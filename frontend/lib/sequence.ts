/**
 * Sequence & FASTA parsing and v3.1 strict canonical AA20 validation.
 *
 * Rules mirror `parse_fasta_records` and `validate_peptide` in
 * `ampscan/models/service.py` so client-side checks agree with the API.
 */

export const AA20 = new Set("ACDEFGHIKLMNPQRSTVWY".split(""));
export const MIN_PEPTIDE_LEN = 5;
export const MAX_PEPTIDE_LEN = 100;
export const SCAN_MAX_LEN = 5000;
export const BATCH_CAP = 2000;
export const MAX_UPLOAD_BYTES = 2 * 1024 * 1024; // 2 MB

export type SeqRecord = { id: string; seq: string };

export const EXAMPLES: {
  id: string;
  name: string;
  seq: string;
  note: string;
  tag: string;
}[] = [
  {
    id: "magainin-2",
    name: "Magainin-2",
    seq: "GIGKFLHSAKKFGKAFVGEIMNS",
    note: "23 aa · AMP",
    tag: "23 aa",
  },
  {
    id: "LL-37",
    name: "LL-37",
    seq: "LLGDFFRKSKEKIGKEFKRIVQRIKDFLRNLVPRTES",
    note: "37 aa · AMP",
    tag: "37 aa",
  },
  {
    id: "melittin",
    name: "Melittin",
    seq: "GIGAVLKVLTTGLPALISWIKRKRQQ",
    note: "26 aa · AMP",
    tag: "26 aa",
  },
  {
    id: "hCAP-18",
    name: "hCAP-18",
    seq: "MKTQRDGHSLGRWSLVLLLLGLVMPLAIIAQVLSYKEAVLRAIDGINQRSSDANLYRLLDLDPRPTMDGDPDTPKPVSFTVKETVCPRTTQQSPEDCDFKKDGLVKRCMGTVTLNQARGSFDISCDKDNKRFALLGDFFRKSKEKIGKEFKRIVQRIKDFLRNLVPRTES",
    note: "170 aa · protein scan",
    tag: "170 aa",
  },
];

export const MAGAININ2 = EXAMPLES[0].seq;
export const HCAP18 = EXAMPLES[3].seq;

function cleanSequence(raw: string): string {
  return raw.replace(/\s+/g, "").replace(/\*+$/, "").toUpperCase();
}

export function stripToSequence(raw: string): string {
  const recs = parseRecords(raw);
  return recs[0]?.seq ?? "";
}

/**
 * Parse a single raw sequence or single/multi-record FASTA string into
 * `{ id, seq }` records, matching `ampscan.models.service.parse_fasta_records`.
 */
export function parseRecords(raw: string): SeqRecord[] {
  const text = (raw || "").trim();
  if (!text) return [];
  const lines = text.split(/\r?\n/);
  if (lines.some((ln) => ln.trimStart().startsWith(">"))) {
    const records: SeqRecord[] = [];
    let curId: string | null = null;
    let buf: string[] = [];
    for (const ln of lines) {
      const s = ln.trim();
      if (!s) continue;
      if (s.startsWith(">")) {
        if (curId !== null) {
          records.push({ id: curId, seq: cleanSequence(buf.join("")) });
        }
        const header = s.slice(1).trim();
        curId = header ? header.split(/\s+/)[0] : `seq_${records.length + 1}`;
        buf = [];
      } else {
        buf.push(s);
      }
    }
    if (curId !== null) {
      records.push({ id: curId, seq: cleanSequence(buf.join("")) });
    }
    return records;
  }
  return [{ id: "query_1", seq: cleanSequence(text) }];
}

/** Validate one sequence against v3.1 strict canonical 20-AA and length bounds. */
export function validateSeq(
  seq: string,
  opts: { minLen?: number; maxLen?: number } = {},
): string[] {
  const minLen = opts.minLen ?? MIN_PEPTIDE_LEN;
  const maxLen = opts.maxLen ?? MAX_PEPTIDE_LEN;
  const errors: string[] = [];
  if (!seq) {
    errors.push("Empty sequence.");
    return errors;
  }
  const bad = [...new Set([...seq].filter((c) => !AA20.has(c)))].sort().join("");
  if (bad) {
    errors.push(
      `Non-canonical characters found: ${bad}. Only the 20 standard amino acids (A–Y, excluding B, J, O, U, X, Z) are supported.`,
    );
  }
  if (seq.length < minLen || seq.length > maxLen) {
    errors.push(`Length ${seq.length} aa is outside the ${minLen}–${maxLen} aa peptide range.`);
  }
  return errors;
}

export type InputAnalysis =
  | { kind: "empty" }
  | { kind: "single"; record: SeqRecord }
  | { kind: "scan"; record: SeqRecord }
  | {
      kind: "batch";
      records: SeqRecord[];
      validCount: number;
      invalidCount: number;
      truncated: boolean;
    }
  | { kind: "invalid"; error: string };

/**
 * Inspect raw textarea/FASTA input and determine how Option A should route it:
 *   - empty:   illustrative microscope animation alone
 *   - single:  1 canonical peptide (5–100 aa) → /predict
 *   - scan:    1 canonical protein (101–5,000 aa) → /scan
 *   - batch:   2+ FASTA records (capped at BATCH_CAP) → /predict-batch
 *   - invalid: client-side validation error to surface inline in the notebook
 */
export function analyzeInput(raw: string): InputAnalysis {
  const trimmed = raw.trim();
  if (!trimmed) return { kind: "empty" };

  const recs = parseRecords(trimmed);
  if (!recs.length) return { kind: "empty" };

  if (recs.length === 1) {
    const rec = recs[0];
    if (!rec.seq) {
      return {
        kind: "invalid",
        error: "Empty sequence after stripping FASTA header.",
      };
    }
    const bad = [...new Set([...rec.seq].filter((c) => !AA20.has(c)))].sort().join("");
    if (bad) {
      return {
        kind: "invalid",
        error: `Non-canonical characters found: ${bad}. AMPscan v3.1 requires standard 20-AA sequences.`,
      };
    }
    if (rec.seq.length < MIN_PEPTIDE_LEN) {
      return {
        kind: "invalid",
        error: `Sequence is ${rec.seq.length} aa — minimum supported length is ${MIN_PEPTIDE_LEN} aa.`,
      };
    }
    if (rec.seq.length > SCAN_MAX_LEN) {
      return {
        kind: "invalid",
        error: `Sequence is ${rec.seq.length.toLocaleString()} aa — protein scan supports up to ${SCAN_MAX_LEN.toLocaleString()} aa.`,
      };
    }
    if (rec.seq.length > MAX_PEPTIDE_LEN) {
      return { kind: "scan", record: rec };
    }
    return { kind: "single", record: rec };
  }

  const truncated = recs.length > BATCH_CAP;
  const capped = recs.slice(0, BATCH_CAP);
  let validCount = 0;
  let invalidCount = 0;
  for (const r of capped) {
    if (validateSeq(r.seq).length === 0) validCount++;
    else invalidCount++;
  }
  if (validCount === 0) {
    return {
      kind: "invalid",
      error: `None of the ${capped.length} FASTA records are valid 5–100 aa canonical peptides.`,
    };
  }
  return {
    kind: "batch",
    records: capped,
    validCount,
    invalidCount,
    truncated,
  };
}
