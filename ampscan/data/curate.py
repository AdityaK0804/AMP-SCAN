"""Shortcut-free v3 multi-source dataset curation for AMPscan.

Ingests all downloaded real scientific datasets from `data/raw_v3/`, enforces:
  - Strict canonical 20-AA alphabet (`AA20`) with ZERO `X` characters in canonical datasets
    (eliminating the 100%-precision `X` shortcut discovered in v1/v1.1).
  - Exclusion of computationally predicted `Candidate AMP` records from DRAMP `specific_amps.xlsx`.
  - Clean separation of natural vs synthetic/patent origin metadata.
  - Explicit quarantine (drop) of cross-class exact sequence collisions rather than blind override.
  - Extraction of experimentally inactive GRAMPA peptides (`min_log10_MIC > 2.0`, i.e., >100 uM)
    as real lab-tested hard negatives (when absent from all positive AMP databases).
  - Multi-task auxiliary tables:
      * `mic_regression_v3.parquet` (quantitative log10 MIC uM across major pathogens from GRAMPA)
      * `toxicity_v3.parquet` (experimental hemolysis, cytotoxicity & combined toxicity from CHAMP)
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

from ampscan.constants import AA20_SET, MAX_LEN, MIN_LEN, PROCESSED_V3_DIR, RAW_V3_DIR

SYNTHETIC_RE = re.compile(r"synthetic|construct|engineered|designed|de novo|artificial|patent", re.IGNORECASE)


def parse_fasta(path: Path) -> list[tuple[str, str]]:
    records: list[tuple[str, str]] = []
    hdr: str | None = None
    chunks: list[str] = []
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if hdr is not None:
                    records.append((hdr, "".join(chunks)))
                hdr = line[1:].strip()
                chunks = []
            else:
                chunks.append(line)
        if hdr is not None:
            records.append((hdr, "".join(chunks)))
    return records


def normalize_canonical(raw_seq: Any) -> tuple[str | None, str]:
    """Return `(clean_seq, status)` enforcing strict 5-100 aa canonical AA20."""
    if raw_seq is None or (isinstance(raw_seq, float) and pd.isna(raw_seq)):
        return None, "empty"
    s = str(raw_seq).strip().replace(" ", "").replace("\t", "").replace("\r", "").replace("\n", "")
    if not s:
        return None, "empty"
    # Reject lowercase D-amino acids in canonical 20-L-AA corpus (preserve in non_canonical catalog)
    if any("a" <= ch <= "z" for ch in s):
        return None, "contains_d_aa_or_lowercase"
    if not (MIN_LEN <= len(s) <= MAX_LEN):
        return None, "out_of_length_range"
    if not set(s).issubset(AA20_SET):
        return None, "non_canonical_aa"
    return s, "ok"


def stable_seq_id(prefix: str, seq: str) -> str:
    digest = hashlib.sha1(seq.encode("ascii")).hexdigest()[:12].upper()
    return f"{prefix}_{digest}"


def _classify_origin(source_name: str, raw_origin: str = "") -> str:
    if "patent" in source_name or "stapled" in source_name:
        return "synthetic_or_patent"
    if raw_origin and SYNTHETIC_RE.search(raw_origin):
        return "synthetic_or_patent"
    if raw_origin:
        return "natural"
    return "unknown"


def _add_records(
    seq_bucket: dict[str, dict[str, Any]],
    non_canon_rows: list[dict[str, Any]],
    stats: dict[str, dict[str, int]],
    source_tag: str,
    rows: list[tuple[str, Any, str]],
    priority: int,
) -> None:
    """Ingest `(raw_id, raw_seq, origin_hint)` into a class bucket with strict canonical filtering."""
    st = Counter()
    for raw_id, raw_seq, origin_hint in rows:
        st["raw_in"] += 1
        clean, status = normalize_canonical(raw_seq)
        st[status] += 1
        if clean is None:
            if status in ("contains_d_aa_or_lowercase", "non_canonical_aa"):
                non_canon_rows.append(
                    {
                        "source": source_tag,
                        "raw_id": str(raw_id),
                        "reason": status,
                        "raw_seq": str(raw_seq).strip()[:200],
                    }
                )
            continue
        origin = _classify_origin(source_tag, origin_hint)
        if clean not in seq_bucket:
            seq_bucket[clean] = {
                "seq": clean,
                "length": len(clean),
                "starts_m": int(clean.startswith("M")),
                "primary_source": source_tag,
                "primary_raw_id": str(raw_id),
                "priority": priority,
                "sources": {source_tag},
                "origin": origin,
            }
            st["unique_added"] += 1
        else:
            rec = seq_bucket[clean]
            rec["sources"].add(source_tag)
            if priority < rec["priority"]:
                rec["priority"] = priority
                rec["primary_source"] = source_tag
                rec["primary_raw_id"] = str(raw_id)
            if rec["origin"] == "unknown" and origin != "unknown":
                rec["origin"] = origin
            st["dedup_merged"] += 1
    stats[source_tag] = dict(st)


def curate_v3_corpus(
    raw_dir: Path = RAW_V3_DIR,
    out_dir: Path = PROCESSED_V3_DIR,
) -> dict[str, Any]:
    """Curate canonical binary AMP/non-AMP corpus + auxiliary MIC & toxicity tables."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pos_bucket: dict[str, dict[str, Any]] = {}
    neg_bucket: dict[str, dict[str, Any]] = {}
    non_canon_rows: list[dict[str, Any]] = []
    source_stats: dict[str, dict[str, int]] = {}

    # 1. DRAMP 4.0 (prioritize curated general/clinical/stability/expanded/stapled, then patent)
    dramp_dir = raw_dir / "dramp4"
    dramp_specs = [
        ("dramp4_clinical", "clinical_amps.xlsx", 1),
        ("dramp4_stability", "stability_amps.xlsx", 2),
        ("dramp4_general", "general_amps.xlsx", 3),
        ("dramp4_expanded", "expanded_amps.xlsx", 4),
        ("dramp4_specific_stapled", "specific_amps.xlsx", 5),
        ("dramp4_patent", "patent_amps.xlsx", 8),
    ]
    for tag, fname, prio in dramp_specs:
        fp = dramp_dir / fname
        if not fp.exists():
            continue
        df = pd.read_excel(fp)
        if tag == "dramp4_specific_stapled" and "Specific_Type" in df.columns:
            # Exclude unverified computational "Candidate AMP" predictions!
            before = len(df)
            df = df[df["Specific_Type"].astype(str).str.strip().str.lower() != "candidate amp"].copy()
            print(f"  [curate] {tag}: kept {len(df)}/{before} real experimental entries (dropped Candidate AMPs)", flush=True)
        id_col = "DRAMP_ID" if "DRAMP_ID" in df.columns else df.columns[0]
        seq_col = "Sequence" if "Sequence" in df.columns else [c for c in df.columns if "seq" in c.lower()][0]
        src_col = "Source" if "Source" in df.columns else None
        rows = [
            (r[id_col], r[seq_col], str(r[src_col]) if src_col and pd.notna(r[src_col]) else "")
            for _, r in df.iterrows()
        ]
        _add_records(pos_bucket, non_canon_rows, source_stats, tag, rows, priority=prio)

    # 2. GRAMPA (quantitative MIC assays -> split active AMPs vs lab-inactive hard negatives + full MIC table)
    grampa_path = raw_dir / "grampa" / "grampa.csv"
    mic_summary: dict[str, Any] = {}
    if grampa_path.exists():
        gdf = pd.read_csv(grampa_path)
        gdf["seq_clean"] = gdf["sequence"].map(lambda x: normalize_canonical(x)[0])
        gdf_canon = gdf[gdf["seq_clean"].notna()].copy()
        # Unmodified canonical rows for binary active/inactive classification
        unmod = gdf_canon[~gdf_canon["is_modified"].astype(bool)] if "is_modified" in gdf_canon.columns else gdf_canon
        seq_mic = unmod.groupby("seq_clean")["value"].agg(["min", "median", "count"]).reset_index()

        # Clearly active AMPs: min log10(MIC uM) <= 1.5 (<= 31.6 uM)
        active_df = seq_mic[seq_mic["min"] <= 1.5]
        _add_records(
            pos_bucket,
            non_canon_rows,
            source_stats,
            "grampa_active_mic",
            [(f"GRAMPA_{i}", r["seq_clean"], "") for i, r in active_df.iterrows()],
            priority=4,
        )

        # Experimentally weak/inactive hard negatives: min log10(MIC uM) > 2.0 (> 100 uM across all tested species)
        inactive_df = seq_mic[seq_mic["min"] > 2.0]
        _add_records(
            neg_bucket,
            non_canon_rows,
            source_stats,
            "grampa_inactive_hard_neg",
            [(f"GRAMPA_INACT_{i}", r["seq_clean"], "experimental_inactive") for i, r in inactive_df.iterrows()],
            priority=1,
        )

        # Build quantitative MIC multi-task table (per canonical sequence across top pathogens)
        top_species = ["E. coli", "S. aureus", "P. aeruginosa", "C. albicans", "B. subtilis", "S. epidermidis"]
        piv = (
            unmod[unmod["bacterium"].isin(top_species)]
            .groupby(["seq_clean", "bacterium"])["value"]
            .median()
            .unstack("bacterium")
        )
        piv.columns = [f"log10_mic_{c.lower().replace('. ', '_').replace(' ', '_')}" for c in piv.columns]
        agg_all = unmod.groupby("seq_clean")["value"].agg(
            min_log10_mic="min",
            median_log10_mic="median",
            n_mic_assays="count",
        )
        mic_df = agg_all.join(piv, how="left").reset_index().rename(columns={"seq_clean": "seq"})
        mic_df["seq_id"] = mic_df["seq"].map(lambda s: stable_seq_id("SEQ", s))
        mic_df.to_parquet(out_dir / "mic_regression_v3.parquet", index=False)
        mic_summary = {
            "n_unique_canonical_unmodified_seqs": int(len(mic_df)),
            "n_total_canonical_unmodified_assays": int(len(unmod)),
            "species_columns": list(piv.columns),
            "per_species_counts": {col: int(mic_df[col].notna().sum()) for col in piv.columns},
        }

    # 3. AMPlify positives + balanced negatives
    amp_dir = raw_dir / "amplify"
    amp_pos_rows: list[tuple[str, str, str]] = []
    for fn in ("AMPlify_AMP_train_common.fa", "AMPlify_AMP_test_common.fa"):
        p = amp_dir / fn
        if p.exists():
            amp_pos_rows.extend((h.split()[0], s, "") for h, s in parse_fasta(p))
    if amp_pos_rows:
        _add_records(pos_bucket, non_canon_rows, source_stats, "amplify_amp", amp_pos_rows, priority=6)

    amp_neg_rows: list[tuple[str, str, str]] = []
    for fn in ("AMPlify_non_AMP_train_balanced.fa", "AMPlify_non_AMP_test_balanced.fa"):
        p = amp_dir / fn
        if p.exists():
            amp_neg_rows.extend((h.split()[0], s, "uniprot_amplify_balanced") for h, s in parse_fasta(p))
    if amp_neg_rows:
        _add_records(neg_bucket, non_canon_rows, source_stats, "amplify_non_amp_balanced", amp_neg_rows, priority=5)

    # 4. amPEPpy positives + length-proportional negatives
    ampep_dir = raw_dir / "ampeppy"
    if (ampep_dir / "M_model_train_AMP_sequence.numbered.fasta").exists():
        rows = [(h.split()[0], s, "") for h, s in parse_fasta(ampep_dir / "M_model_train_AMP_sequence.numbered.fasta")]
        _add_records(pos_bucket, non_canon_rows, source_stats, "ampeppy_amp", rows, priority=7)
    if (ampep_dir / "M_model_train_nonAMP_proplen.fasta").exists():
        rows = [
            (h.split()[0], s, "uniprot_ampeppy_proplen")
            for h, s in parse_fasta(ampep_dir / "M_model_train_nonAMP_proplen.fasta")
        ]
        _add_records(neg_bucket, non_canon_rows, source_stats, "ampeppy_non_amp_proplen", rows, priority=6)

    # 5. UniProtKB / Swiss-Prot Reviewed Cleaved Mature Non-AMP Peptides (Priority 2 — cleanest mature negatives!)
    uniprot_tsv = raw_dir / "uniprot" / "uniprot_mature_non_amps.tsv"
    if uniprot_tsv.exists():
        udf = pd.read_csv(uniprot_tsv, sep="\t")
        for tag, grp in udf.groupby("query_tag"):
            rows = [
                (f"{r['accession']}_{r['start']}_{r['end']}", r["seq"], f"uniprot_{tag}")
                for _, r in grp.iterrows()
            ]
            _add_records(neg_bucket, non_canon_rows, source_stats, f"uniprot_{tag}", rows, priority=2)

    # 6. CHAMP / AMPToxPred Experimental Toxicity / Hemolysis / Cytotoxicity Auxiliary Table
    champ_dir = raw_dir / "champ"
    tox_summary: dict[str, Any] = {}
    if champ_dir.exists():
        tox_maps: dict[str, dict[str, set[int]]] = {
            "combined_toxicity": defaultdict(set),
            "hemolysis": defaultdict(set),
            "cytotoxicity": defaultdict(set),
        }
        file_groups = {
            "combined_toxicity": ("complete_train.csv", "complete_valid.csv", "complete_test.csv"),
            "hemolysis": ("hemolysis_train.csv", "hemolysis_valid.csv", "hemolysis_test.csv"),
            "cytotoxicity": ("cytotoxicity_train.csv", "cytotoxicity_valid.csv", "cytotoxicity_test.csv"),
        }
        for task, fnames in file_groups.items():
            for fn in fnames:
                fp = champ_dir / fn
                if not fp.exists():
                    continue
                cdf = pd.read_csv(fp)
                for _, r in cdf.iterrows():
                    clean, _ = normalize_canonical(r["sequence"])
                    if clean is not None:
                        tox_maps[task][clean].add(int(r["label"]))

        all_tox_seqs = sorted(set().union(*[set(m.keys()) for m in tox_maps.values()]))
        tox_rows = []
        conflicts = Counter()
        for seq in all_tox_seqs:
            row: dict[str, Any] = {"seq_id": stable_seq_id("SEQ", seq), "seq": seq, "length": len(seq)}
            for task, mp in tox_maps.items():
                vals = mp.get(seq)
                if not vals:
                    row[task] = None
                elif len(vals) == 1:
                    row[task] = next(iter(vals))
                else:
                    row[task] = None
                    conflicts[task] += 1
            tox_rows.append(row)
        tox_df = pd.DataFrame(tox_rows)
        tox_df.to_parquet(out_dir / "toxicity_v3.parquet", index=False)
        tox_summary = {
            "n_unique_canonical_seqs": int(len(tox_df)),
            "label_counts": {
                task: {
                    "pos": int((tox_df[task] == 1).sum()),
                    "neg": int((tox_df[task] == 0).sum()),
                    "conflicts_dropped": int(conflicts[task]),
                }
                for task in tox_maps
            },
        }

    # 7. Cross-class exact conflict adjudication -> QUARANTINE & DROP (no blind override!)
    exact_conflicts = sorted(set(pos_bucket.keys()) & set(neg_bucket.keys()))
    conflict_rows = []
    for seq in exact_conflicts:
        p_rec = pos_bucket.pop(seq)
        n_rec = neg_bucket.pop(seq)
        conflict_rows.append(
            {
                "seq": seq,
                "length": len(seq),
                "pos_sources": ",".join(sorted(p_rec["sources"])),
                "neg_sources": ",".join(sorted(n_rec["sources"])),
            }
        )
    pd.DataFrame(conflict_rows).to_csv(out_dir / "cross_class_conflicts_v3.tsv", sep="\t", index=False)

    # 8. Assemble master canonical binary table
    master_rows: list[dict[str, Any]] = []
    for label, prefix, bucket in ((1, "V3_POS", pos_bucket), (0, "V3_NEG", neg_bucket)):
        for seq in sorted(bucket.keys()):
            rec = bucket[seq]
            master_rows.append(
                {
                    "id": stable_seq_id(prefix, seq),
                    "seq": seq,
                    "label": label,
                    "length": rec["length"],
                    "starts_m": rec["starts_m"],
                    "primary_source": rec["primary_source"],
                    "primary_raw_id": rec["primary_raw_id"],
                    "all_sources": ",".join(sorted(rec["sources"])),
                    "n_sources": len(rec["sources"]),
                    "origin": rec["origin"],
                    "is_mature_negative": int(
                        label == 0
                        and (
                            rec["primary_source"].startswith("uniprot_")
                            or rec["primary_source"] == "grampa_inactive_hard_neg"
                        )
                    ),
                }
            )
    master_df = pd.DataFrame(master_rows)
    master_df.to_parquet(out_dir / "canonical_pool_v3.parquet", index=False)
    pd.DataFrame(non_canon_rows).to_parquet(out_dir / "non_canonical_catalog.parquet", index=False)

    pos_df = master_df[master_df["label"] == 1]
    neg_df = master_df[master_df["label"] == 0]
    audit = {
        "alphabet": "strict_AA20_no_X",
        "length_range": [MIN_LEN, MAX_LEN],
        "n_pos_canonical": int(len(pos_df)),
        "n_neg_canonical": int(len(neg_df)),
        "n_total_canonical": int(len(master_df)),
        "n_cross_class_exact_conflicts_quarantined": len(exact_conflicts),
        "n_non_canonical_archived": len(non_canon_rows),
        "pos_median_length": float(pos_df["length"].median()) if len(pos_df) else 0.0,
        "neg_median_length": float(neg_df["length"].median()) if len(neg_df) else 0.0,
        "pos_starts_m_rate": round(float(pos_df["starts_m"].mean()), 4) if len(pos_df) else 0.0,
        "neg_starts_m_rate": round(float(neg_df["starts_m"].mean()), 4) if len(neg_df) else 0.0,
        "neg_mature_count": int(neg_df["is_mature_negative"].sum()),
        "neg_mature_starts_m_rate": round(
            float(neg_df.loc[neg_df["is_mature_negative"] == 1, "starts_m"].mean()), 4
        )
        if int(neg_df["is_mature_negative"].sum()) > 0
        else 0.0,
        "pos_by_primary_source": pos_df["primary_source"].value_counts().to_dict(),
        "neg_by_primary_source": neg_df["primary_source"].value_counts().to_dict(),
        "source_ingestion_stats": source_stats,
        "auxiliary_tasks": {
            "mic_regression": mic_summary,
            "toxicity_classification": tox_summary,
        },
    }
    (out_dir / "curation_audit_v3.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(
        f"[curate] Canonical pool ready: {audit['n_pos_canonical']} POS + {audit['n_neg_canonical']} NEG "
        f"(quarantined {len(exact_conflicts)} conflicts; archived {len(non_canon_rows)} non-canonical).",
        flush=True,
    )
    return audit
