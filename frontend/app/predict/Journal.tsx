"use client";
import { flushSync } from "react-dom";
import { useMemo, useRef, useState, useEffect } from "react";
import {
  AlertTriangle,
  ArrowDown,
  ChevronLeft,
  ChevronRight,
  Pencil,
  Plus,
  Upload,
  X,
  BookOpen,
  Bookmark,
  Play,
  Check,
} from "lucide-react";
import Mark from "@/components/Mark";
import {
  analyzeInput,
  BATCH_CAP,
  EXAMPLES,
  MAX_UPLOAD_BYTES,
  parseRecords,
} from "@/lib/sequence";

type Entry = {
  label: string;
  body: string;
  date: number;
  view: string;
  /** Absent on entries saved before sequences were wired up. */
  seq?: string;
};

export type RetryDraft = {
  seq: string;
  error: string;
  nonce: number;
};

export type CommitRecord = {
  label: string;
  seq: string;
  nonce: number;
};

const storage = "ampscan.preview.journal.1";
const instantStorage = "ampscan.preview.instant.1";

export default function Journal({
  status,
  onPlay,
  requestOpen,
  retryDraft,
  commitRecord,
  onOpenChange,
}: {
  status: string;
  onPlay: (
    label: string,
    note: string,
    seq?: string,
    fromHistory?: boolean,
    instant?: boolean,
  ) => void;
  requestOpen: number;
  retryDraft?: RetryDraft | null;
  commitRecord?: CommitRecord | null;
  onOpenChange?: (open: boolean) => void;
}) {
  const [entries, setEntries] = useState<Entry[]>([]);
  const [targetPage, setTargetPage] = useState<number | null>(null);
  const sheetRef = useRef<HTMLDivElement>(null);
  const [selected, setPage] = useState<number | null>(null);
  const page = selected ?? entries.length;
  const [seq, setSeq] = useState("");
  const [notice, setNotice] = useState("");
  const [inlineError, setInlineError] = useState("");
  const [uploadedFile, setUploadedFile] = useState<{ name: string; count: number } | null>(null);
  const [dragOver, setDragOver] = useState(false);
  const [instant, setInstant] = useState(false);

  const cover = useRef<HTMLButtonElement>(null);
  const leaf = useRef<HTMLElement>(null);
  const seqField = useRef<HTMLTextAreaElement>(null);
  const fileInput = useRef<HTMLInputElement>(null);
  const turning = useRef(false);
  const closing = useRef(false);
  const drag = useRef<{
    sheet: HTMLElement;
    direction: number;
    fraction: number;
  } | null>(null);
  const reduced = () => matchMedia("(prefers-reduced-motion:reduce)").matches;
  const origin = useRef<{ id: number; x: number; y: number } | null>(null);
  const swiping = useRef(false);
  const modal = useRef<HTMLDialogElement>(null);
  const lastRetryNonce = useRef(0);
  const lastCommitNonce = useRef(0);

  const current = entries[page],
    latest = entries.length;
  const leftPage = Math.min(page, targetPage ?? page);
  const rightPage = Math.max(page, targetPage ?? page);

  const analysis = useMemo(() => analyzeInput(seq), [seq]);

  useEffect(() => {
    try {
      const saved = JSON.parse(localStorage.getItem(storage) ?? "[]");
      if (
        !Array.isArray(saved) ||
        !saved.every(
          (x) =>
            typeof x?.label === "string" &&
            typeof x.body === "string" &&
            typeof x.view === "string" &&
            (x.seq === undefined || typeof x.seq === "string") &&
            Number.isFinite(x.date),
        )
      )
        throw Error();
      setEntries(
        saved.map((entry) => ({
          ...entry,
          label: entry.label.replace(/^DEMO-(\d+)$/, "Entry $1"),
        })),
      );
    } catch {
      setNotice("Could not read local history.");
    }
    try {
      if (localStorage.getItem(instantStorage) === "1") setInstant(true);
    } catch {
      // Ignore storage errors
    }
  }, []);

  function open() {
    setPage(null);
    modal.current?.showModal();
    onOpenChange?.(true);
    modal.current?.focus({ preventScroll: true });
  }

  useEffect(() => {
    if (requestOpen && !modal.current?.open) {
      modal.current?.showModal();
      onOpenChange?.(true);
    }
  }, [requestOpen, onOpenChange]);

  // Restore a rejected or failed submission into the editable draft with its error inline.
  useEffect(() => {
    if (!retryDraft || retryDraft.nonce === lastRetryNonce.current) return;
    lastRetryNonce.current = retryDraft.nonce;
    setPage(null);
    setSeq(retryDraft.seq);
    setInlineError(retryDraft.error);
    setUploadedFile(null);
    if (!modal.current?.open) {
      modal.current?.showModal();
      onOpenChange?.(true);
    }
    requestAnimationFrame(() => seqField.current?.focus({ preventScroll: true }));
  }, [retryDraft, onOpenChange]);

  // Commit a successfully classified draft into local history so failed/rejected runs
  // never pollute the user's saved notebook pages.
  useEffect(() => {
    if (!commitRecord || commitRecord.nonce === lastCommitNonce.current) return;
    lastCommitNonce.current = commitRecord.nonce;
    setEntries((prev) => {
      const record: Entry = {
        label: commitRecord.label,
        body: "",
        date: Date.now(),
        view: "Microscope",
        seq: commitRecord.seq,
      };
      const next = [...prev, record];
      try {
        localStorage.setItem(storage, JSON.stringify(next));
        setNotice("Saved on this device.");
      } catch {
        setNotice("Browser storage unavailable. Saved for this visit only.");
      }
      setPage(prev.length);
      return next;
    });
  }, [commitRecord]);

  function startTurn(direction: number, destination = page + direction) {
    const right = leaf.current;
    if (!right || !direction || turning.current || closing.current || reduced())
      return;
    // Mount both faces before the first pointer frame. The exposed page
    // underneath is already the destination, even during a slow drag.
    flushSync(() => setTargetPage(destination));
    const sheet = sheetRef.current!;
    sheet.style.top = right.offsetTop + "px";
    drag.current = { sheet, direction, fraction: 0 };
    positionSheet(0);
  }
  function angle(direction: number, progress: number) {
    return (
      "rotateY(" + -180 * (direction === 1 ? progress : 1 - progress) + "deg)"
    );
  }
  function positionSheet(fraction: number) {
    const active = drag.current;
    if (!active) return;
    active.fraction = fraction;
    active.sheet.style.transform = angle(active.direction, fraction);
  }
  function moveSheet(px: number) {
    const direction = px < 0 ? 1 : -1;
    if (drag.current?.direction !== direction) {
      if (drag.current) setTargetPage(null);
      drag.current = null;
      if (page + direction < 0 || page + direction > latest) return;
      startTurn(direction);
    }
    positionSheet(
      Math.min(0.94, Math.abs(px) / (leaf.current!.clientWidth * 1.25)),
    );
  }
  async function go(n: number) {
    if (turning.current || closing.current) return;
    const next = Math.max(0, Math.min(latest, n));
    if (!drag.current && next !== page) startTurn(Math.sign(next - page), next);
    const active = drag.current;
    if (!active) {
      setPage(next);
      return;
    }
    drag.current = null;
    turning.current = true;
    const { sheet, direction, fraction } = active;
    const end = next === page ? 0 : 1;
    const animation = sheet.animate(
      [
        { transform: angle(direction, fraction) },
        { transform: angle(direction, end) },
      ],
      {
        duration: Math.max(240, Math.abs(end - fraction) * 520),
        fill: "forwards",
        easing: "cubic-bezier(.22,.55,.25,1)",
      },
    );
    await animation.finished.catch(() => {});
    if (!closing.current) {
      flushSync(() => {
        setPage(next);
        setTargetPage(null);
      });
    }
    turning.current = false;
  }
  async function close(after?: () => void, skipAnimation = false) {
    const dialog = modal.current,
      button = cover.current;
    if (!button || !dialog || closing.current) return;
    closing.current = true;
    flushSync(() => setTargetPage(null));
    drag.current = null;
    origin.current = null;
    const spread = dialog.querySelector(".openSpread") as HTMLElement;
    const from = spread.getBoundingClientRect();
    const dest = button.querySelector(".binding")!.getBoundingClientRect();
    if (!reduced() && !skipAnimation) {
      dialog.classList.add("shutting");
      const shell = button
        .querySelector(".coverFace")!
        .cloneNode(true) as HTMLElement;
      shell.classList.add("closingCover");
      spread.appendChild(shell);
      const narrow = innerWidth <= 650;
      const width = narrow ? from.width : from.width / 2;
      const x = dest.left + dest.width / 2 - (from.right - width / 2);
      const y = dest.top + dest.height / 2 - (from.top + from.height / 2);
      const flight = spread.animate(
        [
          { transform: "none", offset: 0 },
          {
            transform:
              "translateX(" +
              -width * (narrow ? 0 : 0.24) +
              "px) rotateZ(-2deg)",
            offset: 0.42,
          },
          {
            transform:
              "translate(" +
              x +
              "px," +
              y +
              "px) perspective(900px) rotateX(48deg) rotateZ(-9deg) scale(" +
              dest.width / width +
              "," +
              (dest.height / from.height) * 1.48 +
              ")",
            offset: 1,
          },
        ],
        { duration: 880, easing: "cubic-bezier(.36,0,.3,1)", fill: "both" },
      );
      await flight.finished.catch(() => {});
      flight.cancel();
      shell.remove();
    }
    dialog.close();
    dialog.classList.remove("shutting");
    closing.current = false;
    after?.();
  }

  async function ingestFile(file: File) {
    if (file.size > MAX_UPLOAD_BYTES) {
      setInlineError(
        `File is too large (${(file.size / (1024 * 1024)).toFixed(1)} MB). Keep FASTA uploads under 2 MB.`,
      );
      return;
    }
    try {
      const text = await file.text();
      const trimmed = text.trim();
      if (!trimmed) {
        setInlineError(`"${file.name}" is empty.`);
        return;
      }
      const recs = parseRecords(trimmed);
      setSeq(trimmed);
      setUploadedFile({ name: file.name, count: recs.length });
      const check = analyzeInput(trimmed);
      setInlineError(check.kind === "invalid" ? check.error : "");
      requestAnimationFrame(() => seqField.current?.focus({ preventScroll: true }));
    } catch {
      setInlineError(`Could not read "${file.name}".`);
    }
  }

  function clearUploadedFile() {
    setUploadedFile(null);
    if (fileInput.current) fileInput.current.value = "";
  }

  function loadExample(exampleSeq: string) {
    setPage(null);
    clearUploadedFile();
    setSeq(exampleSeq);
    setInlineError("");
    requestAnimationFrame(() => seqField.current?.focus({ preventScroll: true }));
  }

  function nextLabel(): string {
    if (uploadedFile) {
      const stem = uploadedFile.name.replace(/\.[^.]+$/, "").trim();
      if (stem) return stem;
    }
    return "Entry " + String(latest + 1).padStart(2, "0");
  }

  function save(play: boolean) {
    // Trim only. Collapsing whitespace would fold a FASTA header into the
    // residues, and the API would read the whole line as a header.
    const cleaned = seq.trim();
    const check = analyzeInput(cleaned);

    if (check.kind === "invalid") {
      setInlineError(check.error);
      seqField.current?.focus({ preventScroll: true });
      return;
    }

    setInlineError("");
    const label = nextLabel();

    if (play && cleaned) {
      // Defer persisting to History until scoring succeeds so rejected/offline runs
      // don't leave broken entries behind.
      setSeq("");
      clearUploadedFile();
      void close(() => onPlay(label, "", cleaned, false, instant), instant);
      return;
    }

    const record: Entry = {
      label,
      body: "",
      date: Date.now(),
      view: "Microscope",
      seq: cleaned,
    };
    const next = [...entries, record];
    try {
      localStorage.setItem(storage, JSON.stringify(next));
      setNotice("Saved on this device.");
    } catch {
      setNotice("Browser storage unavailable. Saved for this visit only.");
    }
    setEntries(next);
    setPage(latest);
    setSeq("");
    clearUploadedFile();
    if (play) {
      void close(() => onPlay(record.label, record.body, record.seq, true));
    }
  }

  function hintText(): string {
    if (analysis.kind === "single") {
      return `1 peptide (${analysis.record.seq.length} aa) · Ready to classify.`;
    }
    if (analysis.kind === "scan") {
      return `${analysis.record.seq.length} aa protein · Will run sliding-window scan.`;
    }
    if (analysis.kind === "batch") {
      const parts = [`${analysis.records.length} FASTA records · Batch scoring`];
      if (analysis.invalidCount > 0) parts.push(`${analysis.invalidCount} invalid will be flagged`);
      if (analysis.truncated) parts.push(`capped at ${BATCH_CAP}`);
      return parts.join(" · ") + ".";
    }
    return "5–100 standard amino acids, multi-FASTA, or >100 aa protein to scan.";
  }

  function primaryActionLabel(): string {
    if (analysis.kind === "batch") return `Score batch (${analysis.records.length})`;
    if (analysis.kind === "scan") return "Scan protein";
    if (seq.trim()) return "Save & classify";
    return "Save & play";
  }

  function renderHistory(index: number, moving = false) {
    const historyStart = Math.max(0, Math.min(index - 1, latest - 3));
    return (
      <aside className={moving ? "turnBack" : undefined}>
        <h2>
          <BookOpen size={21} />
          History
        </h2>
        <p className="historyStatus" role="status">
          {notice || (index > 0 ? "Drag right to go back" : "Saved in this browser")}
        </p>
        <div className="savedPages">
          {!entries.length && <em>Your saved entries will appear here.</em>}
          {entries.slice(historyStart, historyStart + 3).map((entry, offset) => {
            const i = historyStart + offset;
            return (
              <button
                key={i}
                aria-current={index === i ? "page" : undefined}
                onClick={() => go(i)}
              >
                <span>{String(i + 1).padStart(2, "0")}</span>
                {entry.label}
              </button>
            );
          })}
        </div>
        {latest > 3 && (
          <button className="lastSaved" onClick={() => go(latest - 1)}>
            Latest saved entry ↗
          </button>
        )}
        <section className="noteSamples" aria-label="Examples">
          <h3>
            <Bookmark size={17} /> Examples
          </h3>
          <div className="exampleChips">
            {EXAMPLES.map((ex) => (
              <button
                key={ex.id}
                type="button"
                className="exampleChip"
                title={ex.note}
                onClick={() => loadExample(ex.seq)}
              >
                {ex.name}
              </button>
            ))}
          </div>
        </section>
      </aside>
    );
  }

  function renderLeaf(index: number, moving = false) {
    const current = entries[index];
    return (
      <section className={moving ? "leaf turnFace" : "leaf"} ref={moving ? undefined : leaf}>
        <small>{current ? new Date(current.date).toLocaleString() : "Microscope"}</small>
        {current ? (
          <>
            <h2>{current.label}</h2>
            <p>{current.view}</p>
            {current.seq && <code className="entrySeq">{current.seq}</code>}
            {current.body && <blockquote>{current.body}</blockquote>}
            <div className="journalActions">
              <button
                className="inkAction"
                onClick={() => {
                  const skip = Boolean(instant && current.seq);
                  void close(
                    () => onPlay(current.label, current.body, current.seq, true, skip),
                    skip,
                  );
                }}
              >
                <Play size={15} />
                {current.seq ? "Classify again" : "Replay animation"}
              </button>
              {current.seq && (
                <button
                  type="button"
                  onClick={() => {
                    setPage(null);
                    clearUploadedFile();
                    setSeq(current.seq ?? "");
                    setInlineError("");
                    requestAnimationFrame(() => seqField.current?.focus({ preventScroll: true }));
                  }}
                >
                  <Pencil size={14} />
                  Edit as new
                </button>
              )}
            </div>
          </>
        ) : (
          <>
            <h2>New entry</h2>
            <div className="seqHeader">
              <label htmlFor={moving ? undefined : "notebook-seq-input"}>
                Peptide or FASTA sequence
              </label>
              <button
                type="button"
                className="uploadFastaBtn"
                onClick={() => fileInput.current?.click()}
              >
                <Upload size={13} />
                Upload FASTA
              </button>
              {!moving && (
                <input
                  ref={fileInput}
                  type="file"
                  accept=".fa,.fasta,.faa,.txt"
                  className="sr-only"
                  aria-label="Upload FASTA file"
                  onChange={(e) => {
                    const f = e.target.files?.[0];
                    if (f) void ingestFile(f);
                    e.target.value = "";
                  }}
                />
              )}
            </div>
            <textarea
              id={moving ? undefined : "notebook-seq-input"}
              ref={moving ? undefined : seqField}
              className={
                "seqField" +
                (inlineError ? " isInvalid" : "") +
                (dragOver ? " isDragOver" : "")
              }
              value={seq}
              spellCheck={false}
              placeholder="Paste amino acids, multi-FASTA, or drop a .fasta file…"
              aria-invalid={inlineError ? true : undefined}
              aria-describedby={inlineError ? "notebook-seq-error notebook-seq-hint" : "notebook-seq-hint"}
              onChange={(e) => {
                setSeq(e.target.value);
                if (inlineError) setInlineError("");
                if (uploadedFile && !e.target.value.trim()) clearUploadedFile();
              }}
              onDragOver={(e) => {
                e.preventDefault();
                setDragOver(true);
              }}
              onDragLeave={() => setDragOver(false)}
              onDrop={(e) => {
                e.preventDefault();
                setDragOver(false);
                const f = e.dataTransfer?.files?.[0];
                if (f) void ingestFile(f);
              }}
            />
            {uploadedFile && (
              <div className="fileChipRow">
                <span className="fileChip">
                  {uploadedFile.name} · {uploadedFile.count} record
                  {uploadedFile.count === 1 ? "" : "s"}
                  <button
                    type="button"
                    aria-label="Clear uploaded file"
                    onClick={() => {
                      setSeq("");
                      setInlineError("");
                      clearUploadedFile();
                    }}
                  >
                    <X size={12} />
                  </button>
                </span>
              </div>
            )}
            {inlineError && (
              <p id="notebook-seq-error" className="seqError" role="alert">
                <AlertTriangle size={14} aria-hidden="true" />
                <span>{inlineError}</span>
              </p>
            )}
            <p id="notebook-seq-hint" className="seqHint">
              {hintText()}
            </p>
            <div className="serviceRow">
              <span className="serviceLine">{status}</span>
              <label className="instantToggle">
                <input
                  type="checkbox"
                  checked={instant}
                  onChange={(e) => {
                    const checked = e.target.checked;
                    setInstant(checked);
                    try {
                      localStorage.setItem(instantStorage, checked ? "1" : "0");
                    } catch {
                      // Ignore storage errors
                    }
                  }}
                />
                <span>Instant readout</span>
              </label>
            </div>
            <div className="journalActions">
              <button type="button" onClick={() => save(false)}>
                <Check size={16} />
                Save
              </button>
              <button type="button" className="inkAction" onClick={() => save(true)}>
                <Play size={14} />
                {primaryActionLabel()}
              </button>
            </div>
          </>
        )}
        <span className="dragHint">← Drag or use the arrows →</span>
      </section>
    );
  }

  return (
    <>
      <button
        className="closedLog"
        ref={cover}
        aria-label="Open lab notebook"
        onClick={open}
      >
        <span className="pointerTag">
          <b>1</b>Open notebook
          <ArrowDown size={16} />
        </span>
        <span className="binding">
          <span className="coverFace">
            <Mark />
            <strong>Lab Notebook</strong>
            <small>AMPscan</small>
          </span>
        </span>
      </button>
      <dialog
        ref={modal}
        className="notebook"
        aria-label="Lab notebook"
        onClose={() => onOpenChange?.(false)}
        onCancel={(e) => {
          e.preventDefault();
          void close();
        }}
        onClick={(e) => {
          if (e.target === e.currentTarget) void close();
        }}
        onKeyDown={(e) => {
          if ((e.target as HTMLElement).matches("input,textarea")) return;
          if (e.key === "ArrowLeft") go(page - 1);
          if (e.key === "ArrowRight") go(page + 1);
        }}
      >
        <div className="journalBody">
          <div className="journalBar">
            <button
              disabled={!page}
              aria-label="Previous page"
              onClick={() => go(page - 1)}
            >
              <ChevronLeft size={19} />
            </button>
            <span>
              Page {page + 1} of {latest + 1}
            </span>
            <button
              disabled={!current}
              aria-label="Next page"
              onClick={() => go(page + 1)}
            >
              <ChevronRight size={19} />
            </button>
            <button className="newPage" onClick={() => go(latest)}>
              <Plus size={16} />
              New entry
            </button>
            <button
              className="closeBook"
              aria-label="Close notebook"
              aria-keyshortcuts="Escape"
              title="Close notebook (Esc)"
              onClick={() => void close()}
            >
              <kbd aria-hidden="true">Esc</kbd>
              <X size={20} />
            </button>
          </div>
          <div
            className="openSpread"
            onPointerDown={(e) => {
              if (!e.isPrimary || e.button !== 0 || turning.current || closing.current) return;
              swiping.current = false;
              const target = e.target as HTMLElement;
              if (target.closest("input,textarea,label,.leaf button,.noteSamples button")) return;
              origin.current = { id: e.pointerId, x: e.clientX, y: e.clientY };
              // Preserve the original button as the tap target until a drag starts.
              target.setPointerCapture(e.pointerId);
            }}
            onPointerMove={(e) => {
              const start = origin.current;
              if (!start || e.pointerId !== start.id) return;
              const dx = e.clientX - start.x;
              if (!swiping.current) {
                if (Math.abs(dx) < 6) return;
                if (Math.abs(dx) < Math.abs(e.clientY - start.y)) {
                  origin.current = null;
                  return;
                }
                swiping.current = true;
                e.currentTarget.setPointerCapture(e.pointerId);
              }
              moveSheet(dx);
            }}
            onPointerCancel={(e) => {
              if (origin.current?.id !== e.pointerId) return;
              origin.current = null;
              void go(page);
            }}
            onPointerUp={(e) => {
              const start = origin.current;
              if (!start || start.id !== e.pointerId) return;
              origin.current = null;
              if (!swiping.current) return;
              const dx = e.clientX - start.x;
              void go(page + (dx > 42 ? -1 : dx < -42 ? 1 : 0));
            }}
            onClickCapture={(e) => {
              if (swiping.current && e.detail > 0) e.stopPropagation();
            }}
          >
            {renderHistory(leftPage)}
            {renderLeaf(rightPage)}
            {targetPage !== null && (
              <div className="turnSheet" ref={sheetRef} aria-hidden="true" inert>
                {renderLeaf(leftPage, true)}
                {renderHistory(rightPage, true)}
              </div>
            )}
          </div>
        </div>
      </dialog>
    </>
  );
}
