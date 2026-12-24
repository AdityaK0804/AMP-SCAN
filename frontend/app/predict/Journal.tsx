"use client";
import { useRef, useState, useEffect } from "react";
import {
  ArrowDown,
  ChevronLeft,
  ChevronRight,
  Plus,
  X,
  BookOpen,
  Bookmark,
  Play,
  Check,
} from "lucide-react";
import Mark from "@/components/Mark";

type Entry = {
  label: string;
  body: string;
  date: number;
  view: string;
  /** Absent on entries saved before sequences were wired up. */
  seq?: string;
};
const examples = [
  { title: "Magainin-2", note: "Reading group · Check how the original paper names this peptide before citing it." },
  { title: "LL-37", note: "Lab meeting · Add the source and figure number to the shared reading list." },
];

const storage = "ampscan.preview.journal.1";
export default function Journal({
  status,
  onPlay,
  requestOpen,
}: {
  status: string;
  onPlay: (label: string, note: string, seq?: string) => void;
  requestOpen: number;
}) {
  const [entries, setEntries] = useState<Entry[]>([]);
  const [example, setExample] = useState(0);
  const [page, setPage] = useState(0);
  const [body, setBody] = useState("");
  const [seq, setSeq] = useState("");
  const [notice, setNotice] = useState("");
  const cover = useRef<HTMLButtonElement>(null);
  const leaf = useRef<HTMLElement>(null);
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
  const current = entries[page],
    latest = entries.length;
  const historyStart = Math.max(0, Math.min(page - 1, latest - 3));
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
      setEntries(saved.map(entry => ({
        ...entry,
        label: entry.label.replace(/^DEMO-(\d+)$/, "Entry $1"),
      })));
      setPage(saved.length);
    } catch {
      setNotice("Could not read local history.");
    }
  }, []);
  function open() {
    setPage(entries.length);
    modal.current?.showModal();
    modal.current?.focus({ preventScroll: true });
  }
  useEffect(() => {
    if (requestOpen) modal.current?.showModal();
  }, [requestOpen]);
  function startTurn(direction: number, destination = page + direction) {
    const right = leaf.current;
    if (!right || !direction || turning.current || closing.current || reduced())
      return;
    const sheet = document.createElement("div");
    sheet.className = "turnSheet";
    sheet.setAttribute("aria-hidden", "true");
    sheet.inert = true;
    const face = right.cloneNode(true) as HTMLElement;
    face.removeAttribute("id");
    face.className = "leaf turnFace";
    face.querySelectorAll("[id]").forEach((n) => n.removeAttribute("id"));
    if (direction < 0) {
      const target = entries[destination];
      if (target) {
        const heading = document.createElement("h2"),
          summary = document.createElement("blockquote");
        heading.textContent = target.label;
        summary.textContent = target.body || "No notes added.";
        face.replaceChildren(heading, summary);
      }
    }
    const back = document.createElement("div");
    back.className = "turnBack";
    back.textContent = "AMPscan  ·  " + String(page + 1);
    sheet.append(face, back);
    right.parentElement!.appendChild(sheet);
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
      drag.current?.sheet.remove();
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
    if (end === 1 && direction === 1) setPage(next);
    const animation = sheet.animate(
      [
        { transform: angle(direction, fraction) },
        { transform: angle(direction, end) },
      ],
      {
        duration: Math.max(240, Math.abs(end - fraction) * 720),
        fill: "forwards",
        easing: "cubic-bezier(.22,.55,.25,1)",
      },
    );
    await animation.finished.catch(() => {});
    if (end === 1) setPage(next);
    sheet.remove();
    turning.current = false;
  }
  async function close(after?: () => void) {
    const dialog = modal.current,
      button = cover.current;
    if (!button || !dialog || closing.current) return;
    closing.current = true;
    drag.current?.sheet.remove();
    drag.current = null;
    origin.current = null;
    const spread = dialog.querySelector(".openSpread") as HTMLElement;
    const from = spread.getBoundingClientRect();
    const dest = button.querySelector(".binding")!.getBoundingClientRect();
    if (!reduced()) {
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
  function save(play: boolean) {
    // Trim only. Collapsing whitespace would fold a FASTA header into the
    // residues, and the API would read the whole line as a header.
    const cleaned = seq.trim();
    const record: Entry = {
      label: "Entry " + String(latest + 1).padStart(2, "0"),
      body,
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
    setBody("");
    setSeq("");
    if (play) {
      void close(() => onPlay(record.label, record.body, record.seq));
    }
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
            <button className="closeBook" aria-label="Close notebook" aria-keyshortcuts="Escape"
              title="Close notebook (Esc)" onClick={() => void close()}>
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
              if (target.closest("input,textarea,label,.leaf button")) return;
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
            <aside>
              <h2>
                <BookOpen size={21} />
                History
              </h2>
              <p className="historyStatus" role="status">
                {notice || (page > 0 ? "Drag right to go back" : "Saved in this browser")}
              </p>
              <div className="savedPages">
                {!entries.length && <em>Your saved entries will appear here.</em>}
                {entries.slice(historyStart, historyStart + 3).map((entry, offset) => {
                  const i = historyStart + offset;
                  return (
                    <button
                      key={i}
                      aria-current={page === i ? "page" : undefined}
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
                <h3><Bookmark size={17} /> Examples</h3>
                <section className="sampleTabs">
                  {examples.map((item, i) => (
                    <button key={item.title} aria-pressed={example === i}
                      onClick={() => setExample(i)}>{item.title}</button>
                  ))}
                </section>
                <p aria-live="polite">{examples[example].note}</p>
              </section>
            </aside>
            <section className="leaf" key={page} ref={leaf}>
              <small>
                {current
                  ? new Date(current.date).toLocaleString()
                  : "Microscope"}
              </small>
              {current ? (
                <>
                  <h2>{current.label}</h2>
                  <p>{current.view}</p>
                  {current.seq && <code className="entrySeq">{current.seq}</code>}
                  <blockquote>{current.body || "No notes added."}</blockquote>
                  <button
                    className="inkAction"
                    onClick={() => {
                      void close(() => onPlay(current.label, current.body, current.seq));
                    }}
                  >
                    <Play size={15} />
                    {current.seq ? "Classify again" : "Replay animation"}
                  </button>
                </>
              ) : (
                <>
                  <h2>New entry</h2>
                  <label>
                    Peptide sequence
                    <textarea
                      className="seqField"
                      value={seq}
                      spellCheck={false}
                      placeholder="Enter text here…"
                      maxLength={2000}
                      onChange={(e) => setSeq(e.target.value)}
                    />
                  </label>
                  <p className="seqHint">
                    5 to 100 standard amino acids, or one FASTA record. Leave it empty for the
                    animation alone.
                  </p>
                  <label>
                    Notes
                    <textarea
                      value={body}
                      placeholder="Write a note here…"
                      maxLength={600}
                      onChange={(e) => setBody(e.target.value)}
                    />
                  </label>
                  <p>{status}</p>
                  <div className="journalActions">
                    <button onClick={() => save(false)}>
                      <Check size={16} />
                      Save
                    </button>
                    <button className="inkAction" onClick={() => save(true)}>
                      <Play size={14} />
                      {seq.trim() ? "Save & classify" : "Save & play"}
                    </button>
                  </div>
                </>
              )}
              <span className="dragHint">← Drag or use the arrows →</span>
            </section>
          </div>
        </div>
      </dialog>
    </>
  );
}
