"use client";

import { useState, useEffect, useRef, type ReactNode } from "react";
import Link from "next/link";
import { ArrowRight, Check, Flame, PenLine, RotateCcw } from "lucide-react";
import Mark from "@/components/Mark";
import { metrics } from "@/lib/reports";

const options = [
  ["ROC-AUC", "roc_auc", "Ranking performance"],
  ["Accuracy", "accuracy", "Correct classifications"],
  ["MCC", "mcc", "Correlation at a 0.50 cutoff"],
];
const models = [
  ["AMPscan Deep", "ampscan_v31_deep_teacher"],
  ["AMPscan Cascade", "ampscan_v31_cascade"],
  ["AMPscan Fast", "ampscan_v31_fast_onnx"],
  ["AI4AMP", "ai4amp"],
  ["Macrel", "macrel"],
  ["AMPlify", "amplify"],
];

type Result = { count: number; scores: number[] };
export default function Workbench({ flask }: { flask: ReactNode }) {
  const [choice, setChoice] = useState(0);
  const [note, setNote] = useState("");
  const [stage, setStage] = useState<"edit" | "busy" | "done" | "failed">(
    "edit",
  );
  const [result, setResult] = useState<Result>();
  const [label, key] = options[choice];
  const busy = stage === "busy",
    done = stage === "done";
  const field = useRef<HTMLTextAreaElement>(null);
  const slip = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (done) slip.current?.focus({ preventScroll: true });
    if (!busy) return;
    let alive = true;
    let timer = 0;
    const reveal = new Promise<void>((resolve) => {
      timer = window.setTimeout(
        resolve,
        matchMedia("(prefers-reduced-motion: reduce)").matches ? 0 : 2450,
      );
    });
    Promise.all([metrics(), reveal])
      .then(([data]) => {
        if (!alive) return;
        const cohort = data?.v31_benchmark?.cohort_2b_clean_ood;
        if (!cohort?.n || !cohort.metrics) throw Error();
        const scores = models.map(([, id]) => cohort.metrics[id]?.[key]);
        if (!scores.every(Number.isFinite)) throw Error();
        setResult({ count: cohort.n, scores });
        setStage("done");
      })
      .catch(() => {
        if (alive) setStage("failed");
      });
    return () => {
      alive = false;
      clearTimeout(timer);
    };
  }, [busy, done, key]);
  function start() {
    if (!busy && !done) setStage("busy");
  }
  return (
    <div className={"room " + stage}>
      <div className="roomNav">
        <Link href="/">
          <Mark />
          AMPscan
        </Link>
        <nav>
          <Link href="/studio?view=book">Other concepts</Link>
          <Link href="/metrics">Full report ↗</Link>
        </nav>
      </div>
      <main className="roomScene">
        <div className="roomHeading">
          <h1>Benchmark workbench</h1>
          <p role="status">
            {busy
              ? "Loading the saved comparison…"
              : done
                ? "The report is in your notebook."
                : "Choose a metric in the book, then tap the flask."}
          </p>
        </div>
        <div className="counter">
          <article className="spread">
            <div className="pageLeft">
              <small>AMPscan · Cohort 2b</small>
              <h2>Field notes</h2>
              <fieldset disabled={busy || done}>
                <legend>Compare models by</legend>
                {options.map(([name, id, detail], i) => (
                  <label key={name}>
                    <input
                      type="radio"
                      name="measure"
                      checked={i === choice}
                      onChange={() => setChoice(i)}
                    />
                    <span>
                      <b>{name}</b>
                      <em>{detail}</em>
                    </span>
                  </label>
                ))}
              </fieldset>
              <span className="folioNo">01</span>
            </div>
            <div className="pageRight">
              <label htmlFor="notes">
                <PenLine size={17} />
                My notes
              </label>
              <textarea
                id="notes"
                ref={field}
                readOnly={busy || done}
                placeholder="Jot down a question…"
                maxLength={220}
                value={note}
                onChange={(e) => setNote(e.target.value)}
              />
              {stage === "failed" ? (
                <p role="alert">Report unavailable or incomplete. Try again.</p>
              ) : (
                <p>
                  Notes stay in this tab. The report uses saved benchmark
                  scores.
                </p>
              )}
              <button className="cook" disabled={busy || done} onClick={start}>
                <Flame size={16} />
                {busy ? "Loading…" : "Reveal scores"}
                <ArrowRight size={16} />
              </button>
              <span className="folioNo">02</span>
              {done && result && (
                <div className="receipt" ref={slip} tabIndex={-1}>
                  <small>
                    <Check size={15} /> Cohort 2b ·{" "}
                    {result.count.toLocaleString("en-US")}
                  </small>
                  <h2>{label}</h2>
                  <dl>
                    {models.map(([name], i) => (
                      <div key={name}>
                        <dt>{name}</dt>
                        <dd>
                          {key === "accuracy"
                            ? (result.scores[i] * 100).toFixed(2) + "%"
                            : result.scores[i].toFixed(4)}
                        </dd>
                      </div>
                    ))}
                  </dl>
                  <button
                    className="cook"
                    onClick={() => {
                      setStage("edit");
                      field.current?.focus({ preventScroll: true });
                    }}
                  >
                    <RotateCcw size={15} />
                    Back to notes
                  </button>
                </div>
              )}
            </div>
          </article>
          <button
            className="flaskProp"
            disabled={busy || done}
            onClick={start}
            aria-label="Heat flask and reveal scores"
          >
            <i />
            <i />
            <i />
            {flask}
            <span>
              {busy ? "Heating…" : done ? "Report ready" : "Tap to heat"}
            </span>
          </button>
        </div>
      </main>
      <footer>
        <span>Built by BioXtreme</span>
        <span>Published benchmark data · No live predictions</span>
      </footer>
    </div>
  );
}
