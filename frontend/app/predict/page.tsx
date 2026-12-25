"use client";

import { useEffect, useRef, useState } from "react";
import { useRouter } from "next/navigation";
import Link from "next/link";
import Image from "next/image";
import { ArrowDown, Pencil, RotateCcw } from "lucide-react";
import Journal, { type CommitRecord, type RetryDraft } from "./Journal";
import Mark from "@/components/Mark";
import { health } from "@/lib/reports";
import {
  classifyFailure,
  predictBatch,
  scanProtein,
  scoreWithFallback,
} from "@/lib/ampscanClient";
import { analyzeInput } from "@/lib/sequence";
import Readout, { type Outcome } from "./Readout";
import { Tools, Apparatus } from "./Equipment";
import "./theatre.css";

export default function Theatre() {
  const router = useRouter();
  const [light, setLight] = useState(true);
  const [pull, setPull] = useState(0);
  const [leaving, setLeaving] = useState(false);
  const [name, setName] = useState("");
  const [stage, setStage] = useState<"idle" | "moving" | "finished">("idle");
  const [status, setStatus] = useState("Checking service…");
  const start = useRef<number | null>(null);
  const [requestOpen, setOpen] = useState(0);
  const [memo, setMemo] = useState("");
  const [outcome, setOutcome] = useState<Outcome | null>(null);
  const [lastSeq, setLastSeq] = useState("");
  const [retryDraft, setRetryDraft] = useState<RetryDraft | null>(null);
  const [commitRecord, setCommitRecord] = useState<CommitRecord | null>(null);
  const [notebookOpen, setNotebookOpen] = useState(false);
  const [instantReveal, setInstantReveal] = useState(false);
  const run = useRef(0);
  const dismiss = useRef<HTMLButtonElement>(null);
  const reduced = () => matchMedia("(prefers-reduced-motion: reduce)").matches;

  useEffect(() => {
    let active = true;
    health()
      .then((data) => {
        if (!active) return;
        setStatus(
          data.ready
            ? "Service ready"
            : "Scoring unavailable. Notes save locally.",
        );
      })
      .catch(() => {
        if (active) setStatus("Service offline. Notes save locally.");
      });
    router.prefetch("/");
    return () => {
      active = false;
    };
  }, [router]);

  useEffect(() => {
    if (!leaving) return;
    const timer = setTimeout(() => router.push("/"), reduced() ? 0 : 570);
    return () => clearTimeout(timer);
  }, [leaving, router]);

  useEffect(() => {
    if (stage === "finished") dismiss.current?.focus({ preventScroll: true });
  }, [stage]);

  useEffect(() => {
    if (stage !== "moving") return;
    const timer = setTimeout(
      () => setStage("finished"),
      reduced() ? 0 : 3950,
    );
    return () => clearTimeout(timer);
  }, [stage]);

  /** Starts the instrument animation (or jumps straight to readout when `instant`
   *  is enabled) and routes single/batch/scan sequences in parallel. */
  function play(
    label: string,
    note: string,
    seq = "",
    fromHistory = false,
    instant = false,
  ) {
    if (stage !== "idle") return;
    setName(label);
    setMemo(note);
    // Bump first: a sequence-free playback must also drop a pending response,
    // or it would land under this entry's name.
    const token = ++run.current;
    const trimmed = seq.trim();
    setLastSeq(trimmed);
    const skip = Boolean(instant && trimmed);
    setInstantReveal(skip);
    setStage(skip ? "finished" : "moving");
    if (!trimmed) {
      setOutcome(null);
      return;
    }

    const analysis = analyzeInput(trimmed);
    if (analysis.kind === "invalid") {
      setOutcome({ kind: "rejected", error: analysis.error });
      return;
    }
    if (analysis.kind === "empty") {
      setOutcome(null);
      return;
    }

    setOutcome({ kind: "scoring" });

    const commitIfNew = () => {
      if (!fromHistory) {
        setCommitRecord({ label, seq: trimmed, nonce: token });
      }
    };

    const handleFailure = async (err: unknown) => {
      const failure = await classifyFailure(err);
      if (token !== run.current) return;
      setOutcome(
        failure.kind === "unreachable"
          ? { kind: "offline", detail: failure.detail }
          : failure,
      );
    };

    if (analysis.kind === "batch") {
      predictBatch(analysis.records, { mode: "fast", includeMultitask: false })
        .then((data) => {
          if (token !== run.current) return;
          setOutcome({ kind: "batch", data });
          commitIfNew();
        })
        .catch(handleFailure);
      return;
    }

    if (analysis.kind === "scan") {
      scanProtein(trimmed, { window: 25, step: 1, mode: "fast" })
        .then((data) => {
          if (token !== run.current) return;
          if (!data.valid) {
            setOutcome({ kind: "rejected", error: data.error });
            return;
          }
          setOutcome({ kind: "scan", data });
          commitIfNew();
        })
        .catch(handleFailure);
      return;
    }

    scoreWithFallback(trimmed)
      .then(({ result, auxSkipped }) => {
        if (token !== run.current) return;
        if (result.valid) {
          setOutcome({ kind: "scored", data: result, auxSkipped });
          commitIfNew();
        } else {
          setOutcome({ kind: "rejected", error: result.error });
        }
      })
      .catch(handleFailure);
  }

  const isProblem =
    outcome !== null &&
    (outcome.kind === "rejected" ||
      outcome.kind === "offline" ||
      outcome.kind === "failed" ||
      outcome.kind === "no-weights");

  const problemMessage =
    outcome?.kind === "rejected"
      ? outcome.error
      : outcome && "detail" in outcome
        ? outcome.detail
        : "";

  return (
    <main
      className={
        "theatre " +
        "scope " +
        stage +
        (light ? " lit" : " dim") +
        (leaving ? " exiting" : "") +
        (instantReveal ? " instant" : "")
      }
    >
      <header>
        <Link href="/">
          <Mark />
          AMPscan
        </Link>
        <span>Microscope</span>
      </header>
      <section className="stage">
        <Image
          className="rearWall"
          priority
          fill
          sizes="100vw"
          src="/media/optics-wall.webp"
          alt=""
        />
        <div className="lighting" />
        <div className="tableTop" aria-hidden="true">
          {Array.from({ length: 9 }, (_, i) => (
            <div key={i} />
          ))}
        </div>
        <div className="cabinet" aria-hidden="true">
          {[0, 1, 2].map((n) => (
            <i key={n} />
          ))}
        </div>
        <Tools scope />
        <div className="instrument">
          <Apparatus scope moving={stage === "moving"} paused={notebookOpen} />
          <button
            type="button"
            disabled={stage !== "idle"}
            aria-label="Look inside the microscope"
            onClick={() => play("Inside the lens", "")}
          />
          <span className="pointerTag">
            <b>2</b>
            Look inside
            <ArrowDown size={16} />
          </span>
        </div>
        <Journal
          requestOpen={requestOpen}
          status={status}
          onPlay={play}
          retryDraft={retryDraft}
          commitRecord={commitRecord}
          onOpenChange={setNotebookOpen}
        />
        <div
          className="pendant"
          style={{ transform: "translateY(" + pull + "px)" }}
        >
          <button
            type="button"
            aria-label="Toggle lamp or pull down to return home"
            aria-pressed={light}
            onPointerDown={(e) => {
              if (!e.isPrimary) return;
              start.current = e.clientY;
              e.currentTarget.setPointerCapture(e.pointerId);
            }}
            onPointerMove={(e) => {
              if (start.current != null)
                setPull(Math.min(110, Math.max(0, e.clientY - start.current)));
            }}
            onPointerUp={(e) => {
              if (start.current === null) return;
              const delta = e.clientY - start.current;
              start.current = null;
              setPull(0);
              if (delta >= 55) setLeaving(true);
              else if (Math.abs(delta) < 10) setLight((v) => !v);
            }}
            onPointerCancel={() => {
              setPull(0);
              start.current = null;
            }}
            onClick={(e) => {
              if (e.detail === 0) setLight((v) => !v);
            }}
            onKeyDown={(e) => {
              if (e.key === "ArrowDown") setLeaving(true);
            }}
          >
            <i />
            <span />
          </button>
          <small>
            {pull >= 55
              ? "Release for home"
              : "Click for light · Pull for home"}
          </small>
        </div>
        {stage !== "idle" && (
          <div className="reveal" aria-live="polite">
            <div className="lens" aria-hidden="true">
              {[0, 1, 2].map((layer) => (
                <div className={"depth depth" + layer} key={layer}>
                  {Array.from({ length: 22 }, (_, i) => {
                    const n = i + layer * 22;
                    return (
                      <i
                        key={n}
                        style={{
                          left: 50 + 50 * Math.sin(n * 47.9) + "%",
                          top: 50 + 50 * Math.cos(n * 7.4) + "%",
                          width: 3 + ((n * 17) % 9) + "%",
                          transform: "rotate(" + n * 43 + "deg)",
                        }}
                      />
                    );
                  })}
                </div>
              ))}
            </div>
            {stage === "finished" && (
              <div className={"demoSlip" + (outcome ? " withReadout" : "")}>
                {outcome ? (
                  <Readout outcome={outcome} title={name} />
                ) : (
                  <>
                    <small>Microscope</small>
                    <h2>{name}</h2>
                    {memo && <blockquote>{memo}</blockquote>}
                    <p>Illustrative animation. No sequence was submitted.</p>
                  </>
                )}
                <div className="readoutActions">
                  {isProblem && lastSeq && (
                    <button
                      ref={dismiss}
                      type="button"
                      onClick={() => {
                        setStage("idle");
                        setOutcome(null);
                        setRetryDraft({
                          seq: lastSeq,
                          error: problemMessage,
                          nonce: Date.now(),
                        });
                      }}
                    >
                      <Pencil size={15} />
                      Edit &amp; retry
                    </button>
                  )}
                  <button
                    ref={isProblem && lastSeq ? undefined : dismiss}
                    type="button"
                    className={isProblem && lastSeq ? "secondaryAction" : undefined}
                    onClick={() => {
                      setStage("idle");
                      setOutcome(null);
                      setOpen((v) => v + 1);
                    }}
                  >
                    <RotateCcw size={16} />
                    Back to notebook
                  </button>
                </div>
              </div>
            )}
          </div>
        )}
      </section>
      <footer>
        <span>Built by BioXtreme</span>
        <Link href="/">Return home ↑</Link>
      </footer>
    </main>
  );
}
