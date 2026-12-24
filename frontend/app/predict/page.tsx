"use client";

import { Suspense, useEffect, useRef, useState } from "react";
import { useSearchParams, useRouter } from "next/navigation";
import Link from "next/link";
import Image from "next/image";
import { FlaskConical, Microscope, ArrowDown, RotateCcw } from "lucide-react";
import Journal from "./Journal";
import Mark from "@/components/Mark";
import { health } from "@/lib/reports";
import { predict, AmpscanApiError } from "@/lib/ampscanClient";
import Readout, { type Outcome } from "./Readout";
import { Tools, Apparatus } from "./Equipment";
import "./theatre.css";

function Theatre() {
  const params = useSearchParams(),
    router = useRouter();
  const scope = params.get("view") !== "flask";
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
            ? "Service ready. Your sequence will be scored for real."
            : "Service is up but no model is loaded, so sequences come back without a score.",
        );
      })
      .catch(() => {
        if (active)
          setStatus("Service unreachable. Notes still save; scoring needs the backend on port 8000.");
      });
    router.prefetch("/");
    return () => {
      active = false;
    };
  }, [router]);
  useEffect(() => {
    setStage("idle");
  }, [scope]);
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
      reduced() ? 0 : scope ? 3950 : 2400,
    );
    return () => clearTimeout(timer);
  }, [stage, scope]);
  /** Starts the instrument animation and, when a sequence came with the entry,
   *  scores it in parallel so the result is ready as the lens comes into focus. */
  function play(label: string, note: string, seq = "") {
    if (stage !== "idle") return;
    setName(label);
    setMemo(note);
    setStage("moving");
    const trimmed = seq.trim();
    if (!trimmed) {
      setOutcome(null);
      return;
    }
    const token = ++run.current;
    setOutcome({ kind: "scoring" });
    predict(trimmed, { mode: "fast" })
      .then((res) => {
        if (token !== run.current) return;
        setOutcome(
          res.valid ? { kind: "scored", data: res } : { kind: "rejected", error: res.error },
        );
      })
      .catch((err: unknown) => {
        if (token !== run.current) return;
        if (err instanceof AmpscanApiError) {
          if (err.isMissingWeights) {
            setOutcome({ kind: "no-weights", detail: err.message });
            return;
          }
          if (err.isUnreachable) {
            setOutcome({
              kind: "offline",
              detail:
                err.status === 0
                  ? err.message
                  : "The page reached its API proxy, but nothing answered on port 8000.",
            });
            return;
          }
          setOutcome({ kind: "failed", detail: err.message });
          return;
        }
        setOutcome({
          kind: "failed",
          detail: err instanceof Error ? err.message : "Unknown error.",
        });
      });
  }
  return (
    <main
      className={
        "theatre " +
        (scope ? "scope " : "boiler ") +
        stage +
        (light ? " lit" : " dim") +
        (leaving ? " exiting" : "")
      }
    >
      <header>
        <Link href="/">
          <Mark />
          AMPscan
        </Link>
        <nav>
          <Link
            href="/predict?view=flask"
            aria-current={!scope ? "page" : undefined}
          >
            <FlaskConical size={17} />
            Flask
          </Link>
          <Link
            href="/predict?view=scope"
            aria-current={scope ? "page" : undefined}
          >
            <Microscope size={17} />
            Microscope
          </Link>
        </nav>
        <span>Classify · Preview</span>
      </header>
      <section className="stage">
        <Image
          className="rearWall"
          priority
          fill
          sizes="100vw"
          src={scope ? "/media/optics-wall.png" : "/media/wall.png"}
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
        <Tools scope={scope} />
        <div className="instrument">
          <Apparatus scope={scope} moving={stage !== "idle"} />
          <button
            type="button"
            disabled={stage !== "idle"}
            aria-label="Play instrument preview"
            onClick={() => play("DEMO-01", "")}
          />
          <span className="pointerTag">
            <b>2</b>
            {scope ? "Look inside" : "Heat the flask"}
            <ArrowDown size={16} />
          </span>
        </div>
        <Journal
          scope={scope}
          requestOpen={requestOpen}
          status={status}
          onPlay={play}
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
            {scope && (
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
            )}
            {stage === "finished" && (
              <div className={"demoSlip" + (outcome ? " withReadout" : "")}>
                {outcome ? (
                  <Readout outcome={outcome} title={name} />
                ) : (
                  <>
                    <small>{scope ? "Microscope" : "Flask"} · Demo only</small>
                    <h2>{name}</h2>
                    {memo && <blockquote>{memo}</blockquote>}
                    <p>Illustrative animation. No sequence was submitted.</p>
                  </>
                )}
                <button
                  ref={dismiss}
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
export default function Page() {
  return (
    <Suspense>
      <Theatre />
    </Suspense>
  );
}
