"use client";

import { Suspense, useEffect, useRef, useState } from "react";
import Link from "next/link";
import { useSearchParams } from "next/navigation";
import {
  ArrowRight,
  BookOpen,
  FlaskConical,
  ScanLine,
  PenLine,
  RotateCcw,
  ArrowLeft,
} from "lucide-react";
import Flask from "@/components/Flask";
import Mark from "@/components/Mark";
import { metrics, type MetricsResponse } from "@/lib/reports";
import "./studio.css";
import "./room.css";
import Workbench from "./Workbench";

const views = [
  {
    id: "book",
    label: "Notebook",
    Icon: BookOpen,
    title: "Field notes",
    verb: "Open the notebook",
    action: "Turn the page",
    busy: "Turning the page…",
  },
  {
    id: "bench",
    label: "Lab bench",
    Icon: FlaskConical,
    title: "The lab bench",
    verb: "Select the flask",
    action: "Heat the flask",
    busy: "Warming the flask…",
  },
  {
    id: "slide",
    label: "Slide viewer",
    Icon: ScanLine,
    title: "Slide archive",
    verb: "Load the slide",
    action: "Develop the slide",
    busy: "Developing the slide…",
  },
];
const names = [
  ["Deep", "ampscan_v31_deep_teacher"],
  ["Cascade", "ampscan_v31_cascade"],
  ["Fast", "ampscan_v31_fast_onnx"],
];
type Cohort = NonNullable<
  MetricsResponse["v31_benchmark"]
>["cohort_2b_clean_ood"];
function Emblem() {
  return (
    <svg viewBox="0 0 240 170" className="engraving" aria-hidden="true">
      {Array.from({ length: 36 }, (_, i) => (
        <ellipse
          key={i}
          cx="120"
          cy="85"
          rx="88"
          ry="32"
          transform={"rotate(" + i * 5 + " 120 85)"}
          fill="none"
          stroke="currentColor"
          strokeWidth=".75"
        />
      ))}
      <circle cx="120" cy="85" r="11" fill="currentColor" />
    </svg>
  );
}
function Slide() {
  return (
    <div className="mount">
      <div className="aperture">
        {Array.from({ length: 42 }, (_, i) => (
          <i
            key={i}
            style={{
              left: ((i * 47) % 101) + "%",
              top: ((i * 73) % 97) + "%",
              width: 8 + (i % 5) * 8,
              animationDelay: -i * 0.3 + "s",
            }}
          />
        ))}
      </div>
      <span>AMPscan &nbsp; / &nbsp; 02B</span>
      <b>◉</b>
    </div>
  );
}
function Studio() {
  const params = useSearchParams();
  const v = views.find((x) => x.id === params.get("view")) ?? views[0];
  const [stage, setStage] = useState<"closed" | "write" | "busy" | "done">(
    "closed",
  );
  const [notes, setNotes] = useState("");
  const [cohort, setCohort] = useState<Cohort>();
  const [error, setError] = useState(false);
  const input = useRef<HTMLTextAreaElement>(null);
  useEffect(() => {
    setStage("closed");
    setError(false);
  }, [v.id]);
  useEffect(() => {
    if (stage === "write") input.current?.focus({ preventScroll: true });
    if (stage !== "busy") return;
    let active = true;
    const wait = window.matchMedia("(prefers-reduced-motion:reduce)").matches
      ? 0
      : 1800;

    let reveal = 0;
    const animation = new Promise<void>((resolve) => {
      reveal = window.setTimeout(resolve, wait);
    });
    Promise.all([metrics(), animation])
      .then(([report]) => {
        if (!active) return;
        const result = report?.v31_benchmark?.cohort_2b_clean_ood;
        if (!result?.metrics) throw new Error();
        setCohort(result);
        setStage("done");
      })
      .catch(() => {
        if (active) {
          setError(true);
          setStage("write");
        }
      });
    return () => {
      active = false;
      clearTimeout(reveal);
    };
  }, [stage, v.id]);
  if (!params.has("view") || params.get("view") === "desk")
    return <Workbench flask={<Flask />} />;
  const closed = stage === "closed";
  return (
    <div className={"studio " + v.id + " " + stage}>
      <header>
        <Link href="/" className="studioLogo">
          <Mark /> AMPscan
        </Link>
        <nav aria-label="Choose a design">
          {views.map(({ id, label, Icon }) => (
            <Link
              key={id}
              aria-current={id === v.id ? "page" : undefined}
              href={"/studio?view=" + id}
              scroll={false}
            >
              <Icon size={17} />
              {label}
            </Link>
          ))}
        </nav>
        <Link href="/studio">Workbench ↗</Link>
      </header>
      <main>
        <div className="desk">
          <div className="prop">
            {v.id === "book" ? (
              <div className="journal">
                <div className="leaves" />
                <div className="leather">
                  <small>BIOXTREME</small>
                  <Emblem />
                  <strong>Field Notes</strong>
                  <span>AMPscan · Cohort 2b</span>
                </div>
                <div className="bookmark" />
              </div>
            ) : v.id === "bench" ? (
              <Flask />
            ) : (
              <Slide />
            )}
            {closed && (
              <button
                className="hotspot"
                onClick={() => setStage("write")}
                aria-label={v.verb}
              />
            )}
          </div>
          {closed ? (
            <section className="instructions">
              <h1>{v.title}</h1>
              <p>
                {v.verb} to jot down a question, then reveal the published
                AMPscan benchmark.
              </p>
              <button className="enter" onClick={() => setStage("write")}>
                <PenLine size={18} /> {v.verb}
                <ArrowRight size={18} />
              </button>
            </section>
          ) : (
            <section className="paper">
              {stage === "write" ? (
                <>
                  <button className="return" onClick={() => setStage("closed")}>
                    <ArrowLeft size={15} /> Close
                  </button>
                  <label htmlFor="entry">Research notes</label>
                  <textarea
                    id="entry"
                    ref={input}
                    value={notes}
                    maxLength={420}
                    onChange={(e) => setNotes(e.target.value)}
                    placeholder="What would you like to compare?"
                  />
                  <div className="marginNote">
                    Notes stay in this tab. They don’t affect the scores.
                  </div>
                  {error && (
                    <p role="alert">
                      Report unavailable. Try again when the service is online.
                    </p>
                  )}
                  <button
                    className="enter"
                    onClick={() => {
                      setError(false);
                      setStage("busy");
                    }}
                  >
                    {v.action} <ArrowRight size={17} />
                  </button>
                </>
              ) : stage === "busy" ? (
                <div className="develop" role="status">
                  <v.Icon size={48} />
                  <h2>{v.busy}</h2>
                  <div />
                </div>
              ) : (
                <div className="printout">
                  <small>Published benchmark · Cohort 2b</small>
                  <h2>{cohort?.n?.toLocaleString("en-US")} sequences</h2>
                  {notes && <blockquote>{notes}</blockquote>}
                  <table>
                    <thead>
                      <tr>
                        <th>Model</th>
                        <th>ROC-AUC</th>
                        <th>Accuracy</th>
                      </tr>
                    </thead>
                    <tbody>
                      {names.map(([label, key]) => {
                        const score = cohort?.metrics[key];
                        return (
                          <tr key={key}>
                            <th>{label}</th>
                            <td>{score?.roc_auc?.toFixed(4) ?? "—"}</td>
                            <td>
                              {score?.accuracy != null
                                ? (score.accuracy * 100).toFixed(2) + "%"
                                : "—"}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                  <button className="enter" onClick={() => setStage("write")}>
                    <RotateCcw size={16} />
                    Back to notes
                  </button>
                </div>
              )}
            </section>
          )}
        </div>
      </main>
      <footer>
        <span>Built by BioXtreme</span>
        <span>Design preview · Saved benchmark data only</span>
      </footer>
    </div>
  );
}
export default function Page() {
  return (
    <Suspense>
      <Studio />
    </Suspense>
  );
}
