"use client";
import { useState, useEffect } from "react";
import Link from "next/link";
import { ArrowDown, ArrowRight, ArrowUpRight, Minus, Plus } from "lucide-react";
import Access, { Availability } from "./Access";
import Explorer from "./Explorer";

import Sculpture from "./Sculpture";
import Footer from "./Footer";
import Mark from "./Mark";
import { metrics, type MetricsResponse } from "@/lib/reports";

const models = [
  ["ampscan_v31_deep_teacher", "AMPscan Deep"],
  ["ampscan_v31_cascade", "AMPscan Cascade"],
  ["ampscan_v31_fast_onnx", "AMPscan Fast"],
  ["ai4amp", "AI4AMP"],
  ["macrel", "Macrel"],
  ["amplify", "AMPlify"],
];
const measures = [
  ["roc_auc", "ROC-AUC"],
  ["mcc", "MCC"],
  ["pr_auc", "PR-AUC"],
];
const guide = [
  [
    "Compare models",
    "Change the metric above to reorder all six models. Choose MCC to compare classification performance at the same 0.50 cutoff.",
  ],
  [
    "Read the speed chart",
    "Open the full report. Each horizontal tick represents a tenfold increase in throughput. Models without measured CPU speeds appear only in the table.",
  ],
  [
    "Check performance by length",
    "In the report, compare the two bars for 51–100 amino acids. This analysis uses the internal test set, separate from the external comparison.",
  ],
];
function warmScene() {
  void import("../app/predict/Microscope");
}

function Brand() {
  return (
    <a className="word" href="#top">
      <Mark />
      AMPscan
    </a>
  );
}

export default function Landing({
  kind,
}: {
  kind: "atlas" | "pulse" | "folio";
}) {
  const [data, setData] = useState<MetricsResponse>();
  const [failed, setFailed] = useState(false);
  const [measure, setMeasure] = useState("roc_auc");
  const [open, setOpen] = useState(0);
  useEffect(() => {
    let active = true;
    metrics()
      .then((d) => {
        if (active) setData(d);
      })
      .catch(() => {
        if (active) setFailed(true);
      });
    return () => {
      active = false;
    };
  }, []);
  const cohort = data?.v31_benchmark?.cohort_2b_clean_ood;
  const rows = models
    .map(([id, name]) => ({ name, value: cohort?.metrics?.[id]?.[measure] }))
    .sort((a, b) => (b.value ?? -1) - (a.value ?? -1));
  const speed =
    data?.v31_benchmark?.throughput_cpu_4core?.ampscan_v31_fast_onnx_seq_per_s;
  const accuracy = cohort?.metrics?.ampscan_v31_cascade?.accuracy;
  const atlas = kind === "atlas",
    pulse = kind === "pulse";
  return (
    <div
      id="top"
      className={"design " + kind}
      onClickCapture={(event) => {
        if (
          (event.target as Element).closest("a,button") &&
          !matchMedia("(prefers-reduced-motion: reduce)").matches
        )
          navigator.vibrate?.(9);
      }}
    >
      <header className="wrap">
        <Brand />
        <nav>
          <a href="#comparison">Compare</a>
          <a href="#models">Models</a>
          <a href="#access">Local use</a>
          <Link href="/about">Methods</Link>
        </nav>
        <Link
          className="report"
          href="/predict"
          onPointerEnter={warmScene}
          onFocus={warmScene}
        >
          Classify <ArrowUpRight size={16} />
        </Link>
      </header>
      <section className="intro wrap">
        <Sculpture kind={kind} />
        <div className="copy">
          <h1>
            {atlas ? (
              <>
                Antimicrobial
                <br />
                <em>peptide analysis</em>
              </>
            ) : pulse ? (
              "AMPscan"
            ) : (
              <>
                Peptide
                <br />
                <em>analysis</em>
              </>
            )}
          </h1>
          <p>
            AMPscan estimates whether a peptide sequence has antimicrobial
            activity. Check model performance here before interpreting a
            prediction.
          </p>
          <div className="actions">
            <Link className="primary" href="/metrics">
              Explore results <ArrowRight size={18} />
            </Link>
            <a href="#access">
              Use locally <ArrowDown size={16} />
            </a>
          </div>
          <Availability />
        </div>
      </section>
      <aside className="variants" aria-label="Landing page designs">
        {[
          ["/", "Atlas"],
          ["/pulse", "Pulse"],
          ["/folio", "Folio"],
        ].map(([href, name], i) => (
          <Link
            key={href}
            href={href}
            aria-current={name.toLowerCase() === kind ? "page" : undefined}
          >
            0{i + 1} {name}
          </Link>
        ))}
      </aside>
      <Access report={data?.v31_benchmark} />
      <div className="ribbon">
        <dl className="wrap">
          {[
            [cohort?.n?.toLocaleString("en-US"), "Test sequences"],
            [
              cohort?.metrics?.ampscan_v31_deep_teacher?.roc_auc?.toFixed(4),
              "Deep ROC-AUC",
            ],
            [
              speed?.toLocaleString("en-US", { maximumFractionDigits: 0 }),
              "Fast sequences / sec",
            ],
            [
              accuracy != null ? (accuracy * 100).toFixed(2) + "%" : undefined,
              "Cascade accuracy",
            ],
          ].map(([value, label]) => (
            <div key={label}>
              <dt>{label}</dt>
              <dd>{value ?? "—"}</dd>
            </div>
          ))}
        </dl>
      </div>
      <section className="wrap chapter" id="comparison">
        <div>
          <div className="micro">Cohort 2b</div>
          <h2>
            {atlas
              ? "Model comparison"
              : pulse
                ? "Score spectrum"
                : "A common test"}
          </h2>
          <p>
            All six models were evaluated on the same sequences in Cohort 2b.
            Higher scores indicate better performance on the selected measure.
          </p>
          <Link className="lineLink" href="/metrics">
            See data and CPU speeds <ArrowUpRight size={17} />
          </Link>
        </div>
        <div>
          <div className="chooser">
            {measures.map(([id, label]) => (
              <button
                key={id}
                aria-pressed={id === measure}
                onClick={() => setMeasure(id)}
              >
                {label}
              </button>
            ))}
          </div>
          {cohort?.metrics ? (
            <div className="race" aria-live="polite" key={measure}>
              {rows.map(({ name, value }, i) => (
                <div
                  className="ranking"
                  key={name}
                  style={{ animationDelay: i * 50 + "ms" }}
                >
                  <span>{name}</span>
                  <div>
                    <i
                      className={name.startsWith("AMPscan") ? "ours" : ""}
                      style={{ width: (value ?? 0) * 100 + "%" }}
                    />
                  </div>
                  <b>{value?.toFixed(4) ?? "—"}</b>
                </div>
              ))}
            </div>
          ) : (
            <p role="status">
              {failed || data
                ? "Benchmark unavailable. Check the reporting service."
                : "Reading the report…"}
            </p>
          )}
        </div>
      </section>
      <Explorer kind={kind} data={data} />
      <section className="wrap chapter" id="guide">
        <div>
          <div className="micro">Reading the data</div>
          <h2>
            How to read
            <br />
            the report
          </h2>
          <svg className="guideArt" viewBox="0 0 330 105" aria-hidden="true">
            {Array.from({ length: 42 }, (_, i) => {
              const y = 46 + 32 * Math.sin(i * 0.24 + open);
              return (
                <g key={i} style={{ animationDelay: i * 45 + "ms" }}>
                  <path
                    d={"M" + (5 + i * 7.6) + " " + y + " V" + (92 - y)}
                    stroke="currentColor"
                    opacity=".45"
                  />
                  <circle cx={5 + i * 7.6} cy={y} r={2.5} fill="currentColor" />
                  <circle
                    cx={5 + i * 7.6}
                    cy={92 - y}
                    r={2.5}
                    fill="currentColor"
                  />
                </g>
              );
            })}
          </svg>
        </div>
        <div>
          {guide.map(([title, body], i) => (
            <div className="lesson" key={title}>
              <button
                aria-expanded={open === i}
                onClick={() => setOpen(open === i ? -1 : i)}
              >
                {title}
                {open === i ? <Minus /> : <Plus />}
              </button>
              {open === i && <p>{body}</p>}
            </div>
          ))}
          <Link className="lineLink" href="/metrics">
            Open report <ArrowUpRight size={16} />
          </Link>
        </div>
      </section>
      <Footer />
    </div>
  );
}
