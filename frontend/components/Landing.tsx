"use client";
import { useState, useEffect, useRef } from "react";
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

type StatSpec = {
  label: string;
  target: number | undefined;
  format: (v: number) => string;
};

function RibbonStats({ stats }: { stats: StatSpec[] }) {
  const hostRef = useRef<HTMLDivElement>(null);
  const [visible, setVisible] = useState(false);
  const [progress, setProgress] = useState<number[]>(() => stats.map(() => 0));
  const animatedRef = useRef(false);

  const hasData = stats.some((s) => typeof s.target === "number" && Number.isFinite(s.target));

  useEffect(() => {
    const el = hostRef.current;
    if (!el || visible) return;
    if (typeof IntersectionObserver === "undefined") {
      setVisible(true);
      return;
    }
    const io = new IntersectionObserver(
      (entries) => {
        if (entries.some((e) => e.isIntersecting)) {
          setVisible(true);
          io.disconnect();
        }
      },
      { threshold: 0.2 },
    );
    io.observe(el);
    return () => io.disconnect();
  }, [visible]);

  const count = stats.length;

  useEffect(() => {
    if (!visible || !hasData || animatedRef.current) return;
    animatedRef.current = true;

    if (matchMedia("(prefers-reduced-motion: reduce)").matches) {
      setProgress(Array.from({ length: count }, () => 1));
      return;
    }

    const duration = 1400;
    const stagger = 90;
    const start = performance.now();
    let raf = 0;

    function tick(now: number) {
      let done = true;
      const next = Array.from({ length: count }, (_, i) => {
        const elapsed = Math.max(0, now - start - i * stagger);
        const p = Math.min(1, elapsed / duration);
        if (p < 1) done = false;
        return 1 - Math.pow(1 - p, 3);
      });
      setProgress(next);
      if (!done) raf = requestAnimationFrame(tick);
    }

    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [visible, hasData, count]);

  return (
    <div className="ribbon" ref={hostRef}>
      <dl className="wrap">
        {stats.map((s, i) => {
          const finalText = s.target != null ? s.format(s.target) : "—";
          const display =
            s.target != null ? s.format(s.target * (progress[i] ?? 0)) : "—";
          return (
            <div key={s.label}>
              <dt>{s.label}</dt>
              <dd aria-label={finalText}>{display}</dd>
            </div>
          );
        })}
      </dl>
    </div>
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
            <Link
              className="primary"
              href="/predict"
              onPointerEnter={warmScene}
              onFocus={warmScene}
            >
              Classify peptides <ArrowRight size={18} />
            </Link>
            <Link href="/metrics">Explore results</Link>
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
      <RibbonStats
        stats={[
          {
            label: "Test sequences",
            target: cohort?.n,
            format: (v) => Math.round(v).toLocaleString("en-US"),
          },
          {
            label: "Deep ROC-AUC",
            target: cohort?.metrics?.ampscan_v31_deep_teacher?.roc_auc,
            format: (v) => v.toFixed(4),
          },
          {
            label: "Fast sequences / sec",
            target: speed,
            format: (v) => Math.round(v).toLocaleString("en-US"),
          },
          {
            label: "Cascade accuracy",
            target: accuracy != null ? accuracy * 100 : undefined,
            format: (v) => v.toFixed(2) + "%",
          },
        ]}
      />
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
