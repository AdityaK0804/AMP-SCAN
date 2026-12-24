"use client";

import { useEffect, useState } from "react";
import { metrics, type MetricsResponse } from "@/lib/reports";

const models = [
  ["ampscan_v31_deep_teacher", "Deep Teacher"],
  ["ampscan_v31_cascade", "Cascade", "ampscan_v31_cascade_live_seq_per_s"],
  ["ampscan_v31_fast_onnx", "Fast", "ampscan_v31_fast_onnx_seq_per_s"],
  ["ai4amp", "AI4AMP"],
  ["macrel", "Macrel", "reference_macrel_onnx_seq_per_s"],
  ["amplify", "AMPlify", "reference_amplify_cpu_seq_per_s"],
  ["v1.1_rf_425d", "Legacy RF"],
];
const fmt = (n?: number, places = 4) =>
  typeof n === "number" && Number.isFinite(n) ? n.toFixed(places) : "—";

export default function Benchmarks() {
  const [report, setReport] = useState<MetricsResponse>();
  const [error, setError] = useState("");
  const [request, setRequest] = useState(0);
  const [metric, setMetric] = useState("roc_auc");
  useEffect(() => {
    let active = true;
    metrics()
      .then((data) => {
        if (!data?.api_version) throw new Error("Unrecognized report format.");
        if (active) setReport(data);
      })
      .catch((err) => {
        if (active) setError(err.message);
      });
    return () => {
      active = false;
    };
  }, [request]);

  const benchmark = report?.v31_benchmark;
  const cohort = benchmark?.cohort_2b_clean_ood;
  const rows = models.map(([key, name, speedKey]) => ({
    name,
    score: cohort?.metrics?.[key],
    speed: benchmark?.throughput_cpu_4core?.[speedKey],
  }));
  const points = rows.flatMap(({ name, score, speed }) => {
    const value = score?.[metric];
    return speed && speed > 0 && typeof value === "number"
      ? [{ name, speed, value }]
      : [];
  });
  const min =
    Math.floor(Math.min(...points.map((p) => p.value)) * 100 - 1) / 100;
  const max =
    Math.ceil(Math.max(...points.map((p) => p.value)) * 100 + 1) / 100;
  const lengths = Object.entries(
    report?.v30_intact_benchmark?.v3_test_length_stratified ?? {},
  );
  const audit = report?.v3_split_audit;
  const hits = audit?.verified_zero_leakage_all_pairs;
  const test = audit?.splits?.test;

  return (
    <div className="space-y-6">
      <header className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <p className="eyebrow">Model evaluation {report?.api_version}</p>
          <h1 className="heading">Benchmarks</h1>
        </div>
        <button
          className="action"
          disabled={!report && !error}
          onClick={() => {
            setError("");
            setReport(undefined);
            setRequest((n) => n + 1);
          }}
        >
          Refresh report ↻
        </button>
      </header>
      {!report ? (
        <p className="panel p-6" role="status">
          {error ? "Report unavailable. " + error : "Loading benchmark data…"}
        </p>
      ) : (
        <>
          <section className="panel p-5 sm:p-8">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <h2>CPU speed and {metric === "roc_auc" ? "ROC-AUC" : "MCC"}</h2>
              <select
                aria-label="Performance metric"
                value={metric}
                onChange={(e) => setMetric(e.target.value)}
              >
                <option value="roc_auc">ROC-AUC</option>
                <option value="mcc">MCC</option>
              </select>
            </div>
            <p className="text-sm text-muted">
              External Cohort 2b ·{" "}
              {cohort?.n?.toLocaleString("en-US") ?? "Unknown number of"}{" "}
              sequences · 4 CPU cores
            </p>
            {points.length ? (
              <figure aria-label="Speed versus score. Exact values in table below.">
                <div className="plot" aria-hidden="true">
                  {[0, 1, 2, 3, 4].map((i) => (
                    <div
                      className="gridline"
                      key={i}
                      style={{ bottom: i * 25 + "%" }}
                    >
                      <span>{fmt(min + ((max - min) * i) / 4, 3)}</span>
                    </div>
                  ))}
                  {["1", "10", "100", "1k", "10k", "100k"].map((tick, i) => (
                    <span
                      className="tick"
                      key={tick}
                      style={{ left: i * 20 + "%" }}
                    >
                      {tick}
                    </span>
                  ))}
                  {points.map((p) => (
                    <div
                      className="point"
                      key={p.name}
                      style={{
                        left: Math.log10(p.speed) * 20 + "%",
                        bottom: ((p.value - min) / (max - min)) * 100 + "%",
                      }}
                    >
                      <span style={p.speed > 1000 ? { right: 0 } : { left: 0 }}>
                        {p.name}
                      </span>
                    </div>
                  ))}
                </div>
                <figcaption className="text-center text-xs text-muted">
                  Sequences per second · logarithmic scale
                </figcaption>
              </figure>
            ) : (
              <p className="py-5">Paired scores and throughput unavailable.</p>
            )}
            <div
              className="mt-6 overflow-x-auto"
              tabIndex={0}
              role="region"
              aria-label="Model results"
            >
              <table>
                <thead>
                  <tr>
                    {[
                      "Model",
                      "Seq/s",
                      "ROC-AUC",
                      "PR-AUC",
                      "Accuracy",
                      "MCC",
                      "ECE-15",
                      "Brier",
                    ].map((k) => (
                      <th key={k}>{k}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {rows.map(({ name, speed, score }) => (
                    <tr key={name}>
                      <th scope="row">{name}</th>
                      <td>{speed?.toLocaleString("en-US") ?? "—"}</td>
                      {[
                        "roc_auc",
                        "pr_auc",
                        "accuracy",
                        "mcc",
                        "ece_15",
                        "brier",
                      ].map((k) => (
                        <td key={k}>{fmt(score?.[k])}</td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <p className="mt-4 text-sm text-muted">
              Accuracy and MCC use a 0.50 cutoff. A dash means the report
              omitted that value. Only models with measured throughput appear on
              the chart.
            </p>
          </section>
          <div className="grid gap-6 lg:grid-cols-2">
            <section className="panel p-6">
              <h2>ROC-AUC by length</h2>
              <p className="mb-5 text-sm text-muted">
                Internal v3 test · Tabular (gray) and stacked ensemble (teal)
              </p>
              {!lengths.length && "Length report unavailable."}
              {lengths.map(([range, group]) => {
                const a = group?.v3_lgbm_485d?.roc_auc;
                const b = group?.v3_stacked_ensemble?.roc_auc;
                return (
                  <div
                    className="mb-4 grid grid-cols-[5rem_1fr] items-center text-sm"
                    key={range}
                  >
                    <span>{range} aa</span>
                    <div>
                      {[a, b].map((v, i) => (
                        <div
                          key={i}
                          className="flex items-center gap-3 font-mono text-xs"
                        >
                          <div className="flex-1">
                            <div
                              className="h-2 rounded-sm"
                              style={{
                                width: (v ?? 0) * 100 + "%",
                                background: i
                                  ? "var(--accent)"
                                  : "var(--muted)",
                              }}
                            />
                          </div>
                          <span className="sr-only">
                            {i ? "Ensemble" : "Tabular"}
                          </span>
                          {fmt(v)}
                        </div>
                      ))}
                    </div>
                    {range === "51-100" &&
                      typeof a === "number" &&
                      typeof b === "number" && (
                        <p className="col-span-2 mt-3">
                          Ensemble difference for 51–100 aa:{" "}
                          {fmt((b - a) * 100, 2)} percentage points.
                        </p>
                      )}
                  </div>
                );
              })}
            </section>
            <section className="panel p-6">
              <h2>Data integrity</h2>
              <p className="mb-4 text-sm text-muted">
                Cross-split homology hits and test-set controls
              </p>
              <dl>
                {[
                  ["Validation vs. training", fmt(hits?.val_vs_train_hits, 0)],
                  ["Test vs. training", fmt(hits?.test_vs_train_hits, 0)],
                  ["Test vs. validation", fmt(hits?.test_vs_val_hits, 0)],
                  ["AUC (−length)", fmt(test?.auc_minus_length, 3)],
                  ["AUC (−starts with M)", fmt(test?.auc_minus_starts_m, 3)],
                  ["Noncanonical count", fmt(test?.non_canonical_count, 0)],
                ].map(([label, value]) => (
                  <div
                    className="flex justify-between border-t border-[var(--line)] py-3 text-sm"
                    key={label}
                  >
                    <dt>{label}</dt>
                    <dd className="font-mono">{value}</dd>
                  </div>
                ))}
              </dl>
            </section>
          </div>
        </>
      )}
    </div>
  );
}
