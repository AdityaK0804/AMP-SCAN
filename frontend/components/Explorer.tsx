"use client";

import { useState } from "react";
import Sculpture from "./Sculpture";
import type { MetricsResponse } from "@/lib/reports";

const profiles = [
  [
    "Fast",
    "ONNX",
    "ampscan_v31_fast_onnx",
    "A compact model reads physical and chemical features. The four-core CPU benchmark measures how many sequences it processes in a second.",
  ],
  [
    "Cascade",
    "Adaptive ensemble",
    "ampscan_v31_cascade",
    "Cascade combines Fast with a protein transformer. On this external test set its accuracy was within one percentage point of Deep’s.",
  ],
  [
    "Deep",
    "ESM-2",
    "ampscan_v31_deep_teacher",
    "The full ensemble uses a 35-million-parameter protein transformer for every sequence. Its ROC-AUC is the highest of the six models in this comparison.",
  ],
];
export default function Explorer({
  kind,
  data,
}: {
  kind: string;
  data?: MetricsResponse;
}) {
  const [index, setIndex] = useState(0);
  const [name, tech, id, text] = profiles[index];
  const scores = data?.v31_benchmark?.cohort_2b_clean_ood?.metrics?.[id];
  return (
    <section id="models" className="explorer">
      <div className="wrap">
        <div className="visual" data-scene={index}>
          <Sculpture key={index} kind={kind} view={index + 1} />
        </div>
        <div className="story">
          <div className="micro">Model architecture</div>
          <h2>
            {kind === "atlas"
              ? "Meet the models"
              : kind === "pulse"
                ? "Model signals"
                : "Three perspectives"}
          </h2>
          <div className="chooser">
            {profiles.map(([item], i) => (
              <button
                key={item}
                onClick={() => setIndex(i)}
                aria-pressed={i === index}
              >
                {item}
              </button>
            ))}
          </div>
          <div key={name} className="reading" aria-live="polite">
            <strong>{tech}</strong>
            <p>{text}</p>
            <dl>
              {[
                ["ROC-AUC", "roc_auc"],
                ["PR-AUC", "pr_auc"],
                ["MCC", "mcc"],
              ].map(([label, key]) => (
                <div key={key}>
                  <dt>{label}</dt>
                  <dd>{scores?.[key]?.toFixed(4) ?? "—"}</dd>
                </div>
              ))}
            </dl>
          </div>
        </div>
      </div>
    </section>
  );
}
