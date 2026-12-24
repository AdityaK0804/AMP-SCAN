"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import {
  ArrowRight,
  Monitor,
  Terminal,
  FileJson,
  Download,
  Copy,
} from "lucide-react";
import { health, type MetricsResponse } from "@/lib/reports";

const choices = [
  ["Browser", Monitor],
  ["Terminal", Terminal],
  ["Agent", FileJson],
] as const;
const command = "python -m json.tool reports/v31_benchmark/metrics_v31.json";
const prompt =
  "Read the attached AMPscan benchmark JSON. Compare Deep, Cascade, Fast and Macrel on Cohort 2b using ROC-AUC and accuracy. Quote the sample size, label missing CPU speeds as unreported and distinguish saved measurements from new tests.";

export function Availability() {
  const [status, setStatus] = useState("Checking local service");
  useEffect(() => {
    let active = true;
    async function update() {
      try {
        const result = await health();
        if (active)
          setStatus(
            result.status === "reports_only"
              ? "Reports only · Classification offline"
              : result.status === "reports_incomplete"
                ? "Reports incomplete · Classification offline"
                : result.ready && result.status === "ok"
                  ? "Model service ready"
                  : "Model service unavailable",
          );
      } catch {
        if (active) setStatus("Service offline");
      }
    }
    update();
    const timer = setInterval(update, 60000);
    return () => {
      active = false;
      clearInterval(timer);
    };
  }, []);
  return (
    <span role="status" className="availability">
      {status}
    </span>
  );
}

export default function Access({
  report,
}: {
  report: MetricsResponse["v31_benchmark"];
}) {
  const [choice, setChoice] = useState(0);
  const [message, setMessage] = useState("");
  function save() {
    const url = URL.createObjectURL(
      new Blob([JSON.stringify(report, null, 2)], { type: "application/json" }),
    );
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "metrics_v31.json";
    anchor.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
  async function copy() {
    try {
      await navigator.clipboard.writeText(choice === 1 ? command : prompt);
      setMessage("Copied");
    } catch {
      setMessage("Select and copy the text above");
    }
  }
  return (
    <section className="access wrap" id="access">
      <div>
        <h2>Use AMPscan locally</h2>
        <div className="chooser">
          {choices.map(([label, Icon], i) => (
            <button
              key={label}
              aria-pressed={choice === i}
              onClick={() => {
                setChoice(i);
                setMessage("");
              }}
            >
              <Icon size={16} />
              {label}
            </button>
          ))}
        </div>
      </div>
      <div className="accessBody" key={choice}>
        <h3>
          {
            [
              "Explore the benchmark",
              "Read the report offline",
              "Ask your agent about the results",
            ][choice]
          }
        </h3>
        <p>
          {
            [
              "Compare model performance and inspect the test data. The dashboard reads saved results without sending a peptide sequence.",
              "From the project root, use Python to read the saved benchmark JSON. This command works offline without installing AMPscan or starting a server.",
              "Download the aggregate report, attach it to a file-capable agent and use the question below. Only the benchmark file is included.",
            ][choice]
          }
        </p>
        {choice !== 0 && <code>{choice === 1 ? command : prompt}</code>}
        <div className="accessLinks">
          {choice === 0 ? (
            <Link href="/metrics">
              View results <ArrowRight size={16} />
            </Link>
          ) : (
            <button onClick={copy}>
              <Copy size={15} />
              {choice === 1 ? "Copy command" : "Copy question"}
            </button>
          )}
          {choice !== 1 && (
            <button
              disabled={!report?.cohort_2b_clean_ood?.metrics}
              onClick={save}
            >
              <Download size={16} />
              Download JSON
            </button>
          )}
        </div>
        <small role="status">{message}</small>
      </div>
    </section>
  );
}
