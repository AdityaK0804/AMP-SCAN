"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import {
  ArrowRight,
  Monitor,
  Terminal,
  Box,
  Download,
  Copy,
} from "lucide-react";
import { health, type MetricsResponse } from "@/lib/reports";

const choices = [
  ["Browser", Monitor],
  ["Python CLI", Terminal],
  ["Docker / API", Box],
] as const;

const cliCommand = [
  'git clone https://github.com/AdityaK0804/AMP-SCAN.git && cd AMP-SCAN',
  'pip install -e ".[dl,gbdt,api]"   # or ".[api]" for lightweight fast ONNX mode',
  'AMPSCAN_WEIGHTS_REPO=<hf-user>/ampscan-v31 ampscan-fetch-weights --profile all',
  'ampscan predict -i peptides.fasta --mode cascade --multitask -o results.tsv',
].join("\n");

const dockerCommand = [
  'docker build -t ampscan-api .',
  'docker run --rm -p 8000:7860 -e AMPSCAN_WEIGHTS_REPO=<hf-user>/ampscan-v31 ampscan-api',
  '# Or run locally without Docker:',
  'uvicorn services.predict_api.main:app --host 0.0.0.0 --port 8000',
].join("\n");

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
      await navigator.clipboard.writeText(
        choice === 1 ? cliCommand : dockerCommand,
      );
      setMessage("Copied to clipboard");
    } catch {
      setMessage("Select and copy the commands above");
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
              "Classify peptides or FASTA files in your browser",
              "Run all models locally via Python CLI",
              "Serve the FastAPI backend with Docker",
            ][choice]
          }
        </h3>
        <p>
          {
            [
              "Paste a single peptide, upload a multi-FASTA batch (up to 2,000 sequences), or scan a full precursor protein directly on the web.",
              "Install the full stack for Meta ESM-2 Cascade/Deep, MIC potency, toxicity safety, and precursor scanning—or use fast ONNX mode on CPU alone.",
              "Launch the self-contained inference API locally on port 8000 for batch screening, sliding-window scans, and automated pipelines.",
            ][choice]
          }
        </p>
        {choice !== 0 && <code>{choice === 1 ? cliCommand : dockerCommand}</code>}
        <div className="accessLinks">
          {choice === 0 ? (
            <Link href="/predict">
              Open classifier <ArrowRight size={16} />
            </Link>
          ) : (
            <button onClick={copy}>
              <Copy size={15} />
              Copy commands
            </button>
          )}
          {choice === 0 ? (
            <button
              disabled={!report?.cohort_2b_clean_ood?.metrics}
              onClick={save}
            >
              <Download size={16} />
              Download benchmark JSON
            </button>
          ) : (
            <a
              href="https://github.com/AdityaK0804/AMP-SCAN#readme"
              target="_blank"
              rel="noreferrer"
            >
              Full setup guide ↗
            </a>
          )}
        </div>
        <small role="status">{message}</small>
      </div>
    </section>
  );
}
