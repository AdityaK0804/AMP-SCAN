"use client";

import { useState } from "react";
import { AlertTriangle, PlugZap, ShieldAlert } from "lucide-react";
import type {
  PredictBatchResponse,
  PredictValid,
  ScanResponse,
} from "@/lib/ampscanClient";

export type ScanValid = Extract<ScanResponse, { valid: true }>;

/** What came back from a classification attempt, as the theatre needs to show it. */
export type Outcome =
  | { kind: "scoring" }
  /** auxSkipped: the MIC and safety heads were dropped to save the score. */
  | { kind: "scored"; data: PredictValid; auxSkipped?: boolean }
  /** Multi-FASTA batch classification via /predict-batch. */
  | { kind: "batch"; data: PredictBatchResponse }
  /** Sliding-window protein scan via /scan (>100 aa). */
  | { kind: "scan"; data: ScanValid }
  /** The API accepted the request and rejected the sequence (200, valid:false). */
  | { kind: "rejected"; error: string }
  /** 503: the service is up but started without model weights. */
  | { kind: "no-weights"; detail: string }
  /** Could not reach the service at all. */
  | { kind: "offline"; detail: string }
  | { kind: "failed"; detail: string };

function Dial({ value }: { value: number }) {
  const v = Math.min(1, Math.max(0, value));
  const r = 46;
  const c = 2 * Math.PI * r;
  return (
    <svg className="scoreDial" viewBox="0 0 110 110" role="img" aria-label={`P(AMP) ${v.toFixed(4)}`}>
      <circle cx="55" cy="55" r={r} fill="none" strokeWidth="9" className="dialTrack" />
      <circle
        cx="55"
        cy="55"
        r={r}
        fill="none"
        strokeWidth="9"
        strokeLinecap="round"
        className="dialValue"
        strokeDasharray={`${c * v} ${c - c * v}`}
        transform="rotate(-90 55 55)"
      />
      <text x="55" y="52" className="dialNumber">
        {v.toFixed(3)}
      </text>
      <text x="55" y="68" className="dialCaption">
        P(AMP)
      </text>
    </svg>
  );
}

function Rows({ rows }: { rows: [string, string][] }) {
  return (
    <dl className="readoutRows">
      {rows.map(([k, v]) => (
        <div key={k}>
          <dt>{k}</dt>
          <dd>{v}</dd>
        </div>
      ))}
    </dl>
  );
}

const n = (x: number, d = 2) => x.toFixed(d);

/** SplitConformalClassifier.predict_sets returns "AMP", "non-AMP" or
 *  "Uncertain", the last meaning the set holds both classes: the model is
 *  abstaining, even though p_amp still falls on one side of 0.5. */
function conformalNote(call: string, alpha: number, label: string): string {
  const pct = Math.round((1 - alpha) * 100);
  if (call === "Uncertain")
    return `Abstains at ${pct}% confidence: the set holds both classes, so treat the call as unresolved.`;
  if (call !== label) return `The ${pct}% conformal set says ${call}, against the 0.50 threshold call.`;
  return `Holds at ${pct}% confidence.`;
}

function BatchReadout({ data, title }: { data: PredictBatchResponse; title: string }) {
  const [selectedIdx, setSelectedIdx] = useState(0);
  const ampCount = data.results.filter((r) => r.valid && r.label === "AMP").length;
  const negCount = data.results.filter((r) => r.valid && r.label !== "AMP").length;
  const active = data.results[selectedIdx] ?? data.results[0];

  return (
    <div className="readout batchReadout">
      <small>
        {title} · {data.n_total} FASTA records · mode {data.mode}
      </small>
      <h2>
        {ampCount} AMP · {negCount} non-AMP
      </h2>
      {data.n_invalid > 0 && (
        <p className="hint">
          {data.n_invalid} record{data.n_invalid === 1 ? "" : "s"} could not be scored (outside
          5–100 aa or non-canonical characters).
        </p>
      )}

      <div className="batchList" role="listbox" aria-label="Batch classification results">
        {data.results.map((row, idx) => {
          const isSelected = idx === selectedIdx;
          const badgeClass = !row.valid
            ? "badgeErr"
            : row.conformal_call === "Uncertain"
              ? "badgeUnsure"
              : row.label === "AMP"
                ? "badgeAmp"
                : "badgeNeg";
          return (
            <button
              key={`${row.id}-${idx}`}
              type="button"
              role="option"
              aria-selected={isSelected}
              className={"batchRow" + (isSelected ? " isSelected" : "")}
              onClick={() => setSelectedIdx(idx)}
            >
              <span className="batchRowId">
                {row.id || `seq_${idx + 1}`}
                <small>{row.length} aa</small>
              </span>
              <span className="batchRowScore">
                {row.valid ? row.p_amp.toFixed(3) : "—"}
              </span>
              <span className={"batchBadge " + badgeClass}>
                {row.valid ? row.label : "Invalid"}
              </span>
            </button>
          );
        })}
      </div>

      {active && (
        <div className="batchDetail">
          <div className="batchDetailHead">
            <strong>{active.id || `seq_${selectedIdx + 1}`}</strong>
            <span>
              {active.valid
                ? `P(AMP) ${active.p_amp.toFixed(3)} · conformal: ${active.conformal_call}`
                : "Rejected"}
            </span>
          </div>
          {!active.valid && <p className="batchDetailErr">{active.error}</p>}
          {active.seq && <code className="readoutSeq">{active.seq}</code>}
        </div>
      )}
    </div>
  );
}

function ScanReadout({ data, title }: { data: ScanValid; title: string }) {
  const topPeak = data.peaks[0] ?? null;
  const peakScore = topPeak ? topPeak.max_p_amp : data.top_window.p_amp;

  return (
    <div className={"readout " + (data.protein_level_call ? "callAmp" : "callNeg")}>
      <small>
        {title} · {data.protein_length} aa · window {data.window} (step {data.step})
      </small>
      <div className="readoutHead">
        <Dial value={peakScore} />
        <div>
          <h2>
            {data.n_peaks > 0
              ? `${data.n_peaks} AMP domain${data.n_peaks === 1 ? "" : "s"}`
              : "No AMP domain"}
          </h2>
          <p className="conformal">
            {data.n_windows} windows scanned at threshold {n(data.peak_threshold)}.
          </p>
        </div>
      </div>

      {topPeak ? (
        <>
          <h3>Top discovered peak</h3>
          <Rows
            rows={[
              [
                "Domain span",
                `${topPeak.domain_start}–${topPeak.domain_end} (${topPeak.domain_length} aa)`,
              ],
              ["Max P(AMP)", n(topPeak.max_p_amp, 3)],
              ["Mean P(AMP)", n(topPeak.mean_p_amp, 3)],
              ["Merged windows", String(topPeak.n_windows)],
            ]}
          />
          <code className="readoutSeq">{topPeak.peak_window_seq}</code>
          {data.peaks.length > 1 && (
            <>
              <h3>Additional peaks ({data.peaks.length - 1})</h3>
              <Rows
                rows={data.peaks.slice(1, 5).map((p, i) => [
                  `Peak ${i + 2} (${p.domain_start}–${p.domain_end})`,
                  `max ${n(p.max_p_amp, 3)}`,
                ])}
              />
            </>
          )}
        </>
      ) : (
        <>
          <h3>Top window</h3>
          <Rows
            rows={[
              ["Position", `${data.top_window.start}–${data.top_window.end}`],
              ["Peak P(AMP)", n(data.top_window.p_amp, 3)],
            ]}
          />
          <code className="readoutSeq">{data.top_window.seq}</code>
        </>
      )}
    </div>
  );
}

export default function Readout({ outcome, title }: { outcome: Outcome; title: string }) {
  if (outcome.kind === "scoring") {
    return (
      <div className="readout">
        <small>Scoring</small>
        <h2>Working…</h2>
        <p>Waiting on the AMPscan service.</p>
      </div>
    );
  }

  if (outcome.kind === "batch") {
    return <BatchReadout data={outcome.data} title={title} />;
  }

  if (outcome.kind === "scan") {
    return <ScanReadout data={outcome.data} title={title} />;
  }

  if (outcome.kind !== "scored") {
    const titles: Record<string, string> = {
      rejected: "Sequence rejected",
      "no-weights": "No model loaded",
      offline: "Backend unreachable",
      failed: "Request failed",
    };
    const detail = outcome.kind === "rejected" ? outcome.error : outcome.detail;
    const Icon =
      outcome.kind === "rejected" ? AlertTriangle : outcome.kind === "offline" ? PlugZap : ShieldAlert;
    return (
      <div className={"readout problem " + outcome.kind}>
        <small>
          <Icon size={15} /> No score
        </small>
        <h2>{titles[outcome.kind]}</h2>
        <p>{detail}</p>
        {outcome.kind === "no-weights" && (
          <p className="hint">
            The API answered, so the wiring is fine. It started without model weights, so every scoring
            route returns 503 until <code>models/v31/</code> is in place.
          </p>
        )}
        {outcome.kind === "offline" && (
          <p className="hint">
            Start it with <code>uvicorn services.predict_api.main:app --port 8000</code>, then try again.
          </p>
        )}
      </div>
    );
  }

  const d = outcome.data;
  const phys = d.physicochemical;
  const mic = d.potency_mic ?? null;
  const safety = d.safety ?? null;
  /** MIC head names as trained, e.g. min_mic_uM, mic_e_coli_uM. */
  const MIC_LABELS: Record<string, string> = {
    min: "Lowest MIC",
    e_coli: "E. coli",
    s_aureus: "S. aureus",
    p_aeruginosa: "P. aeruginosa",
  };
  const micRows: [string, string][] = mic
    ? Object.entries(mic)
        .filter(([k]) => k.endsWith("_uM"))
        .map(([k, v]) => {
          const key = k.replace(/_uM$/, "").replace(/^mic_/, "").replace(/_mic$/, "");
          return [MIC_LABELS[key] ?? key.replace(/_/g, " "), `${n(v)} µM`] as [string, string];
        })
    : [];

  const unresolved = d.conformal_call === "Uncertain";
  return (
    <div className={"readout " + (unresolved ? "callUnsure" : d.label === "AMP" ? "callAmp" : "callNeg")}>
      <small>
        {title} · {d.length} aa · mode {d.mode}
        {d.routed_to_deep ? " · escalated to ESM-2" : ""}
      </small>
      <div className="readoutHead">
        <Dial value={d.p_amp} />
        <div>
          <h2>{d.label}</h2>
          <p className="conformal">{conformalNote(d.conformal_call, d.conformal_alpha, d.label)}</p>
        </div>
      </div>

      <code className="readoutSeq">{d.seq}</code>

      <h3>Biophysics</h3>
      <Rows
        rows={[
          ["Net charge, pH 7", n(phys.net_charge_ph7)],
          ["GRAVY", n(phys.gravy)],
          ["Hydrophobic moment", n(phys.hydrophobic_moment_global)],
          ["Isoelectric point", n(phys.isoelectric_point)],
          ["Aromatic fraction", n(phys.aromatic_fraction, 3)],
          ["Cysteines", String(phys.cys_count)],
        ]}
      />

      {micRows.length > 0 && (
        <>
          <h3>Predicted potency</h3>
          <Rows rows={micRows} />
        </>
      )}

      {safety && (safety.hemolysis_risk || safety.cytotoxicity_risk || safety.overall_safety_risk) && (
        <>
          <h3>Predicted safety</h3>
          <Rows
            rows={
              [
                safety.p_hemolytic !== undefined &&
                  ([`Hemolysis (${safety.hemolysis_risk})`, n(safety.p_hemolytic, 3)] as [string, string]),
                safety.p_cytotoxic !== undefined &&
                  ([`Cytotoxicity (${safety.cytotoxicity_risk})`, n(safety.p_cytotoxic, 3)] as [
                    string,
                    string,
                  ]),
                safety.p_toxic_combined !== undefined &&
                  ([`Combined (${safety.overall_safety_risk})`, n(safety.p_toxic_combined, 3)] as [
                    string,
                    string,
                  ]),
              ].filter(Boolean) as [string, string][]
            }
          />
        </>
      )}

      {!mic && !safety && (
        <p className="hint">
          {outcome.auxSkipped
            ? "The potency and safety heads failed on this server, most likely because the ESM-2 backbone could not load. The AMP call above is unaffected: it runs on ONNX alone."
            : "Potency and safety heads are not loaded on this server, so only the AMP call is shown."}
        </p>
      )}
    </div>
  );
}
