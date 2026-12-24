"use client";

import { AlertTriangle, PlugZap, ShieldAlert } from "lucide-react";
import type { PredictValid } from "@/lib/ampscanClient";

/** What came back from a classification attempt, as the theatre needs to show it. */
export type Outcome =
  | { kind: "scoring" }
  /** auxSkipped: the MIC and safety heads were dropped to save the score. */
  | { kind: "scored"; data: PredictValid; auxSkipped?: boolean }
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
