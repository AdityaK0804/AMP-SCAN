/**
 * AMPscan v3.1 API client.
 *
 * Types and request bodies here are verified against the running service at
 * services/predict_api/main.py (routes) and ampscan/models/service.py (payloads),
 * not against services/predict_api/API_CONTRACT.md, which lags in places.
 *
 * The older lib/api.ts speaks the v1.1 contract (primary / secondary /
 * features_preview, {sequences:[{sequence}]}) which the v3.1 service no longer
 * serves. Use this module for anything that scores a sequence.
 *
 * Base URL resolution:
 *   NEXT_PUBLIC_API_URL if set, else "/api", which next.config.mjs rewrites to
 *   API_ORIGIN (default http://127.0.0.1:8000). The rewrite keeps the call
 *   same-origin, so CORS does not apply in dev.
 *
 *   In production either point NEXT_PUBLIC_API_URL straight at the deployed API
 *   (https://<user>-<space>.hf.space), in which case that origin must be listed in
 *   the service's AMPSCAN_CORS_ORIGINS, or leave it as "/api" and set API_ORIGIN to
 *   the deployed API so the proxy keeps calls same-origin. Both are build-time
 *   values: NEXT_PUBLIC_API_URL is inlined into the client bundle and API_ORIGIN is
 *   read by the rewrite, so changing either needs a redeploy. See
 *   deploy/space/DEPLOY.md.
 */

export const API_BASE = (process.env.NEXT_PUBLIC_API_URL ?? "/api").replace(/\/+$/, "");

/** fast = ONNX student only. cascade = student, escalating uncertain or long
 *  peptides to ESM-2 (first escalation downloads the backbone from HuggingFace).
 *  deep = full teacher ensemble on everything. Use "fast" for interactive UI. */
export type Mode = "fast" | "cascade" | "deep";

export type Objective = "balanced" | "maximize_amp" | "reduce_toxicity";

export type RiskTier = "low" | "moderate" | "high";

export type Physicochemical = {
  length: number;
  net_charge_ph7: number;
  charge_density: number;
  isoelectric_point: number;
  gravy: number;
  hydrophobic_moment_global: number;
  hydrophobic_moment_max_w11: number;
  boman_index: number;
  aromatic_fraction: number;
  cys_count: number;
};

/** Keys are produced dynamically from the MIC heads that were trained, e.g.
 *  min_log10_mic / min_mic_uM / log10_mic_e_coli / mic_e_coli_uM. */
export type PotencyMic = Record<string, number>;

export type Safety = {
  p_hemolytic?: number;
  hemolysis_risk?: RiskTier;
  p_cytotoxic?: number;
  cytotoxicity_risk?: RiskTier;
  p_toxic_combined?: number;
  overall_safety_risk?: RiskTier;
};

export type ShapDriver = {
  feature: string;
  shap_value: number;
  feature_value: number;
  direction: "toward_AMP" | "toward_nonAMP";
};

export type PredictInvalid = {
  valid: false;
  error: string;
  seq: string;
  length: number;
};

export type PredictValid = {
  valid: true;
  error: null;
  id: string;
  seq: string;
  length: number;
  mode: Mode;
  routed_to_deep: boolean;
  p_amp: number;
  label: "AMP" | "non-AMP";
  /** Split-conformal set at alpha: "AMP", "non-AMP", or "Uncertain" when the
   *  set holds both classes and the model is abstaining. */
  conformal_call: "AMP" | "non-AMP" | "Uncertain" | (string & {});
  conformal_alpha: number;
  target_prior: number | null;
  physicochemical: Physicochemical;
  potency_mic?: PotencyMic | null;
  safety?: Safety | null;
  top_shap_drivers?: ShapDriver[];
};

export type PredictResponse = PredictValid | PredictInvalid;

/** A batch row is leaner than a /predict response: predict_batch
 *  (ampscan/models/service.py:390-446) sets only these keys per row. `mode`,
 *  `conformal_alpha`, `target_prior` and `physicochemical` are not per-row —
 *  `mode` is on the envelope and the rest are absent. */
export type BatchRowValid = {
  id: string;
  valid: true;
  error: null;
  seq: string;
  length: number;
  p_amp: number;
  label: "AMP" | "non-AMP";
  conformal_call: "AMP" | "non-AMP" | "Uncertain" | (string & {});
  routed_to_deep: boolean;
  potency_mic?: PotencyMic | null;
  safety?: Safety | null;
};

export type BatchRowInvalid = PredictInvalid & { id: string };

export type BatchRow = BatchRowValid | BatchRowInvalid;

export type PredictBatchResponse = {
  mode: Mode;
  n_total: number;
  n_valid: number;
  n_invalid: number;
  routed_fraction: number;
  results: BatchRow[];
};

export type ScanWindow = {
  /** 1-based, inclusive on both ends. */
  start: number;
  end: number;
  seq: string;
  p_amp: number;
};

/** A merged run of contiguous above-threshold windows (_summarize_peak,
 *  ampscan/models/service.py:140-152). Coordinates are 1-based and inclusive. */
export type ScanPeak = {
  domain_start: number;
  domain_end: number;
  domain_length: number;
  n_windows: number;
  max_p_amp: number;
  mean_p_amp: number;
  peak_window_start: number;
  peak_window_end: number;
  peak_window_seq: string;
};

export type ScanResponse =
  | { valid: false; error: string }
  | {
      valid: true;
      error: null;
      protein_id: string;
      protein_length: number;
      window: number;
      step: number;
      mode: Mode;
      protein_level_call: boolean;
      peak_threshold: number;
      n_windows: number;
      n_peaks: number;
      top_window: ScanWindow;
      peaks: ScanPeak[];
      windows: ScanWindow[];
    };

/** Positive `importance` means mutating this residue lowers P(AMP): it matters. */
export type ResidueSensitivity = {
  pos1: number;
  aa: string;
  importance: number;
  alanine_scan_delta: number;
  min_mutant_p: number;
  max_mutant_p: number;
  best_substitution: string;
  best_sub_delta: number;
};

export type OptimizeSuggestion = {
  /** e.g. "K11R": original residue, 1-based position, substitution. */
  mutation: string;
  pos1: number;
  orig: string;
  alt: string;
  seq: string;
  p_amp: number;
  delta_p_amp: number;
  delta_charge_ph7: number;
  delta_gravy: number;
  delta_muh_11: number;
  objective_score: number;
  /** Only present when the aux heads are loaded. */
  safety?: Safety;
  potency_mic?: PotencyMic;
  delta_p_hemolytic?: number;
  delta_log10_mic_e_coli?: number;
};

export type OptimizeResponse =
  | PredictInvalid
  | {
      valid: true;
      error: null;
      id: string;
      wild_type: {
        seq: string;
        length: number;
        p_amp: number;
        physicochemical: Physicochemical;
        safety: Safety | null;
        potency_mic: PotencyMic | null;
      };
      objective: Objective;
      n_mutants_screened: number;
      residue_sensitivity: ResidueSensitivity[];
      suggestions: OptimizeSuggestion[];
    };

export type ExplainResponse =
  | PredictInvalid
  | {
      valid: true;
      error: null;
      id: string;
      seq: string;
      length: number;
      p_amp: number;
      attribution_method: string;
      residue_sensitivity: ResidueSensitivity[];
      top_shap_drivers: ShapDriver[];
      physicochemical: Physicochemical;
    };

export type HealthResponse = {
  status: "ok" | "degraded_missing_weights";
  version: string;
  ready: boolean;
  c_fast_features_enabled: boolean;
  deep_loaded: boolean;
  multitask_available: boolean;
  /** Whether torch + transformers are installed in the deployment. */
  deep_stack_installed?: boolean;
  /** Whether the Stage 2 teacher weights are on disk. */
  teacher_artifacts_present?: boolean;
  /** What this deployment can actually serve. A fast-mode-only deployment reports
   *  ["fast"], and "cascade" / "deep" requests to it return 503. */
  supported_modes: Mode[];
  esm_backbone: string | null;
};

/** /metrics returns the committed report JSONs as-is; shapes follow
 *  reports/v31_benchmark/metrics_v31.json etc., so they stay loose here. */
export type MetricsResponse = {
  api_version: string;
  v31_benchmark: Record<string, unknown> | null;
  v30_intact_benchmark: Record<string, unknown> | null;
  v3_split_audit: Record<string, unknown> | null;
};

/** Thrown for any non-2xx. `status` 503 means the service started without model
 *  weights; `detail` then reads "Model artifacts missing; run ampscan-train-v31
 *  first." Surface that to the user as "backend has no weights loaded" rather
 *  than as a network error. */
export class AmpscanApiError extends Error {
  readonly status: number;
  readonly detail: unknown;

  constructor(status: number, detail: unknown, message: string) {
    super(message);
    this.name = "AmpscanApiError";
    this.status = status;
    this.detail = detail;
  }

  get isMissingWeights(): boolean {
    return this.status === 503;
  }

  /** Certainly a transport failure: fetch itself did not complete, or a proxy
   *  said it could not reach the upstream. */
  get isTransport(): boolean {
    return this.status === 0 || this.status === 502 || this.status === 504;
  }

  /** A 500 with a non-JSON body. The Next.js rewrite answers this way when
   *  nothing is listening on the API port, but Starlette also returns a plain
   *  "Internal Server Error" for an unhandled exception, so this alone cannot
   *  say which happened: `classifyFailure` probes /health to settle it. */
  get isAmbiguous500(): boolean {
    return this.status === 500 && !(this.detail !== null && typeof this.detail === "object");
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${API_BASE}${path}`, init);
  } catch (cause) {
    throw new AmpscanApiError(
      0,
      null,
      `Cannot reach the AMPscan API at ${API_BASE}${path}. ` +
        (API_BASE.startsWith("/")
          ? "Is the backend running and API_ORIGIN pointed at it?"
          : "Check that the API is awake and that this origin is in its CORS allow-list.")
    );
  }
  if (!res.ok) {
    let detail: unknown = null;
    let text = "";
    try {
      text = await res.text();
      detail = text ? (JSON.parse(text) as unknown) : null;
    } catch {
      detail = text || null;
    }
    const msg =
      detail && typeof detail === "object" && "detail" in (detail as Record<string, unknown>)
        ? String((detail as Record<string, unknown>).detail)
        : `API ${res.status} ${res.statusText}`;
    throw new AmpscanApiError(res.status, detail, msg);
  }
  return (await res.json()) as T;
}

function postJson<T>(path: string, body: unknown): Promise<T> {
  return request<T>(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
}

export function health(): Promise<HealthResponse> {
  return request<HealthResponse>("/health", { cache: "no-store" });
}

export function metrics(): Promise<MetricsResponse> {
  return request<MetricsResponse>("/metrics", { cache: "no-store" });
}

export type PredictOptions = {
  mode?: Mode;
  targetPrior?: number | null;
  includeMultitask?: boolean;
  includeShap?: boolean;
};

/** Score one peptide, 5-100 canonical residues. Accepts a bare sequence or a
 *  single-record FASTA. Check `valid` before reading `p_amp`: a rejected
 *  sequence comes back 200 with valid:false and a human-readable `error`. */
export function predict(sequence: string, opts: PredictOptions = {}): Promise<PredictResponse> {
  return postJson<PredictResponse>("/predict", {
    sequence,
    mode: opts.mode ?? "fast",
    target_prior: opts.targetPrior ?? null,
    include_multitask: opts.includeMultitask ?? true,
    include_shap: opts.includeShap ?? false,
  });
}

export type BatchItem = { id?: string; seq: string };

/** Up to BATCH_MAX_SIZE items (2,000 in ampscan/models/service.py). Note the
 *  wire field is `seq`, not `sequence`: sending `sequence` returns 422. */
export function predictBatch(
  items: BatchItem[],
  opts: Omit<PredictOptions, "includeShap"> = {}
): Promise<PredictBatchResponse> {
  return postJson<PredictBatchResponse>("/predict-batch", {
    items: items.map((it, i) => ({ id: it.id ?? `seq_${i + 1}`, seq: it.seq })),
    mode: opts.mode ?? "fast",
    target_prior: opts.targetPrior ?? null,
    include_multitask: opts.includeMultitask ?? false,
  });
}

export type ScanOptions = {
  window?: number;
  step?: number;
  mode?: Mode;
  peakThreshold?: number;
  targetPrior?: number | null;
};

/** Sliding-window scan of a whole protein, up to 5,000 aa. Windows are capped;
 *  raise `step` if the response comes back valid:false about window count. */
export function scanProtein(sequence: string, opts: ScanOptions = {}): Promise<ScanResponse> {
  return postJson<ScanResponse>("/scan", {
    sequence,
    window: opts.window ?? 25,
    step: opts.step ?? 1,
    mode: opts.mode ?? "fast",
    peak_threshold: opts.peakThreshold ?? 0.5,
    target_prior: opts.targetPrior ?? null,
  });
}

/** Per-residue sensitivity heatmap plus TreeSHAP biophysical drivers. TreeSHAP
 *  loads the teacher bundle on first call, so expect a slower first response. */
export function explain(
  sequence: string,
  opts: { topShapK?: number; targetPrior?: number | null } = {}
): Promise<ExplainResponse> {
  return postJson<ExplainResponse>("/explain", {
    sequence,
    top_shap_k: opts.topShapK ?? 10,
    target_prior: opts.targetPrior ?? null,
  });
}

/** Exhaustive 19xL single-edit mutagenesis, ranked. */
export function optimize(
  sequence: string,
  opts: { objective?: Objective; topK?: number; targetPrior?: number | null } = {}
): Promise<OptimizeResponse> {
  return postJson<OptimizeResponse>("/optimize", {
    sequence,
    objective: opts.objective ?? "balanced",
    top_k: opts.topK ?? 10,
    target_prior: opts.targetPrior ?? null,
  });
}

export type Failure =
  /** The service is up but started without model weights. */
  | { kind: "no-weights"; detail: string }
  /** Nothing answered: the backend is not running, or cannot be reached. */
  | { kind: "unreachable"; detail: string }
  /** The service received the request and failed to answer it. */
  | { kind: "failed"; detail: string };

/** Turn a thrown error into the one state worth showing a user. An ambiguous
 *  500 is settled by probing /health: if that answers, the service is up and
 *  this was a failed request, not a disconnection. */
export async function classifyFailure(err: unknown): Promise<Failure> {
  if (!(err instanceof AmpscanApiError)) {
    return { kind: "failed", detail: err instanceof Error ? err.message : "Unknown error." };
  }
  if (err.isMissingWeights) return { kind: "no-weights", detail: err.message };
  if (err.isTransport) {
    return {
      kind: "unreachable",
      detail: err.status === 0 ? err.message : "Nothing answered for the AMPscan API.",
    };
  }
  if (err.isAmbiguous500) {
    try {
      await health();
      return {
        kind: "failed",
        detail: "The service is up but failed while handling the request. Check the uvicorn log.",
      };
    } catch {
      return {
        kind: "unreachable",
        detail: "The page reached its API proxy, but nothing answered on port 8000.",
      };
    }
  }
  return { kind: "failed", detail: err.message };
}

/** Score one peptide without letting the optional heads cost you the score.
 *
 *  With MIC and safety models installed, `predict_one` runs the ESM-2 backbone
 *  for them even in fast mode, where the AMP score itself is pure ONNX. A
 *  server that cannot load that backbone (cold HuggingFace cache, no outbound
 *  network) would then fail the whole request. So: ask for the heads, and on
 *  any failure but missing weights, retry once without them. `auxSkipped` says
 *  the second call is what answered.
 *
 *  The retry runs even for what looks like a transport failure. Starlette
 *  raises an unhandled exception outside the CORS middleware, so cross-origin
 *  a 500 from a failed ESM-2 load reaches the browser without CORS headers and
 *  fetch reports it as a network error. If the service really is down, the
 *  second attempt fails too and the caller still learns that.
 */
export async function scoreWithFallback(
  sequence: string,
  opts: PredictOptions = {},
): Promise<{ result: PredictResponse; auxSkipped: boolean }> {
  try {
    const result = await predict(sequence, { mode: "fast", includeMultitask: true, ...opts });
    return { result, auxSkipped: false };
  } catch (err) {
    if (err instanceof AmpscanApiError && err.isMissingWeights) throw err;
    const result = await predict(sequence, { mode: "fast", ...opts, includeMultitask: false });
    return { result, auxSkipped: true };
  }
}
