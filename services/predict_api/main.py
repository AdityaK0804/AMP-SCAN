"""AMPscan v3.1 FastAPI Inference & Peptide Design Service.

Run from repository root:
    uvicorn services.predict_api.main:app --host 0.0.0.0 --port 8000

Endpoints:
  GET  /health         — Service status, ONNX/C-kernel flags, available modes & heads
  GET  /metrics        — Live verified v3.1 & v3.0 & Cohort 2b benchmark report JSON
  POST /predict        — Single peptide scoring (fast | cascade | deep) + MIC + safety + SHAP
  POST /predict-batch  — Vectorized batch scoring up to 2,000 peptides
  POST /scan           — Sliding-window protein scanner with contiguous domain peak merging
  POST /optimize       — Exhaustive 19*L in-silico mutagenesis + ranked 1-edit design suggestions
  POST /explain        — Primary-model residue sensitivity heatmap + TreeSHAP biophysical drivers
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from ampscan.constants import ROOT
from ampscan.models.service import BATCH_MAX_SIZE, DeepStackUnavailable, get_service

app = FastAPI(
    title="AMPscan v3.1 AI/ML API",
    version="3.1.0",
    description=(
        "Shortcut-free, homology-aware antimicrobial peptide screening, potency (MIC), "
        "safety (hemolysis/cytotoxicity), protein scanning, and in-silico optimization API."
    ),
)

_default_origins = "http://localhost:3000,http://127.0.0.1:3000"
_cors_origins = [
    o.strip()
    for o in os.environ.get("AMPSCAN_CORS_ORIGINS", _default_origins).split(",")
    if o.strip()
]

# Optional regex, for hosts whose origin is not known ahead of time — notably Vercel
# preview deployments, which get a fresh subdomain per commit. Example:
#   AMPSCAN_CORS_ORIGIN_REGEX=https://ampscan-[a-z0-9-]+\.vercel\.app
_cors_origin_regex = os.environ.get("AMPSCAN_CORS_ORIGIN_REGEX") or None

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_origin_regex=_cors_origin_regex,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Accept", "Authorization"],
)

# Hosts that route by path prefix forward the prefix to the service rather than stripping
# it: on Vercel, `GET /api/predict` arrives here as `/api/predict`, which matches no route
# and would 404. Set AMPSCAN_STRIP_PATH_PREFIX=/api there. Both shapes keep working, so
# the same image serves a prefixed host and a proxy that already strips (the Next.js dev
# rewrite), and nothing changes when the variable is unset.
_strip_prefix = (os.environ.get("AMPSCAN_STRIP_PATH_PREFIX") or "").rstrip("/")


class _StripPathPrefix:
    """ASGI middleware removing a leading path prefix before routing."""

    def __init__(self, inner: Any, prefix: str) -> None:
        self._inner = inner
        self._prefix = prefix

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        if scope.get("type") in ("http", "websocket"):
            path = scope.get("path", "")
            if path == self._prefix or path.startswith(self._prefix + "/"):
                scope = dict(scope)
                scope["path"] = path[len(self._prefix) :] or "/"
                raw = scope.get("raw_path")
                if isinstance(raw, bytes):
                    encoded = self._prefix.encode()
                    if raw.startswith(encoded):
                        scope["raw_path"] = raw[len(encoded) :] or b"/"
                # Keep root_path in step so generated URLs still carry the prefix.
                scope["root_path"] = scope.get("root_path", "") + self._prefix
        await self._inner(scope, receive, send)


@app.exception_handler(DeepStackUnavailable)
def _deep_stack_unavailable(request: Request, exc: DeepStackUnavailable) -> JSONResponse:
    """Stage 2 was asked for in a fast-mode-only deployment: that is a 503, not a crash."""
    return JSONResponse(status_code=503, content={"detail": str(exc)})


ModeType = Literal["fast", "cascade", "deep"]

# Default inference mode for /predict and /explain-style single-peptide calls. The
# fast-mode-only deployment image sets AMPSCAN_DEFAULT_MODE=fast so that a request
# that names no mode does not fall through to a Stage 2 path that cannot run there.
_DEFAULT_MODE: ModeType = os.environ.get("AMPSCAN_DEFAULT_MODE", "cascade")  # type: ignore[assignment]
if _DEFAULT_MODE not in ("fast", "cascade", "deep"):
    _DEFAULT_MODE = "cascade"
ObjectiveType = Literal["balanced", "maximize_amp", "reduce_toxicity"]


class PredictRequest(BaseModel):
    sequence: str = Field(..., min_length=1, max_length=2000, description="Single peptide or 1-record FASTA.")
    mode: ModeType = Field(
        _DEFAULT_MODE,
        description="fast (ONNX student only), cascade (auto Meta ESM-2 escalation), or deep.",
    )
    target_prior: float | None = Field(
        None,
        gt=0.0,
        lt=1.0,
        description="Optional Bayes prior-shift prevalence (e.g. 0.01 for 1:100 proteome triage).",
    )
    include_multitask: bool = Field(True, description="Include GRAMPA MIC potency and CHAMP safety heads.")
    include_shap: bool = Field(False, description="Include top-8 TreeSHAP biophysical feature attributions.")


class BatchItem(BaseModel):
    id: str = Field("", max_length=200)
    seq: str = Field(..., min_length=1, max_length=2000)


class BatchPredictRequest(BaseModel):
    items: list[BatchItem] = Field(..., min_length=1, max_length=BATCH_MAX_SIZE)
    mode: ModeType = Field("fast")
    target_prior: float | None = Field(None, gt=0.0, lt=1.0)
    include_multitask: bool = Field(False)


class ScanRequest(BaseModel):
    sequence: str = Field(..., min_length=5, max_length=10000, description="Full protein sequence or FASTA (<=5,000 aa).")
    window: int = Field(25, ge=5, le=100)
    step: int = Field(1, ge=1, le=100)
    mode: ModeType = Field("fast")
    peak_threshold: float = Field(0.50, ge=0.05, le=0.99)
    target_prior: float | None = Field(None, gt=0.0, lt=1.0)


class OptimizeRequest(BaseModel):
    sequence: str = Field(..., min_length=5, max_length=2000, description="Wild-type canonical peptide (5-100 aa).")
    objective: ObjectiveType = Field("balanced")
    top_k: int = Field(10, ge=1, le=50)
    target_prior: float | None = Field(None, gt=0.0, lt=1.0)


class ExplainRequest(BaseModel):
    sequence: str = Field(..., min_length=5, max_length=2000)
    top_shap_k: int = Field(10, ge=1, le=30)
    target_prior: float | None = Field(None, gt=0.0, lt=1.0)


def _load_json_if_exists(path: Path) -> dict | None:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


@app.get("/health")
def health():
    return get_service().health()


@app.get("/metrics")
def metrics():
    """Return live verified v3.1, v3.0, and data-split audit JSONs directly from reports/."""
    v31 = _load_json_if_exists(ROOT / "reports" / "v31_benchmark" / "metrics_v31.json")
    v30 = _load_json_if_exists(ROOT / "reports" / "v3_benchmark" / "metrics_v3.json")
    splits = _load_json_if_exists(ROOT / "data" / "splits_v3" / "split_stats_v3.json")
    return {
        "api_version": "3.1.0",
        "v31_benchmark": v31,
        "v30_intact_benchmark": v30,
        "v3_split_audit": splits,
    }


@app.post("/predict")
def predict(req: PredictRequest):
    svc = get_service()
    if not svc.ready:
        raise HTTPException(status_code=503, detail="Model artifacts missing; run ampscan-train-v31 first.")
    return svc.predict_one(
        raw_seq=req.sequence,
        mode=req.mode,
        target_prior=req.target_prior,
        include_multitask=req.include_multitask,
        include_shap=req.include_shap,
    )


@app.post("/predict-batch")
def predict_batch(req: BatchPredictRequest):
    svc = get_service()
    if not svc.ready:
        raise HTTPException(status_code=503, detail="Model artifacts missing; run ampscan-train-v31 first.")
    items = [{"id": it.id, "seq": it.seq} for it in req.items]
    return svc.predict_batch(
        items=items,
        mode=req.mode,
        target_prior=req.target_prior,
        include_multitask=req.include_multitask,
    )


@app.post("/scan")
def scan(req: ScanRequest):
    svc = get_service()
    if not svc.ready:
        raise HTTPException(status_code=503, detail="Model artifacts missing; run ampscan-train-v31 first.")
    return svc.scan_protein(
        raw_seq=req.sequence,
        window=req.window,
        step=req.step,
        mode=req.mode,
        peak_threshold=req.peak_threshold,
        target_prior=req.target_prior,
    )


@app.post("/optimize")
def optimize(req: OptimizeRequest):
    svc = get_service()
    if not svc.ready:
        raise HTTPException(status_code=503, detail="Model artifacts missing; run ampscan-train-v31 first.")
    return svc.optimize_peptide(
        raw_seq=req.sequence,
        objective=req.objective,
        top_k=req.top_k,
        target_prior=req.target_prior,
    )


@app.post("/explain")
def explain(req: ExplainRequest):
    """Primary-model-aligned residue mutational sensitivity heatmap + native TreeSHAP drivers."""
    svc = get_service()
    if not svc.ready:
        raise HTTPException(status_code=503, detail="Model artifacts missing; run ampscan-train-v31 first.")
    opt = svc.optimize_peptide(
        raw_seq=req.sequence,
        objective="balanced",
        top_k=5,
        target_prior=req.target_prior,
    )
    if not opt["valid"]:
        return opt
    from ampscan.features.biophysical import featurize_many

    xb = featurize_many([opt["wild_type"]["seq"]])
    # TreeSHAP needs the teacher bundle (lightgbm + shap), which the fast-mode-only
    # deployment image does not carry. Degrade to the mutagenesis heatmap alone rather
    # than failing the whole call.
    shap_drivers, shap_error = svc.try_shap_drivers(xb[0], top_k=req.top_shap_k)
    return {
        "valid": True,
        "error": None,
        "id": opt["id"],
        "seq": opt["wild_type"]["seq"],
        "length": opt["wild_type"]["length"],
        "p_amp": opt["wild_type"]["p_amp"],
        "attribution_method": "primary_model_in_silico_mutagenesis_and_treeshap",
        "residue_sensitivity": opt["residue_sensitivity"],
        "top_shap_drivers": shap_drivers,
        "shap_error": shap_error,
        "physicochemical": opt["wild_type"]["physicochemical"],
    }


# What a container host serves. `app` stays a plain FastAPI instance so tests and local
# runs are unaffected; only this name carries the prefix stripping, and only when
# AMPSCAN_STRIP_PATH_PREFIX is set.
asgi_app: Any = _StripPathPrefix(app, _strip_prefix) if _strip_prefix else app
