"""Unified thread-safe AMPscan v3.1 inference, multi-task, TreeSHAP, OOD & protein-scanner service.

Single source of truth shared by:
  - FastAPI backend (`services/predict_api/main.py`)
  - Portable CLI (`ampscan/cli.py`)
  - Python SDK callers & test suites

Features:
  - Input validation & FASTA parsing (strict AA20 canonical + clear warning if non-canonical chars)
  - Selectable inference mode:
      * `fast`:    OpenMP C 497-D + Distilled ONNX Student (~54,943 seq/s on 4 CPU cores)
      * `cascade`: Confidence + length-routed Meta ESM-2 35M + ONNX MultiScaleMaskedCNN
      * `deep`:    Full Teacher Ensemble on 100% of inputs
  - Split Conformal Prediction sets (`AMP`, `Uncertain`, `non-AMP`) + optional Bayes prior-shift
  - Multi-Task Potency (`log10 MIC µM` & `µM`) + Safety (`Hemolysis`, `Cytotoxicity`, `Combined Toxicity`)
  - Native TreeSHAP biophysical feature attributions
  - Contiguous peak-interval merging protein scanner (discovers multiple AMP domains per precursor!)
"""

from __future__ import annotations

import json
import os
import re
import threading
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np

from ampscan.constants import AA20_SET, MAX_LEN, MIN_LEN, MODELS_DIR
from ampscan.features.biophysical import FEATURE_NAMES, featurize_many, physicochemical_summary
from ampscan.models.calibration import LogitAffineCalibrator
from ampscan.models.cascade import AMPscanV31Engine
from ampscan.models.optimizer import run_in_silico_optimization

# `ampscan.models.esm2` pulls in torch + transformers; it is imported lazily so that a
# fast-mode-only deployment boots without the `dl` extra installed.

SCAN_MAX_LEN = 5000
SCAN_MAX_WINDOWS = 4000
BATCH_MAX_SIZE = 2000

_WS_RE = re.compile(r"\s+")


class DeepStackUnavailable(RuntimeError):
    """Raised when `cascade`/`deep` is requested but the `[dl]` extra is not installed.

    The fast-mode-only deployment image omits torch/transformers/lightgbm on purpose, so
    Stage 2 cannot run there. Callers (FastAPI) should surface this as HTTP 503.
    """


def deep_stack_available() -> bool:
    """True when torch + transformers are importable, i.e. Stage 2 can run at all."""
    from importlib.util import find_spec

    try:
        return find_spec("torch") is not None and find_spec("transformers") is not None
    except (ImportError, ValueError):  # pragma: no cover - defensive
        return False


def parse_fasta_records(raw: str) -> list[tuple[str, str]]:
    """Parse single raw sequence or multi-FASTA text into `(id, seq)` tuples."""
    text = (raw or "").strip()
    if not text:
        return []
    lines = text.splitlines()
    if any(ln.lstrip().startswith(">") for ln in lines):
        records: list[tuple[str, str]] = []
        cur_id: str | None = None
        buf: list[str] = []
        for ln in lines:
            s = ln.strip()
            if not s:
                continue
            if s.startswith(">"):
                if cur_id is not None:
                    records.append((cur_id, "".join(buf)))
                cur_id = s[1:].strip().split()[0] if s[1:].strip() else f"seq_{len(records) + 1}"
                buf = []
            else:
                buf.append(_WS_RE.sub("", s))
        if cur_id is not None:
            records.append((cur_id, "".join(buf)))
        return records
    return [("query_1", _WS_RE.sub("", text))]


def validate_peptide(raw: str, min_len: int = MIN_LEN, max_len: int = MAX_LEN) -> dict[str, Any]:
    """Validate single peptide sequence against strict canonical AA20 and length bounds."""
    recs = parse_fasta_records(raw)
    if not recs:
        return {"valid": False, "error": "Empty input sequence.", "seq": "", "length": 0}
    if len(recs) > 1:
        return {
            "valid": False,
            "error": f"Received {len(recs)} FASTA records; use batch endpoint for multiple peptides.",
            "seq": recs[0][1],
            "length": len(recs[0][1]),
        }
    seq_id, seq_raw = recs[0]
    seq = seq_raw.rstrip("*").strip().upper()
    if not seq:
        return {"valid": False, "error": "Empty sequence after stripping FASTA header.", "seq": "", "length": 0}
    bad = sorted(set(seq) - AA20_SET)
    if bad:
        return {
            "valid": False,
            "error": f"Non-canonical amino acid characters found: {''.join(bad)}. AMPscan v3 enforces strict canonical 20-AA input to prevent X-channel shortcut bias.",
            "seq": seq,
            "length": len(seq),
        }
    if len(seq) < min_len or len(seq) > max_len:
        return {
            "valid": False,
            "error": f"Length {len(seq)} outside supported peptide range [{min_len}, {max_len}]. Use /scan for longer proteins.",
            "seq": seq,
            "length": len(seq),
        }
    return {"valid": True, "error": None, "id": seq_id, "seq": seq, "length": len(seq)}


def _risk_tier(p: float) -> str:
    if p >= 0.70:
        return "high"
    if p >= 0.40:
        return "moderate"
    return "low"


def _merge_scan_peaks(
    windows: list[dict[str, Any]],
    threshold: float = 0.50,
) -> list[dict[str, Any]]:
    """Merge contiguous above-threshold windows into discovered AMP domain intervals."""
    peaks: list[dict[str, Any]] = []
    cur: list[dict[str, Any]] = []
    for w in windows:
        if w["p_amp"] >= threshold:
            if cur and w["start"] <= cur[-1]["end"]:
                cur.append(w)
            else:
                if cur:
                    peaks.append(_summarize_peak(cur))
                cur = [w]
        else:
            if cur:
                peaks.append(_summarize_peak(cur))
                cur = []
    if cur:
        peaks.append(_summarize_peak(cur))
    peaks.sort(key=lambda d: d["max_p_amp"], reverse=True)
    return peaks


def _summarize_peak(cluster: list[dict[str, Any]]) -> dict[str, Any]:
    best = max(cluster, key=lambda w: w["p_amp"])
    return {
        "domain_start": cluster[0]["start"],
        "domain_end": cluster[-1]["end"],
        "domain_length": cluster[-1]["end"] - cluster[0]["start"] + 1,
        "n_windows": len(cluster),
        "max_p_amp": round(float(best["p_amp"]), 4),
        "mean_p_amp": round(float(np.mean([w["p_amp"] for w in cluster])), 4),
        "peak_window_start": best["start"],
        "peak_window_end": best["end"],
        "peak_window_seq": best["seq"],
    }


class AMPscanService:
    """Thread-safe unified serving facade for AMPscan v3.1."""

    def __init__(
        self,
        v31_dir: Path = MODELS_DIR / "v31",
        v3_aux_dir: Path = MODELS_DIR / "v3",
        threads: int | None = None,
        load_deep_on_init: bool = False,
    ):
        self.v31_dir = Path(v31_dir)
        self.v3_aux_dir = Path(v3_aux_dir)
        self.threads = threads or int(os.environ.get("AMPSCAN_THREADS", "4"))
        self._lock = threading.RLock()
        self._deep_sem = threading.Semaphore(int(os.environ.get("AMPSCAN_MAX_DEEP_CONCURRENCY", "2")))
        self.has_deep_stack = deep_stack_available()
        # Stage 2 needs the teacher artifacts as well as the libraries. A fast-profile
        # weight download leaves these out, so advertising `deep` on the strength of an
        # installed torch would promise a mode that fails on first use.
        self.has_teacher_artifacts = self._stat_teacher_artifacts()

        self.ready = (self.v31_dir / "ampscan_fast_student.onnx").exists() and (
            self.v31_dir / "engine_config.json"
        ).exists()
        self.engine: AMPscanV31Engine | None = (
            AMPscanV31Engine(models_dir=self.v31_dir, threads=self.threads, load_deep=load_deep_on_init)
            if self.ready
            else None
        )

        # Auxiliary multi-task models (loaded lazily to keep startup snappy)
        self._mic_models: dict[str, Any] = {}
        self._safety_models: dict[str, dict[str, Any]] = {}
        self._aux_loaded = False
        self._shap_explainer: Any = None
        self.has_multitask = any(self.v3_aux_dir.glob("safety_*.joblib")) or any(
            self.v3_aux_dir.glob("mic_reg_*.joblib")
        )

    def _ensure_ready(self) -> AMPscanV31Engine:
        if self.engine is None:
            raise RuntimeError(
                f"AMPscan v3.1 model artifacts not found in {self.v31_dir}. "
                "Run `ampscan-download && ampscan-build-v3 && ampscan-train-v31` first."
            )
        return self.engine

    def _stat_teacher_artifacts(self) -> bool:
        return (self.v31_dir / "teacher_bundle.joblib").exists() and (
            self.v31_dir / "v31_multiscale_cnn.onnx"
        ).exists()

    def teacher_artifacts_present(self) -> bool:
        """Whether the Stage 2 artifacts are on disk, re-checked until they appear.

        The flag set at startup would otherwise keep refusing `cascade` and `deep` in a
        long-lived process even after someone ran the `--profile deep` fetch that the 503
        asks for. Once seen, the answer is cached: the engine never unloads them.
        """
        if not self.has_teacher_artifacts:
            self.has_teacher_artifacts = self._stat_teacher_artifacts()
        return self.has_teacher_artifacts

    def _check_mode(self, mode: str) -> None:
        """Reject `cascade`/`deep` early when Stage 2 cannot run, saying what is missing."""
        if mode == "fast":
            return
        if not self.has_deep_stack:
            raise DeepStackUnavailable(
                f"Mode '{mode}' needs the deep-learning stack (torch + transformers), which is not "
                "installed in this deployment. Use mode='fast', or install the '[dl]' extra."
            )
        if not self.teacher_artifacts_present():
            raise DeepStackUnavailable(
                f"Mode '{mode}' needs the teacher artifacts (teacher_bundle.joblib and "
                f"v31_multiscale_cnn.onnx), which are not in {self.v31_dir}. Use mode='fast', or "
                "fetch them with `ampscan-fetch-weights --profile deep`."
            )

    @property
    def stage2_available(self) -> bool:
        """True when both the libraries and the teacher artifacts for Stage 2 are present."""
        return self.has_deep_stack and self.teacher_artifacts_present()

    @property
    def supported_modes(self) -> list[str]:
        return ["fast", "cascade", "deep"] if self.stage2_available else ["fast"]

    def _ensure_aux(self) -> None:
        if self._aux_loaded:
            return
        with self._lock:
            if self._aux_loaded:
                return
            for col in ("min_log10_mic", "log10_mic_e_coli", "log10_mic_s_aureus", "log10_mic_p_aeruginosa"):
                p = self.v3_aux_dir / f"mic_reg_{col}.joblib"
                if p.exists():
                    self._mic_models[col] = joblib.load(p)
            for col in ("hemolysis", "cytotoxicity", "combined_toxicity"):
                p = self.v3_aux_dir / f"safety_{col}.joblib"
                if p.exists():
                    self._safety_models[col] = joblib.load(p)
            self._aux_loaded = True

    def _ensure_shap(self):
        if self._shap_explainer is not None:
            return self._shap_explainer
        with self._lock:
            if self._shap_explainer is None:
                eng = self._ensure_ready()
                eng.ensure_deep()
                assert eng.teacher_bundle is not None
                import shap

                self._shap_explainer = shap.TreeExplainer(eng.teacher_bundle["lgbm_497d"])
        return self._shap_explainer

    def health(self) -> dict[str, Any]:
        from ampscan.features.biophysical import _load_fast_bio

        return {
            "status": "ok" if self.ready else "degraded_missing_weights",
            "version": "3.1.0",
            "ready": self.ready,
            "c_fast_features_enabled": _load_fast_bio() is not None,
            "deep_loaded": bool(self.engine and self.engine.deep_loaded),
            "multitask_available": self.has_multitask,
            "deep_stack_installed": self.has_deep_stack,
            "teacher_artifacts_present": self.teacher_artifacts_present(),
            "supported_modes": self.supported_modes,
            "esm_backbone": self.engine.cfg.get("esm_hf_id") if self.engine else None,
        }

    def predict_multitask_batch(
        self,
        seqs: Sequence[str],
        xb: np.ndarray | None = None,
        xe: np.ndarray | None = None,
    ) -> list[dict[str, Any]]:
        """Run Potency (GRAMPA log10 MIC) & Safety (CHAMP Hemolysis/Cytotoxicity) heads."""
        self._ensure_aux()
        if not seqs or (not self._mic_models and not self._safety_models):
            return [{} for _ in seqs]
        from ampscan.models.esm2 import extract_esm2_multilayer_embeddings

        eng = self._ensure_ready()
        feats = featurize_many(seqs) if xb is None else xb
        esm_emb = (
            extract_esm2_multilayer_embeddings(seqs, model_name=eng.cfg["esm_model_key"])
            if xe is None
            else xe
        )
        xf = np.hstack([feats, esm_emb])

        mic_preds = {col: mdl.predict(xf) for col, mdl in self._mic_models.items()}
        safety_preds: dict[str, np.ndarray] = {}
        for col, obj in self._safety_models.items():
            raw = obj["model"].predict_proba(xf)[:, 1]
            cal = LogitAffineCalibrator.from_dict(obj["calibrator"])
            safety_preds[col] = cal.predict_proba(raw)

        out: list[dict[str, Any]] = []
        for i in range(len(seqs)):
            potency: dict[str, float] = {}
            for col, arr in mic_preds.items():
                log_v = float(arr[i])
                potency[col] = round(log_v, 3)
                um_key = col.replace("log10_", "") + "_uM"
                potency[um_key] = round(float(10.0**log_v), 2)

            safety: dict[str, Any] = {}
            if "hemolysis" in safety_preds:
                ph = float(safety_preds["hemolysis"][i])
                safety["p_hemolytic"] = round(ph, 4)
                safety["hemolysis_risk"] = _risk_tier(ph)
            if "cytotoxicity" in safety_preds:
                pc = float(safety_preds["cytotoxicity"][i])
                safety["p_cytotoxic"] = round(pc, 4)
                safety["cytotoxicity_risk"] = _risk_tier(pc)
            if "combined_toxicity" in safety_preds:
                pt = float(safety_preds["combined_toxicity"][i])
                safety["p_toxic_combined"] = round(pt, 4)
                safety["overall_safety_risk"] = _risk_tier(pt)
            out.append({"potency_mic": potency, "safety": safety})
        return out

    def shap_drivers_one(self, xb_row: np.ndarray, top_k: int = 8) -> list[dict[str, Any]]:
        """Compute native TreeSHAP top-K biophysical feature attributions for one peptide."""
        explainer = self._ensure_shap()
        sv = explainer.shap_values(xb_row.reshape(1, -1))
        if isinstance(sv, list):
            sv = sv[1]
        vals = np.asarray(sv, dtype=np.float64).reshape(-1)
        idx = np.argsort(np.abs(vals))[::-1][:top_k]
        return [
            {
                "feature": FEATURE_NAMES[int(i)],
                "shap_value": round(float(vals[int(i)]), 4),
                "feature_value": round(float(xb_row[int(i)]), 4),
                "direction": "toward_AMP" if vals[int(i)] >= 0 else "toward_nonAMP",
            }
            for i in idx
        ]

    def try_shap_drivers(self, xb_row: np.ndarray, top_k: int = 8) -> tuple[list[dict[str, Any]], str | None]:
        """TreeSHAP drivers, or `([], reason)` when the teacher bundle or `shap` is absent.

        The fast-mode-only deployment image carries neither, and an optional explanation
        should not turn a successful score into a 500.
        """
        try:
            return self.shap_drivers_one(xb_row, top_k=top_k), None
        except (ImportError, FileNotFoundError, RuntimeError, KeyError) as exc:
            return [], f"TreeSHAP drivers unavailable in this deployment: {exc}"

    def predict_one(
        self,
        raw_seq: str,
        mode: str = "cascade",
        target_prior: float | None = None,
        include_multitask: bool = True,
        include_shap: bool = False,
    ) -> dict[str, Any]:
        val = validate_peptide(raw_seq)
        if not val["valid"]:
            return {
                "valid": False,
                "error": val["error"],
                "seq": val["seq"],
                "length": val["length"],
            }
        self._check_mode(mode)
        eng = self._ensure_ready()
        seq = val["seq"]
        xb = featurize_many([seq])

        routed_to_deep = False
        if mode == "fast":
            probs, _ = eng.predict_fast([seq], xb=xb, target_prior=target_prior)
            conformal_call = eng.student_conformal.predict_sets(probs)[0]
        elif mode == "deep":
            with self._deep_sem:
                probs = eng.predict_deep([seq], xb=xb, target_prior=target_prior)
            conformal_call = eng.teacher_conformal.predict_sets(probs)[0]
            routed_to_deep = True
        else:  # cascade
            with self._deep_sem:
                cres = eng.predict_cascade([seq], xb=xb, target_prior=target_prior)
            probs = cres["probs"]
            conformal_call = cres["conformal_sets"][0]
            routed_to_deep = bool(cres["routed_mask"][0])

        p_amp = float(probs[0])
        res: dict[str, Any] = {
            "valid": True,
            "error": None,
            "id": val["id"],
            "seq": seq,
            "length": val["length"],
            "mode": mode,
            "routed_to_deep": routed_to_deep,
            "p_amp": round(p_amp, 4),
            "label": "AMP" if p_amp >= 0.5 else "non-AMP",
            "conformal_call": conformal_call,
            "conformal_alpha": eng.teacher_conformal.alpha,
            "target_prior": target_prior,
            "physicochemical": physicochemical_summary(seq),
        }
        if include_multitask and self.has_multitask:
            with self._deep_sem:
                mt = self.predict_multitask_batch([seq], xb=xb)[0]
            res["potency_mic"] = mt.get("potency_mic")
            res["safety"] = mt.get("safety")
        if include_shap:
            drivers, shap_error = self.try_shap_drivers(xb[0], top_k=8)
            res["top_shap_drivers"] = drivers
            if shap_error is not None:
                res["shap_error"] = shap_error
        return res

    def predict_batch(
        self,
        items: Sequence[dict[str, str]],
        mode: str = "fast",
        target_prior: float | None = None,
        include_multitask: bool = False,
    ) -> dict[str, Any]:
        if len(items) > BATCH_MAX_SIZE:
            raise ValueError(f"Batch size {len(items)} exceeds maximum {BATCH_MAX_SIZE}.")
        self._check_mode(mode)
        eng = self._ensure_ready()

        results: list[dict[str, Any]] = [{} for _ in items]
        valid_indices: list[int] = []
        valid_seqs: list[str] = []

        for idx, item in enumerate(items):
            sid = item.get("id") or f"item_{idx + 1}"
            v = validate_peptide(item.get("seq", ""))
            if not v["valid"]:
                results[idx] = {
                    "id": sid,
                    "valid": False,
                    "error": v["error"],
                    "seq": v["seq"],
                    "length": v["length"],
                }
            else:
                valid_indices.append(idx)
                valid_seqs.append(v["seq"])
                results[idx] = {
                    "id": sid,
                    "valid": True,
                    "error": None,
                    "seq": v["seq"],
                    "length": v["length"],
                }

        routed_fraction = 0.0
        if valid_seqs:
            xb = featurize_many(valid_seqs)
            if mode == "fast":
                probs, _ = eng.predict_fast(valid_seqs, xb=xb, target_prior=target_prior)
                csets = eng.student_conformal.predict_sets(probs)
                rmask = np.zeros(len(valid_seqs), dtype=bool)
            elif mode == "deep":
                with self._deep_sem:
                    probs = eng.predict_deep(valid_seqs, xb=xb, target_prior=target_prior)
                csets = eng.teacher_conformal.predict_sets(probs)
                rmask = np.ones(len(valid_seqs), dtype=bool)
                routed_fraction = 1.0
            else:
                with self._deep_sem:
                    cres = eng.predict_cascade(valid_seqs, xb=xb, target_prior=target_prior)
                probs = cres["probs"]
                csets = cres["conformal_sets"]
                rmask = cres["routed_mask"]
                routed_fraction = cres["routed_fraction"]

            mt_list = (
                self.predict_multitask_batch(valid_seqs, xb=xb)
                if (include_multitask and self.has_multitask)
                else None
            )
            for j, orig_idx in enumerate(valid_indices):
                p = float(probs[j])
                row = results[orig_idx]
                row.update(
                    {
                        "p_amp": round(p, 4),
                        "label": "AMP" if p >= 0.5 else "non-AMP",
                        "conformal_call": csets[j],
                        "routed_to_deep": bool(rmask[j]),
                    }
                )
                if mt_list is not None:
                    row["potency_mic"] = mt_list[j].get("potency_mic")
                    row["safety"] = mt_list[j].get("safety")

        return {
            "mode": mode,
            "n_total": len(items),
            "n_valid": len(valid_indices),
            "n_invalid": len(items) - len(valid_indices),
            "routed_fraction": round(float(routed_fraction), 4),
            "results": results,
        }

    def scan_protein(
        self,
        raw_seq: str,
        window: int = 25,
        step: int = 1,
        mode: str = "fast",
        peak_threshold: float = 0.50,
        target_prior: float | None = None,
    ) -> dict[str, Any]:
        """Sliding-window protein scan with contiguous AMP domain peak merging."""
        recs = parse_fasta_records(raw_seq)
        if not recs:
            return {"valid": False, "error": "Empty protein sequence."}
        if len(recs) > 1:
            return {"valid": False, "error": "Submit one protein per /scan request."}
        pid, seq_raw = recs[0]
        seq = seq_raw.rstrip("*").strip().upper()
        bad = sorted(set(seq) - AA20_SET)
        if bad:
            return {"valid": False, "error": f"Non-canonical characters in protein: {''.join(bad)}"}
        L = len(seq)
        if L > SCAN_MAX_LEN:
            return {"valid": False, "error": f"Protein length {L} exceeds limit {SCAN_MAX_LEN}."}
        if not (MIN_LEN <= window <= MAX_LEN):
            return {"valid": False, "error": f"Window {window} must be in [{MIN_LEN}, {MAX_LEN}]."}
        if step < 1 or step > MAX_LEN:
            return {"valid": False, "error": f"Step {step} must be in [1, {MAX_LEN}]."}
        if L < window:
            return {"valid": False, "error": f"Protein length {L} is shorter than window {window}."}

        starts = list(range(0, L - window + 1, step))
        if len(starts) > SCAN_MAX_WINDOWS:
            return {
                "valid": False,
                "error": f"Scan generates {len(starts)} windows (max {SCAN_MAX_WINDOWS}). Increase `step`.",
            }

        win_seqs = [seq[s : s + window] for s in starts]
        self._check_mode(mode)
        eng = self._ensure_ready()
        if mode == "fast":
            probs, _ = eng.predict_fast(win_seqs, target_prior=target_prior)
        elif mode == "deep":
            with self._deep_sem:
                probs = eng.predict_deep(win_seqs, target_prior=target_prior)
        else:
            with self._deep_sem:
                probs = eng.predict_cascade(win_seqs, target_prior=target_prior)["probs"]

        windows = [
            {
                "start": s + 1,
                "end": s + window,
                "seq": wseq,
                "p_amp": round(float(p), 4),
            }
            for s, wseq, p in zip(starts, win_seqs, probs)
        ]
        peaks = _merge_scan_peaks(windows, threshold=peak_threshold)
        best_win = max(windows, key=lambda w: w["p_amp"])
        return {
            "valid": True,
            "error": None,
            "protein_id": pid,
            "protein_length": L,
            "window": window,
            "step": step,
            "mode": mode,
            "protein_level_call": False,
            "peak_threshold": peak_threshold,
            "n_windows": len(windows),
            "n_peaks": len(peaks),
            "top_window": best_win,
            "peaks": peaks,
            "windows": windows,
        }

    def optimize_peptide(
        self,
        raw_seq: str,
        objective: str = "balanced",
        top_k: int = 10,
        target_prior: float | None = None,
    ) -> dict[str, Any]:
        val = validate_peptide(raw_seq)
        if not val["valid"]:
            return {"valid": False, "error": val["error"], "seq": val["seq"], "length": val["length"]}
        self._ensure_ready()
        with self._deep_sem:
            opt = run_in_silico_optimization(
                val["seq"],
                service=self,
                objective=objective,
                top_k=top_k,
                target_prior=target_prior,
            )
        return {"valid": True, "error": None, "id": val["id"], **opt}


_SINGLETON: AMPscanService | None = None
_SINGLETON_LOCK = threading.Lock()


def get_service() -> AMPscanService:
    global _SINGLETON
    if _SINGLETON is None:
        with _SINGLETON_LOCK:
            if _SINGLETON is None:
                _SINGLETON = AMPscanService()
    return _SINGLETON
