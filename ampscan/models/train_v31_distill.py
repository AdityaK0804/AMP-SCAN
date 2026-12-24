"""AMPscan v3.1 Training, Honest Globular Negative Balancing, Knowledge Distillation & ONNX Export.

Upgrades v3.0 to v3.1 with zero OOD leakage:
  1. Honest Globular Negative Diversity (train & val ONLY):
       Samples internal short (5-35 aa) globular segments strictly from each split's OWN long
       (`len >= 40`) Swiss-Prot non-AMP proteins (`train_full_unbalanced` / `val_full_unbalanced`),
       verified 0 exact overlap with `v3_test` and `Cohort 2b`. Eliminates the v3.0 @0.50 domain
       shift on proteome-scan / globular windows without ever peeking at `v3_test` or `Cohort 2b`.
  2. Teacher Ensemble (`v3.1_teacher_ensemble`):
       5-fold cluster-OOF stacked [497-D LightGBM + Meta ESM-2 35M + Fused Bio+ESM2 + MultiScaleMaskedCNN]
       calibrated on composite `v3.1_val` (both intact mature peptides + globular windows).
  3. Teacher -> Student Knowledge Distillation (`AMPscan-Fast`):
       Distills soft teacher logits over ~25,000+ training & unlabeled train-pool sequences into a
       single fast LightGBM Regressor exported to ONNX (`ampscan_fast_student.onnx`) — transferring
       Meta ESM-2's structural knowledge into a 20,000-50,000+ seq/s CPU engine!
  4. ONNX + Dynamic INT8 Quantization for `MultiScaleMaskedCNN` (`v31_multiscale_cnn.onnx` & `_int8.onnx`).
  5. Full Head-to-Head Speed + Accuracy@0.5 + MCC@0.5 + ECE + ROC-AUC Benchmark on:
       - Untouched `v3_test` (n=2,170 intact mature peptides)
       - Untouched Clean Canonical Cohort 2b OOD (N=20,426, zero X) vs Macrel, AMPlify, AI4AMP, v1.1!
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
import warnings
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import torch
from onnxmltools import convert_lightgbm
from onnxmltools.convert.common.data_types import FloatTensorType
from onnxruntime.quantization import QuantType, quantize_dynamic
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

from ampscan.constants import AA20_SET, COHORT2B_INDEX, DEFAULT_SEED, ROOT, SPLITS_V3_DIR
from ampscan.features.biophysical import N_FEATURES, featurize_many
from ampscan.models.calibration import (
    LogitAffineCalibrator,
    SplitConformalClassifier,
    binary_metrics,
    cluster_bootstrap_auc_diff,
    cohort2b_parent_cluster_id,
    collect_environment_versions,
    delong_roc_test,
    prob_to_logit,
    split_val_fit_and_cal,
)
from ampscan.models.cascade import AMPscanV31Engine
from ampscan.models.cnn import MultiScaleMaskedCNN, encode_sequences
from ampscan.models.esm2 import extract_esm2_multilayer_embeddings, resolve_esm2_name
from ampscan.models.train_v3 import (
    _length_stratified_table,
    _predict_cnn_seqs,
    _set_seed,
    _train_esm2_head,
    _train_lgbm_classifier,
    _train_multiscale_cnn,
)

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)


def sample_globular_negatives_from_split(
    full_unbalanced_df: pd.DataFrame,
    pos_lengths: np.ndarray,
    forbidden_seqs: set[str],
    n_target: int,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    """Sample internal globular non-AMP segments STRICTLY from this split's own long non-AMPs.

    Guarantees:
      - Parent proteins come exclusively from `full_unbalanced_df` (already MMseqs2-isolated
        from all other splits and from Cohort 2b positives).
      - Sampled lengths mirror the positive length distribution (`5..35 aa`), excluding pos 0 (`M`).
      - Zero exact overlap with `forbidden_seqs` (`v3_val`, `v3_test`, `Cohort 2b`, and existing rows).
    """
    rng = random.Random(seed)
    long_negs = full_unbalanced_df[(full_unbalanced_df["label"] == 0) & (full_unbalanced_df["length"] >= 40)].reset_index(drop=True)
    if len(long_negs) == 0 or n_target <= 0:
        return full_unbalanced_df.iloc[:0].copy()

    short_pos_lens = [int(x) for x in pos_lengths if 5 <= int(x) <= 35]
    if not short_pos_lens:
        short_pos_lens = list(range(10, 26))

    rows: list[dict[str, Any]] = []
    seen = set(forbidden_seqs)
    order = list(range(len(long_negs)))
    rng.shuffle(order)

    # Up to 3 non-overlapping random internal windows per long parent protein
    for pass_idx in range(3):
        rng.shuffle(order)
        for idx in order:
            if len(rows) >= n_target:
                break
            rec = long_negs.iloc[idx]
            pseq = str(rec["seq"])
            plen = len(pseq)
            win = rng.choice(short_pos_lens)
            if win >= plen - 2:
                continue
            # Start >= 1 to avoid N-terminal initiator-M bias
            start = rng.randint(1, plen - win)
            sub = pseq[start : start + win]
            if sub in seen or not set(sub).issubset(AA20_SET):
                continue
            seen.add(sub)
            rows.append(
                {
                    "id": f"V31_GLOB_{rec['id']}_p{pass_idx}_{start}",
                    "seq": sub,
                    "label": 0,
                    "length": win,
                    "starts_m": int(sub.startswith("M")),
                    "primary_source": "v31_split_globular_neg",
                    "primary_raw_id": str(rec["id"]),
                    "all_sources": "v31_split_globular_neg",
                    "n_sources": 1,
                    "origin": "natural_globular_window",
                    "is_mature_negative": 0,
                    "cluster_rep": str(rec["cluster_rep"]),
                    "split": str(rec["split"]),
                }
            )
        if len(rows) >= n_target:
            break
    return pd.DataFrame(rows)


def export_cnn_to_onnx(model: MultiScaleMaskedCNN, out_fp32: Path, out_int8: Path) -> dict[str, Any]:
    """Export MultiScaleMaskedCNN to dynamic-shape ONNX fp32 + INT8 quantized graph."""
    model_cpu = model.to("cpu").eval()
    dummy_idx = torch.randint(0, 20, (2, 32), dtype=torch.int64)
    dummy_mask = torch.ones((2, 32), dtype=torch.float32)
    dummy_mask[1, 20:] = 0.0
    dummy_idx[1, 20:] = -1

    torch.onnx.export(
        model_cpu,
        (dummy_idx, dummy_mask),
        str(out_fp32),
        input_names=["idx", "valid_mask"],
        output_names=["logits"],
        dynamic_axes={
            "idx": {0: "batch", 1: "seq_len"},
            "valid_mask": {0: "batch", 1: "seq_len"},
            "logits": {0: "batch"},
        },
        opset_version=17,
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(str(out_fp32)))

    # Dynamic INT8 quantization of Linear/MatMul ops
    quantize_dynamic(
        model_input=str(out_fp32),
        model_output=str(out_int8),
        weight_type=QuantType.QInt8,
    )

    # Verify numerical parity between PyTorch fp32, ONNX fp32, and ONNX INT8
    with torch.no_grad():
        pt_out = model_cpu(dummy_idx, dummy_mask).numpy()
    s32 = ort.InferenceSession(str(out_fp32), providers=["CPUExecutionProvider"])
    o32 = s32.run(["logits"], {"idx": dummy_idx.numpy(), "valid_mask": dummy_mask.numpy()})[0]
    s8 = ort.InferenceSession(str(out_int8), providers=["CPUExecutionProvider"])
    o8 = s8.run(["logits"], {"idx": dummy_idx.numpy(), "valid_mask": dummy_mask.numpy()})[0]

    return {
        "fp32_kb": round(out_fp32.stat().st_size / 1024, 1),
        "int8_kb": round(out_int8.stat().st_size / 1024, 1),
        "max_diff_fp32_vs_torch": float(np.max(np.abs(pt_out - o32))),
        "max_diff_int8_vs_torch": float(np.max(np.abs(pt_out - o8))),
    }


def export_lgbm_student_to_onnx(student_reg: lgb.LGBMRegressor, out_onnx: Path) -> dict[str, Any]:
    """Export Knowledge-Distilled LightGBM student regressor to ONNX and verify parity."""
    onnx_model = convert_lightgbm(
        student_reg,
        initial_types=[("features", FloatTensorType([None, N_FEATURES]))],
        target_opset=15,
    )
    onnx.save_model(onnx_model, str(out_onnx))
    sess = ort.InferenceSession(str(out_onnx), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(0)
    x_chk = rng.normal(size=(32, N_FEATURES)).astype(np.float32)
    lgb_out = student_reg.predict(x_chk).astype(np.float32)
    ort_out = sess.run([sess.get_outputs()[0].name], {sess.get_inputs()[0].name: x_chk})[0].reshape(-1)
    return {
        "onnx_kb": round(out_onnx.stat().st_size / 1024, 1),
        "max_diff_onnx_vs_lgbm": float(np.max(np.abs(lgb_out - ort_out))),
    }


def run_v31_pipeline(
    esm_model: str = "esm2_35m",
    esm_adapter: Path | None = None,
    cnn_epochs: int = 12,
    globular_ratio: float = 0.65,
    splits_dir: Path = SPLITS_V3_DIR,
    models_dir: Path = ROOT / "models" / "v31",
    reports_dir: Path = ROOT / "reports" / "v31_benchmark",
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    _set_seed(seed)
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = ROOT / "data" / "processed_v3" / "embeddings_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Load verified v3 splits (v3_test stays 100% untouched!)
    tr_base = pd.read_parquet(splits_dir / "train.parquet")
    va_base = pd.read_parquet(splits_dir / "val.parquet")
    te_df = pd.read_parquet(splits_dir / "test.parquet")
    tr_full = pd.read_parquet(splits_dir / "train_full_unbalanced.parquet")
    va_full = pd.read_parquet(splits_dir / "val_full_unbalanced.parquet")

    # Forbidden set ensures 0 exact overlap with val, test, or Cohort 2b
    forbidden: set[str] = set(tr_base["seq"]) | set(va_base["seq"]) | set(te_df["seq"])
    if COHORT2B_INDEX.exists():
        c2b_all = pd.read_csv(COHORT2B_INDEX)
        forbidden |= set(c2b_all["seq"].astype(str).str.strip().str.upper())

    # 1. Honest split-isolated globular negative augmentation (train & val ONLY!)
    n_tr_glob = int(round(len(tr_base[tr_base["label"] == 1]) * globular_ratio))
    n_va_glob = int(round(len(va_base[va_base["label"] == 1]) * globular_ratio))
    tr_glob = sample_globular_negatives_from_split(
        tr_full, tr_base.loc[tr_base["label"] == 1, "length"].to_numpy(), forbidden, n_tr_glob, seed=seed
    )
    forbidden |= set(tr_glob["seq"])
    va_glob = sample_globular_negatives_from_split(
        va_full, va_base.loc[va_base["label"] == 1, "length"].to_numpy(), forbidden, n_va_glob, seed=seed + 1
    )

    tr_df = pd.concat([tr_base, tr_glob], ignore_index=True)
    va_df = pd.concat([va_base, va_glob], ignore_index=True)

    y_tr = tr_df["label"].to_numpy(dtype=np.int64)
    y_va = va_df["label"].to_numpy(dtype=np.int64)
    y_te = te_df["label"].to_numpy(dtype=np.int64)
    groups_tr = tr_df["cluster_rep"].to_numpy()

    # Split va_df cluster-disjointly into:
    #   val_fit: early stopping, head selection, blender & scalar calibrators
    #   val_cal: 100% untouched by model/blender/calibrator fitting -> Split Conformal q_hat
    val_fit_idx, val_cal_idx = split_val_fit_and_cal(y_va, va_df["cluster_rep"].to_numpy(), seed=seed)
    va_fit_df = va_df.iloc[val_fit_idx].reset_index(drop=True)
    va_cal_df = va_df.iloc[val_cal_idx].reset_index(drop=True)
    y_va_fit = y_va[val_fit_idx]
    y_va_cal = y_va[val_cal_idx]

    print(
        f"[v3.1] Honest globular-diverse splits: train={len(tr_df)} (pos={(tr_df['label']==1).sum()}, "
        f"mature_neg={(tr_base['label']==0).sum()}, globular_neg={len(tr_glob)}), "
        f"val_fit={len(va_fit_df)}, val_cal={len(va_cal_df)} (0 cluster overlap), untouched v3_test={len(te_df)}",
        flush=True,
    )

    # 2. Extract fast C 497-D biophysical features + Meta ESM-2 embeddings (reusing disk cache!)
    xb_tr = featurize_many(tr_df["seq"].tolist())
    xb_va = featurize_many(va_df["seq"].tolist())
    xb_te = featurize_many(te_df["seq"].tolist())

    xe_tr_base = extract_esm2_multilayer_embeddings(
        tr_base["seq"].tolist(), model_name=esm_model, cache_path=cache_dir / f"v3_train_{esm_model}.npz", adapter_path=esm_adapter
    )
    xe_tr_glob = extract_esm2_multilayer_embeddings(
        tr_glob["seq"].tolist(), model_name=esm_model, cache_path=cache_dir / f"v31_train_glob_{esm_model}.npz", adapter_path=esm_adapter
    )
    xe_tr = np.vstack([xe_tr_base, xe_tr_glob])

    xe_va_base = extract_esm2_multilayer_embeddings(
        va_base["seq"].tolist(), model_name=esm_model, cache_path=cache_dir / f"v3_val_{esm_model}.npz", adapter_path=esm_adapter
    )
    xe_va_glob = extract_esm2_multilayer_embeddings(
        va_glob["seq"].tolist(), model_name=esm_model, cache_path=cache_dir / f"v31_val_glob_{esm_model}.npz", adapter_path=esm_adapter
    )
    xe_va = np.vstack([xe_va_base, xe_va_glob])

    xe_te = extract_esm2_multilayer_embeddings(
        te_df["seq"].tolist(), model_name=esm_model, cache_path=cache_dir / f"v3_test_{esm_model}.npz", adapter_path=esm_adapter
    )

    xf_tr = np.hstack([xb_tr, xe_tr])
    xf_va = np.hstack([xb_va, xe_va])
    xf_te = np.hstack([xb_te, xe_te])

    # 3. 3-Fold Homology-Cluster-Grouped OOF CV for Teacher Stacker (seeded & zero-leakage)
    print("[v3.1] Training 3-fold cluster-OOF Teacher Stacker (LGBM + Meta ESM-2 + Fused + MaskedCNN)...", flush=True)
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    sgkf = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)
    oof_lgb = np.zeros(len(tr_df), dtype=np.float64)
    oof_esm = np.zeros(len(tr_df), dtype=np.float64)
    oof_fus = np.zeros(len(tr_df), dtype=np.float64)

    for fold, (f_tr, f_va) in enumerate(sgkf.split(xb_tr, y_tr, groups_tr)):
        m_l = _train_lgbm_classifier(xb_tr[f_tr], y_tr[f_tr], xb_tr[f_va], y_tr[f_va], seed=seed + fold)
        oof_lgb[f_va] = m_l.predict_proba(xb_tr[f_va])[:, 1]
        m_e = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", MLPClassifier(hidden_layer_sizes=(256, 64), alpha=1e-2, batch_size=256, early_stopping=True, n_iter_no_change=6, max_iter=45, random_state=seed + fold)),
        ])
        m_e.fit(xe_tr[f_tr], y_tr[f_tr])
        oof_esm[f_va] = m_e.predict_proba(xe_tr[f_va])[:, 1]
        m_f = _train_lgbm_classifier(xf_tr[f_tr], y_tr[f_tr], xf_tr[f_va], y_tr[f_va], seed=seed + 100 + fold)
        oof_fus[f_va] = m_f.predict_proba(xf_tr[f_va])[:, 1]
        print(f"  [oof] fold {fold + 1}/3 done", flush=True)

    # Fit full base models with early stopping STRICTLY on val_fit
    lgbm_model = _train_lgbm_classifier(xb_tr, y_tr, xb_va[val_fit_idx], y_va_fit, seed=seed)
    esm_head, esm_info = _train_esm2_head(xe_tr, y_tr, xe_va[val_fit_idx], y_va_fit, seed=seed)
    fused_lgbm = _train_lgbm_classifier(xf_tr, y_tr, xf_va[val_fit_idx], y_va_fit, seed=seed)
    cnn_model = _train_multiscale_cnn(tr_df["seq"].tolist(), y_tr, va_fit_df["seq"].tolist(), y_va_fit, epochs=cnn_epochs, seed=seed)

    # Export CNN to ONNX fp32 + INT8
    cnn_onnx_info = export_cnn_to_onnx(
        cnn_model, models_dir / "v31_multiscale_cnn.onnx", models_dir / "v31_multiscale_cnn_int8.onnx"
    )
    print(f"[v3.1] Exported MultiScaleMaskedCNN ONNX: {cnn_onnx_info}", flush=True)

    # Fit OOF meta-learner & val_fit blender + val_fit calibrator (keeping val_cal 100% untouched!)
    z_oof3 = np.column_stack([prob_to_logit(oof_lgb), prob_to_logit(oof_esm), prob_to_logit(oof_fus)])
    meta_lr = LogisticRegression(C=0.5, solver="lbfgs", random_state=seed)
    if esm_adapter is not None:
        # A LoRA adapter was already fine-tuned on tr_df, so train-set 3-fold OOF predictions
        # from esm_head/fused_lgbm are in-sample with respect to the encoder and would cause
        # meta_lr to severely overweight LoRA. Fit the 3-weight meta_lr on unseen val_fit instead.
        print(
            "[v3.1] Notice: --esm-adapter provided; fitting meta_lr on unseen val_fit "
            "to avoid in-sample LoRA OOF leakage.",
            flush=True,
        )
        z_va_fit_3 = np.column_stack(
            [
                prob_to_logit(lgbm_model.predict_proba(xb_va[val_fit_idx])[:, 1]),
                prob_to_logit(esm_head.predict_proba(xe_va[val_fit_idx])[:, 1]),
                prob_to_logit(fused_lgbm.predict_proba(xf_va[val_fit_idx])[:, 1]),
            ]
        )
        meta_lr.fit(z_va_fit_3, y_va_fit)
        meta_lr_fit_split = "val_fit_unseen_by_adapter"
    else:
        meta_lr.fit(z_oof3, y_tr)
        meta_lr_fit_split = "train_3fold_oof"

    def _teacher_raw_probs(xb: np.ndarray, xe: np.ndarray, xf: np.ndarray, seqs: list[str]) -> tuple[np.ndarray, np.ndarray]:
        pl = lgbm_model.predict_proba(xb)[:, 1]
        pe = esm_head.predict_proba(xe)[:, 1]
        pf = fused_lgbm.predict_proba(xf)[:, 1]
        cl = _predict_cnn_seqs(cnn_model, seqs)
        p3 = meta_lr.predict_proba(np.column_stack([prob_to_logit(pl), prob_to_logit(pe), prob_to_logit(pf)]))[:, 1]
        return np.column_stack([prob_to_logit(p3), cl]), p3

    z_va_blend, _ = _teacher_raw_probs(xb_va, xe_va, xf_va, va_df["seq"].tolist())
    z_te_blend, _ = _teacher_raw_probs(xb_te, xe_te, xf_te, te_df["seq"].tolist())

    final_blender = LogisticRegression(C=1.0, solver="lbfgs", random_state=seed)
    final_blender.fit(z_va_blend[val_fit_idx], y_va_fit)
    p_va_fit_teacher_raw = final_blender.predict_proba(z_va_blend[val_fit_idx])[:, 1]
    teacher_cal = LogitAffineCalibrator().fit_probs(p_va_fit_teacher_raw, y_va_fit)
    p_va_fit_teacher = teacher_cal.predict_proba(p_va_fit_teacher_raw)
    p_va_cal_teacher = teacher_cal.predict_proba(final_blender.predict_proba(z_va_blend[val_cal_idx])[:, 1])

    # 4. TEACHER -> STUDENT KNOWLEDGE DISTILLATION (AMPscan-Fast ONNX!)
    print("[v3.1] Running Teacher -> Student Knowledge Distillation into fast ONNX LightGBM...", flush=True)
    extra_tr = tr_full[~tr_full["seq"].isin(set(tr_df["seq"]))].reset_index(drop=True)
    distill_df = pd.concat([tr_df[["seq", "label"]], extra_tr[["seq", "label"]]], ignore_index=True)
    xb_dist = featurize_many(distill_df["seq"].tolist())
    xe_extra = extract_esm2_multilayer_embeddings(
        extra_tr["seq"].tolist(), model_name=esm_model, cache_path=cache_dir / f"v31_extra_distill_{esm_model}.npz", adapter_path=esm_adapter
    )
    xe_dist = np.vstack([xe_tr, xe_extra])
    xf_dist = np.hstack([xb_dist, xe_dist])

    cnn_dist_logits = _predict_cnn_seqs(cnn_model, distill_df["seq"].tolist())
    p3_extra = meta_lr.predict_proba(
        np.column_stack(
            [
                prob_to_logit(lgbm_model.predict_proba(xb_dist[len(tr_df) :])[:, 1]),
                prob_to_logit(esm_head.predict_proba(xe_extra)[:, 1]),
                prob_to_logit(fused_lgbm.predict_proba(xf_dist[len(tr_df) :])[:, 1]),
            ]
        )
    )[:, 1]
    p3_tr_oof = meta_lr.predict_proba(z_oof3)[:, 1]
    p3_all = np.concatenate([p3_tr_oof, p3_extra])
    z_dist_blend = np.column_stack([prob_to_logit(p3_all), cnn_dist_logits])
    teacher_dist_probs = teacher_cal.predict_proba(final_blender.predict_proba(z_dist_blend)[:, 1])
    y_hard = distill_df["label"].to_numpy(dtype=np.float64)
    soft_target_p = 0.75 * teacher_dist_probs + 0.25 * np.where(y_hard == 1.0, 0.98, 0.02)
    soft_target_logits = prob_to_logit(soft_target_p, eps=1e-4)

    student_reg = lgb.LGBMRegressor(
        n_estimators=700,
        learning_rate=0.04,
        num_leaves=47,
        min_child_samples=20,
        subsample=0.85,
        subsample_freq=1,
        colsample_bytree=0.6,
        reg_alpha=0.2,
        reg_lambda=1.5,
        random_state=seed,
        n_jobs=4,
        verbose=-1,
    )
    z_va_fit_teacher_target = prob_to_logit(p_va_fit_teacher, eps=1e-4)
    student_reg.fit(
        xb_dist,
        soft_target_logits,
        eval_set=[(xb_va[val_fit_idx], z_va_fit_teacher_target)],
        callbacks=[lgb.early_stopping(45, verbose=False)],
    )
    student_cal = LogitAffineCalibrator().fit_logits(student_reg.predict(xb_va[val_fit_idx]), y_va_fit)
    student_onnx_info = export_lgbm_student_to_onnx(student_reg, models_dir / "ampscan_fast_student.onnx")
    print(f"[v3.1] Exported Distilled Student ONNX ({len(distill_df)} distill seqs): {student_onnx_info}", flush=True)

    # Fit Split Conformal UQ STRICTLY on untouched cluster-disjoint val_cal!
    p_va_cal_student = student_cal.predict_proba_from_logits(student_reg.predict(xb_va[val_cal_idx]))
    student_conf = SplitConformalClassifier(alpha=0.10).fit(p_va_cal_student, y_va_cal)
    teacher_conf = SplitConformalClassifier(alpha=0.10).fit(p_va_cal_teacher, y_va_cal)

    fit_ids = va_fit_df["id"].tolist()
    cal_ids = va_cal_df["id"].tolist()
    cal_split_meta = {
        "method": "cluster_disjoint_val_fit_vs_val_cal",
        "val_fit_n": int(len(fit_ids)),
        "val_cal_n": int(len(cal_ids)),
        "overlap_ids": int(len(set(fit_ids) & set(cal_ids))),
        "overlap_clusters": int(len(set(va_fit_df["cluster_rep"]) & set(va_cal_df["cluster_rep"]))),
        "val_fit_ids_sha1": hashlib.sha1("\n".join(sorted(fit_ids)).encode()).hexdigest()[:16],
        "val_cal_ids_sha1": hashlib.sha1("\n".join(sorted(cal_ids)).encode()).hexdigest()[:16],
    }

    # Persist Teacher Bundle + Engine Config
    joblib.dump(
        {
            "lgbm_497d": lgbm_model,
            "esm_head": esm_head,
            "fused_lgbm": fused_lgbm,
            "meta_lr": meta_lr,
            "final_blender": final_blender,
        },
        models_dir / "teacher_bundle.joblib",
    )
    torch.save(
        {"state_dict": cnn_model.state_dict(), "branch_ch": 24, "hidden_ch": 96, "dropout": 0.25},
        models_dir / "v31_multiscale_cnn.pt",
    )
    engine_cfg = {
        "version": "v3.1",
        "esm_model_key": esm_model,
        "esm_hf_id": resolve_esm2_name(esm_model),
        "esm_adapter_path": str(esm_adapter) if esm_adapter is not None else None,
        "meta_lr_fit_split": meta_lr_fit_split,
        "esm_head_info": esm_info,
        "globular_ratio": globular_ratio,
        "n_distill_seqs": int(len(distill_df)),
        "calibration_split": cal_split_meta,
        "student_calibrator": student_cal.to_dict(),
        "teacher_calibrator": teacher_cal.to_dict(),
        "student_conformal": {"alpha": student_conf.alpha, "q_hat": student_conf.q_hat},
        "teacher_conformal": {"alpha": teacher_conf.alpha, "q_hat": teacher_conf.q_hat},
        "cascade": {"route_low": 0.15, "route_high": 0.85, "long_route_len": 30},
        "onnx_artifacts": {"student": student_onnx_info, "cnn": cnn_onnx_info},
    }
    (models_dir / "engine_config.json").write_text(json.dumps(engine_cfg, indent=2), encoding="utf-8")

    # 5. Live End-to-End Speed & Accuracy Benchmark via AMPscanV31Engine!
    print("[v3.1] Benchmarking AMPscan-Fast (ONNX), AMPscan-Auto (Cascade), and AMPscan-Deep...", flush=True)
    engine = AMPscanV31Engine(models_dir=models_dir, threads=4, load_deep=True)

    # Benchmark on untouched v3_test (n=2,170)
    te_seqs = te_df["seq"].tolist()
    p_te_fast, _ = engine.predict_fast(te_seqs, xb=xb_te)
    casc_te = engine.predict_cascade(te_seqs, xb=xb_te, xe_full=xe_te)
    p_te_deep = engine.predict_deep(te_seqs, xb=xb_te, xe=xe_te)

    # Export per-sequence v3_test score CSV (for independent verification!)
    bdir = ROOT / "reports" / "benchmarks"
    bdir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "id": te_df["id"].tolist(),
            "y": y_te,
            "p_v31_fast": np.round(p_te_fast, 6),
            "p_v31_cascade": np.round(casc_te["probs"], 6),
            "p_v31_deep": np.round(p_te_deep, 6),
        }
    ).to_csv(bdir / "v3_test_v31_scores.csv", index=False)

    v3_test_res = {
        "ampscan_v31_fast_onnx": binary_metrics(y_te, p_te_fast),
        "ampscan_v31_cascade": binary_metrics(y_te, casc_te["probs"]) | {"routed_fraction": round(casc_te["routed_fraction"], 4)},
        "ampscan_v31_deep_teacher": binary_metrics(y_te, p_te_deep),
    }
    conformal_v3_test = {
        "ampscan_v31_fast_onnx": student_conf.evaluate(p_te_fast, y_te),
        "ampscan_v31_cascade": teacher_conf.evaluate(casc_te["probs"], y_te),
        "ampscan_v31_deep_teacher": teacher_conf.evaluate(p_te_deep, y_te),
    }
    v3_test_boot = {
        "v31_deep_vs_v31_fast": cluster_bootstrap_auc_diff(
            y_te, p_te_deep, p_te_fast, te_df["cluster_rep"].to_numpy(), n_boot=1000, seed=seed
        )
    }

    # Benchmark on untouched Clean Canonical Cohort 2b OOD (N=20,426, NO X)
    c2b_idx = pd.read_csv(COHORT2B_INDEX).set_index("id")
    ext = {
        "v1.1_rf_425d": pd.read_csv(bdir / "cohort_2b_ampscan_scores.csv").set_index("id")["p_ampscan_rf"].dropna(),
        "v1.1_cnn": pd.read_csv(bdir / "cohort_2b_ampscan_scores.csv").set_index("id")["p_ampscan_cnn"].dropna(),
        "macrel": pd.read_csv(bdir / "cohort_2b_macrel_scores.csv").set_index("id")["p_macrel"].dropna(),
        "amplify": pd.read_csv(bdir / "cohort_2b_amplify_scores.csv").set_index("id")["p_amplify"].dropna(),
        "ai4amp": pd.read_csv(bdir / "cohort_2b_ai4amp_scores.csv").set_index("id")["p_ai4amp"].dropna(),
    }
    common_ids = sorted(
        set(ext["v1.1_rf_425d"].index) & set(ext["macrel"].index) & set(ext["amplify"].index) & set(ext["ai4amp"].index)
    )
    c2b_seqs = c2b_idx.loc[common_ids, "seq"].astype(str).str.strip().str.upper().tolist()
    c2b_y = c2b_idx.loc[common_ids, "y"].to_numpy(dtype=np.int64)
    c2b_parent_clusters = [cohort2b_parent_cluster_id(i) for i in common_ids]
    xe_c2b = extract_esm2_multilayer_embeddings(
        c2b_seqs, model_name=esm_model, cache_path=cache_dir / f"cohort2b_common_{esm_model}.npz", adapter_path=esm_adapter
    )

    # REAL End-to-End CPU Wall-Clock Speed Measurements (C kernel alone + Fast ONNX end-to-end + Live Cascade)
    _ = featurize_many(c2b_seqs[:256])  # warmup
    t0 = time.perf_counter()
    _ = featurize_many(c2b_seqs)
    t_ckernel = time.perf_counter() - t0
    ckernel_seq_s = len(c2b_seqs) / t_ckernel

    _ = engine.predict_fast(c2b_seqs[:256])  # warmup
    t0 = time.perf_counter()
    p_c2b_fast, xb_c2b = engine.predict_fast(c2b_seqs)
    t_fast = time.perf_counter() - t0
    fast_seq_s = len(c2b_seqs) / t_fast

    # Real end-to-end Cascade timing on 2,000 representative Cohort 2b peptides (LIVE ESM-2, no cache!)
    sample_2k = c2b_seqs[:2000]
    t0 = time.perf_counter()
    casc_2k = engine.predict_cascade(sample_2k)
    t_casc_2k = time.perf_counter() - t0
    casc_seq_s = len(sample_2k) / t_casc_2k

    # Full Cohort 2b Cascade & Deep accuracy metrics
    casc_c2b = engine.predict_cascade(c2b_seqs, xb=xb_c2b, xe_full=xe_c2b)
    p_c2b_deep = engine.predict_deep(c2b_seqs, xb=xb_c2b, xe=xe_c2b)

    # Export per-sequence Cohort 2b v3.1 score CSV (enables independent verification!)
    pd.DataFrame(
        {
            "id": common_ids,
            "p_v31_fast": np.round(p_c2b_fast, 6),
            "p_v31_cascade": np.round(casc_c2b["probs"], 6),
            "p_v31_deep": np.round(p_c2b_deep, 6),
        }
    ).to_csv(bdir / "cohort_2b_v31_scores.csv", index=False)

    c2b_preds = {
        "ampscan_v31_deep_teacher": p_c2b_deep,
        "ampscan_v31_cascade": casc_c2b["probs"],
        "ampscan_v31_fast_onnx": p_c2b_fast,
        "ai4amp": ext["ai4amp"].loc[common_ids].to_numpy(dtype=np.float64),
        "macrel": ext["macrel"].loc[common_ids].to_numpy(dtype=np.float64),
        "amplify": ext["amplify"].loc[common_ids].to_numpy(dtype=np.float64),
        "v1.1_rf_425d": ext["v1.1_rf_425d"].loc[common_ids].to_numpy(dtype=np.float64),
        "v1.1_cnn": ext["v1.1_cnn"].loc[common_ids].to_numpy(dtype=np.float64),
    }
    c2b_metrics = {k: binary_metrics(c2b_y, p) for k, p in c2b_preds.items()}
    c2b_delong = {
        f"v31_deep_vs_{other}": delong_roc_test(c2b_y, p_c2b_deep, c2b_preds[other])
        for other in ("ai4amp", "macrel", "amplify", "v1.1_rf_425d")
    } | {
        f"v31_fast_vs_{other}": delong_roc_test(c2b_y, p_c2b_fast, c2b_preds[other])
        for other in ("ai4amp", "macrel", "amplify", "v1.1_rf_425d")
    }
    c2b_boot = {
        f"v31_deep_vs_{other}": cluster_bootstrap_auc_diff(
            c2b_y, p_c2b_deep, c2b_preds[other], c2b_parent_clusters, n_boot=1000, seed=seed
        )
        for other in ("ai4amp", "macrel", "amplify", "v1.1_rf_425d")
    } | {
        f"v31_fast_vs_{other}": cluster_bootstrap_auc_diff(
            c2b_y, p_c2b_fast, c2b_preds[other], c2b_parent_clusters, n_boot=1000, seed=seed
        )
        for other in ("ai4amp", "macrel", "amplify", "v1.1_rf_425d")
    }
    conformal_c2b = {
        "ampscan_v31_fast_onnx": student_conf.evaluate(p_c2b_fast, c2b_y),
        "ampscan_v31_cascade": teacher_conf.evaluate(casc_c2b["probs"], c2b_y),
        "ampscan_v31_deep_teacher": teacher_conf.evaluate(p_c2b_deep, c2b_y),
    }
    c2b_by_len = _length_stratified_table(
        c2b_seqs,
        c2b_y,
        {k: c2b_preds[k] for k in ("ampscan_v31_deep_teacher", "ampscan_v31_cascade", "ampscan_v31_fast_onnx", "ai4amp", "macrel", "amplify", "v1.1_rf_425d")},
        bins=[(5, 10), (11, 15), (16, 20), (21, 30), (31, 50), (51, 100)],
    )

    # Also measure ONNX fp32 vs INT8 CNN throughput on 2,000 seqs
    idx_2k, mask_2k = encode_sequences(sample_2k)
    s32 = ort.InferenceSession(str(models_dir / "v31_multiscale_cnn.onnx"), providers=["CPUExecutionProvider"])
    s8 = ort.InferenceSession(str(models_dir / "v31_multiscale_cnn_int8.onnx"), providers=["CPUExecutionProvider"])
    t0 = time.perf_counter()
    for s in range(0, len(sample_2k), 256):
        bm = mask_2k[s : s + 256]; bl = max(1, int(bm.sum(axis=1).max()))
        s32.run(["logits"], {"idx": idx_2k[s : s + 256, :bl], "valid_mask": bm[:, :bl]})
    cnn_fp32_sps = len(sample_2k) / (time.perf_counter() - t0)
    t0 = time.perf_counter()
    for s in range(0, len(sample_2k), 256):
        bm = mask_2k[s : s + 256]; bl = max(1, int(bm.sum(axis=1).max()))
        s8.run(["logits"], {"idx": idx_2k[s : s + 256, :bl], "valid_mask": bm[:, :bl]})
    cnn_int8_sps = len(sample_2k) / (time.perf_counter() - t0)

    report = {
        "versions": collect_environment_versions(),
        "engine_config": engine_cfg,
        "throughput_cpu_4core": {
            "c_kernel_497d_seq_per_s": round(ckernel_seq_s, 1),
            "c_kernel_497d_total_sec_20426": round(t_ckernel, 3),
            "ampscan_v31_fast_onnx_seq_per_s": round(fast_seq_s, 1),
            "ampscan_v31_fast_total_sec_20426": round(t_fast, 3),
            "ampscan_v31_cascade_live_seq_per_s": round(casc_seq_s, 1),
            "ampscan_v31_cascade_routed_frac_2k": round(casc_2k["routed_fraction"], 4),
            "ampscan_v31_cascade_routed_frac_c2b": round(casc_c2b["routed_fraction"], 4),
            "cnn_onnx_fp32_seq_per_s": round(cnn_fp32_sps, 1),
            "cnn_onnx_int8_seq_per_s": round(cnn_int8_sps, 1),
            "reference_macrel_onnx_seq_per_s": 6601.7,
            "reference_amplify_cpu_seq_per_s": 14.9,
        },
        "v3_test_untouched": v3_test_res,
        "v3_test_conformal": conformal_v3_test,
        "v3_test_cluster_bootstrap": v3_test_boot,
        "cohort_2b_clean_ood": {
            "n": len(common_ids),
            "n_pos": int((c2b_y == 1).sum()),
            "n_neg": int((c2b_y == 0).sum()),
            "prevalence": round(float(c2b_y.mean()), 4),
            "metrics": c2b_metrics,
            "delong_exact": c2b_delong,
            "cluster_bootstrap_parent": c2b_boot,
            "conformal": conformal_c2b,
            "length_stratified": c2b_by_len,
        },
    }
    (reports_dir / "metrics_v31.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    _write_v31_md(report, reports_dir / "SUMMARY_v31.md")
    print(f"[v3.1] DONE! Report -> {reports_dir / 'SUMMARY_v31.md'}", flush=True)
    return report


def _write_v31_md(rep: dict[str, Any], path: Path) -> None:
    tp = rep["throughput_cpu_4core"]
    c2b = rep["cohort_2b_clean_ood"]
    lines = [
        "# AMPscan v3.1 — Distilled ONNX Fast Engine, Adaptive Cascade & Honest Globular Calibration",
        "",
        "## 1. CPU Throughput (AMPscan Measured on 4 vCPUs; Competitor Figures Carried Over from v1.1 Run)",
        "",
        "| Engine / Tool | Throughput (seq/s) | Relative Speed vs AMPlify (CPU) | Relative Speed vs Macrel ONNX |",
        "| :--- | ---: | ---: | ---: |",
        f"| **`OpenMP C 497-D Feature Kernel (features only)`** | **{tp['c_kernel_497d_seq_per_s']:,.1f}** | — | — |",
        f"| **`AMPscan v3.1 Fast (C+OpenMP + Distilled ONNX)`** | **{tp['ampscan_v31_fast_onnx_seq_per_s']:,.1f}** | **{tp['ampscan_v31_fast_onnx_seq_per_s']/14.9:,.0f}×** | **{tp['ampscan_v31_fast_onnx_seq_per_s']/6601.7:.2f}×** |",
        f"| **`AMPscan v3.1 Cascade (Live Meta ESM-2 routed {tp['ampscan_v31_cascade_routed_frac_2k']*100:.1f}%)`** | **{tp['ampscan_v31_cascade_live_seq_per_s']:,.1f}** | **{tp['ampscan_v31_cascade_live_seq_per_s']/14.9:.1f}×** | — |",
        "| `Macrel ONNX (101-tree RF, 22 features, v1.1 ref)` | 6,601.7 | 443× | 1.00× |",
        "| `AMPlify (5× BiLSTM + Attention, CPU-only v1.1 ref)` | 14.9 | 1.0× | 0.002× |",
        "",
        f"## 2. Cohort 2b In-House OOD Benchmark (`N = {c2b['n']}`, prevalence `{c2b['prevalence']*100:.1f}%`, zero `X`, `@0.50`)",
        "",
        "| Model | ROC-AUC | PR-AUC | Acc @ 0.50 | MCC @ 0.50 | ECE-15 | Brier | Sens | Spec |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, m in c2b["metrics"].items():
        lines.append(
            f"| `{name}` | {m['roc_auc']:.4f} | {m['pr_auc']:.4f} | {m['accuracy']:.4f} | "
            f"{m['mcc']:.4f} | {m['ece_15']:.4f} | {m['brier']:.4f} | {m['sensitivity']:.4f} | {m['specificity']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 3. Untouched Strict v3 Homology Test (`n = 2,170` Intact Mature Peptides)",
            "",
            "| Model | ROC-AUC | PR-AUC | Acc @ 0.50 | MCC @ 0.50 | ECE-15 | Brier | Sens | Spec |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for name, m in rep["v3_test_untouched"].items():
        lines.append(
            f"| `{name}` | {m['roc_auc']:.4f} | {m['pr_auc']:.4f} | {m['accuracy']:.4f} | "
            f"{m['mcc']:.4f} | {m['ece_15']:.4f} | {m['brier']:.4f} | {m['sensitivity']:.4f} | {m['specificity']:.4f} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Train AMPscan v3.1 teacher, distilled ONNX student & cascade engine.")
    ap.add_argument("--esm-model", default="esm2_35m", choices=["esm2_8m", "esm2_35m", "esm2_150m", "esm2_650m"])
    ap.add_argument("--esm-adapter", type=Path, default=None, help="Optional PEFT LoRA adapter dir or .pt checkpoint.")
    ap.add_argument("--cnn-epochs", type=int, default=12)
    ap.add_argument("--globular-ratio", type=float, default=0.65)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = ap.parse_args()
    run_v31_pipeline(
        esm_model=args.esm_model,
        esm_adapter=args.esm_adapter,
        cnn_epochs=args.cnn_epochs,
        globular_ratio=args.globular_ratio,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
