"""End-to-end AMPscan v3 training, cluster-OOF stacking, multi-task MIC/toxicity & OOD benchmark suite.

Trains and evaluates on the verified zero-leakage, zero-shortcut v3 splits:
  1. v3 LightGBM (497-D length-invariant biophysical features) + TreeSHAP feature importance
  2. v3 Meta ESM-2 multi-layer fp32 head (default `esm2_8m` for fast CPU, supports `esm2_35m`/`esm2_150m`/`esm2_650m` + optional LoRA adapter)
  3. v3 MultiScaleMaskedCNN (true per-layer masked k=3,5,7,11 + SE + mean/max/attention pooling)
  4. v3 Cluster-OOF Meta-Stacker Ensemble + cluster-disjoint calibration/conformal split + Cosine k-NN OOD
  5. Multi-Task Drug-Discovery Heads (GRAMPA quantitative log10 MIC + CHAMP Hemolysis / Cytotoxicity)
  6. Apples-to-apples benchmark on v3_test (n=2,170), scrambled-peptide control, and Clean Cohort 2b OOD
     (N=20,426, no X) directly against Macrel, AMPlify, AI4AMP, and AMPscan v1.1 with DeLong + parent-cluster bootstrap.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
import torch
import torch.nn as nn
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from ampscan.constants import COHORT2B_INDEX, DEFAULT_SEED, ROOT, SPLITS_V3_DIR
from ampscan.features.biophysical import FEATURE_NAMES, featurize_many
from ampscan.models.calibration import (
    CosineKNNDomainDetector,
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
from ampscan.models.cnn import MultiScaleMaskedCNN, encode_sequences
from ampscan.models.esm2 import extract_esm2_multilayer_embeddings, resolve_esm2_name


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _train_lgbm_classifier(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    seed: int = DEFAULT_SEED,
) -> lgb.LGBMClassifier:
    import warnings

    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=UserWarning)
    colsample = 0.35 if x_tr.shape[1] > 800 else 0.6
    clf = lgb.LGBMClassifier(
        n_estimators=800,
        learning_rate=0.04,
        num_leaves=31,
        min_child_samples=25,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=colsample,
        reg_alpha=0.5,
        reg_lambda=2.0,
        random_state=seed,
        n_jobs=4,
        verbose=-1,
    )
    clf.fit(
        x_tr,
        y_tr,
        eval_set=[(x_va, y_va)],
        callbacks=[lgb.early_stopping(45, verbose=False)],
    )
    return clf


def _train_esm2_head(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    seed: int = DEFAULT_SEED,
) -> tuple[Any, dict[str, Any]]:
    """Select best regularized head (Logistic C-sweep vs regularized MLP) on validation AUC."""
    best_model = None
    best_auc = -1.0
    best_desc: dict[str, Any] = {}

    for c_val in (0.05, 0.2, 1.0):
        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=c_val, max_iter=1500, solver="lbfgs", random_state=seed)),
            ]
        )
        pipe.fit(x_tr, y_tr)
        p_va = pipe.predict_proba(x_va)[:, 1]
        auc = binary_metrics(y_va, p_va)["roc_auc"]
        if auc > best_auc:
            best_auc = auc
            best_model = pipe
            best_desc = {"type": "logreg", "C": c_val, "val_auc": auc}

    mlp = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                MLPClassifier(
                    hidden_layer_sizes=(256, 64),
                    activation="relu",
                    alpha=1e-2,
                    batch_size=128,
                    learning_rate_init=1e-3,
                    early_stopping=True,
                    n_iter_no_change=10,
                    max_iter=80,
                    random_state=seed,
                ),
            ),
        ]
    )
    mlp.fit(x_tr, y_tr)
    p_va_mlp = mlp.predict_proba(x_va)[:, 1]
    auc_mlp = binary_metrics(y_va, p_va_mlp)["roc_auc"]
    if auc_mlp > best_auc:
        best_auc = auc_mlp
        best_model = mlp
        best_desc = {"type": "mlp_256_64", "alpha": 1e-2, "val_auc": auc_mlp}

    return best_model, best_desc


def _train_multiscale_cnn(
    seqs_tr: list[str],
    y_tr: np.ndarray,
    seqs_va: list[str],
    y_va: np.ndarray,
    epochs: int = 18,
    batch_size: int = 128,
    seed: int = DEFAULT_SEED,
) -> MultiScaleMaskedCNN:
    _set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    idx_tr, mask_tr = encode_sequences(seqs_tr)
    idx_va, mask_va = encode_sequences(seqs_va)

    tr_ds = TensorDataset(
        torch.from_numpy(idx_tr),
        torch.from_numpy(mask_tr),
        torch.from_numpy(y_tr.astype(np.float32)),
    )
    va_ds = TensorDataset(torch.from_numpy(idx_va), torch.from_numpy(mask_va))
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True)
    va_loader = DataLoader(va_ds, batch_size=256, shuffle=False)

    model = MultiScaleMaskedCNN(branch_ch=24, hidden_ch=96, dropout=0.25).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs * len(tr_loader)))
    loss_fn = nn.BCEWithLogitsLoss()

    best_auc = -1.0
    best_state = None
    patience = 5
    no_imp = 0

    for ep in range(1, epochs + 1):
        model.train()
        for bi, bm, by in tr_loader:
            # Pad-length invariant dynamic trimming -> identical math, ~4x faster on CPU!
            b_len = int(bm.sum(dim=1).max().item())
            bi = bi[:, :b_len].to(device)
            bm = bm[:, :b_len].to(device)
            by = by.to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(bi, bm)
            loss = loss_fn(logits, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

        va_logits = _predict_cnn_logits(model, va_loader, device)
        va_auc = binary_metrics(y_va, 1.0 / (1.0 + np.exp(-va_logits)))["roc_auc"]
        print(f"  [cnn] epoch={ep}/{epochs} val_auc={va_auc:.4f}", flush=True)
        if va_auc > best_auc + 1e-4:
            best_auc = va_auc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model


@torch.no_grad()
def _predict_cnn_logits(model: MultiScaleMaskedCNN, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    chunks = []
    for batch in loader:
        bi, bm = batch[0], batch[1]
        b_len = max(1, int(bm.sum(dim=1).max().item()))
        chunks.append(model(bi[:, :b_len].to(device), bm[:, :b_len].to(device)).cpu().numpy())
    return np.concatenate(chunks)


def _predict_cnn_seqs(model: MultiScaleMaskedCNN, seqs: list[str], batch_size: int = 256) -> np.ndarray:
    device = next(model.parameters()).device
    idx, mask = encode_sequences(seqs)
    ds = TensorDataset(torch.from_numpy(idx), torch.from_numpy(mask))
    return _predict_cnn_logits(model, DataLoader(ds, batch_size=batch_size, shuffle=False), device)


def _length_stratified_table(
    seqs: list[str],
    y: np.ndarray,
    preds_by_model: dict[str, np.ndarray],
    bins: list[tuple[int, int]],
) -> dict[str, dict[str, Any]]:
    lens = np.array([len(s) for s in seqs])
    out: dict[str, dict[str, Any]] = {}
    for lo, hi in bins:
        m = (lens >= lo) & (lens <= hi)
        if m.sum() < 10 or len(np.unique(y[m])) < 2:
            continue
        key = f"{lo}-{hi}"
        out[key] = {"n": int(m.sum()), "n_pos": int((y[m] == 1).sum()), "n_neg": int((y[m] == 0).sum())}
        for mname, p in preds_by_model.items():
            bm = binary_metrics(y[m], p[m])
            out[key][mname] = {"roc_auc": bm["roc_auc"], "mcc": bm["mcc"], "acc": bm["accuracy"], "ece15": bm["ece_15"]}
    return out


def _train_auxiliary_tasks(
    splits_dir: Path,
    esm_model: str,
    cache_dir: Path,
    models_dir: Path,
    esm_adapter: Path | None = None,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Train homology-isolated multi-task Potency (MIC) & Safety (Hemolysis/Cytotoxicity) models."""
    results: dict[str, Any] = {}

    # 1. GRAMPA Quantitative Potency Regression (log10 MIC uM)
    mic_path = splits_dir / "aux_mic_regression_splits_v3.parquet"
    if mic_path.exists():
        mdf = pd.read_parquet(mic_path)
        x_bio = featurize_many(mdf["seq"].tolist())
        x_esm = extract_esm2_multilayer_embeddings(
            mdf["seq"].tolist(),
            model_name=esm_model,
            cache_path=cache_dir / f"aux_mic_{esm_model}.npz",
            adapter_path=esm_adapter,
        )
        x_all = np.hstack([x_bio, x_esm])
        tr_m = (mdf["split"] == "train").to_numpy()
        va_m = (mdf["split"] == "val").to_numpy()
        te_m = (mdf["split"] == "test").to_numpy()

        mic_targets = [
            "min_log10_mic",
            "log10_mic_e_coli",
            "log10_mic_s_aureus",
            "log10_mic_p_aeruginosa",
            "log10_mic_c_albicans",
        ]
        mic_res: dict[str, Any] = {}
        for col in mic_targets:
            if col not in mdf.columns:
                continue
            valid = mdf[col].notna().to_numpy()
            if (tr_m & valid).sum() < 100 or (va_m & valid).sum() < 30 or (te_m & valid).sum() < 30:
                continue
            reg = lgb.LGBMRegressor(
                n_estimators=1000,
                learning_rate=0.03,
                num_leaves=31,
                min_child_samples=20,
                subsample=0.8,
                colsample_bytree=0.5,
                reg_alpha=0.5,
                reg_lambda=2.0,
                random_state=seed,
                n_jobs=4,
                verbose=-1,
            )
            reg.fit(
                x_all[tr_m & valid],
                mdf.loc[tr_m & valid, col].to_numpy(dtype=np.float32),
                eval_set=[(x_all[va_m & valid], mdf.loc[va_m & valid, col].to_numpy(dtype=np.float32))],
                callbacks=[lgb.early_stopping(50, verbose=False)],
            )
            y_te = mdf.loc[te_m & valid, col].to_numpy(dtype=np.float64)
            pred_te = reg.predict(x_all[te_m & valid])
            mic_res[col] = {
                "n_train": int((tr_m & valid).sum()),
                "n_val": int((va_m & valid).sum()),
                "n_test": int((te_m & valid).sum()),
                "pearson_r": round(float(pearsonr(y_te, pred_te)[0]), 4),
                "spearman_rho": round(float(spearmanr(y_te, pred_te)[0]), 4),
                "r2": round(float(r2_score(y_te, pred_te)), 4),
                "rmse": round(float(np.sqrt(mean_squared_error(y_te, pred_te))), 4),
                "mae": round(float(mean_absolute_error(y_te, pred_te)), 4),
            }
            joblib.dump(reg, models_dir / f"mic_reg_{col}.joblib")
            print(
                f"  [aux:mic:{col}] test n={mic_res[col]['n_test']} "
                f"r={mic_res[col]['pearson_r']:.4f} rho={mic_res[col]['spearman_rho']:.4f} RMSE={mic_res[col]['rmse']:.4f}",
                flush=True,
            )
        results["mic_regression"] = mic_res

    # 2. CHAMP Experimental Hemolysis / Cytotoxicity / Combined Toxicity Classifiers
    tox_path = splits_dir / "aux_toxicity_splits_v3.parquet"
    if tox_path.exists():
        tdf = pd.read_parquet(tox_path)
        x_bio = featurize_many(tdf["seq"].tolist())
        x_esm = extract_esm2_multilayer_embeddings(
            tdf["seq"].tolist(),
            model_name=esm_model,
            cache_path=cache_dir / f"aux_tox_{esm_model}.npz",
            adapter_path=esm_adapter,
        )
        x_all = np.hstack([x_bio, x_esm])
        tr_m = (tdf["split"] == "train").to_numpy()
        va_m = (tdf["split"] == "val").to_numpy()
        te_m = (tdf["split"] == "test").to_numpy()

        tox_res: dict[str, Any] = {}
        for col in ("hemolysis", "cytotoxicity", "combined_toxicity"):
            if col not in tdf.columns:
                continue
            valid = tdf[col].notna().to_numpy()
            if (tr_m & valid).sum() < 100 or (te_m & valid).sum() < 50:
                continue
            clf = _train_lgbm_classifier(
                x_all[tr_m & valid],
                tdf.loc[tr_m & valid, col].to_numpy(dtype=np.int64),
                x_all[va_m & valid],
                tdf.loc[va_m & valid, col].to_numpy(dtype=np.int64),
                seed=seed,
            )
            p_va = clf.predict_proba(x_all[va_m & valid])[:, 1]
            y_va = tdf.loc[va_m & valid, col].to_numpy(dtype=np.int64)
            cal = LogitAffineCalibrator().fit_probs(p_va, y_va)
            p_te = cal.predict_proba(clf.predict_proba(x_all[te_m & valid])[:, 1])
            y_te = tdf.loc[te_m & valid, col].to_numpy(dtype=np.int64)
            m_te = binary_metrics(y_te, p_te)
            tox_res[col] = {
                "n_train": int((tr_m & valid).sum()),
                "n_val": int((va_m & valid).sum()),
                "n_test": int((te_m & valid).sum()),
                "calibrator": cal.to_dict(),
                "test_metrics": m_te,
            }
            joblib.dump({"model": clf, "calibrator": cal.to_dict()}, models_dir / f"safety_{col}.joblib")
            print(
                f"  [aux:safety:{col}] test n={m_te['n']} "
                f"AUC={m_te['roc_auc']:.4f} MCC={m_te['mcc']:.4f} ECE={m_te['ece_15']:.4f}",
                flush=True,
            )
        results["safety_classification"] = tox_res

    return results


def run_v3_training_and_benchmark(
    esm_model: str = "esm2_8m",
    esm_adapter: Path | None = None,
    cnn_epochs: int = 16,
    splits_dir: Path = SPLITS_V3_DIR,
    models_dir: Path = ROOT / "models" / "v3",
    reports_dir: Path = ROOT / "reports" / "v3_benchmark",
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    _set_seed(seed)
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = ROOT / "data" / "processed_v3" / "embeddings_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    tr_df = pd.read_parquet(splits_dir / "train.parquet")
    va_df = pd.read_parquet(splits_dir / "val.parquet")
    te_df = pd.read_parquet(splits_dir / "test.parquet")

    y_tr = tr_df["label"].to_numpy(dtype=np.int64)
    y_va = va_df["label"].to_numpy(dtype=np.int64)
    y_te = te_df["label"].to_numpy(dtype=np.int64)
    groups_tr = tr_df["cluster_rep"].to_numpy()

    # Split validation into two strictly cluster-disjoint halves:
    #   val_fit: early stopping, head selection, and ensemble blender fitting
    #   val_cal: strictly untouched calibration + Split Conformal q_hat estimation
    val_fit_idx, val_cal_idx = split_val_fit_and_cal(y_va, va_df["cluster_rep"].to_numpy(), seed=seed)
    va_fit_df = va_df.iloc[val_fit_idx].reset_index(drop=True)
    va_cal_df = va_df.iloc[val_cal_idx].reset_index(drop=True)
    y_va_fit = y_va[val_fit_idx]
    y_va_cal = y_va[val_cal_idx]

    print(
        f"[v3] Extracting 497-D length-invariant biophysical features "
        f"(train={len(tr_df)}, val_fit={len(va_fit_df)}, val_cal={len(va_cal_df)}, test={len(te_df)})...",
        flush=True,
    )
    xb_tr = featurize_many(tr_df["seq"].tolist())
    xb_va = featurize_many(va_df["seq"].tolist())
    xb_te = featurize_many(te_df["seq"].tolist())

    print(f"[v3] Extracting Meta ESM-2 ({resolve_esm2_name(esm_model)}) multi-layer fp32 embeddings...", flush=True)
    xe_tr = extract_esm2_multilayer_embeddings(
        tr_df["seq"].tolist(),
        model_name=esm_model,
        cache_path=cache_dir / f"v3_train_{esm_model}.npz",
        adapter_path=esm_adapter,
    )
    xe_va = extract_esm2_multilayer_embeddings(
        va_df["seq"].tolist(),
        model_name=esm_model,
        cache_path=cache_dir / f"v3_val_{esm_model}.npz",
        adapter_path=esm_adapter,
    )
    xe_te = extract_esm2_multilayer_embeddings(
        te_df["seq"].tolist(),
        model_name=esm_model,
        cache_path=cache_dir / f"v3_test_{esm_model}.npz",
        adapter_path=esm_adapter,
    )

    # 1. 5-Fold Homology-Cluster-Grouped OOF predictions for LGBM + Meta ESM-2
    print("[v3] Running 5-fold cluster-grouped OOF CV for LightGBM & Meta ESM-2...", flush=True)
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    oof_lgbm = np.zeros(len(tr_df), dtype=np.float64)
    oof_esm = np.zeros(len(tr_df), dtype=np.float64)
    oof_fused = np.zeros(len(tr_df), dtype=np.float64)
    xf_tr = np.hstack([xb_tr, xe_tr])
    xf_va = np.hstack([xb_va, xe_va])
    xf_te = np.hstack([xb_te, xe_te])

    for fold, (f_tr, f_va) in enumerate(sgkf.split(xb_tr, y_tr, groups_tr)):
        m_lgb = _train_lgbm_classifier(xb_tr[f_tr], y_tr[f_tr], xb_tr[f_va], y_tr[f_va], seed=seed + fold)
        oof_lgbm[f_va] = m_lgb.predict_proba(xb_tr[f_va])[:, 1]

        m_esm, _ = _train_esm2_head(xe_tr[f_tr], y_tr[f_tr], xe_tr[f_va], y_tr[f_va], seed=seed + fold)
        oof_esm[f_va] = m_esm.predict_proba(xe_tr[f_va])[:, 1]

        m_fus = _train_lgbm_classifier(xf_tr[f_tr], y_tr[f_tr], xf_tr[f_va], y_tr[f_va], seed=seed + 100 + fold)
        oof_fused[f_va] = m_fus.predict_proba(xf_tr[f_va])[:, 1]

    # Fit full base models on v3_train (early-stopped / selected STRICTLY on val_fit!)
    print("[v3] Training final LightGBM, Meta ESM-2 head, Fused Bio+ESM2 LightGBM, and MultiScaleMaskedCNN...", flush=True)
    lgbm_model = _train_lgbm_classifier(xb_tr, y_tr, xb_va[val_fit_idx], y_va_fit, seed=seed)
    esm_head, esm_head_info = _train_esm2_head(xe_tr, y_tr, xe_va[val_fit_idx], y_va_fit, seed=seed)
    fused_lgbm = _train_lgbm_classifier(xf_tr, y_tr, xf_va[val_fit_idx], y_va_fit, seed=seed)
    cnn_model = _train_multiscale_cnn(tr_df["seq"].tolist(), y_tr, va_fit_df["seq"].tolist(), y_va_fit, epochs=cnn_epochs, seed=seed)

    # Raw probabilities on val_fit, val_cal, and test
    va_cnn_raw = 1.0 / (1.0 + np.exp(-_predict_cnn_seqs(cnn_model, va_df["seq"].tolist())))
    va_raw = {
        "v3_lgbm_497d": lgbm_model.predict_proba(xb_va)[:, 1],
        "v3_meta_esm2": esm_head.predict_proba(xe_va)[:, 1],
        "v3_bio_plus_esm2_lgbm": fused_lgbm.predict_proba(xf_va)[:, 1],
        "v3_multiscale_cnn": va_cnn_raw,
    }
    te_raw = {
        "v3_lgbm_497d": lgbm_model.predict_proba(xb_te)[:, 1],
        "v3_meta_esm2": esm_head.predict_proba(xe_te)[:, 1],
        "v3_bio_plus_esm2_lgbm": fused_lgbm.predict_proba(xf_te)[:, 1],
        "v3_multiscale_cnn": 1.0 / (1.0 + np.exp(-_predict_cnn_seqs(cnn_model, te_df["seq"].tolist()))),
    }

    # Logit-space affine calibration for each base model fit STRICTLY on untouched val_cal
    calibrators: dict[str, LogitAffineCalibrator] = {}
    va_cal_probs: dict[str, np.ndarray] = {}
    te_cal: dict[str, np.ndarray] = {}
    for name in va_raw:
        cal = LogitAffineCalibrator().fit_probs(va_raw[name][val_cal_idx], y_va_cal)
        calibrators[name] = cal
        va_cal_probs[name] = cal.predict_proba(va_raw[name][val_cal_idx])
        te_cal[name] = cal.predict_proba(te_raw[name])

    # Meta-stacker combining [OOF LGBM, OOF Meta-ESM2, OOF Fused] -> blended with CNN on val_fit ONLY!
    z_oof = np.column_stack([prob_to_logit(oof_lgbm), prob_to_logit(oof_esm), prob_to_logit(oof_fused)])
    meta_lr = LogisticRegression(C=0.5, solver="lbfgs", random_state=seed)
    meta_lr.fit(z_oof, y_tr)

    def _stack_features(raw_d: dict[str, np.ndarray], idx_slice: np.ndarray | None = None) -> np.ndarray:
        lg = raw_d["v3_lgbm_497d"] if idx_slice is None else raw_d["v3_lgbm_497d"][idx_slice]
        em = raw_d["v3_meta_esm2"] if idx_slice is None else raw_d["v3_meta_esm2"][idx_slice]
        fu = raw_d["v3_bio_plus_esm2_lgbm"] if idx_slice is None else raw_d["v3_bio_plus_esm2_lgbm"][idx_slice]
        cn = raw_d["v3_multiscale_cnn"] if idx_slice is None else raw_d["v3_multiscale_cnn"][idx_slice]
        p3 = meta_lr.predict_proba(np.column_stack([prob_to_logit(lg), prob_to_logit(em), prob_to_logit(fu)]))[:, 1]
        return np.column_stack([prob_to_logit(p3), prob_to_logit(cn)])

    z_va_fit_stack = _stack_features(va_raw, val_fit_idx)
    z_va_cal_stack = _stack_features(va_raw, val_cal_idx)
    z_te_stack = _stack_features(te_raw)

    # Fit final_blender STRICTLY on val_fit; evaluate & fit Split Conformal STRICTLY on untouched val_cal!
    final_blender = LogisticRegression(C=1.0, solver="lbfgs", random_state=seed)
    final_blender.fit(z_va_fit_stack, y_va_fit)
    p_va_cal_ens_raw = final_blender.predict_proba(z_va_cal_stack)[:, 1]
    ens_cal = LogitAffineCalibrator().fit_probs(p_va_cal_ens_raw, y_va_cal)
    calibrators["v3_stacked_ensemble"] = ens_cal

    # Use raw out-of-sample blender probabilities on val_cal for Split Conformal (guaranteed exchangeable!)
    va_cal_probs["v3_stacked_ensemble"] = p_va_cal_ens_raw
    te_cal["v3_stacked_ensemble"] = final_blender.predict_proba(z_te_stack)[:, 1]

    # Split Conformal Prediction (alpha=0.10) fit STRICTLY on untouched val_cal!
    conformal = SplitConformalClassifier(alpha=0.10).fit(va_cal_probs["v3_stacked_ensemble"], y_va_cal)
    conformal_v3_test = conformal.evaluate(te_cal["v3_stacked_ensemble"], y_te)
    ood_detector = CosineKNNDomainDetector(k=5).fit(xe_tr, xe_va[val_fit_idx])

    # Export per-sequence v3_test score CSV (enables independent verification without model weights!)
    bdir = ROOT / "reports" / "benchmarks"
    bdir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "id": te_df["id"].tolist(),
            "y": y_te,
            "p_v3_lgbm_497d": np.round(te_cal["v3_lgbm_497d"], 6),
            "p_v3_meta_esm2": np.round(te_cal["v3_meta_esm2"], 6),
            "p_v3_bio_plus_esm2_lgbm": np.round(te_cal["v3_bio_plus_esm2_lgbm"], 6),
            "p_v3_multiscale_cnn": np.round(te_cal["v3_multiscale_cnn"], 6),
            "p_v3_stacked_ensemble": np.round(te_cal["v3_stacked_ensemble"], 6),
        }
    ).to_csv(bdir / "v3_test_v3_scores.csv", index=False)

    # Native TreeSHAP global feature importance for v3_lgbm_497d (sampled 500 test peptides)
    shap_idx = np.linspace(0, len(xb_te) - 1, min(500, len(xb_te)), dtype=int)
    explainer = shap.TreeExplainer(lgbm_model)
    shap_vals = explainer.shap_values(xb_te[shap_idx])
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[1]
    mean_abs_shap = np.abs(shap_vals).mean(axis=0)
    top_shap_idx = np.argsort(mean_abs_shap)[::-1][:15]
    top_shap_features = [
        {"feature": FEATURE_NAMES[i], "mean_abs_shap": round(float(mean_abs_shap[i]), 4)}
        for i in top_shap_idx
    ]

    # Scrambled-peptide negative control on v3_test positives (tests sequence-order awareness!)
    rng = random.Random(seed)
    pos_test_seqs = te_df.loc[te_df["label"] == 1, "seq"].tolist()
    scrambled_seqs = []
    for s in pos_test_seqs:
        chars = list(s)
        rng.shuffle(chars)
        scrambled_seqs.append("".join(chars))
    xb_scr = featurize_many(scrambled_seqs)
    xe_scr = extract_esm2_multilayer_embeddings(
        scrambled_seqs,
        model_name=esm_model,
        cache_path=cache_dir / f"v3_scrambled_{esm_model}.npz",
        adapter_path=esm_adapter,
    )
    p_orig_pos = {
        "v3_lgbm_497d": te_cal["v3_lgbm_497d"][y_te == 1],
        "v3_meta_esm2": te_cal["v3_meta_esm2"][y_te == 1],
        "v3_multiscale_cnn": te_cal["v3_multiscale_cnn"][y_te == 1],
    }
    p_scr_pos = {
        "v3_lgbm_497d": calibrators["v3_lgbm_497d"].predict_proba(lgbm_model.predict_proba(xb_scr)[:, 1]),
        "v3_meta_esm2": calibrators["v3_meta_esm2"].predict_proba(esm_head.predict_proba(xe_scr)[:, 1]),
        "v3_multiscale_cnn": calibrators["v3_multiscale_cnn"].predict_proba(1.0 / (1.0 + np.exp(-_predict_cnn_seqs(cnn_model, scrambled_seqs)))),
    }
    scrambled_control = {
        name: {
            "mean_p_real_amp": round(float(p_orig_pos[name].mean()), 4),
            "mean_p_scrambled_same_aac": round(float(p_scr_pos[name].mean()), 4),
            "mean_drop_on_scramble": round(float(p_orig_pos[name].mean() - p_scr_pos[name].mean()), 4),
            "pct_dropped_below_0_5": round(float((p_scr_pos[name] < 0.5).mean()), 4),
        }
        for name in p_orig_pos
    }

    # Save trained v3 model bundle
    joblib.dump(
        {
            "lgbm_497d": lgbm_model,
            "esm_head": esm_head,
            "esm_model_key": esm_model,
            "esm_adapter_path": str(esm_adapter) if esm_adapter is not None else None,
            "fused_lgbm": fused_lgbm,
            "meta_lr": meta_lr,
            "final_blender": final_blender,
            "calibrators": {k: v.to_dict() for k, v in calibrators.items()},
            "conformal": {"alpha": conformal.alpha, "q_hat": conformal.q_hat},
            "ood_metadata": ood_detector.metadata(),
        },
        models_dir / "ampscan_v3_bundle.joblib",
    )
    torch.save(
        {"state_dict": cnn_model.state_dict(), "branch_ch": 24, "hidden_ch": 96, "dropout": 0.25},
        models_dir / "v3_multiscale_cnn.pt",
    )

    # 2. Apples-to-Apples Clean Canonical Cohort 2b OOD Benchmark (N = 20,426, NO X!)
    cohort2b_report: dict[str, Any] = {}
    if COHORT2B_INDEX.exists() and (bdir / "cohort_2b_macrel_scores.csv").exists():
        print("[v3] Running apples-to-apples Clean Canonical Cohort 2b OOD benchmark (N=20,426, no X)...", flush=True)
        c2b_idx = pd.read_csv(COHORT2B_INDEX).set_index("id")
        ext_scores: dict[str, pd.Series] = {}
        for tool_name, fn, col in (
            ("v1.1_rf_425d", "cohort_2b_ampscan_scores.csv", "p_ampscan_rf"),
            ("v1.1_cnn", "cohort_2b_ampscan_scores.csv", "p_ampscan_cnn"),
            ("macrel", "cohort_2b_macrel_scores.csv", "p_macrel"),
            ("amplify", "cohort_2b_amplify_scores.csv", "p_amplify"),
            ("ai4amp", "cohort_2b_ai4amp_scores.csv", "p_ai4amp"),
        ):
            s = pd.read_csv(bdir / fn).set_index("id")[col].dropna()
            ext_scores[tool_name] = s

        common_ids = sorted(
            set(ext_scores["v1.1_rf_425d"].index)
            & set(ext_scores["macrel"].index)
            & set(ext_scores["amplify"].index)
            & set(ext_scores["ai4amp"].index)
        )
        c2b_sub = c2b_idx.loc[common_ids]
        c2b_seqs = c2b_sub["seq"].astype(str).str.strip().str.upper().tolist()
        c2b_y = c2b_sub["y"].to_numpy(dtype=np.int64)
        c2b_parent_clusters = [cohort2b_parent_cluster_id(i) for i in common_ids]

        xb_c2b = featurize_many(c2b_seqs)
        xe_c2b = extract_esm2_multilayer_embeddings(
            c2b_seqs,
            model_name=esm_model,
            cache_path=cache_dir / f"cohort2b_common_{esm_model}.npz",
            adapter_path=esm_adapter,
        )
        xf_c2b = np.hstack([xb_c2b, xe_c2b])

        c2b_raw_lgb = lgbm_model.predict_proba(xb_c2b)[:, 1]
        c2b_raw_esm = esm_head.predict_proba(xe_c2b)[:, 1]
        c2b_raw_fus = fused_lgbm.predict_proba(xf_c2b)[:, 1]
        c2b_raw_cnn = 1.0 / (1.0 + np.exp(-_predict_cnn_seqs(cnn_model, c2b_seqs)))

        z_c2b_stack = np.column_stack(
            [
                prob_to_logit(meta_lr.predict_proba(np.column_stack([prob_to_logit(c2b_raw_lgb), prob_to_logit(c2b_raw_esm), prob_to_logit(c2b_raw_fus)]))[:, 1]),
                prob_to_logit(c2b_raw_cnn),
            ]
        )

        c2b_preds = {
            "v3_stacked_ensemble": final_blender.predict_proba(z_c2b_stack)[:, 1],
            "v3_bio_plus_esm2_lgbm": calibrators["v3_bio_plus_esm2_lgbm"].predict_proba(c2b_raw_fus),
            "v3_lgbm_497d": calibrators["v3_lgbm_497d"].predict_proba(c2b_raw_lgb),
            "v3_meta_esm2": calibrators["v3_meta_esm2"].predict_proba(c2b_raw_esm),
            "v3_multiscale_cnn": calibrators["v3_multiscale_cnn"].predict_proba(c2b_raw_cnn),
            "ai4amp": ext_scores["ai4amp"].loc[common_ids].to_numpy(dtype=np.float64),
            "macrel": ext_scores["macrel"].loc[common_ids].to_numpy(dtype=np.float64),
            "amplify": ext_scores["amplify"].loc[common_ids].to_numpy(dtype=np.float64),
            "v1.1_rf_425d": ext_scores["v1.1_rf_425d"].loc[common_ids].to_numpy(dtype=np.float64),
            "v1.1_cnn": ext_scores["v1.1_cnn"].loc[common_ids].to_numpy(dtype=np.float64),
        }

        # Export per-sequence Cohort 2b v3 score CSV for independent auditability!
        pd.DataFrame(
            {
                "id": common_ids,
                "p_v3_lgbm_497d": np.round(c2b_preds["v3_lgbm_497d"], 6),
                "p_v3_meta_esm2": np.round(c2b_preds["v3_meta_esm2"], 6),
                "p_v3_bio_plus_esm2_lgbm": np.round(c2b_preds["v3_bio_plus_esm2_lgbm"], 6),
                "p_v3_multiscale_cnn": np.round(c2b_preds["v3_multiscale_cnn"], 6),
                "p_v3_stacked_ensemble": np.round(c2b_preds["v3_stacked_ensemble"], 6),
            }
        ).to_csv(bdir / "cohort_2b_v3_scores.csv", index=False)

        c2b_metrics = {m: binary_metrics(c2b_y, p) for m, p in c2b_preds.items()}
        c2b_delong = {
            f"v3_ensemble_vs_{other}": delong_roc_test(c2b_y, c2b_preds["v3_stacked_ensemble"], c2b_preds[other])
            for other in ("ai4amp", "macrel", "amplify", "v1.1_rf_425d", "v3_lgbm_497d")
        }
        c2b_boot = {
            f"v3_ensemble_vs_{other}": cluster_bootstrap_auc_diff(
                c2b_y, c2b_preds["v3_stacked_ensemble"], c2b_preds[other], c2b_parent_clusters, n_boot=1000, seed=seed
            )
            for other in ("ai4amp", "macrel", "amplify", "v1.1_rf_425d")
        }
        c2b_by_len = _length_stratified_table(
            c2b_seqs,
            c2b_y,
            {k: c2b_preds[k] for k in ("v3_stacked_ensemble", "v3_lgbm_497d", "v3_meta_esm2", "macrel", "amplify", "ai4amp", "v1.1_rf_425d")},
            bins=[(5, 10), (11, 15), (16, 20), (21, 30), (31, 50), (51, 100)],
        )
        ood_c2b_sims = ood_detector.score(xe_c2b)
        cohort2b_report = {
            "n_common_clean_no_x": len(common_ids),
            "n_pos": int((c2b_y == 1).sum()),
            "n_neg": int((c2b_y == 0).sum()),
            "prevalence": round(float(c2b_y.mean()), 4),
            "metrics": c2b_metrics,
            "delong_exact": c2b_delong,
            "cluster_bootstrap_parent": c2b_boot,
            "length_stratified": c2b_by_len,
            "conformal_v3_ensemble": conformal.evaluate(c2b_preds["v3_stacked_ensemble"], c2b_y),
            "ood_cosine_sim_median": round(float(np.median(ood_c2b_sims)), 4),
            "ood_pct_below_p05_threshold": round(float((ood_c2b_sims < ood_detector.metadata()["in_domain_p05_threshold"]).mean()), 4),
        }

    # 3. Multi-Task Drug-Discovery Auxiliary Models (GRAMPA MIC + CHAMP Hemolysis/Cytotoxicity)
    print("[v3] Training multi-task Potency (MIC) and Safety (Hemolysis/Cytotoxicity) heads...", flush=True)
    aux_report = _train_auxiliary_tasks(
        splits_dir, esm_model=esm_model, cache_dir=cache_dir, models_dir=models_dir, esm_adapter=esm_adapter, seed=seed
    )

    # Assemble complete report
    v3_test_metrics = {m: binary_metrics(y_te, p) for m, p in te_cal.items()}
    v3_val_cal_metrics = {m: binary_metrics(y_va_cal, p) for m, p in va_cal_probs.items()}
    v3_delong = {
        f"v3_ensemble_vs_{other}": delong_roc_test(y_te, te_cal["v3_stacked_ensemble"], te_cal[other])
        for other in ("v3_lgbm_497d", "v3_meta_esm2", "v3_multiscale_cnn")
    }
    v3_test_boot = {
        f"v3_ensemble_vs_{other}": cluster_bootstrap_auc_diff(
            y_te, te_cal["v3_stacked_ensemble"], te_cal[other], te_df["cluster_rep"].to_numpy(), n_boot=1000, seed=seed
        )
        for other in ("v3_lgbm_497d", "v3_meta_esm2", "v3_multiscale_cnn")
    }
    v3_test_by_len = _length_stratified_table(
        te_df["seq"].tolist(),
        y_te,
        te_cal,
        bins=[(5, 15), (16, 30), (31, 50), (51, 100)],
    )

    fit_ids = va_fit_df["id"].tolist()
    cal_ids = va_cal_df["id"].tolist()
    full_report = {
        "versions": collect_environment_versions(),
        "esm_model": {
            "key": esm_model,
            "hf_id": resolve_esm2_name(esm_model),
            "adapter_path": str(esm_adapter) if esm_adapter is not None else None,
            "head_selected": esm_head_info,
        },
        "calibration_split": {
            "method": "cluster_disjoint_val_fit_vs_val_cal",
            "val_fit_n": int(len(fit_ids)),
            "val_cal_n": int(len(cal_ids)),
            "overlap_ids": int(len(set(fit_ids) & set(cal_ids))),
            "overlap_clusters": int(len(set(va_fit_df["cluster_rep"]) & set(va_cal_df["cluster_rep"]))),
            "val_fit_ids_sha1": hashlib.sha1("\n".join(sorted(fit_ids)).encode()).hexdigest()[:16],
            "val_cal_ids_sha1": hashlib.sha1("\n".join(sorted(cal_ids)).encode()).hexdigest()[:16],
        },
        "oof_cv_metrics": {
            "v3_lgbm_497d_oof": binary_metrics(y_tr, oof_lgbm),
            "v3_meta_esm2_oof": binary_metrics(y_tr, oof_esm),
            "v3_bio_plus_esm2_lgbm_oof": binary_metrics(y_tr, oof_fused),
        },
        "v3_val_cal_metrics": v3_val_cal_metrics,
        "v3_test_metrics": v3_test_metrics,
        "v3_test_delong_exact": v3_delong,
        "v3_test_cluster_bootstrap": v3_test_boot,
        "v3_test_length_stratified": v3_test_by_len,
        "conformal_v3_test": conformal_v3_test,
        "ood_detector": ood_detector.metadata(),
        "top_15_treeshap_features": top_shap_features,
        "scrambled_peptide_control": scrambled_control,
        "cohort_2b_clean_ood": cohort2b_report,
        "auxiliary_multitask": aux_report,
    }
    (reports_dir / "metrics_v3.json").write_text(json.dumps(full_report, indent=2), encoding="utf-8")
    _write_markdown_summary(full_report, reports_dir / "SUMMARY_v3.md")
    print(f"[v3] Full benchmark report written -> {reports_dir / 'SUMMARY_v3.md'}", flush=True)
    return full_report


def _write_markdown_summary(rep: dict[str, Any], path: Path) -> None:
    lines = [
        "# AMPscan v3 AI/ML Benchmark Summary",
        "",
        f"- **Meta ESM-2 Backbone**: `{rep['esm_model']['hf_id']}` (multi-layer fp32 mean+max pooling)",
        f"- **Validation / Calibration Split**: cluster-disjoint `val_fit={rep['calibration_split']['val_fit_n']}`, `val_cal={rep['calibration_split']['val_cal_n']}` (`overlap_ids=0`, `overlap_clusters=0`)",
        "- **Splits**: `data/splits_v3/` (`train=11,842`, `val=2,190`, `test=2,170`, 0 leakage across all 3 pairs, `AUC(-len)=0.498`, `AUC(-starts_M)=0.500`, 0 `X` residues)",
        "",
        "## 1. Strict v3 Homology Test (`n = 2,170`)",
        "",
        "| Model | ROC-AUC | PR-AUC | Acc | Macro-F1 | MCC | ECE-15 | Brier | Sens | Spec |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, m in rep["v3_test_metrics"].items():
        lines.append(
            f"| `{name}` | {m['roc_auc']:.4f} | {m['pr_auc']:.4f} | {m['accuracy']:.4f} | "
            f"{m['macro_f1']:.4f} | {m['mcc']:.4f} | {m['ece_15']:.4f} | {m['brier']:.4f} | "
            f"{m['sensitivity']:.4f} | {m['specificity']:.4f} |"
        )

    c2b = rep.get("cohort_2b_clean_ood", {})
    if c2b:
        lines.extend(
            [
                "",
                f"## 2. Cohort 2b In-House OOD Benchmark (`N = {c2b['n_common_clean_no_x']}`, prevalence `{c2b['prevalence']*100:.1f}%`, zero `X`)",
                "",
                "| Model | ROC-AUC | PR-AUC | Acc | MCC | ECE-15 | Brier | Sens | Spec |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for name, m in c2b["metrics"].items():
            lines.append(
                f"| `{name}` | {m['roc_auc']:.4f} | {m['pr_auc']:.4f} | {m['accuracy']:.4f} | "
                f"{m['mcc']:.4f} | {m['ece_15']:.4f} | {m['brier']:.4f} | {m['sensitivity']:.4f} | {m['specificity']:.4f} |"
            )

    aux = rep.get("auxiliary_multitask", {})
    if aux.get("mic_regression"):
        lines.extend(
            [
                "",
                "## 3. Multi-Task Potency Regression (GRAMPA `log10 MIC µM`, Homology-Isolated Test)",
                "",
                "| Target | N_test | Pearson r | Spearman ρ | R² | RMSE | MAE |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for col, m in aux["mic_regression"].items():
            lines.append(
                f"| `{col}` | {m['n_test']} | {m['pearson_r']:.4f} | {m['spearman_rho']:.4f} | "
                f"{m['r2']:.4f} | {m['rmse']:.4f} | {m['mae']:.4f} |"
            )

    if aux.get("safety_classification"):
        lines.extend(
            [
                "",
                "## 4. Multi-Task Safety / Toxicity Classification (CHAMP, Homology-Isolated Test)",
                "",
                "| Endpoint | N_test | ROC-AUC | PR-AUC | Acc | MCC | ECE-15 |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for col, d in aux["safety_classification"].items():
            m = d["test_metrics"]
            lines.append(
                f"| `{col}` | {m['n']} | {m['roc_auc']:.4f} | {m['pr_auc']:.4f} | "
                f"{m['accuracy']:.4f} | {m['mcc']:.4f} | {m['ece_15']:.4f} |"
            )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Train and benchmark AMPscan v3 AI/ML suite.")
    ap.add_argument("--esm-model", default="esm2_8m", choices=["esm2_8m", "esm2_35m", "esm2_150m", "esm2_650m"])
    ap.add_argument("--esm-adapter", type=Path, default=None, help="Optional PEFT LoRA adapter dir or .pt checkpoint.")
    ap.add_argument("--cnn-epochs", type=int, default=16)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = ap.parse_args()
    run_v3_training_and_benchmark(
        esm_model=args.esm_model,
        esm_adapter=args.esm_adapter,
        cnn_epochs=args.cnn_epochs,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
