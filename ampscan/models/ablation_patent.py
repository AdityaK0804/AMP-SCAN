"""DRAMP 4.0 Patent-Exclusion Ablation Study (Audit Item 21).

`dramp4_patent` supplies 53.2% of v3_train positives (13,620 / 25,324 in the canonical pool).
Patent sequences are claimed in patent filings and may not all have published wet-lab MIC values.

This ablation trains the exact same v3 models (`v3_lgbm_497d`, `v3_meta_esm2`,
`v3_bio_plus_esm2_lgbm`, and 3-model OOF stacker) WITHOUT ANY `dramp4_patent` sequences in train
or val (re-balancing negatives 1:1 to keep class prior matched), and compares side-by-side against
the full v3 run on:
  1. Full untouched `v3_test` (`n = 2,170`)
  2. Non-patent subset of `v3_test` (strictly curated general/clinical/GRAMPA/AMPlify/amPEPpy AMPs)
  3. Clean Canonical Cohort 2b (`N = 20,426`, zero `X`)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

from ampscan.constants import COHORT2B_INDEX, DEFAULT_SEED, ROOT, SPLITS_V3_DIR
from ampscan.features.biophysical import featurize_many
from ampscan.models.calibration import (
    LogitAffineCalibrator,
    binary_metrics,
    prob_to_logit,
    split_val_fit_and_cal,
)
from ampscan.models.esm2 import extract_esm2_multilayer_embeddings
from ampscan.models.train_v3 import _set_seed, _train_esm2_head, _train_lgbm_classifier


def _drop_patents_and_rebalance(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Drop all `dramp4_patent` positives and subsample negatives 1:1 to preserve balanced prior."""
    pos = df[(df["label"] == 1) & (df["primary_source"] != "dramp4_patent")].reset_index(drop=True)
    neg = df[df["label"] == 0].reset_index(drop=True)
    if len(neg) > len(pos):
        neg = neg.sample(n=len(pos), random_state=seed).reset_index(drop=True)
    out = pd.concat([pos, neg], ignore_index=True)
    return out.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def run_patent_ablation(
    esm_model: str = "esm2_35m",
    splits_dir: Path = SPLITS_V3_DIR,
    reports_dir: Path = ROOT / "reports" / "v3_benchmark",
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    _set_seed(seed)
    reports_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = ROOT / "data" / "processed_v3" / "embeddings_cache"

    tr_full = pd.read_parquet(splits_dir / "train.parquet")
    va_full = pd.read_parquet(splits_dir / "val.parquet")
    te_df = pd.read_parquet(splits_dir / "test.parquet")

    tr_nopat = _drop_patents_and_rebalance(tr_full, seed=seed)
    va_nopat = _drop_patents_and_rebalance(va_full, seed=seed + 1)

    # Load cached ESM-2 embeddings indexed by sequence for instant lookup
    def _load_emb_map(df_all: pd.DataFrame, cache_file: Path) -> dict[str, np.ndarray]:
        arr = extract_esm2_multilayer_embeddings(df_all["seq"].tolist(), model_name=esm_model, cache_path=cache_file)
        return {s: arr[i] for i, s in enumerate(df_all["seq"].tolist())}

    tr_map = _load_emb_map(tr_full, cache_dir / f"v3_train_{esm_model}.npz")
    va_map = _load_emb_map(va_full, cache_dir / f"v3_val_{esm_model}.npz")
    xe_te = extract_esm2_multilayer_embeddings(te_df["seq"].tolist(), model_name=esm_model, cache_path=cache_dir / f"v3_test_{esm_model}.npz")

    xb_tr = featurize_many(tr_nopat["seq"].tolist())
    xb_va = featurize_many(va_nopat["seq"].tolist())
    xb_te = featurize_many(te_df["seq"].tolist())
    xe_tr = np.vstack([tr_map[s] for s in tr_nopat["seq"].tolist()])
    xe_va = np.vstack([va_map[s] for s in va_nopat["seq"].tolist()])
    xf_tr = np.hstack([xb_tr, xe_tr])
    xf_va = np.hstack([xb_va, xe_va])
    xf_te = np.hstack([xb_te, xe_te])

    y_tr = tr_nopat["label"].to_numpy(dtype=np.int64)
    y_va = va_nopat["label"].to_numpy(dtype=np.int64)
    y_te = te_df["label"].to_numpy(dtype=np.int64)

    val_fit_idx, val_cal_idx = split_val_fit_and_cal(y_va, va_nopat["cluster_rep"].to_numpy(), seed=seed)

    # 5-fold seeded cluster-grouped OOF for 3-model stacker
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    oof_lgb = np.zeros(len(tr_nopat), dtype=np.float64)
    oof_esm = np.zeros(len(tr_nopat), dtype=np.float64)
    oof_fus = np.zeros(len(tr_nopat), dtype=np.float64)
    for fold, (f_tr, f_va) in enumerate(sgkf.split(xb_tr, y_tr, tr_nopat["cluster_rep"].to_numpy())):
        oof_lgb[f_va] = _train_lgbm_classifier(xb_tr[f_tr], y_tr[f_tr], xb_tr[f_va], y_tr[f_va], seed=seed + fold).predict_proba(xb_tr[f_va])[:, 1]
        m_e, _ = _train_esm2_head(xe_tr[f_tr], y_tr[f_tr], xe_tr[f_va], y_tr[f_va], seed=seed + fold)
        oof_esm[f_va] = m_e.predict_proba(xe_tr[f_va])[:, 1]
        oof_fus[f_va] = _train_lgbm_classifier(xf_tr[f_tr], y_tr[f_tr], xf_tr[f_va], y_tr[f_va], seed=seed + 100 + fold).predict_proba(xf_tr[f_va])[:, 1]

    lgb_m = _train_lgbm_classifier(xb_tr, y_tr, xb_va[val_fit_idx], y_va[val_fit_idx], seed=seed)
    esm_m, _ = _train_esm2_head(xe_tr, y_tr, xe_va[val_fit_idx], y_va[val_fit_idx], seed=seed)
    fus_m = _train_lgbm_classifier(xf_tr, y_tr, xf_va[val_fit_idx], y_va[val_fit_idx], seed=seed)

    meta_lr = LogisticRegression(C=0.5, solver="lbfgs", random_state=seed)
    meta_lr.fit(np.column_stack([prob_to_logit(oof_lgb), prob_to_logit(oof_esm), prob_to_logit(oof_fus)]), y_tr)

    def _predict_all(xb: np.ndarray, xe: np.ndarray, xf: np.ndarray) -> dict[str, np.ndarray]:
        pl = lgb_m.predict_proba(xb)[:, 1]
        pe = esm_m.predict_proba(xe)[:, 1]
        pf = fus_m.predict_proba(xf)[:, 1]
        ps = meta_lr.predict_proba(np.column_stack([prob_to_logit(pl), prob_to_logit(pe), prob_to_logit(pf)]))[:, 1]
        return {
            "nopat_lgbm_497d": pl,
            "nopat_meta_esm2": pe,
            "nopat_bio_plus_esm2_lgbm": pf,
            "nopat_3model_stack": ps,
        }

    va_cal_raw = _predict_all(xb_va[val_cal_idx], xe_va[val_cal_idx], xf_va[val_cal_idx])
    cals = {k: LogitAffineCalibrator().fit_probs(v, y_va[val_cal_idx]) for k, v in va_cal_raw.items()}
    te_raw = _predict_all(xb_te, xe_te, xf_te)
    te_cal = {k: cals[k].predict_proba(v) for k, v in te_raw.items()}

    # Non-patent subset of v3_test
    non_pat_mask = (te_df["primary_source"] != "dramp4_patent").to_numpy()

    # Cohort 2b evaluation
    bdir = ROOT / "reports" / "benchmarks"
    c2b_idx = pd.read_csv(COHORT2B_INDEX).set_index("id")
    common_ids = sorted(
        set(pd.read_csv(bdir / "cohort_2b_ampscan_scores.csv").dropna(subset=["p_ampscan_rf"])["id"])
        & set(pd.read_csv(bdir / "cohort_2b_macrel_scores.csv").dropna(subset=["p_macrel"])["id"])
        & set(pd.read_csv(bdir / "cohort_2b_amplify_scores.csv").dropna(subset=["p_amplify"])["id"])
        & set(pd.read_csv(bdir / "cohort_2b_ai4amp_scores.csv").dropna(subset=["p_ai4amp"])["id"])
    )
    c2b_seqs = c2b_idx.loc[common_ids, "seq"].astype(str).str.strip().str.upper().tolist()
    c2b_y = c2b_idx.loc[common_ids, "y"].to_numpy(dtype=np.int64)
    xb_c2b = featurize_many(c2b_seqs)
    xe_c2b = extract_esm2_multilayer_embeddings(c2b_seqs, model_name=esm_model, cache_path=cache_dir / f"cohort2b_common_{esm_model}.npz")
    xf_c2b = np.hstack([xb_c2b, xe_c2b])
    c2b_raw = _predict_all(xb_c2b, xe_c2b, xf_c2b)
    c2b_cal = {k: cals[k].predict_proba(v) for k, v in c2b_raw.items()}

    # Compare against full v3 baseline from metrics_v3.json
    base_v3 = json.loads((reports_dir / "metrics_v3.json").read_text(encoding="utf-8"))
    v3_te_scores = pd.read_csv(bdir / "v3_test_v3_scores.csv")
    full_v3_nonpat_test = {
        "v3_lgbm_497d": binary_metrics(y_te[non_pat_mask], v3_te_scores["p_v3_lgbm_497d"].to_numpy()[non_pat_mask]),
        "v3_meta_esm2": binary_metrics(y_te[non_pat_mask], v3_te_scores["p_v3_meta_esm2"].to_numpy()[non_pat_mask]),
        "v3_bio_plus_esm2_lgbm": binary_metrics(y_te[non_pat_mask], v3_te_scores["p_v3_bio_plus_esm2_lgbm"].to_numpy()[non_pat_mask]),
        "v3_stacked_ensemble": binary_metrics(y_te[non_pat_mask], v3_te_scores["p_v3_stacked_ensemble"].to_numpy()[non_pat_mask]),
    }

    report = {
        "esm_model": esm_model,
        "train_full_n": int(len(tr_full)),
        "train_full_patent_pos": int(((tr_full["label"] == 1) & (tr_full["primary_source"] == "dramp4_patent")).sum()),
        "train_nopat_n": int(len(tr_nopat)),
        "train_nopat_pos": int((y_tr == 1).sum()),
        "val_nopat_n": int(len(va_nopat)),
        "v3_test_full_n": int(len(te_df)),
        "v3_test_non_patent_n": int(non_pat_mask.sum()),
        "v3_test_non_patent_pos": int(y_te[non_pat_mask].sum()),
        "nopat_on_v3_test_full": {k: binary_metrics(y_te, p) for k, p in te_cal.items()},
        "full_v3_on_v3_test_full": {
            k: base_v3["v3_test_metrics"][k]
            for k in ("v3_lgbm_497d", "v3_meta_esm2", "v3_bio_plus_esm2_lgbm", "v3_stacked_ensemble")
        },
        "nopat_on_v3_test_non_patent": {k: binary_metrics(y_te[non_pat_mask], p[non_pat_mask]) for k, p in te_cal.items()},
        "full_v3_on_v3_test_non_patent": full_v3_nonpat_test,
        "nopat_on_cohort_2b": {k: binary_metrics(c2b_y, p) for k, p in c2b_cal.items()},
        "full_v3_on_cohort_2b": {
            k: base_v3["cohort_2b_clean_ood"]["metrics"][k]
            for k in ("v3_lgbm_497d", "v3_meta_esm2", "v3_bio_plus_esm2_lgbm", "v3_stacked_ensemble")
        },
    }
    (reports_dir / "patent_ablation_v3.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Write concise Markdown summary
    lines = [
        "# DRAMP 4.0 Patent-Exclusion Ablation Study",
        "",
        f"- Full v3 train: `{report['train_full_n']}` (`{report['train_full_patent_pos']}` patent positives = `{report['train_full_patent_pos']/(report['train_full_n']/2)*100:.1f}%` of positives).",
        f"- No-patent train: `{report['train_nopat_n']}` (`{report['train_nopat_pos']}` non-patent positives, rebalanced 1:1 with non-AMPs).",
        "",
        "## ROC-AUC Comparison (Full v3 vs. Patent-Excluded Training)",
        "",
        "| Evaluation Set | Full v3 (`bio+esm2`) | No-Patent (`bio+esm2`) | Δ AUC | Full v3 (`stacked`) | No-Patent (`3-model stack`) | Δ AUC |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, f_key, n_key in (
        ("Full `v3_test` (`n=2,170`)", "full_v3_on_v3_test_full", "nopat_on_v3_test_full"),
        (f"Non-patent `v3_test` (`n={report['v3_test_non_patent_n']}`)", "full_v3_on_v3_test_non_patent", "nopat_on_v3_test_non_patent"),
        ("Cohort 2b (`N=20,426`)", "full_v3_on_cohort_2b", "nopat_on_cohort_2b"),
    ):
        fb = report[f_key]["v3_bio_plus_esm2_lgbm"]["roc_auc"]
        nb = report[n_key]["nopat_bio_plus_esm2_lgbm"]["roc_auc"]
        fs = report[f_key]["v3_stacked_ensemble"]["roc_auc"]
        ns = report[n_key]["nopat_3model_stack"]["roc_auc"]
        lines.append(
            f"| {label} | {fb:.4f} | {nb:.4f} | {nb - fb:+.4f} | {fs:.4f} | {ns:.4f} | {ns - fs:+.4f} |"
        )
    (reports_dir / "PATENT_ABLATION_v3.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[ablation] Wrote {reports_dir / 'PATENT_ABLATION_v3.md'}", flush=True)
    return report


if __name__ == "__main__":
    run_patent_ablation()
