"""Unit tests for AMPscan v3 features, MultiScaleMaskedCNN pad-invariance, calibration & DeLong."""

from __future__ import annotations

import numpy as np
import torch

from ampscan.features.biophysical import FEATURE_NAMES, N_FEATURES, featurize_many, featurize_one
from ampscan.models.calibration import (
    CosineKNNDomainDetector,
    LogitAffineCalibrator,
    SplitConformalClassifier,
    apply_prior_shift,
    delong_roc_test,
)
from ampscan.models.cnn import MultiScaleMaskedCNN, encode_sequences


def test_biophysical_features_dimension_and_no_length_or_x_shortcut():
    assert N_FEATURES == len(FEATURE_NAMES) == 497
    assert "length" not in FEATURE_NAMES

    seq = "GIGKFLHSAKKFGKAFVGEIMNS"
    f1 = featurize_one(seq)
    assert f1.shape == (N_FEATURES,)
    assert np.isfinite(f1).all()

    # Defensively strips non-canonical X so no X-channel leak is possible
    f_x = featurize_one(seq + "XXX")
    np.testing.assert_allclose(f1, f_x, atol=1e-6)

    # Batch parity with single-sequence extraction
    batch = featurize_many([seq, "LLGDFFRKSKEKIGKEFKRIVQRIKDFLRNLVPRTES"])
    np.testing.assert_allclose(batch[0], f1, atol=1e-6)


def test_multiscale_masked_cnn_is_strictly_pad_invariant():
    """Proves zero pad-bias leakage across all Conv1d layers (fixing v2 CNN1DMasked's bug)."""
    torch.manual_seed(0)
    model = MultiScaleMaskedCNN(branch_ch=16, hidden_ch=64, dropout=0.0)
    model.eval()

    seqs = ["GIGKFLHSAKKFGKAFVGEIMNS", "KWKLFKKIEKVGQNIRDGIIKAGPAVAVVGQATQIAK"]
    idx60, mask60 = encode_sequences(seqs, max_len=60)
    idx100, mask100 = encode_sequences(seqs, max_len=100)

    with torch.no_grad():
        out60 = model(torch.from_numpy(idx60), torch.from_numpy(mask60))
        out100 = model(torch.from_numpy(idx100), torch.from_numpy(mask100))

    # Mathematically invariant to padding length!
    torch.testing.assert_close(out60, out100, atol=1e-5, rtol=1e-5)


def test_calibration_prior_shift_conformal_and_delong():
    rng = np.random.default_rng(42)
    y = np.array([0] * 250 + [1] * 250)
    logits_good = np.where(y == 1, rng.normal(2.0, 1.0, 500), rng.normal(-2.0, 1.0, 500))
    logits_weak = np.where(y == 1, rng.normal(0.8, 1.2, 500), rng.normal(-0.8, 1.2, 500))

    cal = LogitAffineCalibrator().fit_logits(logits_good, y)
    p_cal = cal.predict_proba_from_logits(logits_good)
    assert p_cal.min() < 0.005 and p_cal.max() > 0.995  # No v1 [0.006, 0.993] clamping!

    # Prior shift lowers EVERY predicted probability when moving from 0.50 to 0.01 prevalence
    p_low_prior = cal.predict_proba_from_logits(logits_good, target_prior=0.01, train_prior=0.50)
    assert np.all(p_low_prior < p_cal)
    assert float(p_low_prior.mean()) < float(p_cal.mean()) - 0.05
    assert np.all(apply_prior_shift(logits_good, 0.01, 0.50) < logits_good)

    # Split Conformal coverage guarantee
    conf = SplitConformalClassifier(alpha=0.10).fit(p_cal, y)
    ev = conf.evaluate(p_cal, y)
    assert ev["empirical_coverage"] >= 0.88

    # Exact DeLong test detects significant AUC advantage
    dl = delong_roc_test(y, p_cal, 1.0 / (1.0 + np.exp(-logits_weak)))
    assert dl["delta"] > 0.10 and dl["p_value"] < 1e-5

    # Cosine k-NN OOD detector scores in-domain higher than orthogonal OOD vectors
    ref = rng.normal(1.0, 0.2, size=(100, 16)).astype(np.float32)
    det = CosineKNNDomainDetector(k=5).fit(ref, ref[:20])
    in_s = det.score(ref[:5]).mean()
    out_s = det.score(-ref[:5]).mean()
    assert in_s > out_s + 1.0


def test_fast_c_feature_kernel_matches_python_reference():
    from ampscan.features.biophysical import featurize_many_python

    seqs = [
        "GIGKFLHSAKKFGKAFVGEIMNS",
        "LLGDFFRKSKEKIGKEFKRIVQRIKDFLRNLVPRTES",
        "MKTLLLTLVVVTIVCLDLGYT",
        "ACYCRIPACIAGERRYGTCIYQGRLWAFCC",
        "KWKLF",
    ]
    py_mat = featurize_many_python(seqs)
    c_mat = featurize_many(seqs, use_fast_c=True)
    np.testing.assert_allclose(c_mat, py_mat, atol=1e-5, rtol=1e-5)


def test_v31_onnx_fast_and_cascade_engine_smoke():
    import pytest
    from ampscan.constants import ROOT
    from ampscan.models.cascade import AMPscanV31Engine

    mdir = ROOT / "models" / "v31"
    if not (mdir / "ampscan_fast_student.onnx").exists():
        pytest.skip("v3.1 ONNX artifacts not built locally")

    eng = AMPscanV31Engine(models_dir=mdir, threads=2, load_deep=False)
    seqs = ["GIGKFLHSAKKFGKAFVGEIMNS", "ACYCRIPACIAGERRYGTCIYQGRLWAFCC", "EDDDDEEEQQQQNNSSTTTT"]
    p_fast, feats = eng.predict_fast(seqs)
    assert p_fast.shape == (3,)
    assert feats.shape == (3, N_FEATURES)
    assert np.all((p_fast > 0.0) & (p_fast < 1.0))
    # Classic frog AMP magainin-2 must score much higher than acidic poly-DEQN control
    assert float(p_fast[0]) > float(p_fast[2]) + 0.5


def test_disjoint_val_fit_cal_split_and_cluster_bootstrap():
    from ampscan.models.calibration import (
        cluster_bootstrap_auc_diff,
        cohort2b_parent_cluster_id,
        split_val_fit_and_cal,
    )

    rng = np.random.default_rng(7)
    # 100 clusters x 4 windows each = 400 samples
    clusters = np.repeat([f"C_{i}" for i in range(100)], 4)
    y = np.repeat(np.array([0, 1] * 50), 4)
    fit_idx, cal_idx = split_val_fit_and_cal(y, clusters, seed=42)
    assert len(set(fit_idx.tolist()) & set(cal_idx.tolist())) == 0
    assert len(set(clusters[fit_idx].tolist()) & set(clusters[cal_idx].tolist())) == 0
    assert len(fit_idx) + len(cal_idx) == len(y)

    # Correlated cluster-level noise: cluster bootstrap CI must be wider than naive independent DeLong CI
    cluster_err = np.repeat(rng.normal(0.0, 1.4, size=100), 4)
    sample_err_a = rng.normal(0.0, 0.6, size=400)
    sample_err_b = rng.normal(0.0, 0.9, size=400)
    pa = 1.0 / (1.0 + np.exp(-(1.3 * (2 * y - 1) + cluster_err + sample_err_a)))
    pb = 1.0 / (1.0 + np.exp(-(0.6 * (2 * y - 1) + 0.5 * cluster_err + sample_err_b)))
    dl = delong_roc_test(y, pa, pb)
    cb = cluster_bootstrap_auc_diff(y, pa, pb, clusters, n_boot=300, seed=42)
    assert abs(cb["delta"] - dl["delta"]) < 1e-3
    assert (cb["ci95_high"] - cb["ci95_low"]) > (dl["ci95_high"] - dl["ci95_low"])

    # Parent ID extraction for Cohort 2b fragment negatives
    assert cohort2b_parent_cluster_id("FRAG_NEG_trNEGATIVE54877_7_5") == "FRAG_NEG_trNEGATIVE54877"
    assert cohort2b_parent_cluster_id("DBAASPS_8") == "DBAASPS_8"


def test_esm2_adapter_changes_cache_signature_and_embeddings(tmp_path):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModel

    from ampscan.models.esm2 import (
        _adapter_fingerprint,
        extract_esm2_multilayer_embeddings,
        resolve_esm2_name,
    )

    # Create a tiny valid PEFT LoRA adapter on esm2_8m with non-zero lora_B so outputs genuinely differ
    hf_id = resolve_esm2_name("esm2_8m")
    base = AutoModel.from_pretrained(hf_id)
    peft_m = get_peft_model(
        base,
        LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=["query", "value"], bias="none"),
    )
    for name, p in peft_m.named_parameters():
        if "lora_B" in name:
            torch.nn.init.constant_(p, 0.1)
    adapter_dir = tmp_path / "test_lora_adapter"
    peft_m.save_pretrained(adapter_dir)

    assert _adapter_fingerprint(None) == "stock"
    assert _adapter_fingerprint(adapter_dir) != "stock"

    seqs = ["GIGKFLHSAKKFGKAFVGEIMNS", "EDDDDEEEQQQQNNSSTTTT"]
    cache_file = tmp_path / "shared_cache.npz"
    e_stock = extract_esm2_multilayer_embeddings(seqs, model_name="esm2_8m", cache_path=cache_file, adapter_path=None)
    # Reusing the SAME cache_path with an adapter MUST NOT return stale stock embeddings!
    e_lora = extract_esm2_multilayer_embeddings(seqs, model_name="esm2_8m", cache_path=cache_file, adapter_path=adapter_dir)
    assert e_stock.shape == e_lora.shape
    assert float(np.max(np.abs(e_stock - e_lora))) > 1e-3


def test_score_csvs_reproduce_reported_metrics_without_model_weights():
    import json
    import pandas as pd

    from ampscan.constants import COHORT2B_INDEX, ROOT
    from ampscan.models.calibration import binary_metrics

    bdir = ROOT / "reports" / "benchmarks"
    m3 = json.loads((ROOT / "reports" / "v3_benchmark" / "metrics_v3.json").read_text(encoding="utf-8"))
    m31 = json.loads((ROOT / "reports" / "v31_benchmark" / "metrics_v31.json").read_text(encoding="utf-8"))

    # Disjoint val_fit vs val_cal invariant
    assert m3["calibration_split"]["overlap_ids"] == 0
    assert m3["calibration_split"]["overlap_clusters"] == 0
    assert m31["engine_config"]["calibration_split"]["overlap_ids"] == 0
    assert m31["engine_config"]["calibration_split"]["overlap_clusters"] == 0

    # Reproduce v3_test metrics directly from committed score CSVs
    df_v3_te = pd.read_csv(bdir / "v3_test_v3_scores.csv")
    for model_key, col in (
        ("v3_lgbm_497d", "p_v3_lgbm_497d"),
        ("v3_meta_esm2", "p_v3_meta_esm2"),
        ("v3_bio_plus_esm2_lgbm", "p_v3_bio_plus_esm2_lgbm"),
        ("v3_multiscale_cnn", "p_v3_multiscale_cnn"),
        ("v3_stacked_ensemble", "p_v3_stacked_ensemble"),
    ):
        recomp = binary_metrics(df_v3_te["y"].to_numpy(), df_v3_te[col].to_numpy())
        assert abs(recomp["roc_auc"] - m3["v3_test_metrics"][model_key]["roc_auc"]) <= 0.0002
        assert abs(recomp["mcc"] - m3["v3_test_metrics"][model_key]["mcc"]) <= 0.0005

    df_v31_te = pd.read_csv(bdir / "v3_test_v31_scores.csv")
    for model_key, col in (
        ("ampscan_v31_fast_onnx", "p_v31_fast"),
        ("ampscan_v31_cascade", "p_v31_cascade"),
        ("ampscan_v31_deep_teacher", "p_v31_deep"),
    ):
        recomp = binary_metrics(df_v31_te["y"].to_numpy(), df_v31_te[col].to_numpy())
        assert abs(recomp["roc_auc"] - m31["v3_test_untouched"][model_key]["roc_auc"]) <= 0.0002
        assert abs(recomp["sensitivity"] - m31["v3_test_untouched"][model_key]["sensitivity"]) <= 0.0005

    # Reproduce Cohort 2b metrics directly from committed score CSVs
    c2b_idx = pd.read_csv(COHORT2B_INDEX).set_index("id")
    df_c2b_v31 = pd.read_csv(bdir / "cohort_2b_v31_scores.csv")
    y_c2b = c2b_idx.loc[df_c2b_v31["id"].tolist(), "y"].to_numpy()
    for model_key, col in (
        ("ampscan_v31_fast_onnx", "p_v31_fast"),
        ("ampscan_v31_cascade", "p_v31_cascade"),
        ("ampscan_v31_deep_teacher", "p_v31_deep"),
    ):
        recomp = binary_metrics(y_c2b, df_c2b_v31[col].to_numpy())
        assert abs(recomp["roc_auc"] - m31["cohort_2b_clean_ood"]["metrics"][model_key]["roc_auc"]) <= 0.0002
        assert abs(recomp["mcc"] - m31["cohort_2b_clean_ood"]["metrics"][model_key]["mcc"]) <= 0.0005


