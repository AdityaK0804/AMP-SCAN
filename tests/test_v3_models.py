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

