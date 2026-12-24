"""FastAPI v3.1 endpoint, protein-scanner peak-merging, optimizer & CLI test suite.

Split into:
  - Weight-free tests (always run in CI / fresh clones without model binaries)
  - Live integration tests (auto-run whenever `models/v31/ampscan_fast_student.onnx` is present)
"""

from __future__ import annotations

import subprocess
import sys

import pytest
from fastapi.testclient import TestClient

from ampscan.constants import ROOT
from ampscan.models.service import _merge_scan_peaks, get_service, parse_fasta_records, validate_peptide
from services.predict_api.main import app

client = TestClient(app)

HCAP18_SEQ = (
    "MKTQRDGHSLGRWSLVLLLLGLVMPLAIIAQVLSYKEAVLRAIDGINQRSSDANLYRLLDLDPRPTMDGDPDTPKPVSFTVK"
    "ETVCPRTTQQSPEDCDFKKDGLVKRCMGTVTLNQARGSFDISCDKDNKRFALLGDFFRKSKEKIGKEFKRIVQRIKDFLRNLVPRTES"
)
MAGAININ2_SEQ = "GIGKFLHSAKKFGKAFVGEIMNS"
NON_AMP_CONTROL = "EDDDDEEEQQQQNNSSTTTT"

HAS_V31_MODELS = (ROOT / "models" / "v31" / "ampscan_fast_student.onnx").exists()


# ---------------------------------------------------------------------------
# Weight-free unit tests (always execute in CI on fresh clones)
# ---------------------------------------------------------------------------


def test_fasta_parser_and_strict_aa20_validator():
    recs = parse_fasta_records(">p1 desc\nGIGKFLH\nSAKKFGK\n>p2\nLLGDFFRKSK\n")
    assert recs == [("p1", "GIGKFLHSAKKFGK"), ("p2", "LLGDFFRKSK")]

    # Accepts clean AA20
    v_ok = validate_peptide(MAGAININ2_SEQ)
    assert v_ok["valid"] is True and v_ok["length"] == 23

    # Rejects X (prevents v1 X-channel shortcut!)
    v_x = validate_peptide("GIGKFXHSAKK")
    assert v_x["valid"] is False and "X" in v_x["error"]

    # Rejects multi-FASTA on single endpoint
    v_multi = validate_peptide(">a\nGIGKFLH\n>b\nLLGDFFR")
    assert v_multi["valid"] is False and "2 FASTA" in v_multi["error"]

    # Rejects length bounds
    assert validate_peptide("GIGK")["valid"] is False
    assert validate_peptide("A" * 101)["valid"] is False


def test_peak_merging_discovers_multiple_contiguous_domains():
    windows = [
        {"start": 1, "end": 10, "seq": "A" * 10, "p_amp": 0.1},
        {"start": 5, "end": 14, "seq": "K" * 10, "p_amp": 0.8},
        {"start": 10, "end": 19, "seq": "R" * 10, "p_amp": 0.92},
        {"start": 25, "end": 34, "seq": "D" * 10, "p_amp": 0.2},
        {"start": 40, "end": 49, "seq": "W" * 10, "p_amp": 0.97},
    ]
    peaks = _merge_scan_peaks(windows, threshold=0.5)
    assert len(peaks) == 2
    # Sorted descending by max_p_amp
    assert peaks[0]["max_p_amp"] == 0.97 and peaks[0]["domain_start"] == 40
    assert peaks[1]["domain_start"] == 5 and peaks[1]["domain_end"] == 19 and peaks[1]["n_windows"] == 2


def test_health_and_metrics_endpoints_always_work():
    r_h = client.get("/health")
    assert r_h.status_code == 200
    h = r_h.json()
    assert h["version"] == "3.1.0"
    # `supported_modes` reports what this deployment can actually serve, not what the
    # codebase knows how to do: Stage 2 needs torch, transformers and the teacher
    # artifacts, and a fast-mode-only deployment has none of them. `fast` is always
    # offered, and the three capability flags say why anything else is missing.
    assert "fast" in h["supported_modes"]
    assert set(h["supported_modes"]) <= {"fast", "cascade", "deep"}
    stage2_ready = h["deep_stack_installed"] and h["teacher_artifacts_present"]
    assert set(h["supported_modes"]) == ({"fast", "cascade", "deep"} if stage2_ready else {"fast"})

    r_m = client.get("/metrics")
    assert r_m.status_code == 200
    m = r_m.json()
    assert m["api_version"] == "3.1.0"
    assert m["v31_benchmark"] is not None
    # Sanity bound on the committed /metrics payload (Cohort 2b is an in-house cohort,
    # so keep this as a gross-regression check rather than a brittle >0.93 model-selection gate).
    c2b_auc = m["v31_benchmark"]["cohort_2b_clean_ood"]["metrics"]["ampscan_v31_deep_teacher"]["roc_auc"]
    assert 0.90 <= c2b_auc <= 1.0


# ---------------------------------------------------------------------------
# Live end-to-end tests (require local v3.1 ONNX artifacts)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_V31_MODELS, reason="v3.1 ONNX models not present locally")
def test_predict_fast_cascade_multitask_and_shap():
    r_amp = client.post(
        "/predict",
        json={
            "sequence": MAGAININ2_SEQ,
            "mode": "fast",
            "include_multitask": True,
            "include_shap": True,
        },
    )
    assert r_amp.status_code == 200
    d_amp = r_amp.json()
    assert d_amp["valid"] is True
    assert d_amp["p_amp"] > 0.80 and d_amp["label"] == "AMP"
    assert d_amp["conformal_call"] in {"AMP", "Uncertain", "non-AMP"}
    assert "potency_mic" in d_amp and "mic_e_coli_uM" in d_amp["potency_mic"]
    assert "safety" in d_amp and "p_hemolytic" in d_amp["safety"]
    assert len(d_amp["top_shap_drivers"]) == 8

    r_neg = client.post(
        "/predict",
        json={"sequence": NON_AMP_CONTROL, "mode": "fast", "include_multitask": False},
    )
    assert r_neg.status_code == 200
    d_neg = r_neg.json()
    assert d_neg["label"] == "non-AMP" and d_neg["p_amp"] < 0.35

    # Prior shift lowers predicted probability cleanly
    r_prior = client.post(
        "/predict",
        json={"sequence": MAGAININ2_SEQ, "mode": "fast", "target_prior": 0.01, "include_multitask": False},
    )
    assert r_prior.json()["p_amp"] < d_amp["p_amp"]


@pytest.mark.skipif(not HAS_V31_MODELS, reason="v3.1 ONNX models not present locally")
def test_predict_batch_mixed_valid_and_invalid():
    r = client.post(
        "/predict-batch",
        json={
            "items": [
                {"id": "mag2", "seq": MAGAININ2_SEQ},
                {"id": "bad_x", "seq": "GIGKFXHSAKK"},
                {"id": "ctrl", "seq": NON_AMP_CONTROL},
            ],
            "mode": "fast",
        },
    )
    assert r.status_code == 200
    d = r.json()
    assert d["n_total"] == 3 and d["n_valid"] == 2 and d["n_invalid"] == 1
    assert d["results"][0]["valid"] is True and d["results"][0]["p_amp"] > 0.80
    assert d["results"][1]["valid"] is False
    assert (
        d["results"][2]["valid"] is True
        and d["results"][2]["label"] == "non-AMP"
        and d["results"][2]["p_amp"] < 0.35
    )


@pytest.mark.skipif(not HAS_V31_MODELS, reason="v3.1 ONNX models not present locally")
def test_scan_hcap18_discovers_ll37_active_domain():
    r = client.post(
        "/scan",
        json={"sequence": f">hCAP18\n{HCAP18_SEQ}", "window": 25, "step": 1, "mode": "fast", "peak_threshold": 0.50},
    )
    assert r.status_code == 200
    d = r.json()
    assert d["valid"] is True
    assert d["protein_level_call"] is False
    assert d["protein_length"] == 170
    assert d["n_peaks"] >= 1
    top_peak = d["peaks"][0]
    # Active LL-37 lives at residues 134-170 of human hCAP-18!
    assert top_peak["max_p_amp"] > 0.90
    assert top_peak["domain_end"] >= 160 and top_peak["peak_window_start"] >= 125


@pytest.mark.skipif(not HAS_V31_MODELS, reason="v3.1 ONNX models not present locally")
def test_optimize_and_explain_endpoints():
    r_opt = client.post(
        "/optimize",
        json={"sequence": MAGAININ2_SEQ, "objective": "balanced", "top_k": 5},
    )
    assert r_opt.status_code == 200
    d = r_opt.json()
    assert d["valid"] is True
    assert d["n_mutants_screened"] == 19 * len(MAGAININ2_SEQ)
    assert len(d["residue_sensitivity"]) == len(MAGAININ2_SEQ)
    assert len(d["suggestions"]) == 5
    assert "delta_p_amp" in d["suggestions"][0]

    r_exp = client.post("/explain", json={"sequence": MAGAININ2_SEQ, "top_shap_k": 6})
    assert r_exp.status_code == 200
    e = r_exp.json()
    assert e["valid"] is True
    assert len(e["residue_sensitivity"]) == len(MAGAININ2_SEQ)
    assert len(e["top_shap_drivers"]) == 6


@pytest.mark.skipif(not HAS_V31_MODELS, reason="v3.1 ONNX models not present locally")
def test_portable_cli_predict_scan_and_optimize():
    res_p = subprocess.run(
        [sys.executable, "-m", "ampscan.cli", "predict", "-s", MAGAININ2_SEQ, "--mode", "fast", "--format", "json"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert '"label": "AMP"' in res_p.stdout

    res_s = subprocess.run(
        [sys.executable, "-m", "ampscan.cli", "scan", "-s", HCAP18_SEQ, "--peaks-only", "--mode", "fast"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "domain_start" in res_s.stdout and "170" in res_s.stdout

    res_o = subprocess.run(
        [sys.executable, "-m", "ampscan.cli", "optimize", "-s", MAGAININ2_SEQ, "--top-k", "3", "--format", "json"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert '"n_mutants_screened": 437' in res_o.stdout
