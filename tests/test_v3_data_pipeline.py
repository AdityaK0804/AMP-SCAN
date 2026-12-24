"""Unit and integrity tests for the AMPscan v3 shortcut-free data pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ampscan.constants import SPLITS_V3_DIR
from ampscan.data.curate import normalize_canonical
from ampscan.data.split import _assign_clusters_lpt_stratified, _balance_split_length_and_m, _split_diagnostics


def test_normalize_canonical_rejects_x_lowercase_and_bounds():
    assert normalize_canonical("GIGKFLHSAKKFGKAFVGEIMNS") == ("GIGKFLHSAKKFGKAFVGEIMNS", "ok")
    assert normalize_canonical("  GIGKF \n") == ("GIGKF", "ok")
    # Strict AA20: reject X and ambiguous codes so no X-shortcut can ever leak in
    assert normalize_canonical("GIGKFXHSAKK")[0] is None
    assert normalize_canonical("GIGKFBHSAKK")[0] is None
    # Reject lowercase D-amino acids in canonical 20-L-AA corpus
    assert normalize_canonical("GIGkFLHSAKK")[1] == "contains_d_aa_or_lowercase"
    # Length bounds [5, 100]
    assert normalize_canonical("GIGK")[1] == "out_of_length_range"
    assert normalize_canonical("A" * 101)[1] == "out_of_length_range"
    assert normalize_canonical("A" * 5) == ("AAAAA", "ok")
    assert normalize_canonical("A" * 100)[1] == "ok"


def test_lpt_cluster_assignment_never_splits_clusters():
    clusters = [(f"C{i}", [f"S{i}_{j}" for j in range((i % 7) + 1)], i % 5) for i in range(60)]
    mapping = _assign_clusters_lpt_stratified(clusters, ratios=(0.70, 0.15, 0.15), seed=42)
    for rep, members, _ in clusters:
        assigned = {mapping[m] for m in members}
        assert len(assigned) == 1, f"Cluster {rep} was split across {assigned}"
    counts = pd.Series(list(mapping.values())).value_counts(normalize=True)
    assert 0.62 <= counts["train"] <= 0.78
    assert 0.08 <= counts["val"] <= 0.22
    assert 0.08 <= counts["test"] <= 0.22


def test_dual_debiasing_eliminates_length_and_initiator_m_shortcuts():
    rng = np.random.default_rng(7)
    rows = []
    # Confounded synthetic pool: positives mostly short & no-M, negatives mostly long & starts-M
    for i in range(120):
        length = int(rng.choice([10, 12, 20, 22, 40, 42]))
        starts_m = 1 if i % 10 == 0 else 0
        seq = ("M" if starts_m else "G") + "A" * (length - 1)
        rows.append(
            {
                "id": f"P{i}",
                "seq": seq,
                "label": 1,
                "length": length,
                "len_bin": (length - 5) // 5,
                "starts_m": starts_m,
                "is_mature_negative": 0,
                "cluster_rep": f"CP{i}",
            }
        )
    for i in range(160):
        length = int(rng.choice([10, 12, 20, 22, 40, 42, 70, 80]))
        is_mature = 1 if i < 90 else 0
        starts_m = 0 if is_mature else (1 if i % 2 == 0 else 0)
        seq = ("M" if starts_m else "K") + "L" * (length - 1)
        rows.append(
            {
                "id": f"N{i}",
                "seq": seq,
                "label": 0,
                "length": length,
                "len_bin": (length - 5) // 5,
                "starts_m": starts_m,
                "is_mature_negative": is_mature,
                "cluster_rep": f"CN{i}",
            }
        )
    df = pd.DataFrame(rows)
    balanced = _balance_split_length_and_m(df, seed=42)
    diag = _split_diagnostics(balanced)
    assert diag["n_pos"] == diag["n_neg"] and diag["n_pos"] > 20
    assert abs(diag["auc_minus_length"] - 0.5) < 0.03
    assert diag["pos_starts_m_rate"] == diag["neg_starts_m_rate"]
    # Mature cleaved negatives in matched bins (length <= 42) must be prioritized over non-mature ones
    avail_mature_m0 = len(df[(df["label"] == 0) & (df["length"] <= 42) & (df["starts_m"] == 0) & (df["is_mature_negative"] == 1)])
    chosen_mature_m0 = len(balanced[(balanced["label"] == 0) & (balanced["starts_m"] == 0) & (balanced["is_mature_negative"] == 1)])
    assert chosen_mature_m0 == min(avail_mature_m0, len(balanced[(balanced["label"] == 0) & (balanced["starts_m"] == 0)]))
    assert diag["neg_mature_fraction"] > 0.60


def test_v3_split_stats_manifest_integrity():
    stats_path = SPLITS_V3_DIR / "split_stats_v3.json"
    if not stats_path.exists():
        pytest.skip("split_stats_v3.json not built yet")
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    assert stats["clustering_params"]["cov_mode"] == 5
    assert stats["clustering_params"]["cluster_mode"] == 1
    for pair_key, hits in stats["verified_zero_leakage_all_pairs"].items():
        assert hits == 0, f"Leakage found in {pair_key}: {hits}"
    for sp in ("train", "val", "test"):
        d = stats["splits"][sp]
        assert d["non_canonical_count"] == 0
        assert abs(d["auc_minus_length"] - 0.5) < 0.025
        assert abs(d["pos_starts_m_rate"] - d["neg_starts_m_rate"]) < 0.04
        assert abs(d["median_len_pos"] - d["median_len_neg"]) <= 2.0


def test_fixed_point_pruning_non_convergence_raises(tmp_path, monkeypatch):
    """Audit Item 17: if balanced boundary pruning never converges, split builder MUST raise RuntimeError."""
    import ampscan.data.split as split_mod

    # Minimal synthetic canonical dataframe (enough sequences for 3 splits)
    rows = []
    for i in range(60):
        lbl = i % 2
        seq = ("K" if lbl else "E") * 15 + chr(65 + (i % 20))
        rows.append(
            {
                "id": f"S_{i}",
                "seq": seq,
                "label": lbl,
                "length": len(seq),
                "starts_m": 0,
                "is_mature_negative": int(lbl == 0),
                "primary_source": "dramp4_general" if lbl else "uniprot_ft_peptide",
            }
        )
    df = pd.DataFrame(rows)
    in_pq = tmp_path / "canonical_pool_v3.parquet"
    df.to_parquet(in_pq, index=False)

    # Stub clustering (1 sequence per cluster) and force persistent hits during balanced pruning rounds
    monkeypatch.setattr(split_mod, "run_mmseqs_connected_clusters", lambda *a, **kw: {r["id"]: r["id"] for r in rows})

    def _fake_search(query_fasta, target_fasta, work_dir, **kw):
        if "bal_prune_r" in str(work_dir):
            return {"S_1"}  # the same hit every round, so a round eventually removes nothing
        return set()

    monkeypatch.setattr(split_mod, "run_mmseqs_search_hits", _fake_search)

    with pytest.raises(RuntimeError, match="failed to converge"):
        split_mod.build_v3_splits(
            processed_dir=tmp_path,
            splits_dir=tmp_path / "out_splits",
            isolate_cohort2b_pos=False,
        )

