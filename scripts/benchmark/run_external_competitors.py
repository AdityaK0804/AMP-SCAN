#!/usr/bin/env python3
"""Benchmark external competitors (Macrel, AI4AMP, AMPlify) against AMPscan v3/v3.1
on the homology-filtered AMPBenchmark (N=5,567) and GRAMPA Assayed-Inactive (N=3,656) cohorts,
and run a biophysical failure-mode audit of GRAMPA assayed-inactive false positives.

Reads per-sequence score CSVs in `reports/external_validation/`:
  - ampbenchmark_zeroshot_scores.csv  (+ _macrel_, _ai4amp_, _amplify_ scores)
  - grampa_assayed_inactive_scores.csv (+ _macrel_, _ai4amp_, _amplify_ scores)

Writes:
  - reports/external_validation/external_competitor_metrics.json
  - reports/external_validation/EXTERNAL_COMPETITOR_AND_HARD_NEGATIVE_AUDIT.md
"""

from __future__ import annotations

import csv
import json
import math
import statistics
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ampscan.constants import AA20_SET, MAX_LEN, MIN_LEN, ROOT
from ampscan.models.calibration import binary_metrics, delong_roc_test

EXT_DIR = ROOT / "reports" / "external_validation"
KD_HYDRO = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5,
    "Q": -3.5, "E": -3.5, "G": -0.4, "H": -3.2, "I": 4.5,
    "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8, "P": -1.6,
    "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}


def _load_merged_cohort(
    base_csv: Path,
    competitor_csvs: dict[str, tuple[Path, str]],
) -> pd.DataFrame:
    df = pd.read_csv(base_csv)
    for name, (path, col) in competitor_csvs.items():
        if path.exists():
            cdf = pd.read_csv(path)[["id", col]].dropna()
            df = df.merge(cdf, on="id", how="inner")
    return df


def _evaluate_cohort(df: pd.DataFrame, model_cols: list[tuple[str, str]]) -> dict[str, Any]:
    y = df["y"].to_numpy(dtype=np.int64)
    metrics: dict[str, Any] = {}
    for label, col in model_cols:
        if col in df.columns:
            metrics[label] = binary_metrics(y, df[col].to_numpy(dtype=np.float64))

    delong: dict[str, Any] = {}
    if "p_v31_deep" in df.columns:
        p_ref = df["p_v31_deep"].to_numpy(dtype=np.float64)
        for label, col in model_cols:
            if col in df.columns and col != "p_v31_deep":
                delong[f"v31_deep_vs_{label}"] = delong_roc_test(y, p_ref, df[col].to_numpy(dtype=np.float64))

    return {
        "n": int(len(df)),
        "n_pos": int((y == 1).sum()),
        "n_neg": int((y == 0).sum()),
        "prevalence": round(float(y.mean()), 4),
        "metrics": metrics,
        "delong_vs_v31_deep": delong,
    }


def _reconstruct_grampa_sequences(grampa_csv: Path) -> dict[str, tuple[str, float, int]]:
    seq_min_mic: dict[str, float] = {}
    with grampa_csv.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            s = str(r["sequence"]).strip().upper()
            if MIN_LEN <= len(s) <= MAX_LEN and set(s) <= AA20_SET:
                v = float(r["value"])
                if s not in seq_min_mic or v < seq_min_mic[s]:
                    seq_min_mic[s] = v
    sorted_seqs = sorted(seq_min_mic.keys())
    comb = [(s, seq_min_mic[s], 1) for s in sorted_seqs if seq_min_mic[s] <= 1.5] + [
        (s, seq_min_mic[s], 0) for s in sorted_seqs if seq_min_mic[s] > 2.0
    ]
    return {f"GRAMPA_ASSAY_{i}": item for i, item in enumerate(comb)}


def _biophysical_profile(seq: str) -> dict[str, float]:
    n = len(seq)
    pos_c = sum(1 for c in seq if c in "KR")
    neg_c = sum(1 for c in seq if c in "DE")
    charge = pos_c - neg_c
    gravy = sum(KD_HYDRO[c] for c in seq) / n
    hydro_f = sum(1 for c in seq if c in "AILMFWV") / n
    sx = sum(KD_HYDRO[c] * math.cos(math.radians(100 * i)) for i, c in enumerate(seq))
    sy = sum(KD_HYDRO[c] * math.sin(math.radians(100 * i)) for i, c in enumerate(seq))
    mu_h = math.hypot(sx, sy) / n
    return {
        "length": float(n),
        "net_charge": float(charge),
        "kr_pct": 100.0 * pos_c / n,
        "de_pct": 100.0 * neg_c / n,
        "hydro_pct": 100.0 * hydro_f,
        "gravy": gravy,
        "mu_h_alpha": mu_h,
    }


def _audit_grampa_inactives(df: pd.DataFrame, grampa_csv: Path) -> dict[str, Any]:
    if not grampa_csv.exists():
        return {}
    id_map = _reconstruct_grampa_sequences(grampa_csv)
    records = []
    for r in df.itertuples():
        if r.id not in id_map:
            continue
        seq, mic, y = id_map[r.id]
        prof = _biophysical_profile(seq)
        prof.update(
            {
                "id": r.id,
                "y": int(y),
                "min_log10_mic": float(mic),
                "p_v31_deep": float(r.p_v31_deep),
                "p_macrel": float(r.p_macrel) if hasattr(r, "p_macrel") else math.nan,
                "p_ai4amp": float(r.p_ai4amp) if hasattr(r, "p_ai4amp") else math.nan,
                "p_amplify": float(r.p_amplify) if hasattr(r, "p_amplify") else math.nan,
            }
        )
        records.append(prof)

    def _summarize(group: list[dict[str, Any]]) -> dict[str, float | int]:
        if not group:
            return {"n": 0}
        keys = ["length", "net_charge", "kr_pct", "de_pct", "hydro_pct", "gravy", "mu_h_alpha", "p_v31_deep"]
        out: dict[str, float | int] = {"n": len(group)}
        for k in keys:
            out[k] = round(statistics.mean(x[k] for x in group), 3)
        return out

    actives = [x for x in records if x["y"] == 1]
    inactives = [x for x in records if x["y"] == 0]
    inact_fp = [x for x in inactives if x["p_v31_deep"] >= 0.5]
    inact_tn = [x for x in inactives if x["p_v31_deep"] < 0.5]
    cat_inact = [x for x in inactives if x["net_charge"] >= 2.0]
    noncat_inact = [x for x in inactives if x["net_charge"] < 2.0]

    # Per-model false positive rate on cationic vs non-cationic assayed inactives
    fp_by_model: dict[str, dict[str, float]] = {}
    for col in ("p_v31_deep", "p_macrel", "p_ai4amp", "p_amplify"):
        if any(math.isnan(x[col]) for x in inactives):
            continue
        fp_by_model[col] = {
            "all_inactives_fp_rate": round(sum(1 for x in inactives if x[col] >= 0.5) / len(inactives), 4),
            "cationic_inactives_fp_rate": round(sum(1 for x in cat_inact if x[col] >= 0.5) / len(cat_inact), 4),
            "noncationic_inactives_fp_rate": round(sum(1 for x in noncat_inact if x[col] >= 0.5) / len(noncat_inact), 4),
        }

    return {
        "groups": {
            "active_y1": _summarize(actives),
            "inactive_all_y0": _summarize(inactives),
            "inactive_fp_p_ge_0_5": _summarize(inact_fp),
            "inactive_tn_p_lt_0_5": _summarize(inact_tn),
        },
        "cationic_inactive_fraction": round(len(cat_inact) / len(inactives), 4) if inactives else 0.0,
        "n_cationic_inactives": len(cat_inact),
        "n_noncationic_inactives": len(noncat_inact),
        "fp_rate_by_model": fp_by_model,
    }


def _md_table(cohort_res: dict[str, Any]) -> list[str]:
    lines = [
        "| Model | ROC-AUC | PR-AUC | Acc @ 0.50 | MCC @ 0.50 | Sens | Spec | ECE-15 | Brier |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, m in cohort_res["metrics"].items():
        lines.append(
            f"| `{name}` | {m['roc_auc']:.4f} | {m['pr_auc']:.4f} | {m['accuracy']:.4f} | {m['mcc']:.4f} | "
            f"{m['sensitivity']:.4f} | {m['specificity']:.4f} | {m['ece_15']:.4f} | {m['brier']:.4f} |"
        )
    return lines


def main() -> None:
    model_cols = [
        ("v31_deep_teacher", "p_v31_deep"),
        ("v31_cascade", "p_v31_cascade"),
        ("v31_fast_onnx", "p_v31_fast"),
        ("v30_stacked_ensemble", "p_v30_stacked"),
        ("ai4amp", "p_ai4amp"),
        ("macrel", "p_macrel"),
        ("amplify", "p_amplify"),
    ]

    ab_df = _load_merged_cohort(
        EXT_DIR / "ampbenchmark_zeroshot_scores.csv",
        {
            "macrel": (EXT_DIR / "ampbenchmark_macrel_scores.csv", "p_macrel"),
            "ai4amp": (EXT_DIR / "ampbenchmark_ai4amp_scores.csv", "p_ai4amp"),
            "amplify": (EXT_DIR / "ampbenchmark_amplify_scores.csv", "p_amplify"),
        },
    )
    gr_df = _load_merged_cohort(
        EXT_DIR / "grampa_assayed_inactive_scores.csv",
        {
            "macrel": (EXT_DIR / "grampa_macrel_scores.csv", "p_macrel"),
            "ai4amp": (EXT_DIR / "grampa_ai4amp_scores.csv", "p_ai4amp"),
            "amplify": (EXT_DIR / "grampa_amplify_scores.csv", "p_amplify"),
        },
    )

    ab_res = _evaluate_cohort(ab_df, model_cols)
    gr_res = _evaluate_cohort(gr_df, model_cols)
    gr_audit = _audit_grampa_inactives(gr_df, ROOT / "data" / "raw_v3" / "grampa" / "grampa.csv")

    report = {
        "ampbenchmark_filtered": ab_res,
        "grampa_assayed_filtered": gr_res,
        "grampa_hard_negative_audit": gr_audit,
    }
    out_json = EXT_DIR / "external_competitor_metrics.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    lines = [
        "# Independent External Competitor Benchmark & GRAMPA Hard-Negative Audit",
        "",
        "Head-to-head comparison of **AMPscan v3.1** vs **AI4AMP**, **Macrel**, and **AMPlify** on two independent external cohorts strictly homology-filtered (`>=30%` ID, `--cov-mode 5` + exact match) against AMPscan's `train`/`val`/`test` splits.",
        "",
        "> **Fairness note:** Sequences were homology-filtered against AMPscan's splits, not against competitor training sets, so competitors may retain some training overlap on these public benchmarks.",
        "",
        f"## 1. AMPBenchmark Zero-Shot (`N = {ab_res['n']}`, prevalence `{ab_res['prevalence']*100:.1f}%`)",
        "",
        *_md_table(ab_res),
        "",
        "### Exact DeLong Tests (`v31_deep_teacher` vs Competitors)",
        "",
    ]
    for comp in ("ai4amp", "macrel", "amplify"):
        k = f"v31_deep_vs_{comp}"
        if k in ab_res["delong_vs_v31_deep"]:
            d = ab_res["delong_vs_v31_deep"][k]
            lines.append(
                f"- vs `{comp}`: ΔAUC = `{d['delta']:+.4f}`, 95% CI `[{d['ci95_low']:+.4f}, {d['ci95_high']:+.4f}]`, `p = {d['p_value']:.3g}`"
            )

    lines.extend(
        [
            "",
            f"## 2. GRAMPA Assayed Active vs. Assayed Inactive (`N = {gr_res['n']}`, `{gr_res['n_pos']}` active `<=31.6 µM` vs `{gr_res['n_neg']}` inactive `>100 µM`)",
            "",
            *_md_table(gr_res),
            "",
            "### Exact DeLong Tests (`v31_deep_teacher` vs Competitors)",
            "",
        ]
    )
    for comp in ("ai4amp", "macrel", "amplify"):
        k = f"v31_deep_vs_{comp}"
        if k in gr_res["delong_vs_v31_deep"]:
            d = gr_res["delong_vs_v31_deep"][k]
            lines.append(
                f"- vs `{comp}`: ΔAUC = `{d['delta']:+.4f}`, 95% CI `[{d['ci95_low']:+.4f}, {d['ci95_high']:+.4f}]`, `p = {d['p_value']:.3g}`"
            )

    if gr_audit:
        g = gr_audit["groups"]
        lines.extend(
            [
                "",
                "## 3. Root-Cause Audit of the GRAMPA Specificity Bottleneck",
                "",
                f"- **{gr_audit['n_cationic_inactives']}/{gr_res['n_neg']} ({gr_audit['cationic_inactive_fraction']*100:.1f}%)** of GRAMPA assayed-inactive peptides are **cationic AMP-like analogs** (`net_charge >= +2`).",
                "- False-positive assayed inactives (`p_v31_deep >= 0.50`) are biophysically indistinguishable on gross composition/amphipathicity from active AMPs:",
                "",
                "| Group | N | Mean Len | Net Charge | K+R % | D+E % | Hydrophobic % | GRAVY | α-Helix μH | Mean `p_v31_deep` |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for label, key in [
            ("Active (`y=1`)", "active_y1"),
            ("Inactive ALL (`y=0`)", "inactive_all_y0"),
            ("Inactive FP (`p>=0.5`)", "inactive_fp_p_ge_0_5"),
            ("Inactive TN (`p<0.5`)", "inactive_tn_p_lt_0_5"),
        ]:
            s = g[key]
            lines.append(
                f"| {label} | {s['n']} | {s['length']:.1f} | {s['net_charge']:+.2f} | {s['kr_pct']:.1f}% | "
                f"{s['de_pct']:.1f}% | {s['hydro_pct']:.1f}% | {s['gravy']:+.2f} | {s['mu_h_alpha']:.2f} | {s['p_v31_deep']:.3f} |"
            )

        if gr_audit.get("fp_rate_by_model"):
            lines.extend(
                [
                    "",
                    "### False-Positive Rate on Assayed Inactives (All vs. Cationic vs. Non-Cationic)",
                    "",
                    "| Model | All Inactives FP% | Cationic (`chg >= +2`) FP% | Non-Cationic (`chg < +2`) FP% |",
                    "| :--- | ---: | ---: | ---: |",
                ]
            )
            for col, stats in gr_audit["fp_rate_by_model"].items():
                lines.append(
                    f"| `{col}` | {stats['all_inactives_fp_rate']*100:.1f}% | "
                    f"{stats['cationic_inactives_fp_rate']*100:.1f}% | {stats['noncationic_inactives_fp_rate']*100:.1f}% |"
                )

        lines.extend(
            [
                "",
                "### Recommended Hard-Negative Strategy for v3.2",
                "",
                "1. **Do not add GRAMPA assayed-inactives directly into training while keeping GRAMPA as your external test set** — that would leak the benchmark.",
                "2. **Use a separate assayed-inactive source (e.g. DBAASP experimentally inactive peptides with MIC > 100 µM, MMseqs2-isolated at `<30%` ID from GRAMPA & `v3_test`)** OR split GRAMPA cluster-disjointly into train-hard-negatives vs held-out assayed-inactive test.",
                "3. **Add cationic non-AMP decoys (charge-matched globular windows with `net_charge >= +2`)** from `train_full_unbalanced` alongside `tr_glob` so the classifier cannot rely solely on the `net_charge + amphipathicity` shortcut.",
            ]
        )

    out_md = EXT_DIR / "EXTERNAL_COMPETITOR_AND_HARD_NEGATIVE_AUDIT.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out_json} and {out_md}", flush=True)


if __name__ == "__main__":
    main()
