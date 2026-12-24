# Independent External Competitor Benchmark & GRAMPA Hard-Negative Audit

Head-to-head comparison of **AMPscan v3.1** vs **AI4AMP**, **Macrel**, and **AMPlify** on two independent external cohorts strictly homology-filtered (`>=30%` ID, `--cov-mode 5` + exact match) against AMPscan's `train`/`val`/`test` splits.

> **Fairness note:** Sequences were homology-filtered against AMPscan's splits, not against competitor training sets, so competitors may retain some training overlap on these public benchmarks.

## 1. AMPBenchmark Zero-Shot (`N = 5567`, prevalence `14.2%`)

| Model | ROC-AUC | PR-AUC | Acc @ 0.50 | MCC @ 0.50 | Sens | Spec | ECE-15 | Brier |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v31_deep_teacher` | 0.9437 | 0.8663 | 0.8893 | 0.6426 | 0.8575 | 0.8946 | 0.1742 | 0.0888 |
| `v31_cascade` | 0.9423 | 0.8575 | 0.8897 | 0.6439 | 0.8588 | 0.8948 | 0.1750 | 0.0896 |
| `v31_fast_onnx` | 0.9357 | 0.8349 | 0.8777 | 0.6189 | 0.8575 | 0.8810 | 0.1900 | 0.1006 |
| `v30_stacked_ensemble` | 0.9255 | 0.8362 | 0.7340 | 0.4396 | 0.9054 | 0.7055 | 0.2942 | 0.1784 |
| `ai4amp` | 0.9461 | 0.8631 | 0.9147 | 0.6958 | 0.8436 | 0.9265 | 0.0942 | 0.0673 |
| `macrel` | 0.9379 | 0.8344 | 0.9335 | 0.7265 | 0.7604 | 0.9623 | 0.1255 | 0.0706 |

### Exact DeLong Tests (`v31_deep_teacher` vs Competitors)

- vs `ai4amp`: ΔAUC = `-0.0024`, 95% CI `[-0.0119, +0.0071]`, `p = 0.618`
- vs `macrel`: ΔAUC = `+0.0058`, 95% CI `[-0.0040, +0.0157]`, `p = 0.247`

## 2. GRAMPA Assayed Active vs. Assayed Inactive (`N = 3656`, `3246` active `<=31.6 µM` vs `410` inactive `>100 µM`)

| Model | ROC-AUC | PR-AUC | Acc @ 0.50 | MCC @ 0.50 | Sens | Spec | ECE-15 | Brier |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v31_deep_teacher` | 0.7283 | 0.9486 | 0.8528 | 0.2531 | 0.9187 | 0.3317 | 0.0923 | 0.1121 |
| `v31_cascade` | 0.7268 | 0.9507 | 0.8528 | 0.2531 | 0.9187 | 0.3317 | 0.0883 | 0.1117 |
| `v31_fast_onnx` | 0.7212 | 0.9503 | 0.8378 | 0.2084 | 0.9045 | 0.3098 | 0.0958 | 0.1171 |
| `v30_stacked_ensemble` | 0.7019 | 0.9435 | 0.8687 | 0.2071 | 0.9516 | 0.2122 | 0.0861 | 0.1081 |
| `ai4amp` | 0.7154 | 0.9488 | 0.8189 | 0.2257 | 0.8737 | 0.3854 | 0.1335 | 0.1403 |
| `macrel` | 0.7057 | 0.9371 | 0.7765 | 0.2373 | 0.8112 | 0.5024 | 0.2362 | 0.1680 |

### Exact DeLong Tests (`v31_deep_teacher` vs Competitors)

- vs `ai4amp`: ΔAUC = `+0.0129`, 95% CI `[-0.0077, +0.0334]`, `p = 0.219`
- vs `macrel`: ΔAUC = `+0.0226`, 95% CI `[-0.0029, +0.0482]`, `p = 0.0826`

## 3. Root-Cause Audit of the GRAMPA Specificity Bottleneck

- **265/410 (64.6%)** of GRAMPA assayed-inactive peptides are **cationic AMP-like analogs** (`net_charge >= +2`).
- False-positive assayed inactives (`p_v31_deep >= 0.50`) are biophysically indistinguishable on gross composition/amphipathicity from active AMPs:

| Group | N | Mean Len | Net Charge | K+R % | D+E % | Hydrophobic % | GRAVY | α-Helix μH | Mean `p_v31_deep` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Active (`y=1`) | 3246 | 19.0 | +4.27 | 28.4% | 1.8% | 44.8% | -0.25 | 1.14 | 0.881 |
| Inactive ALL (`y=0`) | 410 | 13.7 | +2.40 | 23.1% | 4.3% | 42.9% | -0.20 | 1.14 | 0.670 |
| Inactive FP (`p>=0.5`) | 274 | 14.3 | +3.21 | 28.2% | 2.5% | 44.1% | -0.23 | 1.28 | 0.877 |
| Inactive TN (`p<0.5`) | 136 | 12.6 | +0.78 | 13.0% | 8.1% | 40.6% | -0.13 | 0.85 | 0.253 |

### False-Positive Rate on Assayed Inactives (All vs. Cationic vs. Non-Cationic)

| Model | All Inactives FP% | Cationic (`chg >= +2`) FP% | Non-Cationic (`chg < +2`) FP% |
| :--- | ---: | ---: | ---: |
| `p_v31_deep` | 66.8% | 83.8% | 35.9% |
| `p_macrel` | 49.8% | 66.4% | 19.3% |
| `p_ai4amp` | 61.5% | 82.6% | 22.8% |

### Recommended Hard-Negative Strategy for v3.2

1. **Do not add GRAMPA assayed-inactives directly into training while keeping GRAMPA as your external test set** — that would leak the benchmark.
2. **Use a separate assayed-inactive source (e.g. DBAASP experimentally inactive peptides with MIC > 100 µM, MMseqs2-isolated at `<30%` ID from GRAMPA & `v3_test`)** OR split GRAMPA cluster-disjointly into train-hard-negatives vs held-out assayed-inactive test.
3. **Add cationic non-AMP decoys (charge-matched globular windows with `net_charge >= +2`)** from `train_full_unbalanced` alongside `tr_glob` so the classifier cannot rely solely on the `net_charge + amphipathicity` shortcut.
