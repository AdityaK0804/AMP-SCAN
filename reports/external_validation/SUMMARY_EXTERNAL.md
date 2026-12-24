# AMPscan v3 / v3.1 Independent External Validation

All external sequences were strictly filtered against `train.fasta`, `val.fasta`, and `test.fasta` using exact-sequence deduplication AND MMseqs2 `--min-seq-id 0.3 -c 0.8 --cov-mode 5 -s 7.5 -e 1.0`.

## A. AMPBenchmark (`BioGenies/NegativeDatasetsArchitectures`, Sidorczuk et al. 2022)

- Raw canonical test sequences: `6064` → Removed `497` (`156` exact + `341` >=30%-ID homologs) → Filtered **`N = 5567`** (`793` AMP / `4774` non-AMP, prevalence `14.2%`).

### Zero-Shot on Homology-Filtered AMPBenchmark Test

| Model | ROC-AUC | PR-AUC | Acc @ 0.50 | MCC @ 0.50 | Sens | Spec | ECE-15 | Brier |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v30_stacked_ensemble` | 0.9255 | 0.8362 | 0.7340 | 0.4396 | 0.9054 | 0.7055 | 0.2942 | 0.1784 |
| `v31_deep_teacher` | 0.9437 | 0.8663 | 0.8893 | 0.6426 | 0.8575 | 0.8946 | 0.1742 | 0.0888 |
| `v31_cascade` | 0.9423 | 0.8575 | 0.8897 | 0.6439 | 0.8588 | 0.8948 | 0.1750 | 0.0896 |
| `v31_fast_onnx` | 0.9357 | 0.8349 | 0.8777 | 0.6189 | 0.8575 | 0.8810 | 0.1900 | 0.1006 |

### Matched-Training Protocol (`v3_lgbm_497d` trained on `exemplary_train_dataset.fa` `n=9759`, evaluated on full `exemplary_test_dataset.fa` `n=6064`)

- ROC-AUC **0.9751** · PR-AUC **0.9494** · Acc **0.9401** · MCC **0.8249** · Sens `0.9157` · Spec `0.9463` · ECE-15 `0.0569` · Brier `0.0461`

## B. Experimentally Assayed Active vs. Assayed Inactive Peptides (GRAMPA Quantitative MIC)

- Raw canonical GRAMPA sequences: `5816` → Removed `2160` (`917` exact + `1243` >=30%-ID homologs) → Filtered **`N = 3656`** (`3246` active `<=31.6 µM` vs `410` assayed inactive `>100 µM`, prevalence `88.8%`).

| Model | ROC-AUC | PR-AUC | Acc @ 0.50 | MCC @ 0.50 | Sens | Spec | ECE-15 | Brier |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v30_stacked_ensemble` | 0.7019 | 0.9435 | 0.8687 | 0.2071 | 0.9516 | 0.2122 | 0.0861 | 0.1081 |
| `v31_deep_teacher` | 0.7283 | 0.9486 | 0.8528 | 0.2531 | 0.9187 | 0.3317 | 0.0923 | 0.1121 |
| `v31_cascade` | 0.7268 | 0.9507 | 0.8528 | 0.2531 | 0.9187 | 0.3317 | 0.0883 | 0.1117 |
| `v31_fast_onnx` | 0.7212 | 0.9503 | 0.8378 | 0.2084 | 0.9045 | 0.3098 | 0.0958 | 0.1171 |
