# DRAMP 4.0 Patent-Exclusion Ablation Study

- Full v3 train: `11842` (`3149` patent positives = `53.2%` of positives).
- No-patent train: `5544` (`2772` non-patent positives, rebalanced 1:1 with non-AMPs).

## ROC-AUC Comparison (Full v3 vs. Patent-Excluded Training)

| Evaluation Set | Full v3 (`bio+esm2`) | No-Patent (`bio+esm2`) | Δ AUC | Full v3 (`stacked`) | No-Patent (`3-model stack`) | Δ AUC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full `v3_test` (`n=2,170`) | 0.8928 | 0.8538 | -0.0390 | 0.8975 | 0.8611 | -0.0364 |
| Non-patent `v3_test` (`n=1625`) | 0.8736 | 0.8688 | -0.0048 | 0.8802 | 0.8749 | -0.0053 |
| Cohort 2b (`N=20,426`) | 0.9118 | 0.9194 | +0.0076 | 0.9110 | 0.9247 | +0.0137 |
