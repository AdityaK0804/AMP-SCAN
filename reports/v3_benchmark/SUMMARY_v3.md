# AMPscan v3 AI/ML Benchmark Summary

- **Meta ESM-2 Backbone**: `facebook/esm2_t12_35M_UR50D` (multi-layer fp32 mean+max pooling)
- **Splits**: `data/splits_v3/` (`train=11,842`, `val=2,190`, `test=2,170`, 0 leakage across all 3 pairs, `AUC(-len)=0.498`, `AUC(-starts_M)=0.500`, 0 `X` residues)

## 1. Strict v3 Homology Test (`n = 2,170`)

| Model | ROC-AUC | PR-AUC | Acc | Macro-F1 | MCC | ECE-15 | Brier |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v3_lgbm_485d` | 0.8705 | 0.8842 | 0.7747 | 0.7743 | 0.5510 | 0.0372 | 0.1475 |
| `v3_meta_esm2` | 0.8758 | 0.8801 | 0.7912 | 0.7911 | 0.5832 | 0.0350 | 0.1442 |
| `v3_bio_plus_esm2_lgbm` | 0.8935 | 0.9012 | 0.7991 | 0.7988 | 0.5996 | 0.0420 | 0.1343 |
| `v3_multiscale_cnn` | 0.8673 | 0.8766 | 0.7862 | 0.7856 | 0.5752 | 0.0313 | 0.1473 |
| `v3_stacked_ensemble` | 0.9024 | 0.9097 | 0.8120 | 0.8118 | 0.6252 | 0.0327 | 0.1272 |

## 2. Apples-to-Apples Clean Canonical Cohort 2b OOD (`N = 20426`, zero `X` shortcut)

| Model | ROC-AUC | PR-AUC | Acc | MCC | ECE-15 | Brier | Sens | Spec |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v3_stacked_ensemble` | 0.9140 | 0.9245 | 0.7596 | 0.5570 | 0.1751 | 0.1618 | 0.9105 | 0.6350 |
| `v3_bio_plus_esm2_lgbm` | 0.9113 | 0.9227 | 0.7589 | 0.5540 | 0.1698 | 0.1596 | 0.9056 | 0.6379 |
| `v3_lgbm_485d` | 0.9046 | 0.9106 | 0.7608 | 0.5578 | 0.1645 | 0.1607 | 0.9074 | 0.6399 |
| `v3_meta_esm2` | 0.8854 | 0.8899 | 0.7335 | 0.5064 | 0.1726 | 0.1787 | 0.8891 | 0.6051 |
| `v3_multiscale_cnn` | 0.8842 | 0.8919 | 0.7587 | 0.5419 | 0.1597 | 0.1695 | 0.8738 | 0.6637 |
| `ai4amp` | 0.9045 | 0.9121 | 0.8420 | 0.6821 | 0.0546 | 0.1197 | 0.7632 | 0.9071 |
| `macrel` | 0.8998 | 0.9017 | 0.8222 | 0.6554 | 0.1058 | 0.1393 | 0.6623 | 0.9542 |
| `amplify` | 0.8991 | 0.9075 | 0.8216 | 0.6421 | 0.0867 | 0.1303 | 0.8277 | 0.8165 |
| `v1.1_rf_425d` | 0.8979 | 0.9044 | 0.6127 | 0.3588 | 0.3082 | 0.2644 | 0.9607 | 0.3256 |
| `v1.1_cnn` | 0.8660 | 0.8712 | 0.5795 | 0.3002 | 0.3336 | 0.2942 | 0.9564 | 0.2685 |

## 3. Multi-Task Potency Regression (GRAMPA `log10 MIC µM`, Homology-Isolated Test)

| Target | N_test | Pearson r | Spearman ρ | R² | RMSE | MAE |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `min_log10_mic` | 1883 | 0.4381 | 0.4076 | 0.1743 | 0.7936 | 0.6115 |
| `log10_mic_e_coli` | 1480 | 0.4878 | 0.4442 | 0.2362 | 0.6741 | 0.5482 |
| `log10_mic_s_aureus` | 1394 | 0.3939 | 0.2983 | 0.0629 | 0.7144 | 0.5977 |
| `log10_mic_p_aeruginosa` | 723 | 0.4872 | 0.4375 | 0.0924 | 0.6636 | 0.5510 |
| `log10_mic_c_albicans` | 609 | 0.1778 | 0.1591 | 0.0303 | 0.7317 | 0.6148 |

## 4. Multi-Task Safety / Toxicity Classification (CHAMP, Homology-Isolated Test)

| Endpoint | N_test | ROC-AUC | PR-AUC | Acc | MCC | ECE-15 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `hemolysis` | 1724 | 0.7119 | 0.6122 | 0.6613 | 0.2957 | 0.0413 |
| `cytotoxicity` | 716 | 0.7954 | 0.9056 | 0.7905 | 0.3407 | 0.0705 |
| `combined_toxicity` | 2237 | 0.7696 | 0.7622 | 0.6938 | 0.3932 | 0.0572 |
