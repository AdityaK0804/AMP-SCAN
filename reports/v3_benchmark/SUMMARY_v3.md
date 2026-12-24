# AMPscan v3 AI/ML Benchmark Summary

- **Meta ESM-2 Backbone**: `facebook/esm2_t12_35M_UR50D` (multi-layer fp32 mean+max pooling)
- **Validation / Calibration Split**: cluster-disjoint `val_fit=1095`, `val_cal=1095` (`overlap_ids=0`, `overlap_clusters=0`)
- **Splits**: `data/splits_v3/` (`train=11,842`, `val=2,190`, `test=2,170`, 0 leakage across all 3 pairs, `AUC(-len)=0.498`, `AUC(-starts_M)=0.500`, 0 `X` residues)

## 1. Strict v3 Homology Test (`n = 2,170`)

| Model | ROC-AUC | PR-AUC | Acc | Macro-F1 | MCC | ECE-15 | Brier | Sens | Spec |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v3_lgbm_497d` | 0.8748 | 0.8879 | 0.7779 | 0.7773 | 0.5584 | 0.0338 | 0.1448 | 0.7290 | 0.8267 |
| `v3_meta_esm2` | 0.8758 | 0.8801 | 0.7926 | 0.7924 | 0.5864 | 0.0317 | 0.1440 | 0.7613 | 0.8240 |
| `v3_bio_plus_esm2_lgbm` | 0.8928 | 0.9002 | 0.8046 | 0.8041 | 0.6124 | 0.0312 | 0.1344 | 0.7539 | 0.8553 |
| `v3_multiscale_cnn` | 0.8632 | 0.8714 | 0.7719 | 0.7707 | 0.5497 | 0.0420 | 0.1512 | 0.6986 | 0.8452 |
| `v3_stacked_ensemble` | 0.8975 | 0.9055 | 0.8120 | 0.8119 | 0.6244 | 0.0413 | 0.1321 | 0.7935 | 0.8304 |

## 2. Cohort 2b In-House OOD Benchmark (`N = 20426`, prevalence `45.2%`, zero `X`)

| Model | ROC-AUC | PR-AUC | Acc | MCC | ECE-15 | Brier | Sens | Spec |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v3_stacked_ensemble` | 0.9110 | 0.9217 | 0.7480 | 0.5394 | 0.1824 | 0.1704 | 0.9124 | 0.6122 |
| `v3_bio_plus_esm2_lgbm` | 0.9118 | 0.9227 | 0.7691 | 0.5684 | 0.1583 | 0.1527 | 0.9004 | 0.6607 |
| `v3_lgbm_497d` | 0.9051 | 0.9110 | 0.7739 | 0.5767 | 0.1492 | 0.1527 | 0.9016 | 0.6685 |
| `v3_meta_esm2` | 0.8854 | 0.8899 | 0.7364 | 0.5102 | 0.1668 | 0.1754 | 0.8870 | 0.6122 |
| `v3_multiscale_cnn` | 0.8837 | 0.8891 | 0.7631 | 0.5479 | 0.1541 | 0.1668 | 0.8693 | 0.6755 |
| `ai4amp` | 0.9045 | 0.9121 | 0.8420 | 0.6821 | 0.0546 | 0.1197 | 0.7632 | 0.9071 |
| `macrel` | 0.8998 | 0.9017 | 0.8222 | 0.6554 | 0.1058 | 0.1393 | 0.6623 | 0.9542 |
| `amplify` | 0.8991 | 0.9075 | 0.8216 | 0.6421 | 0.0867 | 0.1303 | 0.8277 | 0.8165 |
| `v1.1_rf_425d` | 0.8979 | 0.9044 | 0.6127 | 0.3588 | 0.3082 | 0.2644 | 0.9607 | 0.3256 |
| `v1.1_cnn` | 0.8660 | 0.8712 | 0.5795 | 0.3002 | 0.3336 | 0.2942 | 0.9564 | 0.2685 |

## 3. Multi-Task Potency Regression (GRAMPA `log10 MIC µM`, Homology-Isolated Test)

| Target | N_test | Pearson r | Spearman ρ | R² | RMSE | MAE |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `min_log10_mic` | 1883 | 0.4381 | 0.4076 | 0.1743 | 0.7936 | 0.6115 |
| `log10_mic_e_coli` | 1480 | 0.4925 | 0.4486 | 0.2412 | 0.6719 | 0.5460 |
| `log10_mic_s_aureus` | 1394 | 0.3939 | 0.2983 | 0.0629 | 0.7144 | 0.5977 |
| `log10_mic_p_aeruginosa` | 723 | 0.4872 | 0.4375 | 0.0924 | 0.6636 | 0.5510 |
| `log10_mic_c_albicans` | 609 | 0.1778 | 0.1591 | 0.0303 | 0.7317 | 0.6148 |

## 4. Multi-Task Safety / Toxicity Classification (CHAMP, Homology-Isolated Test)

| Endpoint | N_test | ROC-AUC | PR-AUC | Acc | MCC | ECE-15 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `hemolysis` | 1724 | 0.7119 | 0.6122 | 0.6613 | 0.2957 | 0.0413 |
| `cytotoxicity` | 716 | 0.7918 | 0.9048 | 0.7891 | 0.3372 | 0.0698 |
| `combined_toxicity` | 2237 | 0.7696 | 0.7622 | 0.6938 | 0.3932 | 0.0572 |
