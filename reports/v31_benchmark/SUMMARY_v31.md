# AMPscan v3.1 — Distilled ONNX Fast Engine, Adaptive Cascade & Honest Globular Calibration

## 1. CPU Throughput (AMPscan Measured on 4 vCPUs; Competitor Figures Carried Over from v1.1 Run)

| Engine / Tool | Throughput (seq/s) | Relative Speed vs AMPlify (CPU) | Relative Speed vs Macrel ONNX |
| :--- | ---: | ---: | ---: |
| **`OpenMP C 497-D Feature Kernel (features only)`** | **304,209.4** | — | — |
| **`AMPscan v3.1 Fast (C+OpenMP + Distilled ONNX)`** | **76,257.0** | **5,118×** | **11.55×** |
| **`AMPscan v3.1 Cascade (Live Meta ESM-2 routed 42.6%)`** | **116.6** | **7.8×** | — |
| `Macrel ONNX (101-tree RF, 22 features, v1.1 ref)` | 6,601.7 | 443× | 1.00× |
| `AMPlify (5× BiLSTM + Attention, CPU-only v1.1 ref)` | 14.9 | 1.0× | 0.002× |

## 2. Cohort 2b In-House OOD Benchmark (`N = 20426`, prevalence `45.2%`, zero `X`, `@0.50`)

| Model | ROC-AUC | PR-AUC | Acc @ 0.50 | MCC @ 0.50 | ECE-15 | Brier | Sens | Spec |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ampscan_v31_deep_teacher` | 0.9305 | 0.9388 | 0.8592 | 0.7172 | 0.0719 | 0.1032 | 0.8627 | 0.8564 |
| `ampscan_v31_cascade` | 0.9295 | 0.9363 | 0.8594 | 0.7175 | 0.0713 | 0.1041 | 0.8630 | 0.8564 |
| `ampscan_v31_fast_onnx` | 0.9250 | 0.9312 | 0.8469 | 0.6941 | 0.0837 | 0.1122 | 0.8646 | 0.8324 |
| `ai4amp` | 0.9045 | 0.9121 | 0.8420 | 0.6821 | 0.0546 | 0.1197 | 0.7632 | 0.9071 |
| `macrel` | 0.8998 | 0.9017 | 0.8222 | 0.6554 | 0.1058 | 0.1393 | 0.6623 | 0.9542 |
| `amplify` | 0.8991 | 0.9075 | 0.8216 | 0.6421 | 0.0867 | 0.1303 | 0.8277 | 0.8165 |
| `v1.1_rf_425d` | 0.8979 | 0.9044 | 0.6127 | 0.3588 | 0.3082 | 0.2644 | 0.9607 | 0.3256 |
| `v1.1_cnn` | 0.8660 | 0.8712 | 0.5795 | 0.3002 | 0.3336 | 0.2942 | 0.9564 | 0.2685 |

## 3. Untouched Strict v3 Homology Test (`n = 2,170` Intact Mature Peptides)

| Model | ROC-AUC | PR-AUC | Acc @ 0.50 | MCC @ 0.50 | ECE-15 | Brier | Sens | Spec |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ampscan_v31_fast_onnx` | 0.8632 | 0.8787 | 0.7636 | 0.5424 | 0.0687 | 0.1566 | 0.6461 | 0.8811 |
| `ampscan_v31_cascade` | 0.8753 | 0.8920 | 0.7811 | 0.5759 | 0.0723 | 0.1495 | 0.6728 | 0.8894 |
| `ampscan_v31_deep_teacher` | 0.8741 | 0.8905 | 0.7811 | 0.5759 | 0.0750 | 0.1498 | 0.6728 | 0.8894 |
