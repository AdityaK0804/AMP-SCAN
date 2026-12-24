# AMPscan v3.1 — Distilled ONNX Fast Engine, Adaptive Cascade & Honest Globular Calibration

## 1. CPU Throughput (AMPscan Measured on 4 vCPUs; Competitor Figures Carried Over from v1.1 Run)

| Engine / Tool | Throughput (seq/s) | Relative Speed vs AMPlify (CPU) | Relative Speed vs Macrel ONNX |
| :--- | ---: | ---: | ---: |
| **`OpenMP C 497-D Feature Kernel (features only)`** | **165,471.1** | — | — |
| **`AMPscan v3.1 Fast (C+OpenMP + Distilled ONNX)`** | **11,042.5** | **741×** | **1.67×** |
| **`AMPscan v3.1 Cascade (Live Meta ESM-2 routed 43.3%)`** | **1,160.8** | **77.9×** | — |
| `Macrel ONNX (101-tree RF, 22 features, v1.1 ref)` | 6,601.7 | 443× | 1.00× |
| `AMPlify (5× BiLSTM + Attention, CPU-only v1.1 ref)` | 14.9 | 1.0× | 0.002× |

## 2. Cohort 2b In-House OOD Benchmark (`N = 20426`, prevalence `45.2%`, zero `X`, `@0.50`)

| Model | ROC-AUC | PR-AUC | Acc @ 0.50 | MCC @ 0.50 | ECE-15 | Brier | Sens | Spec |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ampscan_v31_deep_teacher` | 0.9309 | 0.9398 | 0.8692 | 0.7357 | 0.0608 | 0.0987 | 0.8468 | 0.8877 |
| `ampscan_v31_cascade` | 0.9295 | 0.9371 | 0.8689 | 0.7352 | 0.0603 | 0.1001 | 0.8483 | 0.8860 |
| `ampscan_v31_fast_onnx` | 0.9254 | 0.9320 | 0.8496 | 0.6988 | 0.0850 | 0.1119 | 0.8624 | 0.8390 |
| `ai4amp` | 0.9045 | 0.9121 | 0.8420 | 0.6821 | 0.0546 | 0.1197 | 0.7632 | 0.9071 |
| `macrel` | 0.8998 | 0.9017 | 0.8222 | 0.6554 | 0.1058 | 0.1393 | 0.6623 | 0.9542 |
| `amplify` | 0.8991 | 0.9075 | 0.8216 | 0.6421 | 0.0867 | 0.1303 | 0.8277 | 0.8165 |
| `v1.1_rf_425d` | 0.8979 | 0.9044 | 0.6127 | 0.3588 | 0.3082 | 0.2644 | 0.9607 | 0.3256 |
| `v1.1_cnn` | 0.8660 | 0.8712 | 0.5795 | 0.3002 | 0.3336 | 0.2942 | 0.9564 | 0.2685 |

## 3. Untouched Strict v3 Homology Test (`n = 2,170` Intact Mature Peptides)

| Model | ROC-AUC | PR-AUC | Acc @ 0.50 | MCC @ 0.50 | ECE-15 | Brier | Sens | Spec |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ampscan_v31_fast_onnx` | 0.8722 | 0.8844 | 0.7718 | 0.5653 | 0.0755 | 0.1524 | 0.6345 | 0.9091 |
| `ampscan_v31_cascade` | 0.8929 | 0.9024 | 0.7883 | 0.5943 | 0.0730 | 0.1406 | 0.6676 | 0.9091 |
| `ampscan_v31_deep_teacher` | 0.8928 | 0.9029 | 0.7879 | 0.5935 | 0.0725 | 0.1407 | 0.6667 | 0.9091 |
