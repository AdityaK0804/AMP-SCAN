# AMPscan v3.1 — Distilled ONNX Fast Engine, Adaptive Cascade & Honest Globular Calibration

## 1. End-to-End CPU Throughput (4 vCPUs, Including Feature Extraction)

| Engine / Tool | Throughput (seq/s) | Relative Speed vs AMPlify | Relative Speed vs Macrel ONNX |
| :--- | ---: | ---: | ---: |
| **`AMPscan v3.1 Fast (C+OpenMP + Distilled ONNX)`** | **54,942.9** | **3,687×** | **8.32×** |
| **`AMPscan v3.1 Cascade (Live Meta ESM-2 routed 44.0%)`** | **87.5** | **5.9×** | — |
| `Macrel ONNX (101-tree RF, 22 features)` | 6,601.7 | 443× | 1.00× |
| `AMPlify (5× BiLSTM + Attention)` | 14.9 | 1.0× | 0.002× |

## 2. Clean Canonical Cohort 2b OOD (`N = 20,426`, Zero `X` Shortcut, Default `@0.50` Threshold)

| Model | ROC-AUC | PR-AUC | Acc @ 0.50 | MCC @ 0.50 | ECE-15 | Brier | Sens | Spec |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ampscan_v31_deep_teacher` | 0.9318 | 0.9400 | 0.8682 | 0.7339 | 0.0566 | 0.0982 | 0.8521 | 0.8815 |
| `ampscan_v31_cascade` | 0.9304 | 0.9377 | 0.8682 | 0.7339 | 0.0576 | 0.0990 | 0.8522 | 0.8814 |
| `ampscan_v31_fast_onnx` | 0.9263 | 0.9329 | 0.8575 | 0.7130 | 0.0699 | 0.1067 | 0.8534 | 0.8609 |
| `ai4amp` | 0.9045 | 0.9121 | 0.8420 | 0.6821 | 0.0546 | 0.1197 | 0.7632 | 0.9071 |
| `macrel` | 0.8998 | 0.9017 | 0.8222 | 0.6554 | 0.1058 | 0.1393 | 0.6623 | 0.9542 |
| `amplify` | 0.8991 | 0.9075 | 0.8216 | 0.6421 | 0.0867 | 0.1303 | 0.8277 | 0.8165 |
| `v1.1_rf_425d` | 0.8979 | 0.9044 | 0.6127 | 0.3588 | 0.3082 | 0.2644 | 0.9607 | 0.3256 |
| `v1.1_cnn` | 0.8660 | 0.8712 | 0.5795 | 0.3002 | 0.3336 | 0.2942 | 0.9564 | 0.2685 |

## 3. Untouched Strict v3 Homology Test (`n = 2,170` Intact Mature Peptides)

| Model | ROC-AUC | PR-AUC | Acc @ 0.50 | MCC @ 0.50 | ECE-15 | Brier |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ampscan_v31_fast_onnx` | 0.8670 | 0.8824 | 0.7645 | 0.5519 | 0.0832 | 0.1570 |
| `ampscan_v31_cascade` | 0.8793 | 0.8959 | 0.7816 | 0.5814 | 0.0797 | 0.1485 |
| `ampscan_v31_deep_teacher` | 0.8799 | 0.8955 | 0.7825 | 0.5833 | 0.0814 | 0.1485 |
