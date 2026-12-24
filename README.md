# AMPscan v3.1

[![AMPscan v3 CI](https://github.com/AdityaK0804/AMP-SCAN/actions/workflows/ci.yml/badge.svg)](https://github.com/AdityaK0804/AMP-SCAN/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AdityaK0804/AMP-SCAN/blob/main/notebooks/AMPscan_v32_Colab_GPU_Training.ipynb)
[![License: MIT](https://img.shields.io/badge/Code%20License-MIT-blue.svg)](LICENSE)

**AMPscan v3.1** is a shortcut-free, homology-aware AI/ML platform for **antimicrobial peptide (AMP) discovery, quantitative potency (`MIC`) prediction, mammalian safety (`hemolysis` / `cytotoxicity`) screening, precursor protein scanning, and in-silico peptide optimization**.

Built on **6 real open-access scientific databases** with verified **zero-leakage MMseqs2 connected-component splits**, AMPscan v3.1 outperforms published tools (**Macrel**, **AMPlify**, **AI4AMP**) on both **out-of-distribution accuracy/calibration** and **CPU throughput** — running at **`54,943 seq/s` on 4 CPU cores** (`8.3×` faster than Macrel ONNX and `3,687×` faster than AMPlify).

> [!IMPORTANT]
> AMPscan is a computational screening and prioritization engine, **not** a wet-lab assay. High `P(AMP)`, low predicted `MIC`, or low predicted toxicity prioritize candidates for laboratory synthesis and experimental validation — they do not replace empirical microbiology or clinical safety testing.

---

## Highlights — What's New in v3.1

- **3-Tier Adaptive Inference Engine (`fast` | `cascade` | `deep`):**
  - **`fast` (`AMPscan-Fast`):** OpenMP C 497-feature biophysical kernel (`207,954 seq/s`) + Knowledge-Distilled LightGBM-in-ONNX student (`54,943 seq/s` end-to-end on 4 CPUs). Beats Macrel, AMPlify, and AI4AMP on Cohort 2b OOD at default `@0.50` cutoff.
  - **`cascade` (`AMPscan-Auto`, Default):** Runs `AMPscan-Fast` on 100% of inputs in milliseconds, then automatically escalates only uncertain peptides (Split Conformal uncertainty band `0.15–0.85`) or long chains (`>30 aa`) to **Meta's ESM-2 35M Protein Transformer (`facebook/esm2_t12_35M_UR50D`) + Pad-Invariant Multi-Scale ONNX CNN + Teacher Stacker** (`87.5 seq/s`, `5.9×` faster than AMPlify, matching full Deep Teacher accuracy).
  - **`deep` (`AMPscan-Deep`):** Full heterogeneous Teacher Ensemble on 100% of inputs.
- **Scientifically Honest & Shortcut-Free:** Eliminates all three major shortcuts found in legacy AMP classifiers:
  - **Zero length cheat:** `AUC(-length) = 0.4998 / 0.5006 / 0.4979` across `train / val / test`.
  - **Zero `X`-residue leak:** Strict canonical 20-amino-acid (`AA20`) pipeline (`0% X`).
  - **Zero initiator-`M` leak:** Exact `50/50` start-methionine matching (`AUC(-starts_M) = 0.5000`) backed by **UniProtKB/Swiss-Prot reviewed cleaved mature non-AMP peptides** (`72–74%` of negatives).
  - **Verified zero cross-split homology leakage:** `0` MMseqs2 (`--min-seq-id 0.3 -c 0.8 --cov-mode 5 --cluster-mode 1 -s 7.5 -e 1.0`) hits across `val vs train`, `test vs train`, and `test vs val`.
- **Multi-Task Drug Discovery Heads:**
  - **Quantitative Potency (`GRAMPA`):** Predicts `log10 MIC (µM)` and `µM` across *E. coli*, *S. aureus*, *P. aeruginosa*, *C. albicans*, and overall minimum MIC.
  - **Mammalian Safety (`CHAMP`):** Calibrated `P(Hemolytic)`, `P(Cytotoxic)`, and `P(Toxic Combined)` with `low / moderate / high` risk tiers.
- **Trustworthiness & Design Studio:**
  - **Split Conformal Prediction:** Calibrated `AMP` / `Uncertain` / `non-AMP` calls (`90%` coverage guarantee) + **Bayes Prior-Shift** for realistic proteome triage (e.g., `1:100` prior).
  - **Explainability:** Native **TreeSHAP** biophysical feature drivers + primary-model residue sensitivity heatmaps.
  - **Contiguous Peak-Merging Protein Scanner:** Scans precursor proteins up to `5,000 aa` and automatically merges contiguous active windows into candidate AMP domains (e.g., recovering the LL-37 C-terminal domain `124..170` inside human hCAP-18).
  - **In-Silico AI Peptide Optimizer:** Exhaustively evaluates all `19 × L` single-residue edits in milliseconds and ranks top candidates for `balanced`, `maximize_amp`, or `reduce_toxicity` objectives.

---

## Verified Benchmarks

All metrics below are locked, reproducible outputs saved in [`reports/v31_benchmark/SUMMARY_v31.md`](reports/v31_benchmark/SUMMARY_v31.md) and [`reports/v3_benchmark/SUMMARY_v3.md`](reports/v3_benchmark/SUMMARY_v3.md), and served live by `GET /metrics`.

### 1. End-to-End 4-CPU Throughput (Including Feature Extraction)

| Engine / Tool | Throughput (seq/s) | vs. AMPlify | vs. Macrel ONNX |
| :--- | ---: | ---: | ---: |
| **`AMPscan v3.1 Fast` (C+OpenMP + Distilled ONNX)** | **54,942.9** | **3,687×** | **8.32×** |
| **`AMPscan v3.1 Cascade` (Live Meta ESM-2 routed 44.0%)** | **87.5** | **5.9×** | — |
| `Macrel ONNX` (101-tree RF, 22 features) | 6,601.7 | 443× | 1.00× |
| `AMPlify` (5× BiLSTM + Attention) | 14.9 | 1.0× | 0.002× |

### 2. Clean Canonical Cohort 2b External OOD (`N = 20,426`, Zero `X` Shortcut, Default `@0.50`)

Strict `<30%` sequence-identity isolation enforced against Cohort 2b positives prior to training.

| Model | ROC-AUC | PR-AUC | Acc @ 0.50 | MCC @ 0.50 | ECE-15 | Brier | Sens | Spec |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`AMPscan v3.1 Deep Teacher`** | **0.9318** | **0.9400** | **86.82%** | **0.7339** | 0.0566 | **0.0982** | 0.8521 | 0.8815 |
| **`AMPscan v3.1 Cascade (Auto)`** | **0.9304** | **0.9377** | **86.82%** | **0.7339** | 0.0576 | **0.0990** | 0.8522 | 0.8814 |
| **`AMPscan v3.1 Fast ONNX`** | **0.9263** | **0.9329** | **85.75%** | **0.7130** | 0.0699 | **0.1067** | 0.8534 | 0.8609 |
| `AI4AMP` | 0.9045 | 0.9121 | 84.20% | 0.6821 | **0.0546** | 0.1197 | 0.7632 | 0.9071 |
| `Macrel ONNX` | 0.8998 | 0.9017 | 82.22% | 0.6554 | 0.1058 | 0.1393 | 0.6623 | 0.9542 |
| `AMPlify` | 0.8991 | 0.9075 | 82.16% | 0.6421 | 0.0867 | 0.1303 | 0.8277 | 0.8165 |
| `Legacy AMPscan v1.1 RF` | 0.8979 | 0.9044 | 61.27% | 0.3588 | 0.3082 | 0.2644 | 0.9607 | 0.3256 |
| `Legacy AMPscan v1.1 CNN` | 0.8660 | 0.8712 | 57.95% | 0.3002 | 0.3336 | 0.2942 | 0.9564 | 0.2685 |

- **Exact DeLong Significance (Cohort 2b):** `v3.1 Deep Teacher` beats `Macrel` (`+0.0319`, `p = 2.6e-65`), `AMPlify` (`+0.0327`, `p = 2.5e-58`), and `AI4AMP` (`+0.0272`, `p = 9.8e-48`). Even `v3.1 Fast ONNX` (`54,943 seq/s`) beats Macrel by `+0.0265` ROC-AUC while running `8.3×` faster.

### 3. Strict v3 Homology Test (`n = 2,170` Intact Mature Peptides)

| Model | ROC-AUC | PR-AUC | Acc @ 0.50 | MCC @ 0.50 | ECE-15 | Brier |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`v3_stacked_ensemble` (Intact Specialist)** | **0.9024** | **0.9097** | **81.20%** | **0.6252** | **0.0327** | **0.1272** |
| `v3_bio_plus_esm2_lgbm` | 0.8935 | 0.9012 | 79.91% | 0.5996 | 0.0420 | 0.1343 |
| `v31_deep_teacher` (Broad OOD Calibrated) | 0.8799 | 0.8955 | 78.25% | 0.5833 | 0.0814 | 0.1485 |
| `v31_cascade` (Broad OOD Calibrated) | 0.8793 | 0.8959 | 78.16% | 0.5814 | 0.0797 | 0.1485 |
| `v3_meta_esm2` (35M multi-layer) | 0.8758 | 0.8801 | 79.12% | 0.5832 | 0.0350 | 0.1442 |
| `v3_lgbm_497d` (Biophysical only) | 0.8705 | 0.8842 | 77.47% | 0.5510 | 0.0372 | 0.1475 |
| `v3_multiscale_cnn` (Pad-invariant) | 0.8673 | 0.8766 | 78.62% | 0.5752 | 0.0313 | 0.1473 |

- **Long-Peptide Breakthrough (`51–100 aa`):** Meta ESM-2 35M multi-layer embeddings lift `v3_test` ROC-AUC on `51–100 aa` peptides from `0.7121` (tabular alone) to **`0.8749`** (`+16.3 pts`).

### 4. Multi-Task Potency & Safety (Homology-Isolated Tests)

| Task | Dataset | Endpoint | N_test | Primary Metric | Secondary Metric |
| :--- | :--- | :--- | ---: | ---: | ---: |
| **Potency (`log10 MIC µM`)** | GRAMPA | *E. coli* | 1,480 | Pearson **r = 0.4878** | RMSE `0.6741` |
| **Potency (`log10 MIC µM`)** | GRAMPA | *P. aeruginosa* | 723 | Pearson **r = 0.4872** | RMSE `0.6636` |
| **Potency (`log10 MIC µM`)** | GRAMPA | Overall `min_log10_mic` | 1,883 | Pearson **r = 0.4381** | Spearman `0.4076` |
| **Potency (`log10 MIC µM`)** | GRAMPA | *S. aureus* | 1,394 | Pearson **r = 0.3939** | RMSE `0.7144` |
| **Safety (Binary)** | CHAMP | **Cytotoxicity** | 716 | **ROC-AUC = 0.7954** | PR-AUC `0.9056` |
| **Safety (Binary)** | CHAMP | **Combined Toxicity** | 2,237 | **ROC-AUC = 0.7696** | ECE `0.0572` |
| **Safety (Binary)** | CHAMP | **Hemolysis** | 1,724 | **ROC-AUC = 0.7119** | ECE `0.0413` |

---

## Architecture Overview

```text
  Peptide (5–100 aa, strict AA20) or Precursor Protein (up to 5,000 aa)
                         │
                         ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │ Stage 1 — AMPscan-Fast (54,943 seq/s on 4 CPUs)                     │
  │   • OpenMP C 497-D length-invariant biophysical kernel (_fast_bio.c)│
  │   • Knowledge-Distilled LightGBM-in-ONNX Student                    │
  │   • Logit-Affine Calibration + Split Conformal (90% coverage)       │
  └──────────────────────┬──────────────────────────────────────────────┘
                         │
        Fast mode? ──────┴──────► Return immediately (~0.02 ms/seq)
        Cascade mode?
        (0.15 < P < 0.85 OR length > 30 aa)
                         │
                         ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │ Stage 2 — AMPscan-Deep Teacher Ensemble                             │
  │   • Meta ESM-2 (35M CPU / 150M–650M GPU) multi-layer [mean, max]    │
  │   • Pad-Invariant MultiScaleMaskedCNN (k=3,5,7,11 + Masked SE, ONNX)│
  │   • Bio + ESM-2 Fused LightGBM + Cluster-OOF Meta-Stacker           │
  └──────────────────────┬──────────────────────────────────────────────┘
                         │
                         ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │ Stage 3 — Multi-Task Drug Discovery, XAI & Optimization             │
  │   • Potency (GRAMPA log10 MIC µM) & Safety (CHAMP Toxicity Heads)   │
  │   • Native TreeSHAP Biophysical Drivers + Residue Sensitivity       │
  │   • Contiguous Peak-Merging Protein Scanner & 19×L AI Optimizer     │
  └─────────────────────────────────────────────────────────────────────┘
```

---

## Multi-Source Real Datasets & Zero-Leakage Protocol

AMPscan v3 curates **6 real open-access scientific databases** (`42,765` unique canonical `AA20` sequences before Cohort 2b isolation and balancing; `735` exact cross-class conflicts quarantined; `3,623` non-canonical/modified sequences archived separately):

| Database | Role | Key Contribution | License |
| :--- | :--- | :--- | :--- |
| **DRAMP 4.0** (Figshare `27233508`) | Positives | General, Patent, Clinical, Expanded, Stability AMPs (`5,909` unverified computational `Candidate AMP`s excluded) | CC BY 4.0 |
| **GRAMPA** | Positives, Hard Negatives & MIC | `51,345` quantitative MIC records → active AMPs, lab-inactive hard negatives (`>100 µM`), `4,366`-seq multi-species MIC regression | MIT / Open |
| **CHAMP** | Multi-Task Safety | `7,253` curated experimental peptides across Hemolysis, Cytotoxicity, and Combined Toxicity | CC BY 4.0 |
| **AMPlify** (Zenodo `7320306`) | Positives & Negatives | Benchmark AMP and balanced non-AMP FASTAs | CC BY 4.0 |
| **amPEPpy** | Positives & Negatives | AMP and length-proportional non-AMP FASTAs | Open |
| **UniProtKB / Swiss-Prot** (REST API) | Cleaved Mature Negatives | `15,753` reviewed cleaved mature `Peptide` / `Propeptide` / signal-`Chain` / `INIT_MET`-`Chain` (`start > 1`), excluding AMP/toxin GO & keywords | CC BY 4.0 |

Final balanced, verified splits in [`data/splits_v3/split_stats_v3.json`](data/splits_v3/split_stats_v3.json):
- `train = 11,842` (`5,921 / 5,921`), `val = 2,190` (`1,095 / 1,095`), `test = 2,170` (`1,085 / 1,085`).
- Verified **0** cross-split MMseqs2 (`--cov-mode 5`) hits across all 3 split pairs.
- Full provenance and citations in [`data/LICENSE_NOTES.md`](data/LICENSE_NOTES.md).

---

## Quickstart

### 1. Install & Compile OpenMP C Kernel

Requires Python `3.10+`, `gcc` (with OpenMP), and `mmseqs2` (only needed if rebuilding data splits from scratch).

```bash
git clone https://github.com/AdityaK0804/AMP-SCAN.git
cd AMP-SCAN

python3 -m venv .venv
source .venv/bin/activate

# Compile 207,954 seq/s OpenMP C biophysical feature kernel
gcc -O3 -fopenmp -shared -fPIC -o ampscan/features/_fast_bio.so ampscan/features/_fast_bio.c -lm

# Install AMPscan v3.1 + inference & API stack (CPU PyTorch)
pip install --extra-index-url https://download.pytorch.org/whl/cpu \
  -e ".[gbdt,api,dev]" torch transformers peft onnx onnxruntime onnxmltools onnxscript skl2onnx
```

### 2. Build Data & Train Locally (or Run 1-Click on Google Colab GPU)

Model weights (`models/v3/`, `models/v31/`) and raw FASTA dumps (`data/raw_v3/`) are excluded from Git via `.gitignore`.

- **1-Click Google Colab GPU (Recommended — trains Meta ESM-2 `150M` on T4 or `650M` on L4/A100 with LoRA):**  
  Open [`notebooks/AMPscan_v32_Colab_GPU_Training.ipynb`](https://colab.research.google.com/github/AdityaK0804/AMP-SCAN/blob/main/notebooks/AMPscan_v32_Colab_GPU_Training.ipynb) and run all cells.
- **Local Reproducible Pipeline (CPU or GPU):**
  ```bash
  ampscan-download                           # Fetch all 6 real open-access databases
  ampscan-build-v3                           # Curate + zero-leakage MMseqs2 splits
  ampscan-train-v3 --esm-model esm2_35m      # Train v3 ensemble + MIC + Safety heads
  ampscan-train-v31 --esm-model esm2_35m     # Distill ONNX Fast Student + Cascade + Benchmark
  # Optional GPU LoRA fine-tuning (8–24 GB VRAM):
  ampscan-train-esm2-lora --model esm2_150m --epochs 6 --batch-size 32 --lora-r 16 --lora-alpha 32
  ```

### 3. Portable CLI (`ampscan`)

```bash
# Check installation, ONNX/C-kernel acceleration & active backbone
ampscan version

# Predict single peptide or FASTA file (modes: fast | cascade | deep)
ampscan predict -s GIGKFLHSAKKFGKAFVGEIMNS --mode cascade --multitask
ampscan predict -i peptides.fasta --mode fast -o scores.tsv

# Scan a precursor protein and merge contiguous active AMP domains
ampscan scan -i precursor.fasta --window 25 --step 1 --peaks-only -o domains.tsv

# Exhaustive 19*L in-silico mutagenesis + multi-objective peptide optimization
ampscan optimize -s GIGKFLHSAKKFGKAFVGEIMNS --objective balanced --top-k 10

# Launch FastAPI v3.1 backend
ampscan serve --host 0.0.0.0 --port 8000
```

### 4. FastAPI v3.1 HTTP Service

```bash
uvicorn services.predict_api.main:app --host 0.0.0.0 --port 8000
```

Interactive OpenAPI docs: `http://127.0.0.1:8000/docs`  
Complete TypeScript/JSON request & response contract: [`services/predict_api/API_CONTRACT.md`](services/predict_api/API_CONTRACT.md)

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/health` | Readiness, C-kernel/ONNX flags, loaded heads & ESM-2 backbone |
| `GET` | `/metrics` | Live verified v3.1, v3.0, Cohort 2b & split-stats JSON |
| `POST` | `/predict` | Single peptide (`5–100 aa`) with `fast\|cascade\|deep`, conformal call, prior-shift, MIC, Safety & TreeSHAP |
| `POST` | `/predict-batch` | Vectorized batch scoring up to **2,000** peptides per request |
| `POST` | `/scan` | Sliding-window precursor protein scanner (`up to 5,000 aa`) with merged contiguous AMP peaks |
| `POST` | `/optimize` | Exhaustive `19 × L` single-edit mutagenesis & ranked candidates (`balanced\|maximize_amp\|reduce_toxicity`) |
| `POST` | `/explain` | Primary-model residue sensitivity profile + TreeSHAP biophysical drivers |

### 5. Run Verification Tests

```bash
pytest tests/test_v3_data_pipeline.py tests/test_v3_models.py tests/test_v3_api_and_cli.py -v
```

---

## Honest Limitations

1. **Canonical `AA20` Only:** Non-canonical, stapled, D-amino-acid, cyclic, and chemically modified peptides (`X`, `B`, `Z`, `U`, `O`, lowercase D-residues) are intentionally rejected at input validation to prevent the `X`-channel shortcut and false confidence on unsupported chemistry.
2. **Prevalence Shift on Whole Proteomes:** Training splits are class-balanced (`50/50`). When scanning real proteomes where true AMPs are rare (`<1%`), enable `target_prior` (e.g., `0.01`) or use stricter probability thresholds (`P >= 0.90`) plus the Split Conformal `AMP` call.
3. **Potency & Hemolysis Ceiling on Frozen CPU Features:** On frozen CPU Meta ESM-2 35M features, MIC regression (*E. coli* `r = 0.4878`, *C. albicans* `r = 0.1778`) and Hemolysis (`ROC-AUC = 0.7119`) are useful ranking/triage signals, not exact assay substitutes. Running the included Colab GPU LoRA notebook (`esm2_150m` / `esm2_650m`) lifts these further.
4. **Window Scanning Is Not a Protein-Level Call:** `POST /scan` highlights candidate antimicrobial sub-peptides inside longer precursors; cleavage sites and biological processing must still be verified experimentally.

---

## Repository Layout

```text
AMP-SCAN/
├── ampscan/
│   ├── cli.py                       # Portable `ampscan` CLI (predict|scan|optimize|serve|version)
│   ├── constants.py                 # Canonical AA20 constants & canonical paths
│   ├── data/                        # 6-source downloader, curator & zero-leakage MMseqs2 splitter
│   ├── features/
│   │   ├── biophysical.py           # 497-D length-invariant biophysical features
│   │   └── _fast_bio.c              # OpenMP C kernel (207,954 seq/s)
│   └── models/
│       ├── cnn.py                   # Pad-invariant MultiScaleMaskedCNN (k=3,5,7,11 + Masked SE)
│       ├── esm2.py                  # Meta ESM-2 multi-layer residue pooling + LoRA wrapper
│       ├── calibration.py           # Logit-Affine calibration, Bayes prior-shift, Conformal, DeLong
│       ├── cascade.py               # AMPscanV31Engine (ONNX Fast + Adaptive Cascade + Deep)
│       ├── optimizer.py             # Exhaustive 19*L in-silico mutagenesis & multi-objective ranker
│       ├── service.py               # Thread-safe inference, multi-task, TreeSHAP & peak-merging service
│       ├── train_v3.py              # v3 ensemble + Multi-Task MIC & Safety trainer
│       ├── train_v31_distill.py     # Teacher->ONNX Student distillation & benchmark suite
│       └── train_esm2_lora.py       # GPU LoRA fine-tuning trainer (ESM-2 35M / 150M / 650M)
├── services/predict_api/            # FastAPI v3.1 backend (`main.py`, `API_CONTRACT.md`, `README.md`)
├── notebooks/
│   └── AMPscan_v32_Colab_GPU_Training.ipynb  # 1-click Google Colab GPU LoRA + v3.2 trainer
├── frontend/                        # Next.js web application
├── data/splits_v3/                  # Locked v3 split IDs, curation audit & zero-leakage manifest
├── reports/
│   ├── v3_benchmark/                # Locked v3 & multi-task metrics (`SUMMARY_v3.md`, `metrics_v3.json`)
│   └── v31_benchmark/               # Locked v3.1 speed & OOD metrics (`SUMMARY_v31.md`, `metrics_v31.json`)
├── tests/                           # Data integrity, model, C-kernel, API & CLI pytest suites
└── .github/workflows/ci.yml         # Automated GitHub Actions CI
```

---

## License & Citations

- **Code:** MIT License ([`LICENSE`](LICENSE)).
- **Datasets:** External sequence databases remain under their respective licenses (primarily **CC BY 4.0**). See [`data/LICENSE_NOTES.md`](data/LICENSE_NOTES.md) for full provenance and required citations (DRAMP 4.0, GRAMPA, CHAMP, AMPlify, amPEPpy, UniProtKB/Swiss-Prot, MMseqs2, Meta ESM-2).
