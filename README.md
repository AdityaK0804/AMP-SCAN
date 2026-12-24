# AMPscan v3.1

[![AMPscan v3 CI](https://github.com/AdityaK0804/AMP-SCAN/actions/workflows/ci.yml/badge.svg)](https://github.com/AdityaK0804/AMP-SCAN/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AdityaK0804/AMP-SCAN/blob/main/notebooks/AMPscan_v32_Colab_GPU_Training.ipynb)
[![License: Apache 2.0](https://img.shields.io/badge/Code%20License-Apache%202.0-blue.svg)](LICENSE)

**AMPscan** is a homology-controlled, shortcut-audited AI/ML platform for **antimicrobial peptide (AMP) discovery (`5–100 aa`, canonical `AA20`)**, quantitative potency (`log10 MIC µM`), mammalian safety (`hemolysis` / `cytotoxicity`), sliding-window precursor protein scanning, and exhaustive `19 × L` in-silico peptide optimization.

> [!IMPORTANT]
> AMPscan is a computational prioritization tool, **not** a laboratory assay. High `P(AMP)`, low predicted `MIC`, or low predicted toxicity do not replace wet-lab microbiology or toxicology assays.

---

## Methodological Rigor First — Why This Build Is Auditable

Most AMP predictors report headline ROC-AUCs on random splits or unverified external benchmarks. AMPscan v3 / v3.1 enforces its data hygiene in code and commits per-sequence prediction CSVs so every claim can be independently checked without trusting our scripts or re-training models:

1. **Leakage and shortcut walls are assertion-enforced, not merely logged.** [`ampscan/data/split.py`](ampscan/data/split.py) raises `AssertionError` and aborts the build on any cross-split MMseqs2 hit, any non-canonical residue (`X/B/Z/U/O/J` or lowercase D-residues), any `|AUC(-length) - 0.5| >= 0.025`, any median length gap `> 2.0 aa`, or any initiator-`M` rate skew `>= 0.04`.
2. **Connected-component clustering with shorter-sequence coverage.** We cluster at `>=30%` identity (`-c 0.8`) using MMseqs2 `--cluster-mode 1 --cov-mode 5 -s 7.5 -e 1.0` (transitive connected components, coverage on the shorter sequence — strictly harder than representative-only `--cov-mode 1`), followed by fixed-point boundary pruning that raises `RuntimeError` if it fails to converge. Verified hits across all three split pairs (`val vs train`, `test vs train`, `test vs val`): **`0 / 0 / 0`**.
3. **Mixed-label clusters are quarantined outright.** `170` connected components (`4,576` sequences) containing both an AMP and a non-AMP at `>=30%` identity were removed from all folds rather than co-assigned. *(Caveat: these are the hardest, most label-ambiguous sequences; quarantining them prevents contradictory training labels but makes our test set easier than one that retains them.)*
4. **OOD homologs purged before training.** `9,571` sequences homologous (`>=30%` ID, `--cov-mode 5`) to Cohort 2b positives were removed from the canonical pool prior to splitting and training.
5. **Cluster-disjoint calibration & conformal split.** Validation is split into strictly cluster-disjoint `val_fit` (early stopping, head selection, blender) and `val_cal` (`overlap_ids = 0`, `overlap_clusters = 0`, used strictly for post-hoc calibration and Split Conformal `q_hat`).
6. **Scrambled-peptide negative control published openly.** Shuffling every test AMP while preserving amino-acid composition drops mean `P(AMP)` by only `0.0496` (`v3_lgbm_497d`), `0.0795` (`v3_meta_esm2`), and `0.0714` (`v3_multiscale_cnn`), with `33.0%–39.4%` of scrambles falling below `0.50` ([`metrics_v3.json`](reports/v3_benchmark/metrics_v3.json)). That is honest evidence that all three model families remain substantially composition-driven.
7. **Every number is independently verifiable from committed score CSVs.** Per-sequence probabilities for **AMPscan v3.0, AMPscan v3.1, Macrel, AMPlify, AI4AMP, and v1.1** are committed in [`reports/benchmarks/`](reports/benchmarks/) and [`reports/external_validation/`](reports/external_validation/), plus locked dependency versions in [`requirements.lock.txt`](requirements.lock.txt) and inside every report JSON.
8. **Measured ONNX numerical parity.** Distilled ONNX student max absolute deviation vs LightGBM: **`1.43e-06`** (`1,605 KB`); ONNX fp32 `MultiScaleMaskedCNN` vs PyTorch: **`2.38e-07`** (`524 KB`).
9. **Two deliberate deployment regimes (`v3.0` vs `v3.1`).** **Use `v3.0`** when classifying intact mature peptides (`v3_test` ROC-AUC `0.8975`, sensitivity `0.7935`). **Use `v3.1`** (`fast | cascade | deep`) for proteome / sliding-window scanning and high-throughput triage (`AMPBenchmark` zero-shot ROC-AUC `0.9437`, Cohort 2b ROC-AUC `0.9305`, `76,257 seq/s` in `fast` mode).

---

## Verified Benchmarks

All metrics below are locked outputs in [`reports/v3_benchmark/metrics_v3.json`](reports/v3_benchmark/metrics_v3.json), [`reports/v31_benchmark/metrics_v31.json`](reports/v31_benchmark/metrics_v31.json), [`reports/v3_benchmark/patent_ablation_v3.json`](reports/v3_benchmark/patent_ablation_v3.json), and [`reports/external_validation/external_validation_metrics.json`](reports/external_validation/external_validation_metrics.json), and are served live by `GET /metrics`.

### 1. Independent External Validation (Published & Experimentally Assayed Sets)

Every external sequence was strictly filtered against `train.fasta`, `val.fasta`, and `test.fasta` using exact-sequence deduplication **and** MMseqs2 `--min-seq-id 0.3 -c 0.8 --cov-mode 5 -s 7.5 -e 1.0` before scoring.

#### A. AMPBenchmark (Sidorczuk et al., *Briefings in Bioinformatics* 2022)
Source: `BioGenies/NegativeDatasetsArchitectures` (`exemplary_test_dataset.fa`).  
Filtering: `6,064` raw canonical sequences → removed `497` (`156` exact + `341` `>=30%`-ID homologs) → **`N = 5,567`** (`793` AMP / `4,774` non-AMP, prevalence **`14.2%`**).

| Protocol & Model | ROC-AUC | PR-AUC | Acc @ 0.50 | MCC @ 0.50 | Sens | Spec | ECE-15 | Brier |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Zero-shot `AMPscan v3.1 Deep Teacher` | **0.9437** | **0.8663** | 88.93% | 0.6426 | 0.8575 | 0.8946 | 0.1742 | **0.0888** |
| Zero-shot `AMPscan v3.1 Cascade (Auto)` | 0.9423 | 0.8575 | **88.97%** | **0.6439** | 0.8588 | **0.8948** | 0.1750 | 0.0896 |
| Zero-shot `AMPscan v3.1 Fast ONNX` | 0.9357 | 0.8349 | 87.77% | 0.6189 | 0.8575 | 0.8810 | 0.1900 | 0.1006 |
| Zero-shot `AMPscan v3.0 Stacked Ensemble` | 0.9255 | 0.8362 | 73.40% | 0.4396 | **0.9054** | 0.7055 | 0.2942 | 0.1784 |
| Matched-training `v3_lgbm_497d` *(trained on `exemplary_train_dataset.fa`, `n=9,759`, scored on full test `n=6,064`)* | **0.9751** | **0.9494** | **94.01%** | **0.8249** | 0.9157 | 0.9463 | **0.0569** | **0.0461** |

*Comparability note:* Published scores in Sidorczuk et al. (2022) trained each architecture on the matching AMPBenchmark training split; zero-shot evaluation is strictly harder (and at `14.2%` prevalence vs our `50%` training prior, unshifted `@0.50` ECE reflects prevalence shift unless `target_prior` is enabled).

#### B. Experimentally Assayed Active vs. Assayed Inactive Peptides (GRAMPA Quantitative MIC)
Replaces unannotated UniProt negatives with peptides **actually synthesized and measured as inactive** (`min_log10_MIC > 2.0`, `>100 µM`) vs active (`<= 1.5`, `<=31.6 µM`).  
Filtering: `5,816` raw canonical GRAMPA sequences → removed `2,160` (`917` exact + `1,243` `>=30%`-ID homologs) → **`N = 3,656`** (`3,246` active / `410` assayed inactive, prevalence **`88.8%`**).

| Zero-Shot Model | ROC-AUC | PR-AUC | Acc @ 0.50 | MCC @ 0.50 | Sens | Spec | ECE-15 | Brier |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `AMPscan v3.1 Deep Teacher` | **0.7283** | 0.9486 | 85.28% | **0.2531** | 0.9187 | **0.3317** | 0.0923 | 0.1121 |
| `AMPscan v3.1 Cascade (Auto)` | 0.7268 | **0.9507** | 85.28% | **0.2531** | 0.9187 | **0.3317** | 0.0883 | 0.1117 |
| `AMPscan v3.1 Fast ONNX` | 0.7212 | 0.9503 | 83.78% | 0.2084 | 0.9045 | 0.3098 | 0.0958 | 0.1171 |
| `AMPscan v3.0 Stacked Ensemble` | 0.7019 | 0.9435 | **86.87%** | 0.2071 | **0.9516** | 0.2122 | **0.0861** | **0.1081** |

*Takeaway:* Discriminating synthesized AMP-like inactive analogues from active AMPs (`0.728` AUC, `0.332` specificity at `0.50`) is substantially harder than discriminating AMPs from random UniProt proteins (`0.944` AUC). Use the quantitative `MIC` head alongside `P(AMP)` when ranking closely related analogues.

---

### 2. Cohort 2b OOD Benchmark (In-House, `N = 20,426`)

**What Cohort 2b is (and its limits):** This is an in-house benchmark we built (`scripts/benchmark/rebuild_cohort2_fair.py`), **not** an independent third-party leaderboard:
- **Positives (`9,236`):** Novel DBAASP synthetic peptides passed through a canonical `AA20` filter with **no activity threshold** (inactive/weak DBAASP analogues are included as positive). **`6.6%`** carry D-amino acids in DBAASP and are scored as their all-L letter sequence. (`1,954` DBAASP positives containing `X` were excluded so all tools score the exact same `20,426` sequences.)
- **Negatives (`11,190`, prevalence `45.2%`):** Length-matched **random internal windows** (up to `4` windows per parent protein) cut from unused long non-AMP proteins (`data/processed/negatives_alphabet.fasta`) — **not** assayed non-AMPs.
- **Asymmetric isolation:** `9,571` sequences homologous (`>=30%` ID) to Cohort 2b positives were purged from AMPscan's training pool before training. The `30%`-ID walls protect AMPscan only; Macrel, AMPlify, and AI4AMP received no equivalent isolation in either direction (they may overlap DBAASP positives or negative parent proteins).

On this cohort, AMPscan v3.1 outperforms Macrel, AMPlify, and AI4AMP on **ranking (ROC-AUC, PR-AUC), accuracy, MCC, and Brier score**, while AI4AMP holds the lowest ECE-15 (`0.0546` vs `0.0713` Cascade / `0.0719` Deep):

| Model | ROC-AUC | PR-AUC | Acc @ 0.50 | MCC @ 0.50 | ECE-15 | Brier | Sens | Spec |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`AMPscan v3.1 Deep Teacher`** | **0.9305** | **0.9388** | 85.92% | 0.7172 | 0.0719 | **0.1032** | 0.8627 | 0.8564 |
| **`AMPscan v3.1 Cascade (Auto)`** | 0.9295 | 0.9363 | **85.94%** | **0.7175** | 0.0713 | 0.1041 | 0.8630 | 0.8564 |
| **`AMPscan v3.1 Fast ONNX`** | 0.9250 | 0.9312 | 84.69% | 0.6941 | 0.0837 | 0.1122 | 0.8646 | 0.8324 |
| `AI4AMP` | 0.9045 | 0.9121 | 84.20% | 0.6821 | **0.0546** | 0.1197 | 0.7632 | 0.9071 |
| `Macrel ONNX` | 0.8998 | 0.9017 | 82.22% | 0.6554 | 0.1058 | 0.1393 | 0.6623 | 0.9542 |
| `AMPlify` | 0.8991 | 0.9075 | 82.16% | 0.6421 | 0.0867 | 0.1303 | 0.8277 | 0.8165 |
| `Legacy AMPscan v1.1 RF` | 0.8979 | 0.9044 | 61.27% | 0.3588 | 0.3082 | 0.2644 | 0.9607 | 0.3256 |
| `Legacy AMPscan v1.1 CNN` | 0.8660 | 0.8712 | 57.95% | 0.3002 | 0.3336 | 0.2942 | 0.9564 | 0.2685 |

- **Statistical Significance (DeLong + Parent-Protein Cluster Bootstrap):** Because Cohort 2b draws up to `4` windows per parent protein, naive DeLong intervals assume independence the data lacks. We therefore report both analytical DeLong and a `1,000`-iteration **parent-protein cluster bootstrap** (`14,922` parent units):
  - `v3.1 Deep` vs `AI4AMP`: `Δ = +0.0259` · DeLong 95% CI `[0.0222, 0.0296]` (`p = 3.0e-43`) · Parent-cluster bootstrap CI **`[0.0224, 0.0297]`** (`p_boot < 0.001`).
  - `v3.1 Deep` vs `Macrel`: `Δ = +0.0306` · DeLong 95% CI `[0.0270, 0.0343]` (`p = 2.0e-60`) · Parent-cluster bootstrap CI **`[0.0269, 0.0344]`** (`p_boot < 0.001`).
  - `v3.1 Deep` vs `AMPlify`: `Δ = +0.0314` · DeLong 95% CI `[0.0274, 0.0354]` (`p = 2.1e-53`) · Parent-cluster bootstrap CI **`[0.0273, 0.0355]`** (`p_boot < 0.001`).
  - `v3.1 Fast ONNX` vs `Macrel`: `Δ = +0.0252` · Parent-cluster bootstrap CI **`[0.0214, 0.0291]`** (`p_boot < 0.001`).
- **Split Conformal Coverage (target `90%`, `alpha = 0.10`, fitted on cluster-disjoint `val_cal`):** Measured empirical coverage on Cohort 2b: `v3.1 Deep = 0.9225` (decided accuracy `90.80%`), `v3.1 Cascade = 0.9216`, `v3.1 Fast = 0.9245`. On `v3.0`, measured coverage is `0.8871` on intact `v3_test` and `0.8497` on shifted Cohort 2b; on `v3.1 Deep`, measured coverage on shifted intact `v3_test` is `0.8627`.

---

### 3. Untouched Strict v3 Homology Test (`n = 2,170` Intact Mature Peptides)

| Model | ROC-AUC | PR-AUC | Acc @ 0.50 | MCC @ 0.50 | ECE-15 | Brier | Sens | Spec |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`v3_stacked_ensemble` (v3.0 Intact)** | **0.8975** | **0.9055** | **81.20%** | **0.6244** | 0.0413 | **0.1321** | **0.7935** | 0.8304 |
| `v3_bio_plus_esm2_lgbm` (v3.0) | 0.8928 | 0.9002 | 80.46% | 0.6124 | **0.0312** | 0.1344 | 0.7539 | 0.8553 |
| `v3_meta_esm2` (v3.0, 35M multi-layer) | 0.8758 | 0.8801 | 79.26% | 0.5864 | 0.0317 | 0.1440 | 0.7613 | 0.8240 |
| `v3_lgbm_497d` (v3.0, biophysical only) | 0.8748 | 0.8879 | 77.79% | 0.5584 | 0.0338 | 0.1448 | 0.7290 | 0.8267 |
| `ampscan_v31_cascade` (v3.1 Auto) | 0.8753 | 0.8920 | 78.11% | 0.5759 | 0.0723 | 0.1495 | 0.6728 | **0.8894** |
| `ampscan_v31_deep_teacher` (v3.1 Deep) | 0.8741 | 0.8905 | 78.11% | 0.5759 | 0.0750 | 0.1498 | 0.6728 | **0.8894** |
| `ampscan_v31_fast_onnx` (v3.1 Fast) | 0.8632 | 0.8787 | 76.36% | 0.5424 | 0.0687 | 0.1566 | 0.6461 | 0.8811 |
| `v3_multiscale_cnn` (v3.0, pad-invariant) | 0.8632 | 0.8714 | 77.19% | 0.5497 | 0.0420 | 0.1512 | 0.6986 | 0.8452 |

- **Why `v3.0` beats `v3.1` on intact peptides (and `v3.1` beats `v3.0` on Cohort 2b & AMPBenchmark):** `v3.1` augments its own `train` and `val` sets with random internal windows cut from its own split's long non-AMP proteins (`globular_ratio = 0.65`, exact-disjoint and `>=30%`-ID-isolated from every evaluation set — so no leakage is involved). That adapts `v3.1` to the fragment background distribution used in proteome scanning and Cohort 2b, raising specificity (`0.88–0.89`) at the cost of lower default `@0.50` recall (`0.646–0.673`) on intact mature peptides. **If you are screening intact mature peptides, use `v3.0` or lower the decision threshold below `0.50`; if you are scanning proteins or metagenomic fragments, use `v3.1`.**
- **Long-peptide bin (`51–100 aa`, `n = 241` — 121 pos / 120 neg):** Adding Meta ESM-2 35M embeddings lifts ROC-AUC from `0.7244` (`v3_lgbm_497d`) to `0.8611` (`v3_meta_esm2`), and the full `v3_stacked_ensemble` reaches `0.8791`. Because `n = 241` is small, treat this as indicative rather than tightly estimated.

---

### 4. CPU Throughput (AMPscan Measured on 4 vCPUs; Competitor Figures Carried Over from v1.1 Run)

| Engine / Tool | Throughput (seq/s) | vs. AMPlify (CPU) | vs. Macrel ONNX |
| :--- | ---: | ---: | ---: |
| **`OpenMP C 497-D Feature Kernel` (features only)** | **304,209.4** | — | — |
| **`AMPscan v3.1 Fast` (C+OpenMP + Distilled ONNX)** | **76,257.0** | **5,118×** | **11.55×** |
| **`AMPscan v3.1 Cascade` (Live Meta ESM-2 routed 42.6%)** | **116.6** | **7.8×** | — |
| `Macrel ONNX` *(101-tree RF, 22 features, carried over from v1.1 run)* | 6,601.7 | 443× | 1.00× |
| `AMPlify` *(5× BiLSTM + Attention, CPU-only, carried over from v1.1 run)* | 14.9 | 1.0× | 0.002× |

*Deployment caveat:* `AMPlify` was timed CPU-only for CPU-deployment parity; it is normally deployed on GPU, so the speed ratio reflects plain-CPU execution rather than AMPlify's GPU ceiling.

---

### 5. Multi-Task Potency & Safety (Homology-Isolated Tests)

| Task | Dataset | Endpoint | N_test | Primary Metric | Secondary Metric |
| :--- | :--- | :--- | ---: | ---: | ---: |
| **Potency (`log10 MIC µM`)** | GRAMPA | *E. coli* | 1,480 | Pearson **r = 0.4925** | RMSE `0.6719` |
| **Potency (`log10 MIC µM`)** | GRAMPA | *P. aeruginosa* | 723 | Pearson **r = 0.4872** | RMSE `0.6636` |
| **Potency (`log10 MIC µM`)** | GRAMPA | Overall `min_log10_mic` | 1,883 | Pearson **r = 0.4381** | Spearman `0.4076` |
| **Potency (`log10 MIC µM`)** | GRAMPA | *S. aureus* | 1,394 | Pearson **r = 0.3939** | RMSE `0.7144` |
| **Potency (`log10 MIC µM`)** | GRAMPA | *C. albicans* | 609 | Pearson r = 0.1778 | RMSE `0.7317` |
| **Safety (Binary)** | CHAMP | **Cytotoxicity** | 716 | **ROC-AUC = 0.7918** | PR-AUC `0.9048` |
| **Safety (Binary)** | CHAMP | **Combined Toxicity** | 2,237 | **ROC-AUC = 0.7696** | ECE `0.0572` |
| **Safety (Binary)** | CHAMP | **Hemolysis** | 1,724 | **ROC-AUC = 0.7119** | ECE `0.0413` |

---

## Multi-Source Dataset & Patent-Exclusion Ablation

AMPscan v3 curates **6 real open-access scientific databases** (`42,765` unique canonical `AA20` sequences before Cohort 2b isolation and balancing; `735` exact cross-class conflicts quarantined; `3,623` non-canonical/modified sequences archived separately; `170` mixed-label clusters / `4,576` sequences quarantined):

| Database | Role | Exact Canonical Contribution | License |
| :--- | :--- | :--- | :--- |
| **DRAMP 4.0** (Figshare `27233508`) | Positives | **`13,620` Patent (`53.8%` of canonical positives)** + `8,624` General + `99` Expanded + `55` Stability + `32` Clinical (`5,909` unverified `Candidate AMP`s excluded) | CC BY 4.0 |
| **GRAMPA** | Positives, Hard Negatives & MIC | `1,493` active AMPs (`<=31.6 µM`), `222` lab-inactive hard negatives (`>100 µM`), `4,366`-seq multi-species MIC regression | Not confirmed |
| **CHAMP** | Multi-Task Safety | `7,253` curated experimental peptides (Hemolysis, Cytotoxicity, Combined Toxicity) | Not confirmed |
| **AMPlify** (Zenodo `7320306`) | Positives & Negatives | `1,186` AMPs + `4,004` balanced non-AMPs | CC BY 4.0 |
| **amPEPpy** | Positives & Negatives | `215` AMPs + `1,434` length-proportional non-AMPs | Not confirmed |
| **UniProtKB / Swiss-Prot** | Cleaved Mature Negatives | `15,753` entries downloaded → **`11,781` unique sequences in canonical pool** (`72–74%` of final v3 negatives) | CC BY 4.0 |

### DRAMP Patent-Exclusion Ablation (`reports/v3_benchmark/PATENT_ABLATION_v3.md`)
Because `dramp4_patent` supplies `53.2%` (`3,149 / 5,921`) of `v3_train` positives and patent filings are not all experimentally validated, we retrained the `v3` pipeline with **zero patent sequences** (`n_train = 5,544`, rebalanced 1:1):

| Evaluation Set | Full v3 (`bio+esm2`) | No-Patent (`bio+esm2`) | Δ AUC | Full v3 (`stacked`) | No-Patent (`3-model stack`) | Δ AUC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Non-patent `v3_test` (`n = 1,625`) | 0.8736 | 0.8688 | `-0.0048` | 0.8802 | 0.8749 | `-0.0053` |
| Cohort 2b (`N = 20,426`) | 0.9118 | **0.9194** | **`+0.0076`** | 0.9110 | **0.9247** | **`+0.0137`** |
| Full `v3_test` (`n = 2,170`, includes patent test seqs) | 0.8928 | 0.8538 | `-0.0390` | 0.8975 | 0.8611 | `-0.0364` |

Removing all patent positives keeps non-patent `v3_test` AUC within `0.0053` and **improves** Cohort 2b OOD AUC by `+0.0137`, confirming our OOD performance does not rely on patent label noise.

---

## Reproducing Our Numbers (No Model Weights Required)

Clone the repo and recompute every AMPscan and competitor table row directly from the committed score CSVs with `pandas` + `scikit-learn`:

```bash
python3 -c "
import pandas as pd
from ampscan.models.calibration import binary_metrics

idx = pd.read_csv('data/splits/dbaasp_ood/cohort2b_index.csv').set_index('id')
v31 = pd.read_csv('reports/benchmarks/cohort_2b_v31_scores.csv')
y = idx.loc[v31['id'], 'y'].to_numpy()
for col in ('p_v31_deep', 'p_v31_cascade', 'p_v31_fast'):
    print(col, binary_metrics(y, v31[col].to_numpy()))

te = pd.read_csv('reports/benchmarks/v3_test_v3_scores.csv')
print('v3_stacked_ensemble (v3_test)', binary_metrics(te['y'].to_numpy(), te['p_v3_stacked_ensemble'].to_numpy()))
"
```

This exact check is enforced automatically in CI by [`test_score_csvs_reproduce_reported_metrics_without_model_weights`](tests/test_v3_models.py).

---

## Architecture Overview

```text
  Peptide (5–100 aa, strict AA20) or Precursor Protein (up to 5,000 aa)
                         │
                         ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │ Stage 1 — AMPscan-Fast (76,257 seq/s on 4 vCPUs)                    │
  │   • OpenMP C 497-D biophysical kernel (_fast_bio.c, 304k seq/s)     │
  │   • Knowledge-Distilled LightGBM-in-ONNX Student (max diff 1.4e-6)  │
  │   • Logit-Affine Calibration + Split Conformal (target 90%, val_cal)│
  └──────────────────────┬──────────────────────────────────────────────┘
                         │
        Fast mode? ──────┴──────► Return immediately (~0.013 ms/seq)
        Cascade mode?
        (0.15 < P < 0.85 OR length > 30 aa)
                         │
                         ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │ Stage 2 — AMPscan-Deep Teacher Ensemble                             │
  │   • Meta ESM-2 (35M CPU / 150M–650M GPU + optional --esm-adapter)   │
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

## Quickstart

### 1. Install (Locked Dependencies) & Compile OpenMP C Kernel

```bash
git clone https://github.com/AdityaK0804/AMP-SCAN.git
cd AMP-SCAN

python3 -m venv .venv
source .venv/bin/activate

# Compile OpenMP C 497-D biophysical feature kernel
gcc -O3 -fopenmp -shared -fPIC -o ampscan/features/_fast_bio.so ampscan/features/_fast_bio.c -lm

# Install exact locked environment (CPU PyTorch)
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.lock.txt
pip install --no-deps -e .
```

### 2. Reproducible Training & Optional GPU LoRA Pipeline

Raw databases (`data/raw_v3/`) and binary weights (`models/v3/`, `models/v31/`) are excluded via `.gitignore`.

```bash
ampscan-download                               # Fetch all 6 real open-access databases
ampscan-build-v3                               # Curate + assertion-enforced zero-leakage MMseqs2 splits
ampscan-train-v3 --esm-model esm2_35m          # Train v3.0 intact ensemble + MIC + Safety + score CSVs
ampscan-train-v31 --esm-model esm2_35m         # Distill ONNX Fast Student + Cascade + score CSVs
```

- **Optional GPU LoRA Pipeline (`--esm-adapter`):** [`train_esm2_lora.py`](ampscan/models/train_esm2_lora.py) saves a PEFT LoRA adapter (`models/v3/esm2_lora/<model>_lora_adapter`), which is wired directly into `ampscan-train-v3 --esm-adapter ...`, `ampscan-train-v31 --esm-adapter ...`, and [`AMPscanV31Engine`](ampscan/models/cascade.py) with adapter-hashed embedding cache isolation. A Colab GPU notebook is provided at [`notebooks/AMPscan_v32_Colab_GPU_Training.ipynb`](notebooks/AMPscan_v32_Colab_GPU_Training.ipynb). **Note:** All benchmark numbers reported in this repository use frozen stock Meta ESM-2 35M weights; GPU LoRA before/after deltas have not yet been measured on GPU hardware.

### 3. Portable CLI (`ampscan`) & FastAPI v3.1 Service

```bash
ampscan version
ampscan predict -s GIGKFLHSAKKFGKAFVGEIMNS --mode cascade --multitask
ampscan scan -i precursor.fasta --window 25 --step 1 --peaks-only -o domains.tsv
ampscan optimize -s GIGKFLHSAKKFGKAFVGEIMNS --objective balanced --top-k 10
ampscan serve --host 0.0.0.0 --port 8000
```

Interactive OpenAPI docs: `http://127.0.0.1:8000/docs` · Full JSON/TypeScript contract: [`services/predict_api/API_CONTRACT.md`](services/predict_api/API_CONTRACT.md)

### 4. Deploy the API as a CPU Container

[`/Dockerfile`](Dockerfile) builds a CPU-only image that serves **`fast` mode only** — the
497-D biophysical kernel plus the distilled LightGBM-in-ONNX student, which is pure ONNX
Runtime and NumPy. torch, transformers and lightgbm are left out, which keeps the image
around 480–500 MB instead of several GB; `cascade` and `deep` return HTTP 503 there, and
`/explain` drops its TreeSHAP drivers. Fast mode peaks near 180 MB of RSS, including a
2,000-peptide batch and a 1,976-window protein scan.

Weights are neither committed nor baked into the image: `ampscan-fetch-weights` pulls
`ampscan_fast_student.onnx` (1.57 MB) and `engine_config.json` from a Hugging Face model
repo named by `AMPSCAN_WEIGHTS_REPO` when the container starts.

```bash
docker build -t ampscan-api .
docker run --rm -p 7860:7860 \
  -e AMPSCAN_WEIGHTS_REPO=<user>/ampscan-v31 \
  -e AMPSCAN_CORS_ORIGINS=https://<your-app>.vercel.app \
  ampscan-api
```

Full steps for a Hugging Face Space, the model repo, and pointing the Next.js frontend at
the deployed API: [`deploy/space/DEPLOY.md`](deploy/space/DEPLOY.md).

### 5. Run Full Verification Test Suite

```bash
pytest tests/ -v
```

---

## Honest Limitations

1. **Canonical `AA20` Only:** Non-canonical, stapled, D-amino-acid, cyclic, and chemically modified peptides (`X`, `B`, `Z`, `U`, `O`, lowercase D-residues) are intentionally rejected at validation to prevent the `X`-channel leak and false confidence on unsupported chemistry.
2. **Prevalence Shift on Proteomes:** Training splits are balanced (`50/50`). On real proteomes or imbalanced external sets (e.g., `14.2%` AMPBenchmark), enable `target_prior` or raise the decision threshold.
3. **Composition Dominance & Hard Assayed Negatives:** Our scrambled-peptide control (`33%–39%` drop below `0.50`) and GRAMPA assayed-inactive cohort (`0.728` AUC, `0.332` specificity at `0.50`) show that sequence-order sensitivity and fine-grained active-vs-inactive analogue discrimination remain open challenges.
4. **Potency & Hemolysis Ceiling on Frozen 35M Features:** *E. coli* MIC (`r = 0.4925`), *C. albicans* MIC (`r = 0.1778`), and Hemolysis (`ROC-AUC = 0.7119`) are ranking/triage signals, not exact assay substitutes.
5. **Window Scanning Is Not a Protein-Level Call:** `POST /scan` highlights candidate antimicrobial sub-peptides inside precursors; proteolytic cleavage sites must be verified experimentally.

---

## License & Citations

- **Code:** Apache-2.0 ([`LICENSE`](LICENSE)). Copyright 2026 Aditya Kumar and Sudheesh Singh. The earlier MIT notice is kept, see [`NOTICE`](NOTICE).
- **Model weights and curated data:** Not covered by the code licence. See [`MODEL_AND_DATA_LICENSE.md`](MODEL_AND_DATA_LICENSE.md).
- **Datasets:** External sequence databases remain under their respective terms, some of which are not yet confirmed. Full provenance and citations in [`data/LICENSE_NOTES.md`](data/LICENSE_NOTES.md).
