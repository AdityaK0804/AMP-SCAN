# Data Licenses & Provenance — AMPscan v3 / v3.1

Code in this repository is licensed under **Apache-2.0** (`LICENSE`, `NOTICE`). The position on model weights and curated tables is in [`MODEL_AND_DATA_LICENSE.md`](../MODEL_AND_DATA_LICENSE.md). External peptide sequence databases are **not** re-licensed and remain under their respective upstream licenses. Raw FASTA/XLSX dumps (`data/raw_v3/`) are excluded from Git via `.gitignore` and can be reproduced cleanly with `ampscan-download && ampscan-build-v3`.

---

## v3.0 / v3.1 Multi-Source Real Datasets (`42,765` Canonical AA20 Pool)

### 1. DRAMP 4.0 (Positives)
- **Source:** Data Repository of Antimicrobial Peptides (Figshare record `27233508`: General, Patent, Clinical, Expanded, Stability, and Specific/Stapled `.xlsx` tables; `5,909` unverified computational `Candidate AMP` predictions explicitly excluded).
- **License:** CC BY 4.0, as stated in the DRAMP 4.0 paper (the Figshare record itself has no licence set)
- **Citation:** Ma et al., *Nucleic Acids Research* 53:D403–D410 (2025), https://doi.org/10.1093/nar/gkae1046; Shi et al., *Nucleic Acids Research* 50:D488–D496 (2022).

### 2. GRAMPA (Positives, Lab-Inactive Hard Negatives & Quantitative MIC Regression)
- **Source:** Giant Repository of AMP Activities (`zswitten/Antimicrobial-Peptides`, `grampa.csv` — `51,345` quantitative MIC records → active AMPs `min_log10_MIC <= 1.5`, lab-inactive hard negatives `min_log10_MIC > 2.0`, and `4,366`-sequence multi-species MIC regression table).
- **License:** Not confirmed. The preprint says the CSV is public but states no licence. It was compiled from APD, DADP, DBAASP, DRAMP and YADAMP, whose own terms also apply.
- **Citation:** Witten & Witten, *bioRxiv* 692681 (2019).

### 3. CHAMP (Multi-Task Mammalian Safety — Hemolysis & Cytotoxicity)
- **Source:** `MaCongLab/CHAMP` (`7,253` curated canonical peptides across Hemolysis, Cytotoxicity, and Combined Toxicity endpoints).
- **License:** Not confirmed.
- **Citation:** MaCongLab CHAMP benchmark dataset (2026).

### 4. AMPlify (Positives & Non-AMP Negatives)
- **Source:** Zenodo DOI `10.5281/zenodo.7320306` (`AMPlify_AMP_train_common.fa`, `AMPlify_AMP_test_common.fa`, `AMPlify_non_AMP_train_balanced.fa`, `AMPlify_non_AMP_test_balanced.fa`).
- **License:** CC BY 4.0
- **Citation:** Li, Sutherland, Hammond et al., *BMC Genomics* 23:77 (2022); Li, Warren & Birol, *BMC Research Notes* 16:11 (2023).

### 5. amPEPpy (Positives & Length-Proportional Non-AMP Negatives)
- **Source:** `tlawrence3/amPEPpy` (`M_model_train_AMP_sequence.numbered.fasta`, `M_model_train_nonAMP_sequence.numbered.fasta`).
- **License:** Not confirmed for the dataset. The sequences come from the AmPEP dataset (Bhadra et al., 2018), and a licence on the amPEPpy code does not settle the data terms.
- **Citation:** Lawrence et al., *Bioinformatics* 37(14):2058–2060 (2021).

### 6. UniProtKB / Swiss-Prot Reviewed Cleaved Mature Non-AMP Peptides (Primary Negatives)
- **Source:** `rest.uniprot.org` REST API query for reviewed (`Swiss-Prot`) cleaved mature `Peptide`, `Propeptide`, signal-`Chain`, transit-`Chain`, and `INIT_MET`-`Chain` entries (`start > 1`, lengths `5–100 aa`), excluding antimicrobial/antibiotic/toxin/defensin/bacteriocin keywords and GO terms (`15,753` cleaved mature entries downloaded; `72–74%` of final v3 negatives).
- **License:** CC BY 4.0
- **Citation:** The UniProt Consortium, *Nucleic Acids Research* 53:D609–D617 (2025).

### 7. DBAASP (Evaluation Only: Cohort 2 / Cohort 2b Positives)
- **Source:** Database of Antimicrobial Activity and Structure of Peptides. Used for out-of-distribution evaluation and homology isolation, not ingested directly for training (GRAMPA includes some DBAASP records). Sequences are committed in `data/splits/dbaasp_ood/`.
- **License:** DBAASP's own terms (https://dbaasp.org/terms-and-conditions): free to copy, adapt and redistribute, with public acknowledgement of DBAASP as the source, including after modification.
- **Citation:** Pirtskhalava et al., *Nucleic Acids Research* 49:D288–D297 (2021), https://doi.org/10.1093/nar/gkaa991

---

## v3 Curation & Zero-Leakage Homology Split Provenance

Full locked statistics are stored in [`data/splits_v3/curation_audit_v3.json`](splits_v3/curation_audit_v3.json) and [`data/splits_v3/split_stats_v3.json`](splits_v3/split_stats_v3.json):

- **Strict Canonical Alphabet:** `AA20` only (`A C D E F G H I K L M N P Q R S T V W Y`), length `5–100 aa`. Zero `X` or non-canonical characters (`3,623` non-canonical/modified sequences archived separately; `735` exact cross-class conflicts quarantined).
- **External OOD Isolation:** Removed `9,571` sequences with `>=30%` identity (`MMseqs2 --cov-mode 5`) to Cohort 2b positives before splitting.
- **Clustering & Split Verification:** `MMseqs2 easy-cluster --min-seq-id 0.3 -c 0.8 --cov-mode 5 --cluster-mode 1 -s 7.5 -e 1.0` + fixed-point balanced boundary pruning.
  - Final splits: `train = 11,842` (`5,921 / 5,921`), `val = 2,190` (`1,095 / 1,095`), `test = 2,170` (`1,085 / 1,085`).
  - Verified cross-split leakage hits: `val vs train = 0`, `test vs train = 0`, `test vs val = 0`.
  - Dual debiasing verified: `AUC(-length) = 0.4998 / 0.5006 / 0.4979`, `AUC(-starts_M) = 0.5000` on all 3 splits.
- **Auxiliary Homology-Isolated Splits:** `aux_mic_regression` (`4,366` sequences, `1,493` clusters) and `aux_toxicity` (`7,253` sequences, `2,440` clusters).

---

## Legacy v1.0 / v1.1 Archive Note

The original v1.x hackathon dataset (`21,337` sequences from DRAMP General + AMPlify Zenodo with `X` allowed and MMseqs2 `--cov-mode 1`) is preserved in `data/splits/` strictly for historical comparison and Cohort 2b benchmark reproduction.
