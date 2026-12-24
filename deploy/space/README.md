---
title: AMPscan v3.1 API
emoji: 🧬
colorFrom: indigo
colorTo: green
sdk: docker
app_port: 7860
pinned: false
short_description: Homology-aware antimicrobial peptide screening API (fast mode)
---

# AMPscan v3.1 inference API

FastAPI service for AMPscan v3.1, running `fast` mode only: the 497-D biophysical
feature kernel plus the distilled LightGBM-in-ONNX student, on CPU.

**This file is the Space's README, not the repository's.** A Hugging Face Space reads the
YAML front matter above to decide which SDK to use and which port to expose, so it has to
sit at the root of the Space repo as `README.md`. Copy it there (see `DEPLOY.md`); do not
replace the repository's own `README.md` with it.

## Routes

| Route | Method | Notes |
|---|---|---|
| `/health` | GET | `ready: false` means the weights were not fetched |
| `/metrics` | GET | Committed v3.1 / v3.0 benchmark JSONs |
| `/predict` | POST | Single peptide, 5–100 canonical residues |
| `/predict-batch` | POST | Up to 2,000 peptides |
| `/scan` | POST | Sliding-window protein scan, up to 5,000 aa |
| `/optimize` | POST | Exhaustive 19×L single-edit mutagenesis |
| `/explain` | POST | Residue sensitivity heatmap |
| `/docs` | GET | OpenAPI UI |

`mode: "cascade"` and `mode: "deep"` return **503**: Stage 2 needs ESM-2 and the teacher
ensemble, which this image leaves out on purpose. `/explain`, and `/predict` with
`include_shap: true`, return `top_shap_drivers: []` with a `shap_error` instead of
failing, because TreeSHAP needs the teacher bundle.

`/health` reports `deep_stack_installed` and `teacher_artifacts_present` separately, so a
503 on `cascade` says whether the libraries or the weights are what is missing.

## Configuration

| Variable | Purpose |
|---|---|
| `AMPSCAN_WEIGHTS_REPO` | Hugging Face **model** repo holding the weights. Required. |
| `HF_TOKEN` | Secret, only while that model repo is private. |
| `AMPSCAN_CORS_ORIGINS` | Comma-separated allowed origins, e.g. the Vercel URL. |
| `AMPSCAN_CORS_ORIGIN_REGEX` | Optional regex for Vercel preview subdomains. |
| `AMPSCAN_THREADS` | ONNX Runtime threads. 2 on free hardware. |
| `AMPSCAN_DEFAULT_MODE` | Mode used when a request names none. `fast` here. |
| `AMPSCAN_MODELS_DIR` | Where weights are written and read. One value for both. |

Scores from this service are computational predictions for research triage, not
experimental results.
