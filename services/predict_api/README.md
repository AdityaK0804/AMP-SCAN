# AMPscan v3.1 FastAPI Inference & Design Service

Thread-safe, ONNX-accelerated FastAPI backend backed by [`AMPscanService`](../../ampscan/models/service.py) (OpenMP C 497-D features + Distilled ONNX Student + Adaptive Cascade with Meta ESM-2 35M + Pad-Invariant MultiScaleMaskedCNN + Multi-Task Potency/Safety + TreeSHAP + In-Silico Optimizer).

## Launch

From the **repository root**:

```bash
uvicorn services.predict_api.main:app --host 0.0.0.0 --port 8000
# or via the portable CLI:
ampscan serve --host 0.0.0.0 --port 8000
```

- Interactive OpenAPI docs: `http://127.0.0.1:8000/docs`
- Exact JSON & TypeScript contract: [`API_CONTRACT.md`](API_CONTRACT.md)

## Endpoints

| Method | Path | Notes |
| :--- | :--- | :--- |
| `GET` | `/health` | Readiness, C-kernel/ONNX flags, active ESM-2 backbone & supported modes |
| `GET` | `/metrics` | Live verified `v3.1`, `v3.0`, Cohort 2b & `split_stats_v3.json` report payload |
| `POST` | `/predict` | Single canonical `AA20` peptide (`5–100 aa`) with `fast\|cascade\|deep`, conformal call, prior-shift, MIC, Safety & TreeSHAP |
| `POST` | `/predict-batch` | Vectorized batch scoring up to **2,000** peptides per request |
| `POST` | `/scan` | Sliding-window protein scanner (`up to 5,000 aa`) with contiguous peak-interval merging (not a protein-level AMP call) |
| `POST` | `/optimize` | Exhaustive `19 × L` single-residue mutagenesis + ranked edits (`balanced\|maximize_amp\|reduce_toxicity`) |
| `POST` | `/explain` | Primary-model residue sensitivity heatmap + TreeSHAP biophysical feature drivers |

## Configuration

- `AMPSCAN_CORS_ORIGINS`: Comma-separated allowed origins (defaults to `http://localhost:3000,http://127.0.0.1:3000`).
- `AMPSCAN_THREADS`: Optional ONNX/OpenMP thread count override.
