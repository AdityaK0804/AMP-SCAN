# Deploying the AMPscan API (Hugging Face Space) and frontend (Vercel)

Status of this document: the code changes it describes are verified; the container image
itself has not been built or run anywhere yet, and nothing below has been deployed.

## 0. What ships, and what it costs

The image in `/Dockerfile` serves **fast mode only**. Fast mode is the 497-D biophysical
kernel plus the distilled LightGBM-in-ONNX student, which is pure ONNX Runtime and NumPy.
Leaving out torch, transformers and lightgbm takes the image from several GB to roughly
480–500 MB, of which scipy (~120 MB), onnxruntime (~75 MB), numpy (~57 MB) and the
`python:3.11-slim` base (~150 MB) are nearly all.

Measured memory, fast mode, on 4 cores (`AMPSCAN_THREADS=4`, weights stubbed; see the
caveat in step 3):

| Stage | RSS |
|---|---|
| Interpreter only | 11 MB |
| App imported | 156 MB |
| Engine loaded, one `/predict` | 167 MB |
| 2,000-peptide batch (0.43 s) | 171 MB |
| 1,976-window protein scan (0.35 s) | 175 MB |
| `/optimize` on a 92-mer, 1,748 mutants (0.50 s) | 179 MB |

A Space on CPU Basic has 2 vCPU, 16 GB RAM and 50 GB of ephemeral disk, so memory is not
a constraint: the service uses a little over 1% of it. Set `AMPSCAN_THREADS=2` to match
the 2 vCPU (the Dockerfile does).

**The real constraint is account tier, not memory.** Hugging Face's own Spaces overview
now states that Docker Spaces require a paid plan to create — PRO for a personal account,
Team or Enterprise for an organization — and free personal accounts are limited to
Gradio Spaces on ZeroGPU. Community reports put the change around July 2026 and quote the
refusal text: "Static Spaces are free for everyone, but hosting Gradio and Docker Spaces
on free cpu-basic requires a PRO subscription." Existing free Docker Spaces appear to keep
running, but a new one does not. So either PRO is needed, or this same image goes to
another host — it is a plain CPU container listening on `$PORT`, so Render, Fly.io, Koyeb
and Cloud Run all take it unchanged.

## 1. Create the model repo and upload the weights

Weights are not in git (`models/` is gitignored) and are not baked into the image. They
belong in a Hugging Face **model** repo, separate from the Space.

Source of the files: the Colab notebook
`notebooks/AMPscan_v32_Colab_GPU_Training.ipynb`, whose last cell tars `models/v3` and
`models/v31` into `ampscan_v32_gpu_models.tar.gz` under `MyDrive/AMPscan_v32/`. Extract
that tarball at the repository root first.

Fast mode needs exactly two files, laid out under a `v31/` prefix in the model repo:

| File in the model repo | Size | Source |
|---|---|---|
| `v31/ampscan_fast_student.onnx` | 1,604.6 KB (1.57 MB) | `models/v31/` |
| `v31/engine_config.json` | ~2 KB | `models/v31/` |

Sizes are from `onnx_artifacts.student.onnx_kb` in
`reports/v31_benchmark/metrics_v31.json`, which records the exported artifact.

Optional, only for a deep-capable image (`--profile deep`):

| File | Size |
|---|---|
| `v31/v31_multiscale_cnn.onnx` | 523.7 KB |
| `v31/teacher_bundle.joblib` | not recorded; check with `ls -lh` |

Optional multi-task heads (`--profile all`), which enable `potency_mic` and `safety` in
responses: `v3/mic_reg_*.joblib` and `v3/safety_*.joblib`. `ampscan-fetch-weights` skips
these without failing if the repo does not carry them.

`AMPSCAN_MODELS_DIR` sets where weights are written and where the service loads them —
one value for both, so they cannot diverge. A file already in place is reused as it is,
whatever `--revision` says, because nothing records which revision produced it; pass
`--force` when switching revision or repo into the same directory.

```bash
pip install -U "huggingface_hub[cli]"
hf auth login
hf repo create ampscan-v31 --repo-type model --private
hf upload ampscan-v31 models/v31/ampscan_fast_student.onnx v31/ampscan_fast_student.onnx --repo-type model
hf upload ampscan-v31 models/v31/engine_config.json v31/engine_config.json --repo-type model
```

`engine_config.json` is also recoverable without the tarball: it is embedded verbatim as
the `engine_config` key of `reports/v31_benchmark/metrics_v31.json`. The `.onnx` is not,
so the tarball (or a retrain) is the only source for it.

## 2. Create the Space

1. New Space → SDK **Docker** → blank template → hardware CPU Basic.
2. Push the repository to the Space remote, with the Space README in place:

```bash
git clone https://huggingface.co/spaces/<user>/ampscan-api /tmp/ampscan-space
# Copy the application source the Dockerfile expects
cd /path/to/AMP-SCAN
rsync -a --exclude .git Dockerfile .dockerignore ampscan services deploy \
      reports/v31_benchmark reports/v3_benchmark /tmp/ampscan-space/
mkdir -p /tmp/ampscan-space/data/splits_v3
cp data/splits_v3/split_stats_v3.json /tmp/ampscan-space/data/splits_v3/
cp deploy/space/README.md /tmp/ampscan-space/README.md   # front matter: sdk, app_port
cd /tmp/ampscan-space && git add -A && git commit -m "AMPscan v3.1 fast API" && git push
```

The Space's `README.md` must carry the YAML front matter in `deploy/space/README.md`
(`sdk: docker`, `app_port: 7860`); without it the Space will not boot as a Docker Space.
Keep the repository's own `README.md` out of the Space.

3. Settings → Variables and secrets:

| Name | Kind | Value |
|---|---|---|
| `AMPSCAN_WEIGHTS_REPO` | variable | `<user>/ampscan-v31` |
| `HF_TOKEN` | secret | a read token, only while the model repo is private |
| `AMPSCAN_CORS_ORIGINS` | variable | `https://<your-app>.vercel.app` |
| `AMPSCAN_CORS_ORIGIN_REGEX` | variable | optional, for preview URLs |

The entrypoint fetches the weights on every container start (about 1.6 MB, a second or
two) rather than baking them in, so rotating weights means pushing to the model repo and
restarting the Space, not rebuilding the image. A Space on free hardware sleeps after
inactivity, so the first request after a sleep pays container start plus that fetch.

4. Check `https://<user>-<space>.hf.space/health`. `ready: true` means the weights
   arrived. `"status": "degraded_missing_weights"` means they did not: check
   `AMPSCAN_WEIGHTS_REPO`, the token, and the `v31/` prefix in the model repo.
   `deep_stack_installed` and `teacher_artifacts_present` are reported separately, so a
   503 on `cascade` tells you whether the libraries or the weights are what is missing.

## 3. Caveat on the numbers above

The memory and latency figures were measured against a **stand-in** ONNX graph (a 497×1
MatMul), because the real 1.57 MB student is not in the repository and this environment
cannot reach huggingface.co. The real graph is a 700-tree LightGBM ensemble, which ONNX
Runtime expands in memory beyond its on-disk size; expect roughly 200–250 MB RSS rather
than 179 MB, and throughput in line with the 76,257 seq/s recorded in
`reports/v31_benchmark/metrics_v31.json` for 4 cores. Neither figure is close to 16 GB.
Re-run `/health` and a batch call after the first real deployment to confirm.

## 4. Point the frontend at the Space

Two options, both supported by `frontend/lib/ampscanClient.ts`, which reads
`NEXT_PUBLIC_API_URL`:

**Direct (no proxy hop).** On Vercel set

```
NEXT_PUBLIC_API_URL=https://<user>-<space>.hf.space
```

The browser then calls the Space directly, so `AMPSCAN_CORS_ORIGINS` on the Space must
list the Vercel origin.

**Proxied (no CORS at all).** Leave `NEXT_PUBLIC_API_URL=/api` and set

```
API_ORIGIN=https://<user>-<space>.hf.space
```

`frontend/next.config.mjs` rewrites `/api/*` to `API_ORIGIN`, so calls stay same-origin
and CORS never applies. This adds a Vercel hop to every request.

`API_ORIGIN` is read at build time by the rewrite, and `NEXT_PUBLIC_API_URL` is inlined
into the client bundle, so a change to either needs a redeploy, not just a restart.

## 5. Building a deep-capable image

Stage 2 needs `torch`, `transformers`, `lightgbm`, `shap` and `scikit-learn`, pulls the
ESM-2 35M backbone from Hugging Face on first use, and wants more than 2 vCPU to be
pleasant. To build one: add `torch --index-url https://download.pytorch.org/whl/cpu`,
`transformers`, `lightgbm`, `shap` and `scikit-learn` to `requirements.txt`, set
`AMPSCAN_WEIGHTS_PROFILE=deep` and `AMPSCAN_DEFAULT_MODE=cascade`, and expect several GB.
CPU-only torch alone is around 200 MB as a wheel and far more unpacked.
