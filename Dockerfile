# AMPscan v3.1 fast-mode inference API — CPU-only container image.
#
# Built for a Hugging Face Space running the Docker SDK, and equally usable on any
# container host (Render, Fly.io, Koyeb, Cloud Run) or locally.
#
# Only `fast` mode ships here: the 497-D biophysical kernel plus the distilled
# LightGBM-in-ONNX student. That path is pure ONNX Runtime + NumPy, so the image
# carries no torch, no transformers and no lightgbm, which keeps it a few hundred MB
# instead of several GB. `cascade` and `deep` return HTTP 503 with an explanatory
# message; see deploy/space/DEPLOY.md to build a deep-capable image.
#
# Weights are NOT baked in and are NOT in git. They are pulled at container start from
# a Hugging Face model repo named by AMPSCAN_WEIGHTS_REPO.
#
# Local build and run:
#   docker build -t ampscan-api .
#   docker run --rm -p 7860:7860 -e AMPSCAN_WEIGHTS_REPO=<user>/ampscan-v31 ampscan-api

FROM python:3.11-slim

# Hugging Face Spaces run the container as UID 1000.
#
# useradd gives /home/user mode 700, which no other UID can even traverse. A host that
# runs the image as a different user then cannot reach the application at all, and
# python reports "No module named 'ampscan'" from a directory that is plainly there.
# Vercel's container runtime does exactly that. 755 keeps the files owned by `user`
# while letting any UID read them; nothing secret lives here, the weights are fetched
# at runtime into a path the running user owns.
RUN useradd -m -u 1000 user && chmod 755 /home/user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    # The repo root is on the import path; the package is not pip-installed, which keeps
    # the heavy training dependencies in pyproject.toml out of the image.
    PYTHONPATH=/home/user/app \
    # Hugging Face caches must live somewhere writable by UID 1000.
    HF_HOME=/home/user/.cache/huggingface \
    # Free Spaces give 2 vCPU, so do not spin up 4 ONNX Runtime threads.
    AMPSCAN_THREADS=2 \
    # A request that names no mode must not fall through to a Stage 2 path this image
    # cannot run.
    AMPSCAN_DEFAULT_MODE=fast \
    AMPSCAN_WEIGHTS_PROFILE=fast \
    # Read by both the weight fetcher and the service, so they agree on one path.
    AMPSCAN_MODELS_DIR=/home/user/app/models \
    PORT=7860

WORKDIR /home/user/app

# Runtime dependencies only, pinned to majors that the v3.1 engine was verified against.
# Deliberately absent: torch, transformers, lightgbm, shap, pandas, pyarrow, scikit-learn.
#
# Installed as root, BEFORE dropping to `user`, so they land in /usr/local rather than
# /home/user/.local. A per-user install is only importable by that UID, and a host that
# runs the image as a different user then starts and dies on "No module named 'uvicorn'".
# Vercel's container runtime does exactly that. A system install works under any UID,
# including the UID 1000 that Hugging Face Spaces uses.
COPY deploy/space/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# The weights directory is written at container start, so it has to be writable by
# whichever UID the host runs as, not just by `user`. Creating it here with open
# permissions is what lets the same image serve a Space running as UID 1000 and a host
# that picks its own UID. Nothing secret is written: these are the public-by-intent
# inference weights, in a container filesystem that is discarded on exit.
RUN mkdir -p /home/user/app/models && chmod 777 /home/user/app/models

USER user

# Application source. data/ and reports/ are needed because /metrics reads the committed
# benchmark JSONs; .dockerignore keeps the large CSV dumps and the frontend out.
COPY --chown=user ampscan ./ampscan
COPY --chown=user services ./services
COPY --chown=user reports/v31_benchmark ./reports/v31_benchmark
COPY --chown=user reports/v3_benchmark ./reports/v3_benchmark
COPY --chown=user data/splits_v3/split_stats_v3.json ./data/splits_v3/split_stats_v3.json
COPY --chown=user deploy/space/entrypoint.sh ./entrypoint.sh

EXPOSE 7860

# A Space restarts the container rather than the process, so fetching weights on start
# costs one ~2 MB download per boot and keeps the image free of model artifacts.
ENTRYPOINT ["bash", "./entrypoint.sh"]
