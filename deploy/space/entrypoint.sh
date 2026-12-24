#!/usr/bin/env bash
# Container entrypoint: pull inference weights, then serve.
#
# Weights live in a Hugging Face *model* repo, not in git and not in the image. Set
# AMPSCAN_WEIGHTS_REPO to its id (e.g. "AdityaK0804/ampscan-v31"). For a private repo,
# also add an HF_TOKEN secret with read access.
#
# --allow-missing means an unset repo is not fatal: the API still boots and answers
# /health and /metrics, while the five scoring routes return 503. That makes a
# misconfigured Space diagnosable from /health instead of a blank crash log.
set -euo pipefail

python -m ampscan.models.fetch_weights \
  --dest "${AMPSCAN_MODELS_DIR:-/home/user/app/models}" \
  --profile "${AMPSCAN_WEIGHTS_PROFILE:-fast}" \
  --allow-missing

exec uvicorn services.predict_api.main:app \
  --host 0.0.0.0 \
  --port "${PORT:-7860}" \
  --workers "${WEB_CONCURRENCY:-1}" \
  --timeout-keep-alive 75
