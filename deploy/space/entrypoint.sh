#!/usr/bin/env bash
# Container entrypoint: pull inference weights, then serve.
#
# Weights live outside git and outside the image, in one of two places. For a private
# Vercel Blob store set AMPSCAN_WEIGHTS_BLOB_BASE to the store URL plus prefix; on
# Vercel the OIDC token is already in the environment, elsewhere set
# BLOB_READ_WRITE_TOKEN. For a Hugging Face model repo set AMPSCAN_WEIGHTS_REPO to its
# id, plus HF_TOKEN if it is private. Blob wins when both are set.
#
# --allow-missing means an unset repo is not fatal: the API still boots and answers
# /health and /metrics, while the five scoring routes return 503. That makes a
# misconfigured Space diagnosable from /health instead of a blank crash log.
set -euo pipefail

# No --dest: both this command and the service read AMPSCAN_MODELS_DIR, so they cannot
# disagree about where the weights landed.
python -m ampscan.models.fetch_weights \
  --profile "${AMPSCAN_WEIGHTS_PROFILE:-fast}" \
  --allow-missing

# asgi_app is `app` unless AMPSCAN_STRIP_PATH_PREFIX is set, which a host that
# forwards its routing prefix (Vercel sends /api/predict, not /predict) needs.
exec uvicorn services.predict_api.main:asgi_app \
  --host 0.0.0.0 \
  --port "${PORT:-7860}" \
  --workers "${WEB_CONCURRENCY:-1}" \
  --timeout-keep-alive 75
