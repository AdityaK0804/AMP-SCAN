"""Fetch AMPscan inference weights from a Hugging Face model repository.

Model weights are never committed to git (`models/` is gitignored). For deployment they
live in a Hugging Face **model** repo, separate from the Space that serves them, and are
pulled down either at image build time or on container start.

Fast mode needs exactly two files:

    models/v31/ampscan_fast_student.onnx   ~1.57 MB  (distilled LightGBM student)
    models/v31/engine_config.json          ~2 KB     (calibrator, conformal q_hat, routing)

Stage 2 (`cascade` / `deep`) additionally needs `v31_multiscale_cnn.onnx` (~0.51 MB) and
`teacher_bundle.joblib`, and the multi-task heads live under `models/v3/`.

Usage:
    ampscan-fetch-weights                       # fast-mode files only
    ampscan-fetch-weights --profile deep        # + CNN ONNX and teacher bundle
    ampscan-fetch-weights --repo me/ampscan-v31 --dest ./models

Environment:
    AMPSCAN_WEIGHTS_REPO   Hugging Face model repo id, e.g. "AdityaK0804/ampscan-v31"
    AMPSCAN_WEIGHTS_REVISION  Optional branch/tag/commit (default "main")
    HF_TOKEN               Access token, only needed while the model repo is private
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

from ampscan.constants import ROOT

# Relative paths inside both the model repo and the local `models/` directory.
FAST_FILES: tuple[str, ...] = (
    "v31/ampscan_fast_student.onnx",
    "v31/engine_config.json",
)

DEEP_FILES: tuple[str, ...] = (
    "v31/v31_multiscale_cnn.onnx",
    "v31/teacher_bundle.joblib",
)

AUX_FILES: tuple[str, ...] = (
    "v3/mic_reg_min_log10_mic.joblib",
    "v3/mic_reg_log10_mic_e_coli.joblib",
    "v3/mic_reg_log10_mic_s_aureus.joblib",
    "v3/mic_reg_log10_mic_p_aeruginosa.joblib",
    "v3/safety_hemolysis.joblib",
    "v3/safety_cytotoxicity.joblib",
    "v3/safety_combined_toxicity.joblib",
)

PROFILES: dict[str, tuple[str, ...]] = {
    "fast": FAST_FILES,
    "deep": FAST_FILES + DEEP_FILES,
    "all": FAST_FILES + DEEP_FILES + AUX_FILES,
}


def fetch_weights(
    repo_id: str,
    dest: Path,
    profile: str = "fast",
    revision: str = "main",
    token: str | None = None,
    optional: tuple[str, ...] = AUX_FILES,
) -> list[Path]:
    """Download the files for `profile` into `dest`, skipping ones already present.

    Files listed in `optional` are skipped with a warning if the repo does not have them,
    so that a repo holding only the binary classifier still satisfies `--profile all`.
    """
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError

    wanted = PROFILES.get(profile)
    if wanted is None:
        raise SystemExit(f"Unknown profile {profile!r}; choose one of {sorted(PROFILES)}.")

    dest.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for rel in wanted:
        target = dest / rel
        if target.exists() and target.stat().st_size > 0:
            print(f"[weights] present, skipping: {target}", flush=True)
            written.append(target)
            continue
        try:
            cached = hf_hub_download(
                repo_id=repo_id,
                filename=rel,
                revision=revision,
                token=token,
                repo_type="model",
            )
        except EntryNotFoundError:
            if rel in optional:
                print(f"[weights] optional file not in {repo_id}: {rel}", flush=True)
                continue
            raise
        target.parent.mkdir(parents=True, exist_ok=True)
        # Copy out of the HF cache so the runtime directory is self-contained and the
        # cache can be dropped from the final image layer.
        shutil.copyfile(cached, target)
        size_mb = target.stat().st_size / 1e6
        print(f"[weights] downloaded {rel} ({size_mb:.2f} MB) -> {target}", flush=True)
        written.append(target)
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch AMPscan weights from a Hugging Face model repo.")
    parser.add_argument(
        "--repo",
        default=os.environ.get("AMPSCAN_WEIGHTS_REPO", ""),
        help="Hugging Face model repo id (or set AMPSCAN_WEIGHTS_REPO).",
    )
    parser.add_argument("--dest", default=str(ROOT / "models"), help="Local models directory.")
    parser.add_argument("--profile", default="fast", choices=sorted(PROFILES))
    parser.add_argument("--revision", default=os.environ.get("AMPSCAN_WEIGHTS_REVISION", "main"))
    parser.add_argument(
        "--allow-missing",
        action="store_true",
        help="Exit 0 instead of failing when --repo is unset (lets a container start degraded).",
    )
    args = parser.parse_args(argv)

    if not args.repo:
        msg = "No model repo given: pass --repo or set AMPSCAN_WEIGHTS_REPO."
        if args.allow_missing:
            print(f"[weights] {msg} Starting without weights; scoring routes will return 503.", flush=True)
            return 0
        print(f"[weights] {msg}", file=sys.stderr)
        return 2

    fetch_weights(
        repo_id=args.repo,
        dest=Path(args.dest),
        profile=args.profile,
        revision=args.revision,
        token=os.environ.get("HF_TOKEN") or None,
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
