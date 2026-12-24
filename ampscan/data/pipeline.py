"""End-to-end CLI entrypoint to curate and build leakage-free v3 datasets & splits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ampscan.constants import DEFAULT_SEED, PROCESSED_V3_DIR, RAW_V3_DIR, SPLITS_V3_DIR
from ampscan.data.curate import curate_v3_corpus
from ampscan.data.split import build_v3_splits


def main() -> None:
    ap = argparse.ArgumentParser(description="Curate real multi-source AMPscan v3 corpus and build verified splits.")
    ap.add_argument("--raw-dir", type=Path, default=RAW_V3_DIR)
    ap.add_argument("--processed-dir", type=Path, default=PROCESSED_V3_DIR)
    ap.add_argument("--splits-dir", type=Path, default=SPLITS_V3_DIR)
    ap.add_argument("--no-isolate-cohort2b", action="store_true", help="Do not exclude Cohort 2b positive homologs.")
    ap.add_argument("--min-seq-id", type=float, default=0.3)
    ap.add_argument("--coverage", type=float, default=0.8)
    ap.add_argument("--sensitivity", type=float, default=7.5)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = ap.parse_args()

    audit = curate_v3_corpus(raw_dir=args.raw_dir, out_dir=args.processed_dir)
    # Persist lightweight curation summary alongside split stats for git tracking
    args.splits_dir.mkdir(parents=True, exist_ok=True)
    (args.splits_dir / "curation_audit_v3.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")

    summary = build_v3_splits(
        processed_dir=args.processed_dir,
        splits_dir=args.splits_dir,
        isolate_cohort2b_pos=not args.no_isolate_cohort2b,
        min_seq_id=args.min_seq_id,
        coverage=args.coverage,
        sensitivity=args.sensitivity,
        threads=args.threads,
        seed=args.seed,
    )
    print(json.dumps(summary["splits"], indent=2))


if __name__ == "__main__":
    main()
