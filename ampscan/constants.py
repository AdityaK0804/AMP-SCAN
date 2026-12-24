"""Core constants, alphabets, and canonical project paths for AMPscan v3."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Where trained artifacts live. Overridable so a deployment can keep weights outside the
# source tree; the weight fetcher and the serving code must agree on one value, so both
# read this rather than deriving their own path from ROOT.
MODELS_DIR = Path(os.environ.get("AMPSCAN_MODELS_DIR") or (ROOT / "models"))

DATA_DIR = ROOT / "data"
RAW_V3_DIR = DATA_DIR / "raw_v3"
PROCESSED_V3_DIR = DATA_DIR / "processed_v3"
SPLITS_V3_DIR = DATA_DIR / "splits_v3"
COHORT2B_INDEX = DATA_DIR / "splits" / "dbaasp_ood" / "cohort2b_index.csv"

# Strict canonical 20 L-amino-acid alphabet (zero X shortcut allowed in canonical models)
AA20 = "ACDEFGHIKLMNPQRSTVWY"
AA20_SET = frozenset(AA20)
AA20_INDEX = {aa: idx for idx, aa in enumerate(AA20)}

# Allowed peptide length window (inclusive)
MIN_LEN = 5
MAX_LEN = 100

# Default random seed
DEFAULT_SEED = 42
