"""Length-invariant, shortcut-free biophysical feature engine for AMPscan v3.

Explicitly excludes raw sequence `length` and non-canonical `X` channels so tabular models
(LightGBM / CatBoost / RF) learn genuine antimicrobial biochemistry rather than dataset length
or alphabet shortcuts.

Feature groups (497 features total):
  1. AAC (20): Canonical amino acid composition frequencies
  2. DPC (400): Canonical dipeptide composition frequencies
  3. Global & Sliding-Window Amphipathicity (7):
     - global_muH_alpha (100 deg), max_muH_alpha_11, mean_muH_alpha_11,
       global_muH_beta (160 deg), max_muH_beta_9, max_gravy_9, min_gravy_9
  4. Charge, Electrostatics & Thermodynamics (13):
     - charge_density_pH7, disulfide_adj_charge_density, isoelectric_point (pI),
       cationic_frac (K+R), anionic_frac (D+E), kr_ratio (K/(K+R)), hist_frac,
       gravy, boman_index, aliphatic_index, aromatic_frac, hydrophobic_frac,
       polar_uncharged_frac
  5. Cysteine & Structural / Defensin Motifs (6):
     - cys_frac, has_even_cys_ge4, cxc_density, cxxc_density, cxxxc_density,
       pro_gly_flex_frac
  6. Reduced-Alphabet CTD — Composition (21) & Transition (21) across 7 physicochemical scales:
     - hydrophobicity, normalized_vdw_volume, polarity, polarizability,
       charge_group, secondary_structure, solvent_accessibility
  7. Regional Profiles — N-terminal (skipping pos-0 M to prevent ORF shortcut), Core, C-terminal (9):
     - charge_density, gravy, hydrophobic_frac for each region
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from ampscan.constants import AA20, AA20_INDEX

# Kyte-Doolittle hydropathy
KD: dict[str, float] = {
    "I": 4.5, "V": 4.2, "L": 3.8, "F": 2.8, "C": 2.5,
    "M": 1.9, "A": 1.8, "G": -0.4, "T": -0.7, "S": -0.8,
    "W": -0.9, "Y": -1.3, "P": -1.6, "H": -3.2, "E": -3.5,
    "Q": -3.5, "D": -3.5, "N": -3.5, "K": -3.9, "R": -4.5,
}

# Eisenberg consensus hydrophobicity (for hydrophobic moment)
EISENBERG: dict[str, float] = {
    "I": 1.38, "F": 1.19, "V": 1.08, "L": 1.06, "W": 0.81,
    "M": 0.64, "A": 0.62, "G": 0.48, "C": 0.29, "Y": 0.26,
    "P": 0.12, "T": -0.05, "S": -0.18, "H": -0.40, "E": -0.74,
    "N": -0.78, "Q": -0.85, "D": -0.90, "K": -1.50, "R": -2.53,
}

# Radzicka-Wolfenden transfer free energy (kcal/mol) used for Boman index
BOMAN: dict[str, float] = {
    "L": -4.92, "I": -4.92, "V": -4.04, "F": -2.98, "M": -2.35,
    "W": -2.33, "A": -1.81, "C": -1.28, "G": -0.94, "Y": 0.14,
    "T": 2.57, "S": 3.40, "H": 4.66, "Q": 5.54, "K": 5.55,
    "N": 6.64, "E": 6.81, "D": 8.72, "R": 14.92, "P": 0.0,
}

# pKa values (EMBOSS / Lehninger standard)
PKA_NTERM = 9.69
PKA_CTERM = 2.34
PKA_POS = {"K": 10.54, "R": 12.48, "H": 6.04}
PKA_NEG = {"D": 3.90, "E": 4.07, "C": 8.18, "Y": 10.46}

HYDROPHOBIC_SET = frozenset("AILMFWVY")
POLAR_UNCHARGED_SET = frozenset("STNQ")
AROMATIC_SET = frozenset("FWY")

# 7 classic Dubchak / Tomii CTD 3-group reduced alphabets
CTD_SCALES: dict[str, tuple[str, str, str]] = {
    "hydrophobicity": ("RKEDQN", "GASTPHY", "CLVIMFW"),
    "vdw_volume": ("GASTPDC", "NVEQIL", "MHKFRYW"),
    "polarity": ("LIFWCMVY", "PATGS", "HQRKNED"),
    "polarizability": ("GASDT", "CPNVEQIL", "KMHFRYW"),
    "charge_grp": ("KR", "ANCQGHILMFPSTWYV", "DE"),
    "sec_struct": ("EALMQKRH", "VIYCWFT", "GNPSD"),
    "solvent_acc": ("ALFCGIVW", "RKQEND", "MPSTHY"),
}

_CTD_LUT: dict[str, dict[str, int]] = {}
for _scale, (_g0, _g1, _g2) in CTD_SCALES.items():
    lut: dict[str, int] = {}
    for ch in _g0:
        lut[ch] = 0
    for ch in _g1:
        lut[ch] = 1
    for ch in _g2:
        lut[ch] = 2
    _CTD_LUT[_scale] = lut

# Precompute angle tables for fast alpha (100 deg) and beta (160 deg) hydrophobic moment
_ALPHA_RAD = math.radians(100.0)
_BETA_RAD = math.radians(160.0)
_COS_A = np.array([math.cos(i * _ALPHA_RAD) for i in range(128)], dtype=np.float64)
_SIN_A = np.array([math.sin(i * _ALPHA_RAD) for i in range(128)], dtype=np.float64)
_COS_B = np.array([math.cos(i * _BETA_RAD) for i in range(128)], dtype=np.float64)
_SIN_B = np.array([math.sin(i * _BETA_RAD) for i in range(128)], dtype=np.float64)


def _build_feature_names() -> list[str]:
    names: list[str] = []
    names.extend(f"aac_{a}" for a in AA20)
    names.extend(f"dpc_{a}{b}" for a in AA20 for b in AA20)
    names.extend(
        [
            "muh_alpha_global",
            "muh_alpha_w11_max",
            "muh_alpha_w11_mean",
            "muh_beta_global",
            "muh_beta_w9_max",
            "gravy_w9_max",
            "gravy_w9_min",
            "charge_density_ph7",
            "charge_density_disulfide_adj",
            "isoelectric_point",
            "cationic_frac",
            "anionic_frac",
            "kr_ratio",
            "hist_frac",
            "gravy",
            "boman_index",
            "aliphatic_index",
            "aromatic_frac",
            "hydrophobic_frac",
            "polar_uncharged_frac",
            "cys_frac",
            "has_even_cys_ge4",
            "cxc_density",
            "cxxc_density",
            "cxxxc_density",
            "pro_gly_frac",
        ]
    )
    for scale in CTD_SCALES:
        names.extend([f"ctd_c_{scale}_g0", f"ctd_c_{scale}_g1", f"ctd_c_{scale}_g2"])
        names.extend([f"ctd_t_{scale}_01", f"ctd_t_{scale}_02", f"ctd_t_{scale}_12"])
    for reg in ("nterm_no_m", "core", "cterm"):
        names.extend([f"{reg}_charge_density", f"{reg}_gravy", f"{reg}_hydrophobic_frac"])
    return names


FEATURE_NAMES: list[str] = _build_feature_names()
N_FEATURES: int = len(FEATURE_NAMES)


def net_charge(seq: str, ph: float = 7.0, disulfide_paired_cys: bool = False) -> float:
    """Henderson-Hasselbalch net charge at given pH."""
    pos = 1.0 / (1.0 + 10.0 ** (ph - PKA_NTERM))
    neg = 1.0 / (1.0 + 10.0 ** (PKA_CTERM - ph))
    cys_count = seq.count("C")
    free_cys = (cys_count % 2) if (disulfide_paired_cys and cys_count >= 2) else cys_count
    for a, pka in PKA_POS.items():
        c = seq.count(a)
        if c:
            pos += c / (1.0 + 10.0 ** (ph - pka))
    for a, pka in PKA_NEG.items():
        c = free_cys if a == "C" else seq.count(a)
        if c:
            neg += c / (1.0 + 10.0 ** (pka - ph))
    return pos - neg


def isoelectric_point(seq: str) -> float:
    """Binary search for isoelectric point pI in [0.0, 14.0]."""
    lo, hi = 0.0, 14.0
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        if net_charge(seq, ph=mid) > 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _hydrophobic_moment_stats(h_arr: np.ndarray, cos_t: np.ndarray, sin_t: np.ndarray, win: int) -> tuple[float, float, float]:
    """Return `(global_muH, max_win_muH, mean_win_muH)` using exact sequence phase."""
    n = len(h_arr)
    if n == 0:
        return 0.0, 0.0, 0.0
    cx = h_arr * cos_t[:n]
    sy = h_arr * sin_t[:n]
    glob = math.hypot(float(cx.sum()), float(sy.sum())) / n
    if n <= win:
        return glob, glob, glob
    # Sliding window via cumulative sums (O(n))
    csx = np.concatenate(([0.0], np.cumsum(cx)))
    csy = np.concatenate(([0.0], np.cumsum(sy)))
    wx = csx[win:] - csx[:-win]
    wy = csy[win:] - csy[:-win]
    mags = np.hypot(wx, wy) / win
    return glob, float(mags.max()), float(mags.mean())


def _region_profile(sub: str) -> tuple[float, float, float]:
    n = len(sub)
    if n == 0:
        return 0.0, 0.0, 0.0
    # Internal side-chain charge density (excludes terminal groups so regions are comparable)
    pos = sum(1.0 / (1.0 + 10.0 ** (7.0 - PKA_POS[c])) for c in sub if c in PKA_POS)
    neg = sum(1.0 / (1.0 + 10.0 ** (PKA_NEG[c] - 7.0)) for c in sub if c in PKA_NEG)
    q_dens = (pos - neg) / n
    gravy = sum(KD.get(c, 0.0) for c in sub) / n
    h_frac = sum(1 for c in sub if c in HYDROPHOBIC_SET) / n
    return q_dens, gravy, h_frac


def featurize_one(seq: str) -> np.ndarray:
    """Extract 497 length-invariant biophysical features for a canonical AA20 sequence."""
    s = seq.strip().upper()
    # Filter defensively to canonical AA20 (zero X leak even if called on uncleaned input)
    canon = [c for c in s if c in AA20_INDEX]
    L = len(canon)
    vec = np.zeros(N_FEATURES, dtype=np.float32)
    if L == 0:
        return vec
    cs = "".join(canon)

    # 1. AAC (20)
    counts = np.zeros(20, dtype=np.float64)
    idx_seq = [AA20_INDEX[c] for c in canon]
    for i in idx_seq:
        counts[i] += 1.0
    vec[0:20] = (counts / L).astype(np.float32)

    # 2. DPC (400)
    if L >= 2:
        dpc = np.zeros(400, dtype=np.float64)
        for j in range(L - 1):
            dpc[idx_seq[j] * 20 + idx_seq[j + 1]] += 1.0
        vec[20:420] = (dpc / (L - 1)).astype(np.float32)

    # 3. Sliding-window amphipathicity & hydropathy (7)
    e_arr = np.array([EISENBERG[c] for c in canon], dtype=np.float64)
    k_arr = np.array([KD[c] for c in canon], dtype=np.float64)
    muh_a_g, muh_a_max, muh_a_mean = _hydrophobic_moment_stats(e_arr, _COS_A, _SIN_A, win=11)
    muh_b_g, muh_b_max, _ = _hydrophobic_moment_stats(e_arr, _COS_B, _SIN_B, win=9)

    gravy_global = float(k_arr.mean())
    if L > 9:
        csk = np.concatenate(([0.0], np.cumsum(k_arr)))
        w9 = (csk[9:] - csk[:-9]) / 9.0
        gravy_w9_max, gravy_w9_min = float(w9.max()), float(w9.min())
    else:
        gravy_w9_max, gravy_w9_min = gravy_global, gravy_global

    # 4. Electrostatics & Thermodynamics (13)
    q_ph7 = net_charge(cs, ph=7.0, disulfide_paired_cys=False)
    q_ds = net_charge(cs, ph=7.0, disulfide_paired_cys=True)
    pi_val = isoelectric_point(cs)
    n_k, n_r = cs.count("K"), cs.count("R")
    n_d, n_e = cs.count("D"), cs.count("E")
    n_h = cs.count("H")
    cat_frac = (n_k + n_r) / L
    ani_frac = (n_d + n_e) / L
    kr_ratio = (n_k / (n_k + n_r)) if (n_k + n_r) > 0 else 0.5
    boman = sum(BOMAN[c] for c in canon) / L
    # Ikai aliphatic index scaled by /100
    aliphatic = (
        100.0 * (cs.count("A") / L)
        + 290.0 * (cs.count("V") / L)
        + 390.0 * ((cs.count("I") + cs.count("L")) / L)
    ) / 100.0
    arom_frac = sum(1 for c in canon if c in AROMATIC_SET) / L
    hydro_frac = sum(1 for c in canon if c in HYDROPHOBIC_SET) / L
    polar_frac = sum(1 for c in canon if c in POLAR_UNCHARGED_SET) / L

    # 5. Cysteine & Structural / Defensin motifs (6)
    n_cys = cs.count("C")
    cys_frac = n_cys / L
    has_even_cys_ge4 = 1.0 if (n_cys >= 4 and n_cys % 2 == 0) else 0.0
    cxc = sum(1 for j in range(L - 2) if canon[j] == "C" and canon[j + 2] == "C") / max(1, L - 2)
    cxxc = sum(1 for j in range(L - 3) if canon[j] == "C" and canon[j + 3] == "C") / max(1, L - 3)
    cxxxc = sum(1 for j in range(L - 4) if canon[j] == "C" and canon[j + 4] == "C") / max(1, L - 4)
    pg_frac = (cs.count("P") + cs.count("G")) / L

    cursor = 420
    physchem = [
        muh_a_g,
        muh_a_max,
        muh_a_mean,
        muh_b_g,
        muh_b_max,
        gravy_w9_max,
        gravy_w9_min,
        q_ph7 / L,
        q_ds / L,
        pi_val / 14.0,
        cat_frac,
        ani_frac,
        kr_ratio,
        n_h / L,
        gravy_global,
        boman,
        aliphatic,
        arom_frac,
        hydro_frac,
        polar_frac,
        cys_frac,
        has_even_cys_ge4,
        cxc,
        cxxc,
        cxxxc,
        pg_frac,
    ]
    vec[cursor : cursor + len(physchem)] = np.asarray(physchem, dtype=np.float32)
    cursor += len(physchem)

    # 6. CTD Composition (3) + Transition (3) across 7 scales = 42 features
    denom_t = max(1, L - 1)
    for scale in CTD_SCALES:
        lut = _CTD_LUT[scale]
        g = [lut[c] for c in canon]
        c0 = g.count(0) / L
        c1 = g.count(1) / L
        c2 = g.count(2) / L
        t01 = t02 = t12 = 0
        for j in range(L - 1):
            a, b = g[j], g[j + 1]
            if a == b:
                continue
            lo_g, hi_g = (a, b) if a < b else (b, a)
            if lo_g == 0 and hi_g == 1:
                t01 += 1
            elif lo_g == 0 and hi_g == 2:
                t02 += 1
            else:
                t12 += 1
        vec[cursor : cursor + 6] = np.asarray(
            [c0, c1, c2, t01 / denom_t, t02 / denom_t, t12 / denom_t], dtype=np.float32
        )
        cursor += 6

    # 7. Regional profiles (N-term skipping pos-0 M, Core, C-term) = 9 features
    # Skipping leading M prevents re-learning an initiator-Met ORF bias in N-term features
    s_no_m = cs[1:] if (L > 4 and cs[0] == "M") else cs
    L_eff = len(s_no_m)
    k_seg = max(1, L_eff // 3)
    nterm = s_no_m[:k_seg]
    cterm = s_no_m[-k_seg:]
    core = s_no_m[k_seg:-k_seg] if L_eff >= 3 * k_seg and (L_eff - 2 * k_seg) > 0 else s_no_m
    reg_vals = [
        *_region_profile(nterm),
        *_region_profile(core),
        *_region_profile(cterm),
    ]
    vec[cursor : cursor + 9] = np.asarray(reg_vals, dtype=np.float32)
    return vec


_FAST_LIB = None
_FAST_LIB_CHECKED = False


def _load_fast_bio():
    global _FAST_LIB, _FAST_LIB_CHECKED
    if _FAST_LIB_CHECKED:
        return _FAST_LIB
    _FAST_LIB_CHECKED = True
    import ctypes
    from pathlib import Path

    so_path = Path(__file__).resolve().with_name("_fast_bio.so")
    if not so_path.exists():
        return None
    try:
        lib = ctypes.CDLL(str(so_path))
        lib.featurize_batch.argtypes = [
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.featurize_batch.restype = None
        _FAST_LIB = lib
    except OSError:
        _FAST_LIB = None
    return _FAST_LIB


def featurize_many_python(seqs: Sequence[str]) -> np.ndarray:
    """Pure-Python reference batch extractor `(N, 497)` float32."""
    out = np.empty((len(seqs), N_FEATURES), dtype=np.float32)
    for i, s in enumerate(seqs):
        out[i] = featurize_one(s)
    return out


def featurize_many(seqs: Sequence[str], use_fast_c: bool = True) -> np.ndarray:
    """Batch-extract `(N, 497)` float32 matrix (uses OpenMP C kernel when compiled)."""
    n = len(seqs)
    if n == 0:
        return np.empty((0, N_FEATURES), dtype=np.float32)
    lib = _load_fast_bio() if use_fast_c else None
    if lib is None:
        return featurize_many_python(seqs)

    import ctypes

    encoded = [s.encode("ascii", errors="ignore") for s in seqs]
    lengths = np.fromiter((len(b) for b in encoded), dtype=np.int32, count=n)
    offsets = np.empty(n, dtype=np.int32)
    if n > 0:
        offsets[0] = 0
        if n > 1:
            np.cumsum(lengths[:-1], out=offsets[1:])
    flat = b"".join(encoded)
    out = np.empty((n, N_FEATURES), dtype=np.float32)
    lib.featurize_batch(
        flat,
        offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        lengths.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ctypes.c_int32(n),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    return out


def physicochemical_summary(seq: str) -> dict[str, float]:
    """Human-readable biophysical summary for API responses & UI display."""
    s = "".join(c for c in seq.strip().upper() if c in AA20_INDEX)
    L = len(s)
    if L == 0:
        return {}
    e_arr = np.array([EISENBERG[c] for c in s], dtype=np.float64)
    k_arr = np.array([KD[c] for c in s], dtype=np.float64)
    muh_g, muh_11, _ = _hydrophobic_moment_stats(e_arr, _COS_A, _SIN_A, win=11)
    q = net_charge(s, ph=7.0)
    return {
        "length": float(L),
        "net_charge_ph7": round(q, 3),
        "charge_density": round(q / L, 4),
        "isoelectric_point": round(isoelectric_point(s), 2),
        "gravy": round(float(k_arr.mean()), 3),
        "hydrophobic_moment_global": round(muh_g, 3),
        "hydrophobic_moment_max_w11": round(muh_11, 3),
        "boman_index": round(sum(BOMAN[c] for c in s) / L, 3),
        "aromatic_fraction": round(sum(1 for c in s if c in AROMATIC_SET) / L, 4),
        "cys_count": float(s.count("C")),
    }
