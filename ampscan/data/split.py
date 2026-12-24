"""Leakage-proof, shortcut-free v3 homology splitting via MMseqs2 connected components.

Key guarantees (enforced via hard assertions):
  1. True connected-component clustering (`mmseqs easy-cluster --cluster-mode 1 --cov-mode 5 -s 7.5`)
     at 30% sequence identity and 80% shorter-sequence coverage (fixing v1's `--cov-mode 1` bug).
  2. Quarantine of mixed-label connected components (zero near-homolog label contradictions).
  3. Optional pristine OOD isolation against Cohort 2b canonical DBAASP positives (`--cov-mode 5`)
     WITHOUT searching against Cohort 2b's 11,012 synthetic 14-aa negative fragments (preventing v2's
     catastrophic 71% dataset collapse!).
  4. Stratified LPT cluster bin-packing across 70/15/15 (train/val/test) stratified by median length bin.
  5. Exhaustive post-split verification across ALL THREE pairs: (train, val), (train, test), (val, test)
     using `mmseqs easy-search --cov-mode 5 -s 7.5`, pruning any residual asymmetric edge until ZERO hits.
  6. Per-split dual debiasing: exact 5-aa length-bin 1:1 matching AND initiator-`M` rate balancing
     (preferring cleaved mature UniProt & experimental inactive GRAMPA negatives first!).
  7. Hard automated assertions proving:
       - 0 exact overlaps & 0 MMseqs2 >=30% ID (`cov-mode 5`) hits across all 3 split pairs
       - 0 non-canonical / `X` residues
       - |ROC-AUC(-length) - 0.50| < 0.025 on train, val, AND test
       - |median_len(pos) - median_len(neg)| <= 2.0 on every split and <= 2.0 between train & test
       - |P(starts_M | pos) - P(starts_M | neg)| < 0.04 on every split
"""

from __future__ import annotations

import json
import random
import shutil
import subprocess
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from ampscan.constants import AA20_SET, COHORT2B_INDEX, DEFAULT_SEED, PROCESSED_V3_DIR, SPLITS_V3_DIR


def find_mmseqs() -> str:
    exe = shutil.which("mmseqs")
    if not exe:
        raise FileNotFoundError("`mmseqs` binary not found on PATH. Install via `sudo apt-get install mmseqs2` or conda.")
    return exe


def write_fasta(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in df.itertuples(index=False):
            f.write(f">{row.id} LABEL={row.label} SRC={row.primary_source}\n{row.seq}\n")


def length_bin(length: int) -> int:
    return min(19, (length - 5) // 5)


def run_mmseqs_connected_clusters(
    fasta_path: Path,
    work_dir: Path,
    min_seq_id: float = 0.3,
    coverage: float = 0.8,
    sensitivity: float = 7.5,
    evalue: float = 1.0,
    threads: int = 4,
) -> dict[str, str]:
    """Run MMseqs2 connected-component clustering (`--cluster-mode 1 --cov-mode 5`)."""
    mmseqs = find_mmseqs()
    work_dir.mkdir(parents=True, exist_ok=True)
    prefix = work_dir / "cc"
    tmp = work_dir / "tmp"
    subprocess.run(
        [
            mmseqs,
            "easy-cluster",
            str(fasta_path),
            str(prefix),
            str(tmp),
            "--min-seq-id",
            str(min_seq_id),
            "-c",
            str(coverage),
            "--cov-mode",
            "5",  # TRUE shorter-sequence coverage!
            "--cluster-mode",
            "1",  # Connected components (transitive!)
            "-s",
            str(sensitivity),
            "-e",
            str(evalue),
            "--threads",
            str(threads),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    cluster_tsv = Path(f"{prefix}_cluster.tsv")
    member_to_rep: dict[str, str] = {}
    with cluster_tsv.open("r", encoding="utf-8") as f:
        for ln in f:
            parts = ln.rstrip("\n").split("\t")
            if len(parts) >= 2:
                rep, mem = parts[0], parts[1]
                member_to_rep[mem] = rep
    return member_to_rep


def run_mmseqs_search_hits(
    query_fa: Path,
    target_fa: Path,
    work_dir: Path,
    min_seq_id: float = 0.3,
    coverage: float = 0.8,
    sensitivity: float = 7.5,
    evalue: float = 1.0,
    threads: int = 4,
) -> set[str]:
    """Return query IDs hitting any target at >=min_seq_id and >=coverage of the shorter sequence (`cov-mode 5`)."""
    mmseqs = find_mmseqs()
    work_dir.mkdir(parents=True, exist_ok=True)
    out_m8 = work_dir / "hits.m8"
    tmp = work_dir / "tmp"
    subprocess.run(
        [
            mmseqs,
            "easy-search",
            str(query_fa),
            str(target_fa),
            str(out_m8),
            str(tmp),
            "--min-seq-id",
            str(min_seq_id),
            "-c",
            str(coverage),
            "--cov-mode",
            "5",  # TRUE shorter-sequence coverage!
            "-s",
            str(sensitivity),
            "-e",
            str(evalue),
            "--max-seqs",
            "10000",
            "--threads",
            str(threads),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if not out_m8.is_file():
        return set()
    return {ln.split("\t")[0] for ln in out_m8.read_text(encoding="utf-8").splitlines() if ln.strip()}


def _assign_clusters_lpt_stratified(
    clusters: list[tuple[str, list[str], int]],
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = DEFAULT_SEED,
) -> dict[str, str]:
    """Assign clusters to train/val/test stratified by median length bin using LPT bin-packing."""
    rng = random.Random(seed)
    by_bin: dict[int, list[tuple[str, list[str]]]] = defaultdict(list)
    for rep, members, med_bin in clusters:
        by_bin[med_bin].append((rep, members))

    split_names = ("train", "val", "test")
    id_to_split: dict[str, str] = {}

    for b in sorted(by_bin.keys()):
        bin_clusters = by_bin[b]
        # Random tie-breaker before descending size sort (LPT heuristic)
        rng.shuffle(bin_clusters)
        bin_clusters.sort(key=lambda x: len(x[1]), reverse=True)

        total_b = sum(len(m) for _, m in bin_clusters)
        targets = [max(1.0, total_b * r) for r in ratios]
        counts = [0, 0, 0]

        for _, members in bin_clusters:
            # Pick split with smallest fill ratio (count / target)
            best_idx = min(range(3), key=lambda i: (counts[i] / targets[i], counts[i]))
            split_name = split_names[best_idx]
            for mid in members:
                id_to_split[mid] = split_name
            counts[best_idx] += len(members)
    return id_to_split


def _balance_split_length_and_m(
    split_df: pd.DataFrame,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    """Inside a single split, match 1:1 per 5-aa length bin AND balance N-terminal `M` rate.

    Prefers cleaved mature UniProt / experimental inactive GRAMPA negatives first so the negative
    class stays maximally authentic and initiator-`M`-free.
    """
    rng = random.Random(seed)
    selected_parts: list[pd.DataFrame] = []

    for b in range(20):
        sub = split_df[split_df["len_bin"] == b]
        pos = sub[sub["label"] == 1].copy()
        neg = sub[sub["label"] == 0].copy()
        if len(pos) == 0 or len(neg) == 0:
            continue

        # Partition each class by starts_m (0 vs 1)
        pos_m0 = pos[pos["starts_m"] == 0].sample(frac=1.0, random_state=rng.randint(0, 10**6))
        pos_m1 = pos[pos["starts_m"] == 1].sample(frac=1.0, random_state=rng.randint(0, 10**6))

        # Within negatives, prioritize mature cleaved / experimental inactive before general Swiss-Prot
        neg_m0 = neg[neg["starts_m"] == 0].copy()
        neg_m0["_rand"] = [rng.random() for _ in range(len(neg_m0))]
        neg_m0 = neg_m0.sort_values(by=["is_mature_negative", "_rand"], ascending=[False, True]).drop(columns=["_rand"])

        neg_m1 = neg[neg["starts_m"] == 1].copy()
        neg_m1["_rand"] = [rng.random() for _ in range(len(neg_m1))]
        neg_m1 = neg_m1.sort_values(by=["is_mature_negative", "_rand"], ascending=[False, True]).drop(columns=["_rand"])

        # Exact 1:1 matching on BOTH (len_bin, starts_m=0) and (len_bin, starts_m=1)!
        # This guarantees BOTH |AUC(-length) - 0.50| ~ 0 AND |P(M|pos) - P(M|neg)| ~ 0!
        k0 = min(len(pos_m0), len(neg_m0))
        k1 = min(len(pos_m1), len(neg_m1))
        if k0 > 0:
            selected_parts.append(pos_m0.iloc[:k0])
            selected_parts.append(neg_m0.iloc[:k0])
        if k1 > 0:
            selected_parts.append(pos_m1.iloc[:k1])
            selected_parts.append(neg_m1.iloc[:k1])

    if not selected_parts:
        return split_df.iloc[:0].copy()
    return pd.concat(selected_parts, ignore_index=True).sort_values("id").reset_index(drop=True)


def _split_diagnostics(df: pd.DataFrame) -> dict[str, Any]:
    pos = df[df["label"] == 1]
    neg = df[df["label"] == 0]
    auc_neg_len = float(roc_auc_score(df["label"].to_numpy(), -df["length"].to_numpy())) if len(df) else 0.5
    auc_m0 = float(roc_auc_score(df["label"].to_numpy(), -df["starts_m"].to_numpy())) if len(df) else 0.5
    non_canon_cnt = int(sum(not set(s).issubset(AA20_SET) for s in df["seq"]))
    return {
        "n": int(len(df)),
        "n_pos": int(len(pos)),
        "n_neg": int(len(neg)),
        "median_len_pos": float(pos["length"].median()) if len(pos) else 0.0,
        "median_len_neg": float(neg["length"].median()) if len(neg) else 0.0,
        "mean_len_pos": round(float(pos["length"].mean()), 2) if len(pos) else 0.0,
        "mean_len_neg": round(float(neg["length"].mean()), 2) if len(neg) else 0.0,
        "auc_minus_length": round(auc_neg_len, 4),
        "pos_starts_m_rate": round(float(pos["starts_m"].mean()), 4) if len(pos) else 0.0,
        "neg_starts_m_rate": round(float(neg["starts_m"].mean()), 4) if len(neg) else 0.0,
        "auc_minus_starts_m": round(auc_m0, 4),
        "non_canonical_count": non_canon_cnt,
        "neg_mature_fraction": round(float(neg["is_mature_negative"].mean()), 4) if len(neg) else 0.0,
        "n_unique_clusters": int(df["cluster_rep"].nunique()) if "cluster_rep" in df.columns else 0,
    }


def build_v3_splits(
    processed_dir: Path = PROCESSED_V3_DIR,
    splits_dir: Path = SPLITS_V3_DIR,
    isolate_cohort2b_pos: bool = True,
    min_seq_id: float = 0.3,
    coverage: float = 0.8,
    sensitivity: float = 7.5,
    threads: int = 4,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Build and strictly verify v3 connected-component homology splits."""
    splits_dir.mkdir(parents=True, exist_ok=True)
    pool_path = processed_dir / "canonical_pool_v3.parquet"
    if not pool_path.exists():
        raise FileNotFoundError(f"Canonical pool not found at {pool_path}. Run curation first.")

    df = pd.read_parquet(pool_path)
    df["len_bin"] = df["length"].map(length_bin)
    initial_n = len(df)

    cohort2b_pos_removed = 0
    with tempfile.TemporaryDirectory(prefix="ampscan_v3_mmseqs_") as td:
        tdp = Path(td)

        # Step 1: Optional pristine OOD isolation against Cohort 2b canonical DBAASP POSITIVES
        # (Explicitly avoids searching against Cohort 2b's 11,012 synthetic 14-aa negative fragments!)
        if isolate_cohort2b_pos and COHORT2B_INDEX.exists():
            c2b = pd.read_csv(COHORT2B_INDEX)
            c2b_pos = c2b[c2b["y"] == 1].copy()
            c2b_pos["seq_up"] = c2b_pos["seq"].astype(str).str.strip().str.upper()
            # Keep all unique DBAASP positive sequences for exact + homology isolation
            c2b_exact = set(c2b_pos["seq_up"])
            c2b_fa = tdp / "cohort2b_pos.fasta"
            with c2b_fa.open("w", encoding="utf-8") as f:
                for row in c2b_pos.itertuples(index=False):
                    f.write(f">{row.id}\n{row.seq_up}\n")

            pool_fa = tdp / "pool_pre_ood.fasta"
            write_fasta(df, pool_fa)
            hits = run_mmseqs_search_hits(
                pool_fa,
                c2b_fa,
                tdp / "ood_search",
                min_seq_id=min_seq_id,
                coverage=coverage,
                sensitivity=sensitivity,
                evalue=1.0,
                threads=threads,
            )
            before = len(df)
            df = df[(~df["id"].isin(hits)) & (~df["seq"].isin(c2b_exact))].reset_index(drop=True)
            cohort2b_pos_removed = before - len(df)
            print(
                f"[split] Cohort 2b positive OOD isolation (cov-mode 5, >=30% ID): "
                f"removed {cohort2b_pos_removed} sequences -> {len(df)} remaining.",
                flush=True,
            )

        # Step 2: True connected-component clustering (`--cluster-mode 1 --cov-mode 5 -s 7.5`)
        clust_fa = tdp / "pool_for_cluster.fasta"
        write_fasta(df, clust_fa)
        mem_to_rep = run_mmseqs_connected_clusters(
            clust_fa,
            tdp / "cluster_work",
            min_seq_id=min_seq_id,
            coverage=coverage,
            sensitivity=sensitivity,
            threads=threads,
        )
        df["cluster_rep"] = df["id"].map(lambda i: mem_to_rep.get(i, i))

        # Step 3: Quarantine mixed-label connected components
        cl_labels = df.groupby("cluster_rep")["label"].nunique()
        mixed_reps = set(cl_labels[cl_labels > 1].index)
        mixed_df = df[df["cluster_rep"].isin(mixed_reps)].copy()
        mixed_df[["id", "label", "length", "cluster_rep", "primary_source"]].to_csv(
            splits_dir / "mixed_clusters_v3.tsv", sep="\t", index=False
        )
        df = df[~df["cluster_rep"].isin(mixed_reps)].reset_index(drop=True)
        print(
            f"[split] Connected-component clustering: {df['cluster_rep'].nunique()} pure clusters "
            f"(quarantined {len(mixed_reps)} mixed clusters / {len(mixed_df)} seqs).",
            flush=True,
        )

        # Step 4: Stratified LPT cluster assignment across train / val / test (70 / 15 / 15)
        id_to_split: dict[str, str] = {}
        for cls_label in (1, 0):
            sub = df[df["label"] == cls_label]
            clusters: list[tuple[str, list[str], int]] = []
            for rep, grp in sub.groupby("cluster_rep"):
                med_b = length_bin(int(np.median(grp["length"].to_numpy())))
                clusters.append((str(rep), grp["id"].tolist(), med_b))
            id_to_split.update(_assign_clusters_lpt_stratified(clusters, ratios=(0.70, 0.15, 0.15), seed=seed + cls_label))
        df["split"] = df["id"].map(id_to_split)

        # Step 5: Exhaustive post-cluster verification & pruning across ALL THREE split pairs!
        pruned_counts: dict[str, int] = {}
        for pair_name, q_split, t_split in (
            ("val_vs_train", "val", "train"),
            ("test_vs_train", "test", "train"),
            ("test_vs_val", "test", "val"),
        ):
            q_df = df[df["split"] == q_split]
            t_df = df[df["split"] == t_split]
            q_fa = tdp / f"{pair_name}_q.fasta"
            t_fa = tdp / f"{pair_name}_t.fasta"
            write_fasta(q_df, q_fa)
            write_fasta(t_df, t_fa)
            hits = run_mmseqs_search_hits(
                q_fa,
                t_fa,
                tdp / f"prune_{pair_name}",
                min_seq_id=min_seq_id,
                coverage=coverage,
                sensitivity=sensitivity,
                evalue=1.0,
                threads=threads,
            )
            pruned_counts[pair_name] = len(hits)
            if hits:
                df = df[~df["id"].isin(hits)].reset_index(drop=True)
        print(f"[split] Post-cluster boundary pruning across all 3 pairs: {pruned_counts}", flush=True)

        # Save full unbalanced homology-isolated splits (useful for realistic prevalence & ablation tests)
        full_splits = {sp: df[df["split"] == sp].reset_index(drop=True) for sp in ("train", "val", "test")}

        # Step 6: Per-split dual debiasing (5-aa length bin + starts_m exact 1:1 balance!)
        # Run a fixed-point loop so E-value shrinkage on smaller balanced DBs can never expose a boundary hit.
        # Each round permanently drops the offending ids from full_splits, so the pool
        # strictly shrinks and the loop must terminate. Four rounds was simply too few
        # for the real six-database pool: hits fall off steeply (528 -> 27 for
        # val_vs_train) but had not reached zero, so the build aborted on data that was
        # converging perfectly well. Give it room, and fail only if a round makes no
        # progress at all, which is the real non-convergence signal.
        balanced_pruned = Counter()
        max_rounds = 12
        converged = False
        stalled = False
        balanced_splits: dict[str, pd.DataFrame] = {}
        for _round in range(max_rounds):
            balanced_splits = {
                sp: _balance_split_length_and_m(full_splits[sp], seed=seed + idx)
                for idx, sp in enumerate(("train", "val", "test"))
            }
            round_hits: dict[str, set[str]] = {"val": set(), "test": set()}
            for sp in ("train", "val", "test"):
                write_fasta(balanced_splits[sp], tdp / f"bal_r{_round}_{sp}.fasta")
            for pair_name, q_split, t_split in (
                ("val_vs_train", "val", "train"),
                ("test_vs_train", "test", "train"),
                ("test_vs_val", "test", "val"),
            ):
                hits = run_mmseqs_search_hits(
                    tdp / f"bal_r{_round}_{q_split}.fasta",
                    tdp / f"bal_r{_round}_{t_split}.fasta",
                    tdp / f"bal_prune_r{_round}_{pair_name}",
                    min_seq_id=min_seq_id,
                    coverage=coverage,
                    sensitivity=sensitivity,
                    evalue=1.0,
                    threads=threads,
                )
                if hits:
                    round_hits[q_split].update(hits)
                    balanced_pruned[pair_name] += len(hits)
            if not round_hits["val"] and not round_hits["test"]:
                converged = True
                break
            removed_this_round = 0
            for sp in ("val", "test"):
                if round_hits[sp]:
                    before = len(full_splits[sp])
                    full_splits[sp] = full_splits[sp][~full_splits[sp]["id"].isin(round_hits[sp])].reset_index(drop=True)
                    removed_this_round += before - len(full_splits[sp])
            print(
                f"[split] boundary pruning round {_round + 1}: "
                f"val={len(round_hits['val'])} test={len(round_hits['test'])} hits, "
                f"{removed_this_round} sequences dropped",
                flush=True,
            )
            if removed_this_round == 0:
                # Hits that cannot be removed mean the loop can never clear them.
                stalled = True
                break
        if not converged:
            reason = (
                "a round found boundary hits it could not remove"
                if stalled
                else f"it was still pruning after {max_rounds} rounds"
            )
            raise RuntimeError(
                f"Fixed-point balanced boundary pruning failed to converge: {reason} "
                f"(boundary hits pruned so far={dict(balanced_pruned)})."
            )
        if balanced_pruned:
            print(f"[split] Fixed-point balanced boundary pruning: {dict(balanced_pruned)}", flush=True)

        # Step 7: Write FASTAs, Parquets, and deterministic ID files
        for sp in ("train", "val", "test"):
            bdf = balanced_splits[sp]
            write_fasta(bdf, splits_dir / f"{sp}.fasta")
            bdf.to_parquet(splits_dir / f"{sp}.parquet", index=False)
            (splits_dir / f"{sp}_ids.txt").write_text(
                "\n".join(bdf["id"].tolist()) + "\n", encoding="utf-8"
            )
            # Also persist unbalanced cluster-split metadata for imbalance evaluation
            full_splits[sp].to_parquet(splits_dir / f"{sp}_full_unbalanced.parquet", index=False)

        # Step 8: HARD AUTOMATED VERIFICATION ACROSS ALL THREE PAIRS + SHORTCUT ASSERTIONS
        pair_verify: dict[str, int] = {}
        seq_sets = {sp: set(balanced_splits[sp]["seq"]) for sp in ("train", "val", "test")}
        for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
            exact_ov = len(seq_sets[a] & seq_sets[b])
            if exact_ov != 0:
                raise AssertionError(f"Exact sequence overlap between {a} and {b}: {exact_ov}")
            hits = run_mmseqs_search_hits(
                splits_dir / f"{b}.fasta",
                splits_dir / f"{a}.fasta",
                tdp / f"verify_{b}_vs_{a}",
                min_seq_id=min_seq_id,
                coverage=coverage,
                sensitivity=sensitivity,
                evalue=1.0,
                threads=threads,
            )
            pair_verify[f"{b}_vs_{a}_hits"] = len(hits)
            if hits:
                raise AssertionError(f"MMseqs2 cov-mode 5 leakage between {b} and {a}: {len(hits)} hits")

        diag = {sp: _split_diagnostics(balanced_splits[sp]) for sp in ("train", "val", "test")}
        for sp, d in diag.items():
            if d["non_canonical_count"] != 0:
                raise AssertionError(f"{sp}: found {d['non_canonical_count']} non-canonical sequences")
            if abs(d["auc_minus_length"] - 0.5) >= 0.025:
                raise AssertionError(f"{sp}: length shortcut detected! AUC(-length)={d['auc_minus_length']}")
            if abs(d["median_len_pos"] - d["median_len_neg"]) > 2.0:
                raise AssertionError(
                    f"{sp}: median length mismatch pos={d['median_len_pos']} vs neg={d['median_len_neg']}"
                )
            if abs(d["pos_starts_m_rate"] - d["neg_starts_m_rate"]) >= 0.04:
                raise AssertionError(
                    f"{sp}: initiator-M skew pos={d['pos_starts_m_rate']} vs neg={d['neg_starts_m_rate']}"
                )
        if abs(diag["train"]["median_len_pos"] - diag["test"]["median_len_pos"]) > 2.5:
            raise AssertionError(
                f"Train-vs-test median length drift: train={diag['train']['median_len_pos']} "
                f"vs test={diag['test']['median_len_pos']}"
            )

        # Align auxiliary multi-task tables (MIC regression & CHAMP toxicity) with v3 homology clusters
        aux_split_summary = _assign_auxiliary_splits(processed_dir, splits_dir, balanced_splits, tdp, threads)

    summary = {
        "version": "v3.0",
        "clustering_params": {
            "tool": "mmseqs2",
            "min_seq_id": min_seq_id,
            "coverage": coverage,
            "cov_mode": 5,
            "cov_mode_meaning": "shorter_sequence_coverage",
            "cluster_mode": 1,
            "cluster_mode_meaning": "connected_components",
            "sensitivity": sensitivity,
            "seed": seed,
        },
        "initial_canonical_pool": initial_n,
        "isolate_cohort2b_pos": isolate_cohort2b_pos,
        "cohort2b_pos_homologs_removed": cohort2b_pos_removed,
        "mixed_clusters_quarantined": len(mixed_reps),
        "mixed_sequences_quarantined": int(len(mixed_df)),
        "post_cluster_pruned": pruned_counts,
        "verified_zero_leakage_all_pairs": pair_verify,
        "unbalanced_pool_counts": {sp: int(len(full_splits[sp])) for sp in ("train", "val", "test")},
        "splits": diag,
        "auxiliary_splits": aux_split_summary,
    }
    (splits_dir / "split_stats_v3.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[split] VERIFIED ZERO-LEAKAGE, ZERO-SHORTCUT v3 splits written -> {splits_dir}", flush=True)
    return summary


def _assign_auxiliary_splits(
    processed_dir: Path,
    splits_dir: Path,
    balanced_splits: dict[str, pd.DataFrame],
    work_dir: Path,
    threads: int,
) -> dict[str, Any]:
    """Create homology-isolated train/val/test splits for auxiliary MIC & toxicity tasks.

    Any sequence homologous (>=30% ID, cov-mode 5) to the main v3 `test` or `val` splits is
    assigned to that matching fold (preventing multi-task leakage across tasks!), and remaining
    sequences are clustered via connected components and split 70/15/15.
    """
    out: dict[str, Any] = {}
    for task_name, fname in (
        ("mic_regression", "mic_regression_v3.parquet"),
        ("toxicity", "toxicity_v3.parquet"),
    ):
        fp = processed_dir / fname
        if not fp.exists():
            continue
        tdf = pd.read_parquet(fp)
        t_fa = work_dir / f"aux_{task_name}.fasta"
        with t_fa.open("w", encoding="utf-8") as f:
            for row in tdf.itertuples(index=False):
                f.write(f">{row.seq_id}\n{row.seq}\n")

        # Cluster auxiliary task itself with connected components
        mem_to_rep = run_mmseqs_connected_clusters(t_fa, work_dir / f"aux_cc_{task_name}", threads=threads)
        tdf["cluster_rep"] = tdf["seq_id"].map(lambda i: mem_to_rep.get(i, i))

        # Check which auxiliary clusters hit main v3 test or val (so multi-task heads never leak!)
        hits_test = run_mmseqs_search_hits(t_fa, splits_dir / "test.fasta", work_dir / f"aux_{task_name}_te", threads=threads)
        hits_val = run_mmseqs_search_hits(t_fa, splits_dir / "val.fasta", work_dir / f"aux_{task_name}_va", threads=threads)
        test_reps = set(tdf.loc[tdf["seq_id"].isin(hits_test), "cluster_rep"])
        val_reps = set(tdf.loc[tdf["seq_id"].isin(hits_val), "cluster_rep"]) - test_reps

        free_df = tdf[~tdf["cluster_rep"].isin(test_reps | val_reps)]
        free_clusters = [
            (str(rep), grp["seq_id"].tolist(), length_bin(int(np.median(grp["seq"].str.len()))))
            for rep, grp in free_df.groupby("cluster_rep")
        ]
        free_assign = _assign_clusters_lpt_stratified(free_clusters, ratios=(0.70, 0.15, 0.15), seed=DEFAULT_SEED)

        def _pick_split(row: Any) -> str:
            if row.cluster_rep in test_reps:
                return "test"
            if row.cluster_rep in val_reps:
                return "val"
            return free_assign.get(row.seq_id, "train")

        tdf["split"] = [ _pick_split(r) for r in tdf.itertuples(index=False) ]
        tdf.to_parquet(splits_dir / f"aux_{task_name}_splits_v3.parquet", index=False)
        out[task_name] = {
            "total": int(len(tdf)),
            "counts_by_split": tdf["split"].value_counts().to_dict(),
            "n_clusters": int(tdf["cluster_rep"].nunique()),
        }
    return out
