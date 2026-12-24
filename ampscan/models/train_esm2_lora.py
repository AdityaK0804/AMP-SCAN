"""GPU-ready LoRA fine-tuning trainer for Meta ESM-2 (35M / 150M / 650M) on AMPscan v3/v3.1.

Run on any NVIDIA GPU (e.g., 8 GB VRAM for `esm2_150m`, 16-24 GB for `esm2_650m`):
    ampscan-train-esm2-lora --model esm2_150m --epochs 6 --batch-size 32 --lr 5e-5 --globular-ratio 0.65
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

from ampscan.constants import COHORT2B_INDEX, DEFAULT_SEED, ROOT, SPLITS_V3_DIR
from ampscan.models.calibration import (
    LogitAffineCalibrator,
    SplitConformalClassifier,
    binary_metrics,
    split_val_fit_and_cal,
)
from ampscan.models.esm2 import ESM2LoRAClassifier, _residue_mask, resolve_esm2_name


class PeptideDataset(Dataset):
    def __init__(self, seqs: list[str], labels: np.ndarray):
        self.seqs = seqs
        self.labels = labels.astype(np.float32)

    def __len__(self) -> int:
        return len(self.seqs)

    def __getitem__(self, idx: int) -> tuple[str, float]:
        return self.seqs[idx], float(self.labels[idx])


def make_collate(tokenizer, max_len: int = 104):
    def _collate(batch):
        seqs, ys = zip(*batch)
        enc = tokenizer(
            list(seqs),
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_len,
            add_special_tokens=True,
        )
        res_mask = _residue_mask(enc["input_ids"], enc["attention_mask"], tokenizer)
        return enc["input_ids"], enc["attention_mask"], res_mask, torch.tensor(ys, dtype=torch.float32)

    return _collate


def _make_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_ratio: float = 0.10,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Linear LR warmup followed by cosine decay to 0."""
    total_steps = max(1, int(total_steps))
    warmup_steps = int(round(total_steps * max(0.0, min(0.5, warmup_ratio))))

    def _lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, progress))))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)


@torch.no_grad()
def predict_logits(model: nn.Module, loader: DataLoader, device: torch.device, use_amp: bool) -> np.ndarray:
    model.eval()
    outs: list[np.ndarray] = []
    for input_ids, attn_mask, res_mask, _ in loader:
        input_ids = input_ids.to(device)
        attn_mask = attn_mask.to(device)
        res_mask = res_mask.to(device)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(input_ids, attn_mask, res_mask)
        outs.append(logits.float().cpu().numpy())
    return np.concatenate(outs)


def train_esm2_lora(
    model_key: str = "esm2_150m",
    splits_dir: Path = SPLITS_V3_DIR,
    out_dir: Path = ROOT / "models" / "v3" / "esm2_lora",
    epochs: int = 6,
    batch_size: int = 32,
    lr: float = 5e-5,
    lora_r: int = 8,
    lora_alpha: int = 16,
    target_modules: Sequence[str] = ("query", "value"),
    warmup_ratio: float = 0.10,
    patience: int = 2,
    globular_ratio: float = 0.0,
    seed: int = DEFAULT_SEED,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    tr_base = pd.read_parquet(splits_dir / "train.parquet")
    va_base = pd.read_parquet(splits_dir / "val.parquet")
    te_df = pd.read_parquet(splits_dir / "test.parquet")

    # Optional split-isolated globular negative augmentation (matches v3.1 distribution when > 0)
    if globular_ratio > 0.0:
        from ampscan.models.train_v31_distill import sample_globular_negatives_from_split

        tr_full = pd.read_parquet(splits_dir / "train_full_unbalanced.parquet")
        va_full = pd.read_parquet(splits_dir / "val_full_unbalanced.parquet")
        forbidden: set[str] = set(tr_base["seq"]) | set(va_base["seq"]) | set(te_df["seq"])
        if COHORT2B_INDEX.exists():
            c2b_all = pd.read_csv(COHORT2B_INDEX)
            forbidden |= set(c2b_all["seq"].astype(str).str.strip().str.upper())

        n_tr_glob = int(round(len(tr_base[tr_base["label"] == 1]) * globular_ratio))
        n_va_glob = int(round(len(va_base[va_base["label"] == 1]) * globular_ratio))
        tr_glob = sample_globular_negatives_from_split(
            tr_full, tr_base.loc[tr_base["label"] == 1, "length"].to_numpy(), forbidden, n_tr_glob, seed=seed
        )
        forbidden |= set(tr_glob["seq"])
        va_glob = sample_globular_negatives_from_split(
            va_full, va_base.loc[va_base["label"] == 1, "length"].to_numpy(), forbidden, n_va_glob, seed=seed + 1
        )
        tr_df = pd.concat([tr_base, tr_glob], ignore_index=True)
        va_df = pd.concat([va_base, va_glob], ignore_index=True)
    else:
        tr_df = tr_base
        va_df = va_base

    # Keep checkpoint selection & calibration strictly on val_fit so val_cal stays untouched
    # for Split Conformal q_hat (matching train_v3.py and train_v31_distill.py).
    y_va = va_df["label"].to_numpy(dtype=np.int64)
    val_fit_idx, val_cal_idx = split_val_fit_and_cal(y_va, va_df["cluster_rep"].to_numpy(), seed=seed)
    va_fit_df = va_df.iloc[val_fit_idx].reset_index(drop=True)
    va_cal_df = va_df.iloc[val_cal_idx].reset_index(drop=True)

    hf_id = resolve_esm2_name(model_key)
    tokenizer = AutoTokenizer.from_pretrained(hf_id)
    collate = make_collate(tokenizer)

    tr_loader = DataLoader(PeptideDataset(tr_df["seq"].tolist(), tr_df["label"].to_numpy()), batch_size=batch_size, shuffle=True, collate_fn=collate)
    va_fit_loader = DataLoader(PeptideDataset(va_fit_df["seq"].tolist(), va_fit_df["label"].to_numpy()), batch_size=batch_size * 2, shuffle=False, collate_fn=collate)
    va_cal_loader = DataLoader(PeptideDataset(va_cal_df["seq"].tolist(), va_cal_df["label"].to_numpy()), batch_size=batch_size * 2, shuffle=False, collate_fn=collate)
    te_loader = DataLoader(PeptideDataset(te_df["seq"].tolist(), te_df["label"].to_numpy()), batch_size=batch_size * 2, shuffle=False, collate_fn=collate)

    target_modules_list = list(target_modules)
    model = ESM2LoRAClassifier(
        model_name=model_key,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        target_modules=target_modules_list,
        gradient_checkpointing=(device.type == "cuda"),
    ).to(device)

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-2)
    total_steps = max(1, epochs * len(tr_loader))
    scheduler = _make_warmup_cosine_scheduler(optimizer, total_steps=total_steps, warmup_ratio=warmup_ratio)
    criterion = nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler(enabled=use_amp)

    best_auc = -1.0
    no_imp = 0
    best_path = out_dir / f"{model_key}_lora_best.pt"
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for input_ids, attn_mask, res_mask, y in tr_loader:
            input_ids, attn_mask, res_mask, y = input_ids.to(device), attn_mask.to(device), res_mask.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(input_ids, attn_mask, res_mask)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total_loss += float(loss.item()) * len(y)

        va_fit_logits = predict_logits(model, va_fit_loader, device, use_amp)
        va_fit_probs = 1.0 / (1.0 + np.exp(-va_fit_logits))
        va_m = binary_metrics(va_fit_df["label"].to_numpy(), va_fit_probs)
        rec = {
            "epoch": epoch,
            "train_loss": round(total_loss / len(tr_df), 4),
            "val_fit_auc": va_m["roc_auc"],
            "val_fit_mcc": va_m["mcc"],
        }
        history.append(rec)
        print(
            f"[esm2-lora] epoch={epoch}/{epochs} loss={rec['train_loss']:.4f} "
            f"val_fit_auc={va_m['roc_auc']:.4f} val_fit_mcc={va_m['mcc']:.4f}",
            flush=True,
        )
        if va_m["roc_auc"] > best_auc + 1e-4:
            best_auc = va_m["roc_auc"]
            no_imp = 0
            torch.save(
                {
                    "model_key": model_key,
                    "lora_r": lora_r,
                    "lora_alpha": lora_alpha,
                    "target_modules": target_modules_list,
                    "globular_ratio": globular_ratio,
                    "state_dict": model.state_dict(),
                },
                best_path,
            )
            model.encoder.save_pretrained(out_dir / f"{model_key}_lora_adapter")
        else:
            no_imp += 1
            if patience > 0 and no_imp >= patience:
                print(f"[esm2-lora] early stopping at epoch {epoch} (best val_fit_auc={best_auc:.4f})", flush=True)
                break

    ckpt = torch.load(best_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["state_dict"])
    va_fit_logits = predict_logits(model, va_fit_loader, device, use_amp)
    va_cal_logits = predict_logits(model, va_cal_loader, device, use_amp)
    te_logits = predict_logits(model, te_loader, device, use_amp)

    # Fit scalar calibrator on val_fit; fit Split Conformal strictly on untouched val_cal
    cal = LogitAffineCalibrator().fit_logits(va_fit_logits, va_fit_df["label"].to_numpy())
    va_fit_p = cal.predict_proba_from_logits(va_fit_logits)
    va_cal_p = cal.predict_proba_from_logits(va_cal_logits)
    te_p = cal.predict_proba_from_logits(te_logits)

    conf = SplitConformalClassifier(alpha=0.10).fit(va_cal_p, va_cal_df["label"].to_numpy())
    fit_ids = va_fit_df["id"].tolist()
    cal_ids = va_cal_df["id"].tolist()
    report = {
        "model_key": model_key,
        "hf_id": hf_id,
        "lora_config": {
            "r": lora_r,
            "alpha": lora_alpha,
            "target_modules": target_modules_list,
            "lr": lr,
            "warmup_ratio": warmup_ratio,
            "batch_size": batch_size,
            "globular_ratio": globular_ratio,
        },
        "calibration_split": {
            "method": "cluster_disjoint_val_fit_vs_val_cal",
            "val_fit_n": int(len(fit_ids)),
            "val_cal_n": int(len(cal_ids)),
            "overlap_ids": int(len(set(fit_ids) & set(cal_ids))),
            "overlap_clusters": int(len(set(va_fit_df["cluster_rep"]) & set(va_cal_df["cluster_rep"]))),
            "val_fit_ids_sha1": hashlib.sha1("\n".join(sorted(fit_ids)).encode()).hexdigest()[:16],
            "val_cal_ids_sha1": hashlib.sha1("\n".join(sorted(cal_ids)).encode()).hexdigest()[:16],
        },
        "calibrator": cal.to_dict(),
        "val_fit_metrics": binary_metrics(va_fit_df["label"].to_numpy(), va_fit_p),
        "val_cal_metrics": binary_metrics(va_cal_df["label"].to_numpy(), va_cal_p),
        "test_metrics": binary_metrics(te_df["label"].to_numpy(), te_p),
        "conformal_test": conf.evaluate(te_p, te_df["label"].to_numpy()),
        "history": history,
    }
    (out_dir / f"{model_key}_lora_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Fine-tune Meta ESM-2 with LoRA on AMPscan v3/v3.1.")
    ap.add_argument("--model", default="esm2_150m", choices=["esm2_8m", "esm2_35m", "esm2_150m", "esm2_650m"])
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--lora-r", type=int, default=8)
    ap.add_argument("--lora-alpha", type=int, default=16)
    ap.add_argument(
        "--target-modules",
        nargs="+",
        default=["query", "value"],
        help="Attention/FFN modules to adapt with LoRA (default: query value).",
    )
    ap.add_argument("--warmup-ratio", type=float, default=0.10)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument(
        "--globular-ratio",
        type=float,
        default=0.0,
        help="Ratio of split-isolated globular negatives to add (set 0.65 to match v3.1).",
    )
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = ap.parse_args()
    train_esm2_lora(
        model_key=args.model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=args.target_modules,
        warmup_ratio=args.warmup_ratio,
        patience=args.patience,
        globular_ratio=args.globular_ratio,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
