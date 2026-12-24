"""GPU-ready LoRA fine-tuning trainer for Meta ESM-2 (35M / 150M / 650M) on AMPscan v3.

Run on any NVIDIA GPU (e.g., 8 GB VRAM for `esm2_150m`, 16-24 GB for `esm2_650m`):
    ampscan-train-esm2-lora --model esm2_150m --epochs 6 --batch-size 32 --lr 2e-4
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

from ampscan.constants import DEFAULT_SEED, ROOT, SPLITS_V3_DIR
from ampscan.models.calibration import LogitAffineCalibrator, SplitConformalClassifier, binary_metrics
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
    lr: float = 2e-4,
    lora_r: int = 8,
    lora_alpha: int = 16,
    seed: int = DEFAULT_SEED,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    tr_df = pd.read_parquet(splits_dir / "train.parquet")
    va_df = pd.read_parquet(splits_dir / "val.parquet")
    te_df = pd.read_parquet(splits_dir / "test.parquet")

    hf_id = resolve_esm2_name(model_key)
    tokenizer = AutoTokenizer.from_pretrained(hf_id)
    collate = make_collate(tokenizer)

    tr_loader = DataLoader(PeptideDataset(tr_df["seq"].tolist(), tr_df["label"].to_numpy()), batch_size=batch_size, shuffle=True, collate_fn=collate)
    va_loader = DataLoader(PeptideDataset(va_df["seq"].tolist(), va_df["label"].to_numpy()), batch_size=batch_size * 2, shuffle=False, collate_fn=collate)
    te_loader = DataLoader(PeptideDataset(te_df["seq"].tolist(), te_df["label"].to_numpy()), batch_size=batch_size * 2, shuffle=False, collate_fn=collate)

    model = ESM2LoRAClassifier(
        model_name=model_key,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        gradient_checkpointing=(device.type == "cuda"),
    ).to(device)

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs * len(tr_loader)))
    criterion = nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler(enabled=use_amp)

    best_auc = -1.0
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

        va_logits = predict_logits(model, va_loader, device, use_amp)
        va_probs = 1.0 / (1.0 + np.exp(-va_logits))
        va_m = binary_metrics(va_df["label"].to_numpy(), va_probs)
        rec = {"epoch": epoch, "train_loss": round(total_loss / len(tr_df), 4), "val_auc": va_m["roc_auc"], "val_mcc": va_m["mcc"]}
        history.append(rec)
        print(f"[esm2-lora] epoch={epoch}/{epochs} loss={rec['train_loss']:.4f} val_auc={va_m['roc_auc']:.4f} val_mcc={va_m['mcc']:.4f}", flush=True)
        if va_m["roc_auc"] > best_auc:
            best_auc = va_m["roc_auc"]
            torch.save({"model_key": model_key, "lora_r": lora_r, "lora_alpha": lora_alpha, "state_dict": model.state_dict()}, best_path)
            model.encoder.save_pretrained(out_dir / f"{model_key}_lora_adapter")

    ckpt = torch.load(best_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["state_dict"])
    va_logits = predict_logits(model, va_loader, device, use_amp)
    te_logits = predict_logits(model, te_loader, device, use_amp)

    cal = LogitAffineCalibrator().fit_logits(va_logits, va_df["label"].to_numpy())
    va_p = cal.predict_proba_from_logits(va_logits)
    te_p = cal.predict_proba_from_logits(te_logits)

    conf = SplitConformalClassifier(alpha=0.10).fit(va_p, va_df["label"].to_numpy())
    report = {
        "model_key": model_key,
        "hf_id": hf_id,
        "calibrator": cal.to_dict(),
        "val_metrics": binary_metrics(va_df["label"].to_numpy(), va_p),
        "test_metrics": binary_metrics(te_df["label"].to_numpy(), te_p),
        "conformal_test": conf.evaluate(te_p, te_df["label"].to_numpy()),
        "history": history,
    }
    (out_dir / f"{model_key}_lora_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Fine-tune Meta ESM-2 with LoRA on AMPscan v3.")
    ap.add_argument("--model", default="esm2_150m", choices=["esm2_8m", "esm2_35m", "esm2_150m", "esm2_650m"])
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lora-r", type=int, default=8)
    ap.add_argument("--lora-alpha", type=int, default=16)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = ap.parse_args()
    train_esm2_lora(
        model_key=args.model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
