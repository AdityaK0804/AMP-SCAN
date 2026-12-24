"""Meta ESM-2 Protein Language Model pipeline (multi-layer fp32 pooling + LoRA fine-tuning).

Fixes all ESM-2 limitations identified in the AMPscan audit:
  1. Casts hidden states to fp32 BEFORE residue-only masking & pooling (fixes fp16 accumulation bug).
  2. Multi-layer pooling (last-K layers weighted/concatenated mean + max pooling over residues only),
     capturing both mid-layer structural/secondary-structure cues and top-layer evolutionary features.
  3. Full LoRA (`peft`) fine-tuning architecture (`ESM2LoRAClassifier`) with learned scalar layer-mix
     and gated attention pooling — ready for single-command GPU training on ESM-2 35M / 150M / 650M.
  4. Fast disk caching of extracted embeddings keyed by `(model_id, sequence_sha1)` so embeddings are
     never recomputed twice across binary, MIC, toxicity, and OOD benchmarks.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

# Supported Meta ESM-2 checkpoints ordered by size
ESM2_MODELS: dict[str, str] = {
    "esm2_8m": "facebook/esm2_t6_8M_UR50D",
    "esm2_35m": "facebook/esm2_t12_35M_UR50D",
    "esm2_150m": "facebook/esm2_t30_150M_UR50D",
    "esm2_650m": "facebook/esm2_t33_650M_UR50D",
}


def resolve_esm2_name(name_or_key: str) -> str:
    return ESM2_MODELS.get(name_or_key.lower(), name_or_key)


def _residue_mask(input_ids: torch.Tensor, attention_mask: torch.Tensor, tokenizer) -> torch.Tensor:
    """Boolean mask selecting ONLY amino-acid residue tokens (excluding CLS/BOS, EOS, PAD)."""
    mask = attention_mask.bool()
    for special_id in (tokenizer.cls_token_id, tokenizer.eos_token_id, tokenizer.pad_token_id):
        if special_id is not None:
            mask = mask & (input_ids != special_id)
    return mask


_ESM_CACHE: dict[tuple[str, str, str], tuple[Any, Any]] = {}


def _adapter_fingerprint(adapter_path: Path | None) -> str:
    """Compute a deterministic content hash for a PEFT LoRA adapter directory or checkpoint file."""
    if adapter_path is None:
        return "stock"
    p = Path(adapter_path).resolve()
    if not p.exists():
        raise FileNotFoundError(f"ESM-2 LoRA adapter path not found: {p}")
    h = hashlib.sha1()
    h.update(str(p).encode("utf-8"))
    if p.is_dir():
        for child in sorted(p.rglob("*")):
            if child.is_file():
                h.update(child.relative_to(p).as_posix().encode("utf-8"))
                h.update(child.read_bytes())
    else:
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


def _get_esm_model(hf_id: str, dev: torch.device, adapter_path: Path | None = None):
    adapter_sig = _adapter_fingerprint(adapter_path)
    key = (hf_id, adapter_sig, str(dev))
    if key not in _ESM_CACHE:
        tokenizer = AutoTokenizer.from_pretrained(hf_id)
        model = AutoModel.from_pretrained(hf_id)
        if adapter_path is not None:
            p = Path(adapter_path).resolve()
            if p.is_dir():
                from peft import PeftModel

                model = PeftModel.from_pretrained(model, str(p))
            else:
                ckpt = torch.load(p, map_location="cpu", weights_only=True)
                from peft import LoraConfig, get_peft_model

                lora_cfg = LoraConfig(
                    r=int(ckpt.get("lora_r", 8)),
                    lora_alpha=int(ckpt.get("lora_alpha", 16)),
                    lora_dropout=0.0,
                    target_modules=list(ckpt.get("target_modules", ["query", "key", "value", "dense"])),
                    bias="none",
                )
                model = get_peft_model(model, lora_cfg)
                enc_sd = {
                    k[len("encoder.") :]: v
                    for k, v in ckpt["state_dict"].items()
                    if k.startswith("encoder.")
                }
                model.load_state_dict(enc_sd, strict=False)
        model.eval().to(dev)
        _ESM_CACHE[key] = (tokenizer, model)
    return _ESM_CACHE[key]


@torch.no_grad()
def extract_esm2_multilayer_embeddings(
    seqs: Sequence[str],
    model_name: str = "esm2_8m",
    last_k_layers: int = 4,
    batch_size: int = 128,
    max_len: int = 104,
    device: str | None = None,
    cache_path: Path | None = None,
    adapter_path: Path | None = None,
) -> np.ndarray:
    """Extract fp32 multi-layer residue-pooled Meta ESM-2 embeddings (`[mean_lastK, max_lastK]`).

    Returns float32 array of shape `(len(seqs), 2 * hidden_size)` where:
      - First `H` dims: average of residue-mean-pooled hidden states across the last `K` layers
      - Next `H` dims: average of residue-max-pooled hidden states across the last `K` layers

    When `adapter_path` is provided (either a PEFT adapter directory saved via `save_pretrained`
    or a checkpoint `.pt` saved by `ampscan-train-esm2-lora`), the LoRA adapter is loaded onto the
    ESM-2 backbone and its content hash is baked into the cache signature so stock embeddings are
    never reused for fine-tuned weights.
    """
    hf_id = resolve_esm2_name(model_name)
    adapter_sig = _adapter_fingerprint(adapter_path)
    seq_list = [s.strip().upper() for s in seqs]
    prefix = hf_id if adapter_path is None else f"{hf_id}|adapter={adapter_sig}"
    sig = hashlib.sha1((prefix + f"|k={last_k_layers}|" + "\n".join(seq_list)).encode("utf-8")).hexdigest()[:16]

    if cache_path is not None and cache_path.exists():
        npz = np.load(cache_path, allow_pickle=False)
        if str(npz["sig"]) == sig and int(npz["embeddings"].shape[0]) == len(seq_list):
            return npz["embeddings"].astype(np.float32)

    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    tokenizer, model = _get_esm_model(hf_id, dev, adapter_path=adapter_path)

    # Sort by length for minimal padding waste during inference, then restore original order
    order = sorted(range(len(seq_list)), key=lambda i: len(seq_list[i]))
    sorted_seqs = [seq_list[i] for i in order]

    h_dim = int(model.config.hidden_size)
    n_layers = int(model.config.num_hidden_layers)
    k_use = min(last_k_layers, n_layers)
    out_sorted = np.empty((len(seq_list), 2 * h_dim), dtype=np.float32)

    use_amp = dev.type == "cuda"
    for start in range(0, len(sorted_seqs), batch_size):
        batch = sorted_seqs[start : start + batch_size]
        enc = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_len,
            add_special_tokens=True,
        )
        enc = {k: v.to(dev) for k, v in enc.items()}
        with torch.amp.autocast(device_type=dev.type, enabled=use_amp):
            outputs = model(**enc, output_hidden_states=True)
        # Cast to fp32 BEFORE pooling (fixes fp16 accumulation drift!)
        res_mask = _residue_mask(enc["input_ids"], enc["attention_mask"], tokenizer)  # (B, T)
        mask_f = res_mask.unsqueeze(-1).float()  # (B, T, 1)
        denom = mask_f.sum(dim=1).clamp(min=1.0)  # (B, 1)

        hs_stack = torch.stack([h.float() for h in outputs.hidden_states[-k_use:]], dim=0).mean(dim=0)  # (B, T, H)
        mean_pool = (hs_stack * mask_f).sum(dim=1) / denom
        hs_neg = hs_stack.masked_fill(~res_mask.unsqueeze(-1), torch.finfo(hs_stack.dtype).min)
        max_pool = hs_neg.amax(dim=1)

        emb = torch.cat([mean_pool, max_pool], dim=-1).cpu().numpy().astype(np.float32)
        out_sorted[start : start + len(batch)] = emb
        done = start + len(batch)
        if done % 2048 == 0 or done == len(sorted_seqs):
            print(f"  [esm2:{model_name}] embedded {done}/{len(sorted_seqs)}", flush=True)

    out = np.empty_like(out_sorted)
    for sorted_pos, orig_idx in enumerate(order):
        out[orig_idx] = out_sorted[sorted_pos]

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, sig=sig, model_id=hf_id, embeddings=out)
    return out


class ESM2LoRAClassifier(nn.Module):
    """Meta ESM-2 + LoRA adapters + learned layer-mix + gated attention pooling head.

    Supports both binary AMP classification (`n_outputs=1`) and multi-task supervision
    (e.g., `[amp_logit, hemolysis_logit, cytotoxicity_logit, log10_mic]`).
    """

    def __init__(
        self,
        model_name: str = "esm2_150m",
        lora_r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.1,
        target_modules: Sequence[str] = ("query", "value"),
        last_k_layers: int = 4,
        n_outputs: int = 1,
        head_dropout: float = 0.2,
        gradient_checkpointing: bool = True,
    ):
        super().__init__()
        from peft import LoraConfig, get_peft_model

        hf_id = resolve_esm2_name(model_name)
        base = AutoModel.from_pretrained(hf_id)
        if gradient_checkpointing and hasattr(base, "gradient_checkpointing_enable"):
            base.gradient_checkpointing_enable()

        lora_cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=list(target_modules),
            bias="none",
        )
        self.encoder = get_peft_model(base, lora_cfg)
        self.hidden_size = int(base.config.hidden_size)
        self.last_k_layers = min(last_k_layers, int(base.config.num_hidden_layers))

        # Learned scalar weights across last K transformer layers
        self.layer_weights = nn.Parameter(torch.zeros(self.last_k_layers))

        # Gated attention pooling over residue tokens
        self.attn_v = nn.Linear(self.hidden_size, self.hidden_size // 2)
        self.attn_u = nn.Linear(self.hidden_size, self.hidden_size // 2)
        self.attn_w = nn.Linear(self.hidden_size // 2, 1)

        self.head = nn.Sequential(
            nn.LayerNorm(self.hidden_size * 2),
            nn.Dropout(head_dropout),
            nn.Linear(self.hidden_size * 2, self.hidden_size // 2),
            nn.GELU(),
            nn.Dropout(head_dropout),
            nn.Linear(self.hidden_size // 2, n_outputs),
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        residue_mask: torch.Tensor,
    ) -> torch.Tensor:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
        w = torch.softmax(self.layer_weights, dim=0)
        hs = sum(w[i] * out.hidden_states[-self.last_k_layers + i].float() for i in range(self.last_k_layers))

        # Mean pooling over residues only (fp32)
        mf = residue_mask.unsqueeze(-1).float()
        p_mean = (hs * mf).sum(dim=1) / mf.sum(dim=1).clamp(min=1.0)

        # Gated attention pooling over residues only
        scores = self.attn_w(torch.tanh(self.attn_v(hs)) * torch.sigmoid(self.attn_u(hs))).squeeze(-1)
        # Under autocast `scores` is fp16, whose max is 65504, so a literal -1e9 raises
        # "value cannot be converted to type c10::Half without overflow". Take the
        # sentinel from the tensor's own dtype so this works in fp16, bf16 and fp32.
        scores = scores.masked_fill(~residue_mask.bool(), torch.finfo(scores.dtype).min)
        aw = torch.softmax(scores, dim=-1) * residue_mask.float()
        aw = aw / aw.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        p_attn = torch.bmm(aw.unsqueeze(1), hs).squeeze(1)

        logits = self.head(torch.cat([p_mean, p_attn], dim=-1))
        return logits.squeeze(-1) if logits.shape[-1] == 1 else logits
