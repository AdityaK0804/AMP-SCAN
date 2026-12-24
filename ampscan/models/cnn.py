"""True Per-Layer Masked Multi-Scale 1D-CNN for canonical peptide sequences.

Fixes the residual pad-leakage bug found in v2 `CNN1DMasked` (which masked only AFTER all 3
biased Conv1d layers, letting ReLU(bias) from pad positions bleed 5 residues into real tail
positions). Here:
  1. Every Conv1d uses `bias=False` followed by masked GroupNorm/ReLU and explicit `x = x * mask`
     after EVERY layer — mathematically guaranteeing exact invariance to pad length!
  2. Multi-scale parallel Inception-style Conv1d branches (`k = 3, 5, 7, 11`) capture 1–3 turns
     of an alpha-helix and beta-strand motifs simultaneously.
  3. Residual Squeeze-and-Excitation (SE) block + Masked Mean + Masked Max + Gated Attention
     Pooling over valid residues only.
  4. Differentiable `forward_onehot(x_onehot, valid_mask)` for faithful Captum Expected Gradients.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ampscan.constants import AA20_INDEX, MAX_LEN

N_AA = 20  # Strict canonical 20-AA channels (zero X shortcut channel!)


def encode_sequences(seqs: Sequence[str], max_len: int = MAX_LEN) -> tuple[np.ndarray, np.ndarray]:
    """Encode sequences to `(idx [N, L], valid_mask [N, L])` with strict AA20 indices."""
    n = len(seqs)
    idx = np.full((n, max_len), -1, dtype=np.int64)
    mask = np.zeros((n, max_len), dtype=np.float32)
    for i, seq in enumerate(seqs):
        s = seq.strip().upper()[:max_len]
        for j, ch in enumerate(s):
            k = AA20_INDEX.get(ch)
            if k is not None:
                idx[i, j] = k
                mask[i, j] = 1.0
    return idx, mask


def indices_to_onehot(idx: torch.Tensor) -> torch.Tensor:
    """Convert `(B, L)` int64 tensor (`-1` pad) to `(B, 20, L)` float32 one-hot."""
    valid = idx >= 0
    safe = idx.clamp(min=0)
    oh = F.one_hot(safe, num_classes=N_AA).float() * valid.unsqueeze(-1).float()
    return oh.permute(0, 2, 1).contiguous()


class MaskedConvBlock(nn.Module):
    """Bias-free Conv1d + per-position channel LayerNorm + GELU + explicit pad zeroing.

    Normalizing across channels per position (rather than across the spatial L axis) guarantees
    exact mathematical invariance to padding length (`max_len`).
    """

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, dropout: float = 0.2):
        super().__init__()
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size, padding=kernel_size // 2, bias=False)
        self.norm = nn.LayerNorm(out_ch)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # mask: (B, 1, L) float in {0, 1}
        x = x * mask
        h = self.conv(x) * mask
        h = self.norm(h.transpose(1, 2)).transpose(1, 2)
        h = F.gelu(h) * mask
        return self.drop(h) * mask


class MaskedSEBlock(nn.Module):
    """Masked Squeeze-and-Excitation channel attention."""

    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        mid = max(8, channels // reduction)
        self.fc = nn.Sequential(
            nn.Linear(channels, mid),
            nn.GELU(),
            nn.Linear(mid, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        denom = mask.sum(dim=-1).clamp(min=1.0)
        pooled = (x * mask).sum(dim=-1) / denom  # (B, C)
        scale = self.fc(pooled).unsqueeze(-1)
        return (x * scale) * mask


class MultiScaleMaskedCNN(nn.Module):
    """Per-layer masked multi-scale CNN with SE attention and Mean+Max+Attention pooling."""

    def __init__(
        self,
        branch_ch: int = 32,
        hidden_ch: int = 128,
        dropout: float = 0.25,
        n_outputs: int = 1,
    ):
        super().__init__()
        # Parallel multi-scale motif branches (k=3, 5, 7, 11 -> 1 to 3 alpha-helical turns)
        self.b3 = MaskedConvBlock(N_AA, branch_ch, kernel_size=3, dropout=dropout)
        self.b5 = MaskedConvBlock(N_AA, branch_ch, kernel_size=5, dropout=dropout)
        self.b7 = MaskedConvBlock(N_AA, branch_ch, kernel_size=7, dropout=dropout)
        self.b11 = MaskedConvBlock(N_AA, branch_ch, kernel_size=11, dropout=dropout)

        ms_ch = branch_ch * 4
        self.refine1 = MaskedConvBlock(ms_ch, hidden_ch, kernel_size=5, dropout=dropout)
        self.refine2 = MaskedConvBlock(hidden_ch, hidden_ch, kernel_size=3, dropout=dropout)
        self.se = MaskedSEBlock(hidden_ch)
        self.res_proj = nn.Conv1d(ms_ch, hidden_ch, kernel_size=1, bias=False) if ms_ch != hidden_ch else nn.Identity()

        # Gated attention pooling over valid residues
        self.attn_v = nn.Linear(hidden_ch, hidden_ch // 2)
        self.attn_u = nn.Linear(hidden_ch, hidden_ch // 2)
        self.attn_w = nn.Linear(hidden_ch // 2, 1)

        # Concatenated [masked_mean, masked_max, masked_attn] -> 3 * hidden_ch
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_ch * 3),
            nn.Dropout(dropout),
            nn.Linear(hidden_ch * 3, hidden_ch),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_ch, n_outputs),
        )

    def forward_onehot(self, x_onehot: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        """Forward pass from `(B, 20, L)` continuous one-hot + `(B, L)` float mask (for IG)."""
        mask = valid_mask.unsqueeze(1).to(dtype=x_onehot.dtype)  # (B, 1, L)
        x0 = x_onehot * mask

        h_ms = torch.cat(
            [self.b3(x0, mask), self.b5(x0, mask), self.b7(x0, mask), self.b11(x0, mask)],
            dim=1,
        )
        h = self.refine1(h_ms, mask)
        h = self.refine2(h, mask)
        h = self.se(h, mask)
        res = self.res_proj(h_ms) * mask
        h = (h + res) * mask  # (B, C, L)

        # 1. Masked mean pooling
        denom = mask.sum(dim=-1).clamp(min=1.0)
        p_mean = h.sum(dim=-1) / denom

        # 2. Masked max pooling
        valid_bool = mask > 0.5
        has_valid = valid_bool.any(dim=-1)
        # Sentinel from the tensor's dtype: a literal -1e9 overflows fp16 under autocast.
        h_neg = h.masked_fill(~valid_bool, torch.finfo(h.dtype).min)
        p_max = torch.where(has_valid, h_neg.amax(dim=-1), torch.zeros_like(p_mean))

        # 3. Masked gated attention pooling
        ht = h.transpose(1, 2)  # (B, L, C)
        scores = self.attn_w(torch.tanh(self.attn_v(ht)) * torch.sigmoid(self.attn_u(ht))).squeeze(-1)  # (B, L)
        scores = scores.masked_fill(~(valid_mask > 0.5), torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=-1) * valid_mask.to(dtype=ht.dtype)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        p_attn = torch.bmm(weights.unsqueeze(1), ht).squeeze(1)

        feat = torch.cat([p_mean, p_max, p_attn], dim=-1)
        out = self.head(feat)
        return out.squeeze(-1) if out.shape[-1] == 1 else out

    def forward(self, idx: torch.Tensor, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
        if valid_mask is None:
            valid_mask = (idx >= 0).float()
        x_oh = indices_to_onehot(idx)
        return self.forward_onehot(x_oh, valid_mask)
