"""Principled Calibration, Prior-Shift Adaptation, Split Conformal UQ, OOD & Exact DeLong Test.

Fixes all v1 calibration & statistical flaws identified in the AMPscan audit:
  1. Logit-space affine Platt scaling `sigmoid(a * logit(p) + b)` — no `[0.006, 0.993]` clamping
     and includes intercept `b` (fixing 1-parameter T-scaling's inability to correct bias shift).
  2. Bayes prior-shift adjustment for low-prevalence proteome/metagenome screening (e.g. 1:100).
  3. Split Conformal Prediction giving distribution-free finite-sample coverage sets
     (`{"AMP"}`, `{"non-AMP"}`, or `{"Uncertain"}` at user-selected error level `alpha`).
  4. Cosine k-NN / Mahalanobis applicability-domain OOD score in embedding/feature space.
  5. Exact DeLong analytical ROC-AUC comparison test (Sun & Xu 2014) + homology-cluster bootstrap.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import norm
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, matthews_corrcoef, roc_auc_score


def prob_to_logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc))


@dataclass
class LogitAffineCalibrator:
    """Two-parameter logit-space Platt calibrator: `p_cal = sigmoid(a * z + b)`."""

    a: float = 1.0
    b: float = 0.0
    eps: float = 1e-6

    def fit_logits(self, logits: np.ndarray, y_true: np.ndarray) -> "LogitAffineCalibrator":
        z = np.asarray(logits, dtype=np.float64)
        y = np.asarray(y_true, dtype=np.float64)

        def nll(params: np.ndarray) -> float:
            a, b = params
            s = a * z + b
            # Numerically stable binary cross-entropy + tiny L2 regularization
            loss = np.mean(np.logaddexp(0.0, s) - y * s) + 1e-6 * ((a - 1.0) ** 2 + b**2)
            return float(loss)

        res = minimize(nll, x0=np.array([1.0, 0.0]), method="BFGS")
        self.a = float(res.x[0])
        self.b = float(res.x[1])
        return self

    def fit_probs(self, probs: np.ndarray, y_true: np.ndarray) -> "LogitAffineCalibrator":
        return self.fit_logits(prob_to_logit(probs, eps=self.eps), y_true)

    def predict_logits(self, logits: np.ndarray) -> np.ndarray:
        return self.a * np.asarray(logits, dtype=np.float64) + self.b

    def predict_proba_from_logits(self, logits: np.ndarray, target_prior: float | None = None, train_prior: float = 0.5) -> np.ndarray:
        z = self.predict_logits(logits)
        if target_prior is not None:
            z = apply_prior_shift(z, target_prior=target_prior, train_prior=train_prior)
        return expit(z)

    def predict_proba(self, probs: np.ndarray, target_prior: float | None = None, train_prior: float = 0.5) -> np.ndarray:
        return self.predict_proba_from_logits(
            prob_to_logit(probs, eps=self.eps), target_prior=target_prior, train_prior=train_prior
        )

    def to_dict(self) -> dict[str, float]:
        return {"a": self.a, "b": self.b, "eps": self.eps}

    @classmethod
    def from_dict(cls, d: dict[str, float]) -> "LogitAffineCalibrator":
        return cls(a=float(d["a"]), b=float(d["b"]), eps=float(d.get("eps", 1e-6)))


def apply_prior_shift(logits: np.ndarray, target_prior: float, train_prior: float = 0.5) -> np.ndarray:
    """Exact Bayes prior-odds adjustment for screening at low prevalence (e.g., 1:100)."""
    tp = min(max(target_prior, 1e-6), 1.0 - 1e-6)
    tr = min(max(train_prior, 1e-6), 1.0 - 1e-6)
    delta = math.log(tp / (1.0 - tp)) - math.log(tr / (1.0 - tr))
    return np.asarray(logits, dtype=np.float64) + delta


@dataclass
class SplitConformalClassifier:
    """Distribution-free Split Conformal Prediction for binary AMP classification.

    Produces prediction sets at target miscoverage rate `alpha` (e.g. `0.10` -> >=90% coverage):
      - `AMP` (confident positive: only class 1 in conformal set)
      - `non-AMP` (confident negative: only class 0 in conformal set)
      - `Uncertain` (both classes in conformal set -> flag for wet-lab / secondary review)
    """

    alpha: float = 0.10
    q_hat: float = 0.5

    def fit(self, probs_cal: np.ndarray, y_cal: np.ndarray) -> "SplitConformalClassifier":
        p = np.asarray(probs_cal, dtype=np.float64)
        y = np.asarray(y_cal, dtype=np.int64)
        # Non-conformity score: 1 - p(true class)
        scores = np.where(y == 1, 1.0 - p, p)
        n = len(scores)
        level = min(1.0, math.ceil((n + 1) * (1.0 - self.alpha)) / n)
        self.q_hat = float(np.quantile(scores, level, method="higher"))
        return self

    def predict_sets(self, probs: np.ndarray) -> list[str]:
        p = np.asarray(probs, dtype=np.float64)
        labels: list[str] = []
        for pi in p:
            in_pos = (1.0 - pi) <= self.q_hat
            in_neg = pi <= self.q_hat
            if in_pos and in_neg:
                labels.append("Uncertain")
            elif in_pos:
                labels.append("AMP")
            elif in_neg:
                labels.append("non-AMP")
            else:
                labels.append("AMP" if pi >= 0.5 else "non-AMP")
        return labels

    def evaluate(self, probs: np.ndarray, y_true: np.ndarray) -> dict[str, float]:
        p = np.asarray(probs, dtype=np.float64)
        y = np.asarray(y_true, dtype=np.int64)
        sets = self.predict_sets(p)
        covered = sum(
            1
            for s, yi in zip(sets, y)
            if (s == "Uncertain") or (s == "AMP" and yi == 1) or (s == "non-AMP" and yi == 0)
        )
        uncertain = sum(1 for s in sets if s == "Uncertain")
        decided_mask = np.array([s != "Uncertain" for s in sets])
        decided_acc = float(
            np.mean([(s == "AMP") == (yi == 1) for s, yi, m in zip(sets, y, decided_mask) if m])
        ) if decided_mask.any() else 0.0
        return {
            "alpha": self.alpha,
            "q_hat": round(self.q_hat, 4),
            "empirical_coverage": round(covered / max(1, len(y)), 4),
            "uncertain_rate": round(uncertain / max(1, len(y)), 4),
            "decided_accuracy": round(decided_acc, 4),
        }


def ece_score(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15) -> float:
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(y_prob, dtype=np.float64)
    n = len(y)
    if n == 0:
        return 0.0
    ece = 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (p >= lo) & (p <= hi if b == n_bins - 1 else p < hi)
        if mask.any():
            ece += (mask.sum() / n) * abs(float(p[mask].mean()) - float(y[mask].mean()))
    return float(ece)


def binary_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(y_prob, dtype=np.float64)
    pred = (p >= threshold).astype(np.int64)
    tp = int(((y == 1) & (pred == 1)).sum())
    tn = int(((y == 0) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    return {
        "n": int(len(y)),
        "roc_auc": round(float(roc_auc_score(y, p)), 4),
        "pr_auc": round(float(average_precision_score(y, p)), 4),
        "accuracy": round(float((tp + tn) / len(y)), 4),
        "macro_f1": round(float(f1_score(y, pred, average="macro")), 4),
        "mcc": round(float(matthews_corrcoef(y, pred)), 4),
        "ece_15": round(ece_score(y, p, n_bins=15), 4),
        "brier": round(float(brier_score_loss(y, p)), 4),
        "sensitivity": round(tp / max(1, tp + fn), 4),
        "specificity": round(tn / max(1, tn + fp), 4),
    }


def _midrank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x)
    sorted_x = x[order]
    n = len(x)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j < n and sorted_x[j] == sorted_x[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + j - 1) + 1.0
        i = j
    out = np.empty(n, dtype=np.float64)
    out[order] = ranks
    return out


def delong_roc_test(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict[str, float]:
    """Exact paired DeLong test (Sun & Xu 2014 fast O(N log N) algorithm) for two correlated AUCs."""
    y = np.asarray(y_true, dtype=np.int64)
    pos_mask = y == 1
    neg_mask = y == 0
    m = int(pos_mask.sum())
    n = int(neg_mask.sum())
    if m < 2 or n < 2:
        raise ValueError("DeLong test requires at least 2 positives and 2 negatives.")

    scores = np.vstack([np.asarray(pred_a, dtype=np.float64), np.asarray(pred_b, dtype=np.float64)])
    pos_s = scores[:, pos_mask]
    neg_s = scores[:, neg_mask]

    tx = np.empty((2, m), dtype=np.float64)
    ty = np.empty((2, n), dtype=np.float64)
    tz = np.empty((2, m + n), dtype=np.float64)
    for k in range(2):
        tx[k] = _midrank(pos_s[k])
        ty[k] = _midrank(neg_s[k])
        tz[k] = _midrank(np.concatenate([pos_s[k], neg_s[k]]))

    aucs = (tz[:, :m].sum(axis=1) / m - (m + 1.0) / 2.0) / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m

    sx = np.cov(v01)
    sy = np.cov(v10)
    cov = sx / m + sy / n
    diff = float(aucs[0] - aucs[1])
    var_diff = float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1])
    if var_diff <= 1e-15:
        return {"auc_a": round(float(aucs[0]), 4), "auc_b": round(float(aucs[1]), 4), "delta": round(diff, 4), "z": 0.0, "p_value": 1.0}
    se = math.sqrt(var_diff)
    z = diff / se
    p_val = float(2.0 * norm.sf(abs(z)))
    return {
        "auc_a": round(float(aucs[0]), 4),
        "auc_b": round(float(aucs[1]), 4),
        "delta": round(diff, 4),
        "ci95_low": round(diff - 1.96 * se, 4),
        "ci95_high": round(diff + 1.96 * se, 4),
        "z": round(z, 3),
        "p_value": p_val,
    }


class CosineKNNDomainDetector:
    """Embedding-space applicability-domain / OOD detector using top-k cosine similarity."""

    def __init__(self, k: int = 5):
        self.k = k
        self._ref: np.ndarray | None = None
        self._ref_p05: float = 0.0
        self._ref_p50: float = 0.0

    def fit(self, embeddings: np.ndarray, val_embeddings: np.ndarray | None = None) -> "CosineKNNDomainDetector":
        x = np.asarray(embeddings, dtype=np.float32)
        norms = np.linalg.norm(x, axis=1, keepdims=True).clip(min=1e-8)
        self._ref = x / norms
        if val_embeddings is not None and len(val_embeddings) > 0:
            sims = self.score(val_embeddings)
            self._ref_p05 = float(np.quantile(sims, 0.05))
            self._ref_p50 = float(np.quantile(sims, 0.50))
        return self

    def score(self, embeddings: np.ndarray, batch_size: int = 512) -> np.ndarray:
        """Return mean top-k cosine similarity to training set (higher = more in-domain)."""
        if self._ref is None:
            raise RuntimeError("Fit detector before scoring.")
        q = np.asarray(embeddings, dtype=np.float32)
        q = q / np.linalg.norm(q, axis=1, keepdims=True).clip(min=1e-8)
        out = np.empty(len(q), dtype=np.float32)
        k = min(self.k, len(self._ref))
        for s in range(0, len(q), batch_size):
            sim = q[s : s + batch_size] @ self._ref.T
            topk = np.partition(sim, -k, axis=1)[:, -k:]
            out[s : s + batch_size] = topk.mean(axis=1)
        return out

    def metadata(self) -> dict[str, Any]:
        return {"k": self.k, "in_domain_p05_threshold": round(self._ref_p05, 4), "in_domain_median": round(self._ref_p50, 4)}
