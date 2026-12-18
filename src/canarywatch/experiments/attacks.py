"""Membership-inference attacks and per-sample vulnerability readouts.

Implements the shadow-free readouts of experiment stages 1a/1b (per-sample
loss, Yeom loss-threshold attack, canary exposure) and the offline LiRA
estimator of stage 1c (Carlini et al. 2022, offline variant: per-sample
OUT Gaussians fitted on the shadow models that excluded the sample; the
score is the negative log-density of the target loss under the OUT
distribution — higher means more member-like).
"""

from __future__ import annotations

import numpy as np
import torch
from scipy import stats


@torch.no_grad()
def per_sample_losses(model, loader, criterion_ps, device) -> tuple[np.ndarray, np.ndarray]:
    """Per-sample losses over a data loader; returns (losses, sample_indices)."""
    model.eval()
    losses, indices = [], []
    for idx, _, X, y in loader:
        X, y = X.to(device), y.to(device)
        out = model(X)
        if isinstance(out, tuple):
            out = out[0]
        loss = criterion_ps(out, y)
        if loss.dim() == 0:
            loss = loss.reshape(1)
        losses.append(loss.detach().cpu())
        indices.append(idx)
    return torch.cat(losses).numpy(), torch.cat(indices).numpy()


def tpr_at_fpr(pos_scores, neg_scores, fpr) -> tuple[float, float]:
    """Set the threshold on negatives so at most a fraction ``fpr`` of them
    exceeds it; returns (threshold, TPR on positives)."""
    pos = np.asarray(pos_scores, dtype=float)
    neg = np.sort(np.asarray(neg_scores, dtype=float))
    allowed = min(int(np.floor(fpr * len(neg))), len(neg) - 1)
    threshold = float(neg[len(neg) - 1 - allowed])
    tpr = float(np.mean(pos > threshold)) if len(pos) else float("nan")
    return threshold, tpr


def roc_auc(pos_scores, neg_scores) -> float:
    """AUC of member (positive) vs non-member (negative) scores."""
    from sklearn.metrics import roc_auc_score

    y = np.concatenate([np.ones(len(pos_scores)), np.zeros(len(neg_scores))])
    s = np.concatenate([pos_scores, neg_scores])
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def canary_exposure(canary_losses, nonmember_losses) -> np.ndarray:
    """Secret-Sharer style per-canary exposure: loss z-score against the
    non-member distribution (higher = more memorized)."""
    nonmember = np.asarray(nonmember_losses, dtype=float)
    mu, sigma = float(np.mean(nonmember)), float(np.std(nonmember)) + 1e-12
    return (np.asarray(canary_losses, dtype=float) - mu) / sigma


def fit_gaussian(values) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    return float(np.mean(values)), float(np.std(values)) + 1e-12


def lira_scores(target_losses, shadow_losses, member_mask) -> np.ndarray:
    """Offline LiRA scores.

    - ``target_losses``: [n_samples] per-sample losses under the target model
    - ``shadow_losses``: [n_shadows, n_samples] losses under the shadows
    - ``member_mask``:   [n_shadows, n_samples] True where the sample was
      in that shadow's training set

    Score per sample: ``-log N(target_loss; mu_out, sigma_out)`` with the
    OUT Gaussian fitted on the shadows that EXCLUDED the sample.
    """
    target = np.asarray(target_losses, dtype=float)
    shadow = np.asarray(shadow_losses, dtype=float)
    mask = np.asarray(member_mask, dtype=bool)
    n_samples = target.shape[0]
    scores = np.full(n_samples, np.nan)
    for s in range(n_samples):
        out_losses = shadow[~mask[:, s], s]
        if len(out_losses) < 2:
            continue
        mu, sigma = fit_gaussian(out_losses)
        scores[s] = -stats.norm.logpdf(target[s], loc=mu, scale=sigma)
    return scores


def shadow_member_mask(n_samples, shadow_count, fraction, seed) -> np.ndarray:
    """Deterministic membership mask: shadow i trains on a random
    ``fraction`` of the sample range (rng keyed by seed and shadow index)."""
    mask = np.zeros((shadow_count, n_samples), dtype=bool)
    for i in range(shadow_count):
        rng = np.random.default_rng(seed * 1_000_003 + i)
        chosen = rng.choice(n_samples, size=int(round(fraction * n_samples)), replace=False)
        mask[i, chosen] = True
    return mask
