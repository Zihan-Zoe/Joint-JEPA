"""Representation geometry, ridge state probing, and counterfactual Action-Blindness metrics."""

from __future__ import annotations

import numpy as np
import torch

from joint_jepa.masks import make_forward_block_mask
from joint_jepa.model import JointJEPABlock


def effective_rank(z: np.ndarray) -> float:
    """Roy-Vetterli spectral entropy effective rank of latent matrix [N, D]."""
    zc = z - z.mean(axis=0, keepdims=True)
    s = np.linalg.svd(zc, compute_uv=False)
    p = (s**2) / np.maximum(np.sum(s**2), 1e-12)
    p = p[p > 1e-12]
    return float(np.exp(-np.sum(p * np.log(p))))


def fit_ridge_probe(
    z_tr: np.ndarray, y_tr: np.ndarray, z_va: np.ndarray, y_va: np.ndarray, lam: float = 1e-2
) -> tuple[np.ndarray, float]:
    """Fit ridge linear probe Z -> Y and return (weights, validation R^2)."""
    x_tr = np.concatenate([z_tr, np.ones((len(z_tr), 1), dtype=np.float64)], axis=1)
    x_va = np.concatenate([z_va, np.ones((len(z_va), 1), dtype=np.float64)], axis=1)
    reg = lam * np.eye(x_tr.shape[1], dtype=np.float64)
    reg[-1, -1] = 0.0
    w = np.linalg.solve(x_tr.T @ x_tr + reg, x_tr.T @ y_tr)
    pred = x_va @ w
    ss_res = float(np.sum((y_va - pred) ** 2))
    ss_tot = float(np.sum((y_va - y_va.mean(axis=0, keepdims=True)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    return w, r2


@torch.no_grad()
def eval_counterfactual_actsep(
    model: JointJEPABlock, u_va: torch.Tensor, a_va: torch.Tensor
) -> float:
    """Counterfactual Action Separation Ratio (ActSepRatio): ||u(+a) - u(-a)|| / baseline_sep.

    Values near 0 indicate Action Blindness (predictions ignore actions); values ~1.0+ indicate
    strong causal sensitivity to action interventions from identical starting states.
    """
    device = u_va.device
    batch_size = min(128, u_va.shape[0])
    t_win = model.t_win
    u_sub = u_va[:batch_size, :t_win]
    a_pos = a_va[:batch_size, : t_win - 1].clone()
    a_neg = a_pos.clone()
    a_neg[:, 1:] = -a_neg[:, 1:]

    fwd_mask = make_forward_block_mask(batch_size, t_win, device)
    u_pos, _ = model.forward_masked(u_sub, model.encode_action(a_pos), fwd_mask)
    u_neg, _ = model.forward_masked(u_sub, model.encode_action(a_neg), fwd_mask)

    cf_sep = (u_pos[:, -1] - u_neg[:, -1]).norm(dim=-1).mean().item()
    perm = torch.roll(u_pos[:, -1], shifts=1, dims=0)
    base_sep = (u_pos[:, -1] - perm).norm(dim=-1).mean().item()
    return float(cf_sep / max(base_sep, 1e-8))
