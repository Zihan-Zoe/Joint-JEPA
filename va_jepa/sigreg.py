"""Isotropic Gaussian anti-collapse regularization (i.i.d. SIGReg & Orth-QMC SIGReg)."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class FlexibleSIGReg(nn.Module):
    """Epps-Pulley characteristic-function Gaussianity regularizer along M unit slices.

    Supports both:
      - ``method="iid"``: M independent unit Gaussian random directions (standard SIGReg).
      - ``method="orth"``: M Haar-random orthonormal directions (reduced QR for M <= D;
        stacked O(D) orthonormal frames for M > D), cutting estimator variance ~4.6x at M = 2D
        without changing the objective formula or weight.
    """

    def __init__(self, method: str = "orth", num_proj: int = 256, knots: int = 17):
        super().__init__()
        if method not in ("iid", "orth"):
            raise ValueError(f"Unsupported method={method!r}; choose 'iid' or 'orth'.")
        self.method = method
        self.num_proj = int(num_proj)
        t = torch.linspace(0.0, 3.0, knots, dtype=torch.float32)
        dt = 3.0 / (knots - 1)
        weights = torch.full((knots,), 2.0 * dt, dtype=torch.float32)
        weights[[0, -1]] = dt
        window = torch.exp(-t.square() / 2.0)
        self.register_buffer("t", t)
        self.register_buffer("phi", window)
        self.register_buffer("weights", weights * window)

    @torch.no_grad()
    def sample_directions(self, d: int, device: torch.device) -> torch.Tensor:
        """Return a (D, M) matrix of unit projection directions."""
        m_total = self.num_proj
        if self.method == "iid":
            a = torch.randn(d, m_total, device=device, dtype=torch.float32)
            return a / a.norm(p=2, dim=0, keepdim=True).clamp(min=1e-8)

        blocks = []
        rem = m_total
        while rem > 0:
            k = min(rem, d)
            mat = torch.randn(d, k, device=device, dtype=torch.float32)
            q, r = torch.linalg.qr(mat, mode="reduced")
            diag_sign = torch.sign(torch.diagonal(r))
            diag_sign[diag_sign == 0] = 1.0
            blocks.append(q * diag_sign.unsqueeze(0))
            rem -= k
        return torch.cat(blocks, dim=1)

    def forward(self, proj: torch.Tensor) -> torch.Tensor:
        """Compute Epps-Pulley Gaussianity penalty on visual latents (V, B, D) or (B, D)."""
        if proj.ndim == 2:
            proj = proj.unsqueeze(0)
        x = proj.float()
        _, batch_size, d_lat = x.shape
        dirs = self.sample_directions(d_lat, x.device)
        x_t = (x @ dirs).unsqueeze(-1) * self.t  # (V, B, M, K)
        err = (x_t.cos().mean(-3) - self.phi).square() + x_t.sin().mean(-3).square()
        statistic = (err @ self.weights) * batch_size
        return statistic.mean()


@torch.no_grad()
def measure_sigreg_estimator_variance(
    sigreg: FlexibleSIGReg, latents_tbd: torch.Tensor, n_draws: int = 64
) -> dict[str, float]:
    """Measure Monte Carlo variance of SIGReg across independent random direction draws."""
    vals = [float(sigreg(latents_tbd).item()) for _ in range(n_draws)]
    arr = np.asarray(vals, dtype=np.float64)
    mean = float(arr.mean())
    std = float(arr.std(ddof=1))
    return {
        "mean": mean,
        "std": std,
        "var": float(arr.var(ddof=1)),
        "cv": float(std / max(abs(mean), 1e-8)),
    }
