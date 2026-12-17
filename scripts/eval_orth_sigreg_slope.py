#!/usr/bin/env python3
"""Verify the Orth-QMC SIGReg vs i.i.d. SIGReg Monte Carlo variance-reduction slope across M."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from joint_jepa import FlexibleSIGReg, measure_sigreg_estimator_variance  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Orth-SIGReg vs i.i.d. SIGReg estimator variance slope check.")
    parser.add_argument("--d_lat", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--t_win", type=int, default=6)
    parser.add_argument("--draws", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Anisotropic test latent batch (matches realistic mid-training JEPA covariance)
    scales = torch.linspace(0.4, 1.8, args.d_lat, device=device)
    latents = torch.randn(args.t_win, args.batch_size, args.d_lat, device=device) * scales

    print(f"SIGReg Estimator Variance Slope (D={args.d_lat}, T={args.t_win}, B={args.batch_size}, draws={args.draws}):")
    print(f"{'M':>6s} | {'Var(iid)':>12s} | {'Var(orth)':>12s} | {'Reduction (iid/orth)':>20s}")
    print("-" * 60)
    for m_proj in (4, 16, 64, 128, 256, 512):
        s_iid = FlexibleSIGReg(method="iid", num_proj=m_proj).to(device)
        s_orth = FlexibleSIGReg(method="orth", num_proj=m_proj).to(device)
        v_iid = measure_sigreg_estimator_variance(s_iid, latents, n_draws=args.draws)["var"]
        v_orth = measure_sigreg_estimator_variance(s_orth, latents, n_draws=args.draws)["var"]
        ratio = v_iid / max(v_orth, 1e-12)
        print(f"{m_proj:6d} | {v_iid:12.6f} | {v_orth:12.6f} | {ratio:19.2f}x")


if __name__ == "__main__":
    main()
