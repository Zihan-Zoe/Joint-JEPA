#!/usr/bin/env python3
"""Train end-to-end from-scratch raw-pixel ViT-Tiny PixelJointJEPA (8.15M params, T=4).

Expected input `.pt` dataset format:
    {
        "Pix": list of uint8 tensors [T_ep, 3, 224, 224],
        "A":   list of float32 tensors [T_ep - 1, act_dim],
    }
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from joint_jepa import PixelJointJEPA, joint_jepa_loss  # noqa: E402

IM_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32)
IM_STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32)


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    db = torch.load(args.data, map_location="cpu", weights_only=False)
    pix_eps = db["train"]["Pix"] if "train" in db else db["Pix"]
    act_eps = db["train"]["A"] if "train" in db else db["A"]
    pix_eps = pix_eps[: args.n_train]
    act_eps = act_eps[: args.n_train]
    act_dim = int(act_eps[0].shape[-1])

    model = PixelJointJEPA(
        action_dim=act_dim,
        d_lat=192,
        n_layers=4,
        n_heads=6,
        sigreg_method=args.sigreg,
        reg_weight=args.reg_weight,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[Pixel Joint-JEPA] params={n_params:,} sigreg={args.sigreg} N={len(pix_eps)} steps={args.steps}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.05)

    im_mean = IM_MEAN.to(device).view(1, 1, 3, 1, 1)
    im_std = IM_STD.to(device).view(1, 1, 3, 1, 1)
    valid = [i for i, a in enumerate(act_eps) if len(a) >= 3]
    t0 = time.perf_counter()

    for step in range(1, args.steps + 1):
        model.train()
        pl, al = [], []
        for _ in range(args.batch_size):
            ei = valid[int(rng.integers(0, len(valid)))]
            t = int(rng.integers(0, len(act_eps[ei]) - 2))
            pl.append(pix_eps[ei][t : t + 4])
            al.append(act_eps[ei][t : t + 3])
        pix = (torch.stack(pl, 0).to(device, non_blocking=True).float() / 255.0 - im_mean) / im_std
        act = torch.stack(al, 0).to(device, non_blocking=True).float()

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            u_seq = model.encode_pixels(pix)
            b_seq = model.a_enc(act)
            mask = model.sample_block_masks(args.batch_size, device)
            u_hat, a_hat = model.forward_masked(u_seq, b_seq, mask)
            loss, stats = joint_jepa_loss(
                u_hat, u_seq, a_hat, act, mask, model.sigreg, sub_steps=args.sub_steps, reg_weight=args.reg_weight
            )

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sch.step()

        if step in (1, 1000, 2000, args.steps):
            print(
                f"  step {step:4d}/{args.steps} | L_v={stats['l_vis']:.4f} L_a={stats['l_act']:.4f} "
                f"reg={stats['l_reg']:.4f} ({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model": model.state_dict(), "args": vars(args)}, out_path)
        print(f"Saved Pixel Joint-JEPA checkpoint to {out_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train from-scratch raw-pixel ViT-Tiny Pixel Joint-JEPA.")
    parser.add_argument("--data", type=str, required=True, help="Path to raw-pixel .pt dataset.")
    parser.add_argument("--sigreg", type=str, default="orth", choices=["orth", "iid"])
    parser.add_argument("--reg_weight", type=float, default=0.09)
    parser.add_argument("--n_train", type=int, default=300)
    parser.add_argument("--sub_steps", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default="")
    train(parser.parse_args())


if __name__ == "__main__":
    main()
