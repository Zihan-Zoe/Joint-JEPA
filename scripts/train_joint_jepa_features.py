#!/usr/bin/env python3
"""Train Joint-JEPA (or parameter-matched Forward-Only JEPA) on cached DINOv2 4x4 features.

Expected input `.pt` file format:
    {
        "V_train": Float/Half tensor [N, T_ep, 4, 4, 384],
        "A_train": Float tensor [N, T_ep - 1, act_dim],
        "sub_steps": int (optional, default 5),
    }
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from joint_jepa import ForwardOnlyJEPA, JointJEPABlock, joint_jepa_loss  # noqa: E402


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data = torch.load(args.data, map_location="cpu", weights_only=False)
    v_tr = data["V_train"][: args.n_train].to(device)
    a_tr = data["A_train"][: args.n_train].float().to(device)
    sub_steps = int(data.get("sub_steps", args.sub_steps))
    act_dim = int(a_tr.shape[-1])

    if args.mode == "joint":
        model = JointJEPABlock(
            d_lat=args.d_lat,
            t_win=args.t_win,
            act_dim=act_dim,
            n_layers=args.layers,
            n_heads=args.heads,
            sigreg_method=args.sigreg,
            num_proj=args.num_proj,
            reg_weight=args.reg_weight,
        ).to(device)
    else:
        model = ForwardOnlyJEPA(
            d_lat=args.d_lat,
            t_win=args.t_win,
            act_dim=act_dim,
            n_layers=args.layers,
            n_heads=args.heads,
            sigreg_method=args.sigreg,
            num_proj=args.num_proj,
            reg_weight=args.reg_weight,
        ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"[Joint-JEPA] mode={args.mode} sigreg={args.sigreg} M={args.num_proj} "
        f"params={n_params:,} N={len(v_tr)} steps={args.steps}",
        flush=True,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.05)

    n_ep, t_ep = v_tr.shape[0], v_tr.shape[1]
    max_t0 = t_ep - args.t_win
    offs_v = torch.arange(args.t_win, device=device).unsqueeze(0)
    offs_a = torch.arange(args.t_win - 1, device=device).unsqueeze(0)
    t0 = time.perf_counter()

    for step in range(1, args.steps + 1):
        model.train()
        ep_idx = torch.randint(0, n_ep, (args.batch_size,), device=device)
        t0_idx = torch.randint(0, max_t0 + 1, (args.batch_size,), device=device)
        v_seq = v_tr[ep_idx.unsqueeze(1), t0_idx.unsqueeze(1) + offs_v].float()
        a_seq = a_tr[ep_idx.unsqueeze(1), t0_idx.unsqueeze(1) + offs_a].float()

        u_seq = model.encode_video(v_seq)
        if args.mode == "joint":
            b_seq = model.encode_action(a_seq)
            mask = model.sample_block_masks(args.batch_size, device, expose_single_boundary=True)
            u_hat, a_hat = model.forward_masked(u_seq, b_seq, mask)
            loss, stats = joint_jepa_loss(
                u_hat, u_seq, a_hat, a_seq, mask, model.sigreg, sub_steps=sub_steps, reg_weight=args.reg_weight
            )
        else:
            u_pred = model.predict_next(u_seq[:, :-1], a_seq)
            l_pred = F.mse_loss(u_pred, u_seq[:, 1:])
            l_reg = args.reg_weight * model.sigreg(u_seq.transpose(0, 1))
            loss = l_pred + l_reg
            stats = {"loss": float(loss.item()), "l_vis": float(l_pred.item()), "l_act": 0.0, "l_reg": float(l_reg.item())}

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sch.step()

        if step in (1, 500, 1000, 2000, args.steps):
            print(
                f"  step {step:4d}/{args.steps} | loss={stats['loss']:.4f} "
                f"l_vis={stats['l_vis']:.4f} l_act={stats['l_act']:.4f} l_reg={stats['l_reg']:.4f} "
                f"({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model": model.state_dict(), "args": vars(args)}, out_path)
        print(f"Saved checkpoint to {out_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Joint-JEPA on cached DINOv2 4x4 features.")
    parser.add_argument("--data", type=str, required=True, help="Path to cached .pt feature dataset.")
    parser.add_argument("--mode", type=str, default="joint", choices=["joint", "fwd_only"])
    parser.add_argument("--sigreg", type=str, default="orth", choices=["orth", "iid"])
    parser.add_argument("--num_proj", type=int, default=256)
    parser.add_argument("--reg_weight", type=float, default=0.09)
    parser.add_argument("--n_train", type=int, default=300)
    parser.add_argument("--t_win", type=int, default=6)
    parser.add_argument("--d_lat", type=int, default=128)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--sub_steps", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default="")
    train(parser.parse_args())


if __name__ == "__main__":
    main()
