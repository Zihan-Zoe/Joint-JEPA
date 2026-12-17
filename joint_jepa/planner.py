"""Unified planners: Zero-Search 1-Shot Direct Planning (~1.8 ms) and Warm-Seeded CEM."""

from __future__ import annotations

import torch

from joint_jepa.masks import make_forward_block_mask, make_planning_block_mask
from joint_jepa.model import ForwardOnlyJEPA, JointJEPABlock, PixelJointJEPA


@torch.no_grad()
def plan_1shot(
    model: JointJEPABlock,
    u_prev: torch.Tensor,
    u_cur: torch.Tensor,
    a_prev: torch.Tensor,
    u_goal: torch.Tensor,
    a_min: torch.Tensor,
    a_max: torch.Tensor,
) -> torch.Tensor:
    """Zero-search single-pass 1-Shot direct planning (~1.8 ms): returns [H, act_dim]."""
    device = u_cur.device
    t_win = model.t_win
    plan_mask = make_planning_block_mask(1, t_win, device)
    u_in = torch.zeros((1, t_win, model.d_lat), device=device)
    u_in[0, 0] = u_prev
    u_in[0, 1] = u_cur
    u_in[0, t_win - 1] = u_goal
    b_in = torch.zeros((1, t_win - 1, model.d_lat), device=device)
    b_in[0, 0] = model.encode_action(a_prev)
    _, a_hat = model.forward_masked(u_in, b_in, plan_mask)
    return a_hat[0, 1:].clamp(a_min, a_max)  # [T-2, act_dim]


@torch.no_grad()
def plan_joint_cem(
    model: JointJEPABlock,
    u_prev: torch.Tensor,
    u_cur: torch.Tensor,
    a_prev: torch.Tensor,
    u_goal: torch.Tensor,
    a_min: torch.Tensor,
    a_max: torch.Tensor,
    pop: int = 256,
    elites_k: int = 24,
    iters: int = 5,
    init_std: float = 0.9,
) -> torch.Tensor:
    """1-Shot warm-seeded CEM refinement using the model's own Forward-Block mask."""
    device = u_cur.device
    t_win = model.t_win
    horizon = t_win - 2
    mu = plan_1shot(model, u_prev, u_cur, a_prev, u_goal, a_min, a_max)
    std = torch.full_like(mu, init_std)

    fwd_mask = make_forward_block_mask(pop, t_win, device)
    u_in = torch.zeros((pop, t_win, model.d_lat), device=device)
    u_in[:, 0] = u_prev.unsqueeze(0)
    u_in[:, 1] = u_cur.unsqueeze(0)
    a_prev_p = a_prev.view(1, 1, model.act_dim).expand(pop, 1, model.act_dim)
    ug_p = u_goal.unsqueeze(0)

    for _ in range(iters):
        af = (mu.unsqueeze(0) + std.unsqueeze(0) * torch.randn((pop, horizon, model.act_dim), device=device)).clamp(
            a_min, a_max
        )
        af[0] = mu
        b_in = model.encode_action(torch.cat([a_prev_p, af], dim=1))
        u_hat, _ = model.forward_masked(u_in, b_in, fwd_mask)
        dist = (u_hat[:, -1] - ug_p).pow(2).mean(dim=-1) + 0.25 * (
            u_hat[:, 2:] - ug_p.unsqueeze(1)
        ).pow(2).mean(dim=(1, 2))
        elites = af[torch.topk(dist, k=elites_k, largest=False).indices]
        mu = elites.mean(dim=0)
        std = elites.std(dim=0).clamp(min=0.05)
    return mu


@torch.no_grad()
def plan_forward_cem(
    model: ForwardOnlyJEPA,
    u_prev: torch.Tensor,
    u_cur: torch.Tensor,
    a_prev: torch.Tensor,
    u_goal: torch.Tensor,
    a_min: torch.Tensor,
    a_max: torch.Tensor,
    horizon: int = 4,
    pop: int = 256,
    elites_k: int = 24,
    iters: int = 5,
) -> torch.Tensor:
    """Standard CEM planner for the parameter-matched ForwardOnlyJEPA control baseline."""
    device = u_cur.device
    mu = torch.zeros((horizon, model.act_dim), device=device)
    std = torch.ones_like(mu)
    u_ctx = torch.stack([u_prev, u_cur], dim=0).unsqueeze(0).expand(pop, 2, -1)
    a0_p = a_prev.view(1, 1, model.act_dim).expand(pop, 1, model.act_dim)
    ug_p = u_goal.unsqueeze(0)

    for _ in range(iters):
        af = (mu.unsqueeze(0) + std.unsqueeze(0) * torch.randn((pop, horizon, model.act_dim), device=device)).clamp(
            a_min, a_max
        )
        af[0] = mu
        u_seq = u_ctx.clone()
        a_seq = a0_p.clone()
        for k in range(horizon):
            a_seq = torch.cat([a_seq, af[:, k : k + 1]], dim=1)
            u_in = u_seq[:, -(model.t_win - 1) :]
            a_in = a_seq[:, -u_in.shape[1] :]
            u_next = model.predict_next(u_in, a_in)[:, -1:]
            u_seq = torch.cat([u_seq, u_next], dim=1)
        dist = (u_seq[:, -1] - ug_p).pow(2).mean(dim=-1) + 0.25 * (
            u_seq[:, 2:] - ug_p.unsqueeze(1)
        ).pow(2).mean(dim=(1, 2))
        elites = af[torch.topk(dist, k=elites_k, largest=False).indices]
        mu = elites.mean(dim=0)
        std = elites.std(dim=0).clamp(min=0.05)
    return mu


@torch.no_grad()
def plan_pixel_joint(
    model: PixelJointJEPA,
    u_prev: torch.Tensor,
    u_cur: torch.Tensor,
    a_prev: torch.Tensor,
    u_goal: torch.Tensor,
    a_min: torch.Tensor,
    a_max: torch.Tensor,
    mode: str = "cem",
    pop: int = 256,
    elites_k: int = 24,
    iters: int = 5,
) -> torch.Tensor:
    """Zero-search 1-Shot (mode='1shot') or 4-step chained CEM (mode='cem') for PixelJointJEPA (T=4)."""
    device = u_cur.device
    plan_mask = torch.zeros((1, 7), dtype=torch.bool, device=device)
    plan_mask[:, 3:6] = True
    u_in1 = torch.zeros((1, 4, model.d_lat), device=device)
    u_in1[0, 0], u_in1[0, 1], u_in1[0, 3] = u_prev, u_cur, u_goal
    b_in1 = torch.zeros((1, 3, model.d_lat), device=device)
    b_in1[0, 0] = model.a_enc(a_prev)
    _, a_init = model.forward_masked(u_in1, b_in1, plan_mask)
    mu = a_init[0, 1:].clamp(a_min, a_max)  # [2, act_dim]
    if mode == "1shot":
        return mu

    horizon = 4
    fwd_mask = torch.zeros((pop, 7), dtype=torch.bool, device=device)
    fwd_mask[:, 4] = True
    fwd_mask[:, 6] = True
    mu4 = torch.cat([mu, mu], dim=0)
    std = torch.full_like(mu4, 0.9)
    a_prev_p = a_prev.view(1, 1, model.act_dim).expand(pop, 1, model.act_dim)
    ug_p = u_goal.unsqueeze(0)

    for _ in range(iters):
        af = (mu4.unsqueeze(0) + std.unsqueeze(0) * torch.randn((pop, horizon, model.act_dim), device=device)).clamp(
            a_min, a_max
        )
        af[0] = mu4
        u_p1 = torch.zeros((pop, 4, model.d_lat), device=device)
        u_p1[:, 0] = u_prev.unsqueeze(0)
        u_p1[:, 1] = u_cur.unsqueeze(0)
        b_p1 = model.a_enc(torch.cat([a_prev_p, af[:, :2]], dim=1))
        u_h1, _ = model.forward_masked(u_p1, b_p1, fwd_mask)

        u_p2 = torch.zeros((pop, 4, model.d_lat), device=device)
        u_p2[:, 0] = u_h1[:, 2]
        u_p2[:, 1] = u_h1[:, 3]
        b_p2 = model.a_enc(af[:, 1:4])
        u_h2, _ = model.forward_masked(u_p2, b_p2, fwd_mask)

        dist = (u_h2[:, 3] - ug_p).pow(2).mean(dim=-1) + 0.25 * (u_h1[:, 3] - ug_p).pow(2).mean(dim=-1)
        elites = af[torch.topk(dist, k=elites_k, largest=False).indices]
        mu4 = elites.mean(dim=0)
        std = elites.std(dim=0).clamp(min=0.05)
    return mu4
