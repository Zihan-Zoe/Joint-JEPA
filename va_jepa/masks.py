"""Block-Span Joint Masking (training) and strictly held-out evaluation masks."""

from __future__ import annotations

import torch


@torch.no_grad()
def sample_block_span_masks(
    batch_size: int,
    t_win: int,
    device: torch.device,
    expose_single_boundary: bool = True,
) -> torch.Tensor:
    """Sample Block-Span Joint Masks over interleaved sequence [u0, b0, u1, b1, ..., u_{T-1}].

    Regimes (for T=6, L=11 tokens):
      - 40% Forward-Block : keep (u0, a0, u1) & future actions; mask ENTIRE future video u2..u_{T-1}.
      - 20% Inverse-Block : keep all video u0..u_{T-1}; mask ENTIRE action sequence a0..a_{T-2}.
      - 20% Planning-Block: keep (u0, a0, u1) & terminal goal u_{T-1}; mask intermediate video & actions.
      - 20% Boundary / Contiguous Span:
            if expose_single_boundary: half mask single boundary (u0,a0) or (u1,a1) so readout
            sees t in {0,1} while keeping joint Block-Backward (u0,u1) strictly UNSEEN;
            half mask a contiguous interior span of 3..6 tokens.
    """
    n_tokens = 2 * t_win - 1
    mask = torch.zeros((batch_size, n_tokens), dtype=torch.bool, device=device)
    u = torch.rand(batch_size, device=device)

    m_fwd = u < 0.40
    m_inv = (u >= 0.40) & (u < 0.60)
    m_pln = (u >= 0.60) & (u < 0.80)
    m_spn = u >= 0.80

    if m_fwd.any():
        mask[m_fwd, 4::2] = True
    if m_inv.any():
        mask[m_inv, 1::2] = True
    if m_pln.any():
        mask[m_pln, 3 : n_tokens - 1] = True

    if m_spn.any():
        idx = torch.where(m_spn)[0].tolist()
        for bi in idx:
            if expose_single_boundary and float(torch.rand(1).item()) < 0.5:
                if float(torch.rand(1).item()) < 0.5:
                    mask[bi, 0] = True
                    mask[bi, 1] = True
                else:
                    mask[bi, 2] = True
                    mask[bi, 3] = True
            else:
                span_hi = min(7, n_tokens - 1)
                span_lo = min(3, span_hi - 1)
                span_len = int(torch.randint(span_lo, span_hi, (1,)).item())
                max_st = max(3, n_tokens - span_len + 1)
                st = int(torch.randint(2, max_st, (1,)).item())
                mask[bi, st : st + span_len] = True
    return mask


def make_forward_block_mask(batch_size: int, t_win: int, device: torch.device) -> torch.Tensor:
    """Keep (u0, a0, u1) + future actions; mask all future video u2..u_{T-1}."""
    mask = torch.zeros((batch_size, 2 * t_win - 1), dtype=torch.bool, device=device)
    mask[:, 4::2] = True
    return mask


def make_inverse_block_mask(batch_size: int, t_win: int, device: torch.device) -> torch.Tensor:
    """Keep all video frames; mask all actions."""
    mask = torch.zeros((batch_size, 2 * t_win - 1), dtype=torch.bool, device=device)
    mask[:, 1::2] = True
    return mask


def make_planning_block_mask(batch_size: int, t_win: int, device: torch.device) -> torch.Tensor:
    """Keep (u0, a0, u1) and goal u_{T-1}; mask all intermediate video & action tokens."""
    n_tokens = 2 * t_win - 1
    mask = torch.zeros((batch_size, n_tokens), dtype=torch.bool, device=device)
    mask[:, 3 : n_tokens - 1] = True
    return mask


def make_unseen_infill_mask(batch_size: int, t_win: int, device: torch.device) -> torch.Tensor:
    """Strictly unseen evaluation mask: mask interior video frames u2..u_{T-3} only."""
    mask = torch.zeros((batch_size, 2 * t_win - 1), dtype=torch.bool, device=device)
    for t in range(2, max(3, t_win - 2)):
        mask[:, 2 * t] = True
    return mask


def make_unseen_backward_mask(batch_size: int, t_win: int, device: torch.device) -> torch.Tensor:
    """Strictly unseen evaluation mask: mask both initial frames (u0, u1) simultaneously."""
    mask = torch.zeros((batch_size, 2 * t_win - 1), dtype=torch.bool, device=device)
    mask[:, 0] = True
    mask[:, 2] = True
    return mask
