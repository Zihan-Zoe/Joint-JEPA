"""Core Joint-JEPA architectures (frozen-feature 1.15M, pixel ViT-Tiny 8.15M, and Fwd-Only control)."""

from __future__ import annotations

import torch
import torch.nn as nn

from joint_jepa.masks import sample_block_span_masks
from joint_jepa.sigreg import FlexibleSIGReg


class JointJEPABlock(nn.Module):
    """Unified 1.15M bidirectional Transformer for interleaved video-action predictive learning.

    Expects 4x4 spatially pooled DINOv2-S/14 patch features (shape [B, T, 4, 4, 384]) and
    standardized macro-actions (shape [B, T-1, act_dim]).
    """

    def __init__(
        self,
        d_lat: int = 128,
        t_win: int = 6,
        act_dim: int = 10,
        n_layers: int = 4,
        n_heads: int = 4,
        sigreg_method: str = "orth",
        num_proj: int = 256,
        reg_weight: float = 0.09,
    ):
        super().__init__()
        self.d_lat = d_lat
        self.t_win = t_win
        self.n_tokens = 2 * t_win - 1
        self.act_dim = act_dim
        self.reg_weight = reg_weight

        self.v_patch_proj = nn.Sequential(nn.LayerNorm(384), nn.Linear(384, 64), nn.GELU())
        self.v_enc = nn.Sequential(
            nn.Linear(16 * 64, 256), nn.LayerNorm(256), nn.GELU(), nn.Linear(256, d_lat)
        )
        self.a_enc = nn.Sequential(
            nn.Linear(act_dim, 128), nn.LayerNorm(128), nn.GELU(), nn.Linear(128, d_lat)
        )
        self.sigreg = FlexibleSIGReg(method=sigreg_method, num_proj=num_proj, knots=17)

        self.mask_token_v = nn.Parameter(torch.randn(1, 1, d_lat) * 0.02)
        self.mask_token_a = nn.Parameter(torch.randn(1, 1, d_lat) * 0.02)
        self.mod_emb = nn.Embedding(2, d_lat)
        self.time_emb = nn.Embedding(t_win, d_lat)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_lat,
            nhead=n_heads,
            dim_feedforward=d_lat * 4,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.v_pred_head = nn.Sequential(nn.LayerNorm(d_lat), nn.Linear(d_lat, d_lat))
        self.a_pred_head = nn.Sequential(nn.LayerNorm(d_lat), nn.Linear(d_lat, act_dim))

        mod_ids = [0 if i % 2 == 0 else 1 for i in range(self.n_tokens)]
        time_ids = [i // 2 for i in range(self.n_tokens)]
        self.register_buffer("mod_ids", torch.tensor(mod_ids, dtype=torch.long))
        self.register_buffer("time_ids", torch.tensor(time_ids, dtype=torch.long))

    def encode_video(self, v4x4: torch.Tensor) -> torch.Tensor:
        orig = v4x4.shape[:-3]
        x = v4x4.reshape(-1, 16, 384).float()
        x = self.v_patch_proj(x).reshape(-1, 16 * 64)
        return self.v_enc(x).view(*orig, self.d_lat)

    def encode_action(self, a: torch.Tensor) -> torch.Tensor:
        return self.a_enc(a.float())

    def forward_masked(
        self, u_seq: torch.Tensor, b_seq: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, _, d_lat = u_seq.shape
        n_tokens = self.n_tokens
        seq = torch.empty((batch_size, n_tokens, d_lat), device=u_seq.device, dtype=u_seq.dtype)
        seq[:, 0::2] = u_seq
        seq[:, 1::2] = b_seq

        m_tok = torch.empty((1, n_tokens, d_lat), device=u_seq.device, dtype=u_seq.dtype)
        m_tok[:, 0::2] = self.mask_token_v
        m_tok[:, 1::2] = self.mask_token_a

        x = torch.where(mask.unsqueeze(-1), m_tok.expand(batch_size, n_tokens, d_lat), seq)
        pos = self.mod_emb(self.mod_ids) + self.time_emb(self.time_ids)
        h = self.transformer(x + pos.unsqueeze(0))
        return self.v_pred_head(h[:, 0::2]), self.a_pred_head(h[:, 1::2])

    @torch.no_grad()
    def sample_block_masks(
        self, batch_size: int, device: torch.device, expose_single_boundary: bool = True
    ) -> torch.Tensor:
        return sample_block_span_masks(
            batch_size=batch_size,
            t_win=self.t_win,
            device=device,
            expose_single_boundary=expose_single_boundary,
        )


class ForwardOnlyJEPA(nn.Module):
    """Parameter-matched 1.15M directional action-conditioned JEPA-WM control baseline."""

    def __init__(
        self,
        d_lat: int = 128,
        t_win: int = 6,
        act_dim: int = 10,
        n_layers: int = 4,
        n_heads: int = 4,
        sigreg_method: str = "orth",
        num_proj: int = 256,
        reg_weight: float = 0.09,
    ):
        super().__init__()
        self.d_lat = d_lat
        self.t_win = t_win
        self.act_dim = act_dim
        self.reg_weight = reg_weight

        self.v_patch_proj = nn.Sequential(nn.LayerNorm(384), nn.Linear(384, 64), nn.GELU())
        self.v_enc = nn.Sequential(
            nn.Linear(16 * 64, 256), nn.LayerNorm(256), nn.GELU(), nn.Linear(256, d_lat)
        )
        self.a_enc = nn.Sequential(
            nn.Linear(act_dim, 128), nn.LayerNorm(128), nn.GELU(), nn.Linear(128, d_lat)
        )
        self.sigreg = FlexibleSIGReg(method=sigreg_method, num_proj=num_proj, knots=17)

        self.time_emb = nn.Embedding(t_win, d_lat)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_lat,
            nhead=n_heads,
            dim_feedforward=d_lat * 4,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.predictor = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.pred_head = nn.Sequential(nn.LayerNorm(d_lat), nn.Linear(d_lat, d_lat))

    def encode_video(self, v4x4: torch.Tensor) -> torch.Tensor:
        orig = v4x4.shape[:-3]
        x = v4x4.reshape(-1, 16, 384).float()
        x = self.v_patch_proj(x).reshape(-1, 16 * 64)
        return self.v_enc(x).view(*orig, self.d_lat)

    def predict_next(self, u_ctx: torch.Tensor, a_ctx: torch.Tensor) -> torch.Tensor:
        """Causal action-conditioned prediction: (u_{0:k}, a_{0:k}) -> u_hat_{1:k+1}."""
        t_len = u_ctx.shape[1]
        x = u_ctx + self.a_enc(a_ctx.float()) + self.time_emb(torch.arange(t_len, device=u_ctx.device)).unsqueeze(0)
        causal_mask = torch.triu(
            torch.ones((t_len, t_len), device=u_ctx.device, dtype=torch.bool), diagonal=1
        )
        h = self.predictor(x, mask=causal_mask)
        return self.pred_head(h)


class PixelJointJEPA(nn.Module):
    """End-to-end from-scratch 8.15M raw-pixel ViT-Tiny Joint-JEPA (2.2x smaller than 18.03M LeWM).

    Uses a from-scratch ViT-Tiny encoder (192-d, 12 layers, 3 heads, patch 14, 224x224 RGB)
    paired with a 4-layer bidirectional Joint-JEPA Transformer over T=4 windows (7 tokens).
    """

    def __init__(
        self,
        action_dim: int,
        d_lat: int = 192,
        n_layers: int = 4,
        n_heads: int = 6,
        sigreg_method: str = "orth",
        reg_weight: float = 0.09,
    ):
        super().__init__()
        from timm.models.vision_transformer import VisionTransformer

        self.encoder = VisionTransformer(
            img_size=224,
            patch_size=14,
            embed_dim=d_lat,
            depth=12,
            num_heads=3,
            num_classes=0,
        )
        self.projector = nn.Sequential(
            nn.Linear(d_lat, 2048),
            nn.BatchNorm1d(2048),
            nn.SiLU(),
            nn.Linear(2048, d_lat),
        )
        self.d_lat = d_lat
        self.t_win = 4
        self.n_tokens = 2 * self.t_win - 1  # 7 tokens: u0, b0, u1, b1, u2, b2, u3
        self.act_dim = action_dim
        self.reg_weight = reg_weight

        self.a_enc = nn.Sequential(
            nn.Linear(action_dim, d_lat), nn.LayerNorm(d_lat), nn.GELU(), nn.Linear(d_lat, d_lat)
        )
        self.mask_v = nn.Parameter(torch.randn(1, 1, d_lat) * 0.02)
        self.mask_a = nn.Parameter(torch.randn(1, 1, d_lat) * 0.02)
        self.mod_emb = nn.Embedding(2, d_lat)
        self.time_emb = nn.Embedding(self.t_win, d_lat)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_lat,
            nhead=n_heads,
            dim_feedforward=d_lat * 4,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.v_head = nn.Sequential(nn.LayerNorm(d_lat), nn.Linear(d_lat, d_lat))
        self.a_head = nn.Sequential(nn.LayerNorm(d_lat), nn.Linear(d_lat, action_dim))
        self.sigreg = FlexibleSIGReg(method=sigreg_method, num_proj=2 * d_lat, knots=17)

        self.register_buffer(
            "mod_ids", torch.tensor([0 if i % 2 == 0 else 1 for i in range(self.n_tokens)], dtype=torch.long)
        )
        self.register_buffer(
            "time_ids", torch.tensor([i // 2 for i in range(self.n_tokens)], dtype=torch.long)
        )

    def encode_pixels(self, pix_btchw: torch.Tensor) -> torch.Tensor:
        """Encode normalized [B, T, 3, 224, 224] RGB clips into [B, T, 192] visual latents."""
        batch_size, t_len, c_ch, h_img, w_img = pix_btchw.shape
        feat = self.encoder(pix_btchw.reshape(batch_size * t_len, c_ch, h_img, w_img))
        return self.projector(feat).view(batch_size, t_len, self.d_lat)

    def forward_masked(
        self, u_seq: torch.Tensor, b_seq: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, _, d_lat = u_seq.shape
        n_tokens = self.n_tokens
        seq = torch.empty((batch_size, n_tokens, d_lat), device=u_seq.device, dtype=u_seq.dtype)
        seq[:, 0::2] = u_seq
        seq[:, 1::2] = b_seq

        mt = torch.empty((1, n_tokens, d_lat), device=u_seq.device, dtype=u_seq.dtype)
        mt[:, 0::2] = self.mask_v
        mt[:, 1::2] = self.mask_a
        x = torch.where(mask.unsqueeze(-1), mt.expand(batch_size, n_tokens, d_lat), seq)
        pos = self.mod_emb(self.mod_ids) + self.time_emb(self.time_ids)
        h = self.transformer(x + pos.unsqueeze(0))
        return self.v_head(h[:, 0::2]), self.a_head(h[:, 1::2])

    @torch.no_grad()
    def sample_block_masks(self, batch_size: int, device: torch.device) -> torch.Tensor:
        mask = torch.zeros((batch_size, 7), dtype=torch.bool, device=device)
        u = torch.rand(batch_size, device=device)
        m_fwd = u < 0.45
        m_inv = (u >= 0.45) & (u < 0.65)
        m_pln = (u >= 0.65) & (u < 0.85)
        m_bnd = u >= 0.85
        if m_fwd.any():
            mask[m_fwd, 4] = True
            mask[m_fwd, 6] = True
        if m_inv.any():
            mask[m_inv, 1::2] = True
        if m_pln.any():
            mask[m_pln, 3:6] = True
        if m_bnd.any():
            mask[m_bnd, 0] = True
            mask[m_bnd, 1] = True
        return mask


def joint_jepa_loss(
    u_hat: torch.Tensor,
    u_seq: torch.Tensor,
    a_hat: torch.Tensor,
    a_seq: torch.Tensor,
    mask: torch.Tensor,
    sigreg: FlexibleSIGReg,
    sub_steps: int = 5,
    reg_weight: float = 0.09,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute Joint-JEPA objective: L_vis + 0.5 * L_act(sub + net-impulse) + reg_weight * L_SIGReg(u)."""
    v_mask = mask[:, 0::2]
    a_mask = mask[:, 1::2]
    l_v = (
        (u_hat - u_seq).pow(2).mean(dim=-1)[v_mask].mean()
        if v_mask.any()
        else torch.tensor(0.0, device=u_seq.device)
    )
    if a_mask.any():
        l_a_sub = (a_hat - a_seq).pow(2).mean(dim=-1)[a_mask].mean()
        batch_size, t_act, act_dim = a_seq.shape
        if sub_steps > 1 and act_dim % sub_steps == 0:
            sub_dim = act_dim // sub_steps
            ah_mean = a_hat.view(batch_size, t_act, sub_steps, sub_dim).mean(dim=2)
            ag_mean = a_seq.view(batch_size, t_act, sub_steps, sub_dim).mean(dim=2)
            l_a_imp = (ah_mean - ag_mean).pow(2).mean(dim=-1)[a_mask].mean()
            l_a = 0.5 * l_a_sub + 1.0 * l_a_imp
        else:
            l_a = l_a_sub
    else:
        l_a = torch.tensor(0.0, device=u_seq.device)

    # Vision-only isotropic Gaussianity regularization (prevents Law 1 subspace segregation!)
    l_reg = reg_weight * sigreg(u_seq.transpose(0, 1).float())
    loss = l_v + 0.5 * l_a + l_reg
    return loss, {
        "loss": float(loss.item()),
        "l_vis": float(l_v.item()),
        "l_act": float(l_a.item()),
        "l_reg": float(l_reg.item()),
    }
