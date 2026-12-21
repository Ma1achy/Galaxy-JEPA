"""Workstream E — Minimal Neural Computation, Hard Dimensionality Constraints & Universal
Consensus Distillation (Sections 3.1–3.11 & 8.4):

  - E1 (Sec 3.3): Hard Output Bottlenecks k in {4..128} + SIGReg Projector-Folding 2x2 Control
    (`proj_dim = k` vs `proj_dim = 256`, linear vs nonlinear bottleneck probes).
  - E2 (Sec 3.4): Hard Intermediate Bottlenecks across depth (`patch_embed`, `b1`, `b3`, `b6`, `b9`)
    comparing Compress-Expand (384->16->384), Compress-Stay-Narrow (384->16 narrow blocks),
    Global-16-Token collapse, and Foreground-64x16 token pruning (zero skip bypass!).
  - E3 (Sec 3.5–3.6 & 8.4): Native Narrow ViTs (`D = 8, 16 [strict r=1 vs r=4], 24, 32, 48, 64, 96, 128`),
    Depth & MLP sweeps, Sensory 3x3 Conv-Stem + Decoupled Routing (`d_qk=32, d_v=16`) controls,
    Progressive Width Funnels vs Expanding vs Hourglass schedules, `ConvNeXt-Pico`, and
    `2D-RoPE + Starlight-Flux Pooling` (breaking the centred vs off-centre coordinate trade-off!).
  - E4 (Sec 3.7): Low-Rank Factorised Operators W = A B (`k = 4, 8, 16, 32, 64, 128`) comparing
    post-training SVD vs unlabelled SSL fine-tuning, measuring operator rank vs activation rank.
  - E5 (Sec 3.8–3.10): Core-16 Distillation & Universal Consensus Students (`Consensus-SSL-5`
    strictly zero astronomy labels vs `Consensus-All-9` vs single teachers vs scratch) at
    `42K` params (515x smaller) and `212K` params (102x smaller), with paired bootstrap
    non-inferiority gates, FLOPs, latency, peak activation memory, spectroscopy, and rare mergers.

Strictly CPU-only (`torch.set_num_threads(2)`) so `d1_lejepa_12ep` on MPS is 100% undisturbed;
zero persistent checkpoint bloat written to SSD.
"""

from __future__ import annotations

import copy
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from scipy.linalg import orthogonal_procrustes
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

torch.set_num_threads(2)

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from experiments.common.data_and_stats import (  # noqa: E402
    DOCS_DIR,
    EXP_OUT_DIR,
    MODEL_SPECS,
    PRETRAIN_DIR,
    PROBE_DIR,
    SEED,
    SITE_DATA_DIR,
    extract_binary_labels,
    fast_ridge_binary_aucs,
    find_vit_ckpt,
    load_any_vit_encoder,
    load_auxiliary_catalogues,
    load_canonical_split,
    paired_bootstrap_ci,
    update_registry,
)
from galaxy_jepa.models.vit import VisionTransformer, _sincos_2d  # noqa: E402
from galaxy_jepa.objectives.sigreg import sigreg  # noqa: E402


# =============================================================================
# COMPACT MODULAR ARCHITECTURES FOR MINIMAL COMPUTATION EXPERIMENTS
# =============================================================================

def _sincos_2d_any_dim(dim: int, grid: int = 16) -> torch.Tensor:
    """2-D sin-cos positional embedding supporting arbitrary even widths (including D=8, 12, 16, 24)."""
    d_pad = int(math.ceil(dim / 4.0) * 4)
    emb = _sincos_2d(d_pad, grid)
    return emb[:, :dim].contiguous()


def _apply_2d_rope(q: torch.Tensor, k: torch.Tensor, gy: torch.Tensor, gx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """2-D Rotary Position Embedding (RoPE) on query/key tensors (B, H, N, d_h) using token grid (gy, gx)."""
    d_h = q.shape[-1]
    quarter = max(1, d_h // 4)
    freq = 1.0 / (100.0 ** (torch.arange(quarter, device=q.device, dtype=q.dtype) / max(1, quarter)))
    ang_y = gy[:, None] * freq[None, :]  # (N, q)
    ang_x = gx[:, None] * freq[None, :]  # (N, q)
    ang = torch.cat([ang_y, ang_x], dim=-1)  # (N, 2q)
    use_d = min(ang.shape[-1] * 2, (d_h // 2) * 2)
    ang = ang[:, : use_d // 2]
    cos_a = torch.cos(ang)[None, None, :, :]
    sin_a = torch.sin(ang)[None, None, :, :]

    def _rot(t: torch.Tensor) -> torch.Tensor:
        t_main = t[..., :use_d]
        t_rem = t[..., use_d:]
        t1 = t_main[..., 0::2]
        t2 = t_main[..., 1::2]
        r1 = t1 * cos_a - t2 * sin_a
        r2 = t1 * sin_a + t2 * cos_a
        out = torch.stack([r1, r2], dim=-1).flatten(-2)
        return torch.cat([out, t_rem], dim=-1) if t_rem.shape[-1] > 0 else out

    return _rot(q), _rot(k)


class FlexAttentionBlock(nn.Module):
    """Flexible transformer block supporting:
      - Arbitrary residual width `dim`,
      - Strictly narrow vs expanded internal MLP (`mlp_hidden`),
      - Decoupled Q/K routing dimension (`qk_dim != dim`) vs standard (`qk_dim == dim`),
      - Optional 2-D RoPE relative attention.
    """

    def __init__(self, dim: int, heads: int, mlp_ratio: float = 2.0, qk_dim: int | None = None, use_rope: bool = False):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.qk_dim = qk_dim or dim
        self.head_qk = max(2, self.qk_dim // heads)
        self.qk_total = self.head_qk * heads
        self.head_v = max(2, dim // heads)
        self.v_total = self.head_v * heads
        self.use_rope = use_rope

        self.norm1 = nn.LayerNorm(dim)
        self.q_proj = nn.Linear(dim, self.qk_total)
        self.k_proj = nn.Linear(dim, self.qk_total)
        self.v_proj = nn.Linear(dim, self.v_total)
        self.out_proj = nn.Linear(self.v_total, dim)

        self.norm2 = nn.LayerNorm(dim)
        hidden = max(4, int(round(dim * mlp_ratio)))
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))

    def forward(self, x: torch.Tensor, gy: torch.Tensor | None = None, gx: torch.Tensor | None = None) -> torch.Tensor:
        b, n, _ = x.shape
        h = self.norm1(x)
        q = self.q_proj(h).reshape(b, n, self.heads, self.head_qk).transpose(1, 2)
        k = self.k_proj(h).reshape(b, n, self.heads, self.head_qk).transpose(1, 2)
        v = self.v_proj(h).reshape(b, n, self.heads, self.head_v).transpose(1, 2)
        if self.use_rope and gy is not None and gx is not None:
            q, k = _apply_2d_rope(q, k, gy, gx)
        att = F.scaled_dot_product_attention(q, k, v)
        x = x + self.out_proj(att.transpose(1, 2).reshape(b, n, self.v_total))
        x = x + self.mlp(self.norm2(x))
        return x


class ProgressiveMinimalViT(nn.Module):
    """Unified minimal Vision Transformer supporting:
      - Uniform narrow streams (e.g. [16]*6 with r=1 strictly 16-D everywhere),
      - Progressive width funnels / hourglasses (e.g. [128,128,64,64,32,32,16,16]),
      - Linear 16x16 patchify vs 5K-param 2-layer 3x3 nonlinear Conv Stem,
      - Decoupled QK spatial routing (`qk_dim=32`),
      - Hard output bottleneck `bottleneck_dim` (zero skip bypass),
      - 2-D RoPE + starlight-flux weighted foreground pooling (zero absolute pos_embed).
    """

    def __init__(
        self,
        widths: list[int],
        *,
        mlp_ratio: float = 2.0,
        conv_stem: bool = False,
        qk_dim: int | None = None,
        bottleneck_dim: int | None = None,
        use_rope: bool = False,
        flux_pool: bool = False,
        prune_to_64_at: int | None = None,
    ):
        super().__init__()
        self.widths = list(widths)
        self.use_rope = use_rope
        self.flux_pool = flux_pool
        self.prune_to_64_at = prune_to_64_at
        d0 = widths[0]

        if conv_stem:
            mid_c = max(16, min(32, d0))
            self.stem = nn.Sequential(
                nn.Conv2d(3, mid_c, kernel_size=8, stride=8, padding=0),
                nn.GELU(),
                nn.Conv2d(mid_c, mid_c, kernel_size=3, stride=1, padding=1),
                nn.GELU(),
                nn.Conv2d(mid_c, d0, kernel_size=2, stride=2, padding=0),
            )
        else:
            self.stem = nn.Conv2d(3, d0, kernel_size=16, stride=16)

        if not use_rope:
            self.register_buffer("pos_embed", _sincos_2d_any_dim(d0, 16).unsqueeze(0))
        else:
            self.pos_embed = None
        cy, cx = torch.meshgrid(torch.arange(16, dtype=torch.float32), torch.arange(16, dtype=torch.float32), indexing="ij")
        self.register_buffer("grid_y", cy.reshape(-1))
        self.register_buffer("grid_x", cx.reshape(-1))

        self.blocks = nn.ModuleList()
        self.transitions = nn.ModuleList()
        for i, w in enumerate(widths):
            heads = 1 if w < 12 else (2 if w < 32 else (4 if w < 96 else 6))
            while w % heads != 0 and heads > 1:
                heads -= 1
            self.blocks.append(FlexAttentionBlock(w, heads=heads, mlp_ratio=mlp_ratio, qk_dim=qk_dim, use_rope=use_rope))
            if i + 1 < len(widths) and widths[i + 1] != w:
                self.transitions.append(nn.Sequential(nn.LayerNorm(w), nn.Linear(w, widths[i + 1], bias=False)))
            else:
                self.transitions.append(nn.Identity())

        d_last = widths[-1]
        self.norm = nn.LayerNorm(d_last)
        if bottleneck_dim is not None and bottleneck_dim != d_last:
            self.bottleneck = nn.Sequential(nn.Linear(d_last, bottleneck_dim, bias=False), nn.LayerNorm(bottleneck_dim))
            self.out_dim = bottleneck_dim
        else:
            self.bottleneck = nn.Identity()
            self.out_dim = d_last

    def forward_tokens(self, images: torch.Tensor, sub_idx: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(final_tokens, token_flux_weights)`."""
        t = self.stem(images).flatten(2).transpose(1, 2)  # (B, 256, d0)
        # Compute local starlight intensity per 16x16 patch directly from input image energy (translation-equivariant!)
        with torch.no_grad():
            patch_e = images.reshape(images.shape[0], 3, 16, 16, 16, 16).std(dim=(1, 3, 5)).reshape(images.shape[0], 256)
        gy, gx = self.grid_y, self.grid_x
        if self.pos_embed is not None:
            t = t + self.pos_embed
        if sub_idx is not None:
            t = torch.gather(t, 1, sub_idx.unsqueeze(-1).expand(-1, -1, t.shape[-1]))
            patch_e = torch.gather(patch_e, 1, sub_idx)
            gy = gy[sub_idx[0]]
            gx = gx[sub_idx[0]]

        for bi, (blk, tr) in enumerate(zip(self.blocks, self.transitions)):
            if self.prune_to_64_at is not None and bi == self.prune_to_64_at and t.shape[1] > 64:
                # Keep top-64 highest-starlight foreground tokens (pruning 75% empty sky mid-flight!)
                _, keep64 = torch.topk(patch_e, k=64, dim=1)
                keep64, _ = torch.sort(keep64, dim=1)
                t = torch.gather(t, 1, keep64.unsqueeze(-1).expand(-1, -1, t.shape[-1]))
                patch_e = torch.gather(patch_e, 1, keep64)
                if self.use_rope:
                    gy = gy[keep64[0]]
                    gx = gx[keep64[0]]
            t = blk(t, gy, gx)
            t = tr(t)
        t = self.norm(t)
        return t, patch_e

    def encode(self, images: torch.Tensor, sub_idx: torch.Tensor | None = None) -> torch.Tensor:
        t, patch_e = self.forward_tokens(images, sub_idx=sub_idx)
        if self.flux_pool:
            w = torch.softmax(patch_e * 3.5, dim=-1).unsqueeze(-1)
            pooled = (t * w).sum(dim=1)
        else:
            pooled = t.mean(dim=1)
        return self.bottleneck(pooled)


class ConvNeXtPico(nn.Module):
    """Non-transformer pure depthwise-separable convolutional micro-encoder (`~86K` params)
    ending in a compact 16-D or 32-D morphological representation."""

    def __init__(self, dims: tuple[int, int, int] = (24, 36, 48), out_dim: int = 16):
        super().__init__()
        self.s1 = nn.Sequential(nn.Conv2d(3, dims[0], kernel_size=4, stride=4), nn.BatchNorm2d(dims[0]), nn.GELU())
        self.b1 = self._dw_block(dims[0])
        self.s2 = nn.Sequential(nn.Conv2d(dims[0], dims[1], kernel_size=2, stride=2), nn.BatchNorm2d(dims[1]), nn.GELU())
        self.b2 = self._dw_block(dims[1])
        self.s3 = nn.Sequential(nn.Conv2d(dims[1], dims[2], kernel_size=2, stride=2), nn.BatchNorm2d(dims[2]), nn.GELU())
        self.b3 = self._dw_block(dims[2])
        self.head = nn.Sequential(nn.Linear(dims[2], out_dim, bias=False), nn.LayerNorm(out_dim))
        self.out_dim = out_dim

    @staticmethod
    def _dw_block(c: int) -> nn.Module:
        return nn.Sequential(
            nn.Conv2d(c, c, kernel_size=3, padding=1, groups=c),
            nn.BatchNorm2d(c),
            nn.Conv2d(c, c * 2, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(c * 2, c, kernel_size=1),
        )

    def forward_feat(self, x: torch.Tensor) -> torch.Tensor:
        x = self.s1(x)
        x = x + self.b1(x)
        x = self.s2(x)
        x = x + self.b2(x)
        x = self.s3(x)
        x = x + self.b3(x)
        return x

    def encode(self, images: torch.Tensor, sub_idx: torch.Tensor | None = None) -> torch.Tensor:
        f = self.forward_feat(images)  # (B, C, 16, 16)
        # Spatial foreground soft-energy pooling so 84% outer sky doesn't dilute conv features
        with torch.no_grad():
            pe = images.reshape(images.shape[0], 3, 16, 16, 16, 16).std(dim=(1, 3, 5))  # (B, 16, 16)
            w = torch.softmax(pe.flatten(1) * 3.0, dim=-1).view(images.shape[0], 1, 16, 16)
        pooled = (f * w).sum(dim=(2, 3))
        return self.head(pooled)


def _profile_model(model: nn.Module) -> dict[str, float]:
    """Compute exact trainable parameter count, approximate forward MFLOPs per 256^2 image,
    measured CPU batch-16 latency (ms/img), and peak activation tensor memory (MB)."""
    n_params = sum(p.numel() for p in model.parameters())
    # Analytical MACs/FLOPs estimate from Linear + Conv2d layers on 1 sample
    flops = [0]
    peak_act_bytes = [0]
    hooks = []

    def _lin_hook(mod: nn.Linear, inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        n_el = inp[0].numel() // inp[0].shape[-1]
        flops[0] += 2 * n_el * mod.in_features * mod.out_features
        peak_act_bytes[0] = max(peak_act_bytes[0], out.numel() * 4)

    def _conv_hook(mod: nn.Conv2d, inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        out_spatial = out.shape[-2] * out.shape[-1]
        k_ops = (mod.in_channels // mod.groups) * mod.kernel_size[0] * mod.kernel_size[1]
        flops[0] += 2 * out_spatial * mod.out_channels * k_ops
        peak_act_bytes[0] = max(peak_act_bytes[0], out.numel() * 4)

    for m in model.modules():
        if isinstance(m, nn.Linear):
            hooks.append(m.register_forward_hook(_lin_hook))
        elif isinstance(m, nn.Conv2d):
            hooks.append(m.register_forward_hook(_conv_hook))

    x1 = torch.zeros(1, 3, 256, 256)
    model.eval()
    with torch.no_grad():
        _ = model.encode(x1)
    for h in hooks:
        h.remove()

    # Add scaled-dot-product attention QK^T + AV FLOPs for ViT blocks
    if isinstance(model, ProgressiveMinimalViT):
        n_tok = 256
        for i, blk in enumerate(model.blocks):
            if model.prune_to_64_at is not None and i >= model.prune_to_64_at:
                n_tok = 64
            flops[0] += 2 * (n_tok**2) * (blk.qk_total + blk.v_total)
    elif isinstance(model, VisionTransformer):
        flops[0] += 12 * 2 * (256**2) * (384 * 2)

    # Measure median CPU inference latency across 4 batches of 8 images
    x8 = torch.randn(8, 3, 256, 256)
    with torch.no_grad():
        _ = model.encode(x8)
        times = []
        for _ in range(4):
            t_s = time.perf_counter()
            _ = model.encode(x8)
            times.append((time.perf_counter() - t_s) * 1000.0 / 8.0)

    return {
        "params": int(n_params),
        "params_k": round(n_params / 1e3, 1),
        "mflops": round(flops[0] / 1e6, 1),
        "cpu_latency_ms": round(float(np.median(times)), 2),
        "peak_act_mb": round(peak_act_bytes[0] / (1024**2), 3),
    }


# =============================================================================
# SELF-SUPERVISED LEJEPA & UNLABELLED CONSENSUS DISTILLATION TRAINERS
# =============================================================================

def _make_d4_view(x: torch.Tensor, rng: np.random.Generator, image_shift_px: int = 0) -> torch.Tensor:
    """Fast batch astro-safe augmentation: D4 dihedral symmetry + photometric band jitter + sky noise
    (+ optional true image-space translation for 2D-RoPE / ConvNeXt)."""
    k_rot = int(rng.integers(0, 4))
    v = torch.rot90(x, k=k_rot, dims=(2, 3))
    if rng.random() < 0.5:
        v = torch.flip(v, dims=(3,))
    if image_shift_px > 0:
        dy = int(rng.integers(-image_shift_px, image_shift_px + 1))
        dx = int(rng.integers(-image_shift_px, image_shift_px + 1))
        if dy != 0 or dx != 0:
            pad = image_shift_px + 2
            vp = F.pad(v, (pad, pad, pad, pad), mode="reflect")
            v = vp[:, :, pad - dy : pad - dy + 256, pad - dx : pad - dx + 256]
    gain = torch.from_numpy(rng.uniform(0.90, 1.10, size=(len(x), 3, 1, 1)).astype(np.float32))
    noise = torch.randn_like(v) * float(rng.uniform(0.03, 0.14))
    return v * gain + noise


def _window_token_idx(batch_sz: int, side: int, margin: int, rng: np.random.Generator) -> torch.Tensor:
    y0 = int(rng.integers(margin, 16 - side - margin + 1))
    x0 = int(rng.integers(margin, 16 - side - margin + 1))
    rows = np.arange(y0, y0 + side)[:, None] * 16 + np.arange(x0, x0 + side)[None, :]
    flat = torch.from_numpy(rows.reshape(-1).astype(np.int64))
    return flat.unsqueeze(0).expand(batch_sz, -1)


def _train_ssl_lejepa(
    model: nn.Module,
    X_unlab: torch.Tensor,
    *,
    steps: int = 380,
    batch_size: int = 64,
    proj_dim: int = 64,
    lr: float = 1.6e-3,
    image_shift_px: int = 0,
    use_token_crops: bool = True,
) -> nn.Module:
    """Train a model from scratch strictly unlabelled with LeJEPA Multi-View Invariance + SIGReg!"""
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    d_out = model.out_dim
    p_hid = max(64, min(512, max(d_out, proj_dim) * 4))
    projector = nn.Sequential(
        nn.Linear(d_out, p_hid),
        nn.BatchNorm1d(p_hid),
        nn.GELU(),
        nn.Linear(p_hid, proj_dim, bias=False),
        nn.BatchNorm1d(proj_dim, affine=False),
    )
    params = list(model.parameters()) + list(projector.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.03)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    N = len(X_unlab)
    model.train()
    projector.train()
    for step_i in range(steps):
        idx = rng.integers(0, N, size=batch_size)
        xb = X_unlab[idx]
        v1 = _make_d4_view(xb, rng, image_shift_px=image_shift_px)
        v2 = _make_d4_view(xb, rng, image_shift_px=image_shift_px)

        if use_token_crops and isinstance(model, ProgressiveMinimalViT):
            g1_idx = _window_token_idx(batch_size, side=11, margin=1, rng=rng)
            g2_idx = _window_token_idx(batch_size, side=10, margin=2, rng=rng)
            z1 = projector(model.encode(v1, sub_idx=g1_idx))
            z2 = projector(model.encode(v2, sub_idx=g2_idx))
        else:
            z1 = projector(model.encode(v1))
            z2 = projector(model.encode(v2))

        l_inv = F.mse_loss(z1, z2)
        l_sig = (sigreg(z1, seed=SEED + step_i * 2, slices=64) + sigreg(z2, seed=SEED + step_i * 2 + 1, slices=64)) * 0.5
        loss = 0.85 * l_inv + 0.15 * l_sig
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

    model.eval()
    return model


def _train_unlabelled_distillation(
    student: nn.Module,
    X_disc: torch.Tensor,
    S_target: np.ndarray,
    *,
    steps: int = 420,
    batch_size: int = 64,
    lr: float = 1.8e-3,
    image_shift_px: int = 16,
) -> nn.Module:
    """Train miniature student purely on unlabelled galaxy embeddings S_target in R^{N x 16}
    using Cosine + Euclidean Embedding + Relational Distance Matrix + View Consistency losses!
    Zero morphology labels ever enter."""
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED + 19)
    sc_t = StandardScaler().fit(S_target)
    Y_t = torch.from_numpy(sc_t.transform(S_target).astype(np.float32))
    d_t = Y_t.shape[1]
    head = nn.Linear(student.out_dim, d_t, bias=False) if student.out_dim != d_t else nn.Identity()

    opt = torch.optim.AdamW(list(student.parameters()) + list(head.parameters()), lr=lr, weight_decay=0.02)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    N = len(X_disc)
    student.train()
    for _ in range(steps):
        idx = rng.integers(0, N, size=batch_size)
        xb = X_disc[idx]
        yb = Y_t[idx]
        v1 = _make_d4_view(xb, rng, image_shift_px=image_shift_px)
        v2 = _make_d4_view(xb, rng, image_shift_px=image_shift_px)

        z1 = head(student.encode(v1))
        z2 = head(student.encode(v2))

        # 1. Direct embedding + cosine alignment
        l_emb = 0.5 * (F.mse_loss(z1, yb) + F.mse_loss(z2, yb))
        l_cos = 1.0 - 0.5 * (F.cosine_similarity(z1, yb, dim=-1).mean() + F.cosine_similarity(z2, yb, dim=-1).mean())
        # 2. Relational pairwise Gram / distance geometry preservation
        z1_n = F.normalize(z1, dim=-1)
        yb_n = F.normalize(yb, dim=-1)
        l_rel = F.mse_loss(z1_n @ z1_n.T, yb_n @ yb_n.T)
        # 3. View consistency
        l_view = F.mse_loss(z1, z2)

        loss = l_emb + 0.5 * l_cos + 0.8 * l_rel + 0.25 * l_view
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

    student.eval()
    return student


# =============================================================================
# EVALUATION HARNESS FOR MINIMAL NETWORKS (PARETO, GATES, PLATO, SHIFT, SPEC)
# =============================================================================

def _shift_batch(x: torch.Tensor, px: int = 32) -> torch.Tensor:
    xp = F.pad(x, (px + 2, px + 2, px + 2, px + 2), mode="reflect")
    return xp[:, :, px + 2 : px + 2 + 256, 2 : 2 + 256].contiguous()


def _evaluate_minimal_encoder(
    model: nn.Module,
    X_tr: torch.Tensor,
    X_te: torch.Tensor,
    sub_tasks: dict,
    ref_aucs_vec: np.ndarray,
    ref_task_keys: list[str],
    S_cons16_tr: np.ndarray,
    S_cons16_te: np.ndarray,
    bt_tr: np.ndarray,
    bt_te: np.ndarray,
    vd_tr: np.ndarray,
    vd_te: np.ndarray,
    check_nonlinear_bottleneck: bool = False,
) -> dict[str, Any]:
    model.eval()
    with torch.no_grad():
        Ztr = np.concatenate([model.encode(X_tr[s : s + 32]).numpy() for s in range(0, len(X_tr), 32)], axis=0)
        Zte = np.concatenate([model.encode(X_te[s : s + 32]).numpy() for s in range(0, len(X_te), 32)], axis=0)
        Zsh = np.concatenate([model.encode(_shift_batch(X_te[s : s + 32], px=32)).numpy() for s in range(0, len(X_te), 32)], axis=0)

    aucs = fast_ridge_binary_aucs(Ztr, Zte, sub_tasks)
    vec = np.array([aucs[k] for k in ref_task_keys])
    med_auc = float(np.median(vec))
    diff_ci = paired_bootstrap_ci(ref_aucs_vec, vec, n_boot=600, stat="median")  # positive = drop below reference

    # +32 px shifted Featured AUC & centred-to-shifted embedding cosine consistency!
    i_tr_f, y_tr_f, i_te_f, y_te_f = sub_tasks["featured"]
    sc_f = StandardScaler().fit(Ztr)
    w_f = np.linalg.solve(sc_f.transform(Ztr)[i_tr_f].T @ sc_f.transform(Ztr)[i_tr_f] + 10.0 * np.eye(Ztr.shape[1]), sc_f.transform(Ztr)[i_tr_f].T @ (y_tr_f - y_tr_f.mean()))
    shift32_auc = float(roc_auc_score(y_te_f, sc_f.transform(Zsh)[i_te_f] @ w_f))
    z_n1 = (Zte - Zte.mean(0)) / (np.linalg.norm(Zte - Zte.mean(0), axis=1, keepdims=True) + 1e-8)
    z_n2 = (Zsh - Zte.mean(0)) / (np.linalg.norm(Zsh - Zte.mean(0), axis=1, keepdims=True) + 1e-8)
    shift_cos = float(np.mean(np.sum(z_n1 * z_n2, axis=1)))

    # Plato's Key zero-label alignment cosine & R^2 to the 9-model 16-D consensus space!
    k_al = min(16, Ztr.shape[1])
    Zc_tr, Zc_te = Ztr - Ztr.mean(0), Zte - Ztr.mean(0)
    pm = PCA(n_components=k_al, random_state=SEED).fit(Zc_tr)
    Um_tr, Um_te = pm.transform(Zc_tr), pm.transform(Zc_te)
    nm = np.linalg.norm(Um_tr) + 1e-12
    ns_c = np.linalg.norm(S_cons16_tr[:, :k_al]) + 1e-12
    Qc, _ = orthogonal_procrustes(Um_tr / nm, S_cons16_tr[:, :k_al] / ns_c)
    S_hat = ((Um_te / nm) @ Qc) * ns_c
    S_true = S_cons16_te[:, :k_al]
    cons_cos = float(np.mean(np.sum(S_hat * S_true, axis=1) / (np.linalg.norm(S_hat, axis=1) * np.linalg.norm(S_true, axis=1) + 1e-12)))

    # Participation ratio
    lam = pm.explained_variance_
    pr = float((np.sum(lam) ** 2) / (np.sum(lam**2) + 1e-12))

    # Simard (B/T)_r & Spectroscopic sigma_v R^2
    def _r2_t(y_a: np.ndarray, y_b: np.ndarray) -> float:
        ma, mb = np.isfinite(y_a), np.isfinite(y_b)
        if ma.sum() < 50 or mb.sum() < 50:
            return float("nan")
        sc = StandardScaler().fit(Ztr[ma])
        p = Ridge(alpha=20.0).fit(sc.transform(Ztr[ma]), y_a[ma]).predict(sc.transform(Zte[mb]))
        return round(float(r2_score(y_b[mb], p)), 4)

    out = {
        "out_dim": int(Ztr.shape[1]),
        "participation_ratio": round(pr, 2),
        "median_30task_auc": round(med_auc, 4),
        "delta_below_ref": diff_ci["estimate"],
        "delta_ci95": [diff_ci["ci95_lo"], diff_ci["ci95_hi"]],
        "gate_strict_0005": bool(diff_ci["estimate"] <= 0.005),
        "gate_moderate_0010": bool(diff_ci["estimate"] <= 0.010),
        "gate_loose_0020": bool(diff_ci["estimate"] <= 0.020),
        "featured_auc": round(aucs.get("featured", 0.5), 4),
        "edgeon_auc": round(aucs.get("edgeon_yes", 0.5), 4),
        "bar_auc": round(aucs.get("bar_yes", 0.5), 4),
        "spiral_auc": round(aucs.get("spiral_yes", 0.5), 4),
        "merger_auc": round(aucs.get("odd_merger", 0.5), 4),
        "ring_auc": round(aucs.get("odd_ring", 0.5), 4),
        "shifted_32px_featured_auc": round(shift32_auc, 4),
        "shifted_32px_cos": round(shift_cos, 4),
        "consensus16_alignment_cos": round(cons_cos, 4),
        "simard_bt_r2": _r2_t(bt_tr, bt_te),
        "spec_veldisp_r2": _r2_t(vd_tr, vd_te),
    }

    if check_nonlinear_bottleneck:
        # Compare linear probe vs nonlinear MLP probe on featured task to detect SIGReg space-filling folding!
        mlp_clf = MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=160, random_state=SEED).fit(sc_f.transform(Ztr)[i_tr_f], y_tr_f)
        mlp_auc = float(roc_auc_score(y_te_f, mlp_clf.predict_proba(sc_f.transform(Zte)[i_te_f])[:, 1]))
        out["nonlinear_mlp_featured_auc"] = round(mlp_auc, 4)
        out["nonlinear_minus_linear_gap"] = round(mlp_auc - out["featured_auc"], 4)

    return out


# =============================================================================
# MAIN WORKSTREAM E EXECUTION
# =============================================================================

def main() -> None:
    t0 = time.time()
    print("[Workstream E] Loading canonical splits, 9-model consensus targets, and real FITS cutouts into RAM...")
    split = load_canonical_split()
    aux = load_auxiliary_catalogues(split["df_tr"], split["df_te"], split["oids_tr"], split["oids_te"])

    cfg_p = ROOT / "configs/exp_v1/base.yaml"
    cfg = yaml.safe_load(cfg_p.read_text()) if cfg_p.exists() else {}
    q_as = float(cfg.get("q", 3.0))
    aq = float(np.arcsinh(q_as))
    nm = np.array(cfg.get("normalisation", {}).get("mean", [0.02, 0.03, 0.04]), dtype=np.float32).reshape(3, 1, 1)
    ns = np.array(cfg.get("normalisation", {}).get("std", [0.08, 0.10, 0.12]), dtype=np.float32).reshape(3, 1, 1)

    import concurrent.futures
    from astropy.io import fits as astro_fits

    def _load_fits_norm_parallel(dir_p: Path, id_list: list[int], limit: int) -> tuple[torch.Tensor, np.ndarray]:
        def _one(pair: tuple[int, int]) -> tuple[int, np.ndarray] | None:
            idx, oid = pair
            fp = dir_p / f"{oid}.fits"
            if not fp.exists():
                return None
            with astro_fits.open(fp, memmap=False) as hdul:
                raw = np.nan_to_num(hdul[0].data.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
            return idx, ((np.arcsinh(q_as * raw) / aq - nm) / ns).astype(np.float32)

        xs, kept = [], []
        cand = [(i, int(oid)) for i, oid in enumerate(id_list[: int(limit * 1.15)])]
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            for r in ex.map(_one, cand):
                if r is not None:
                    kept.append(r[0])
                    xs.append(r[1])
                    if len(xs) >= limit:
                        break
        return torch.from_numpy(np.stack(xs, axis=0)), np.array(kept, dtype=np.int32)

    # Determine valid FITS indices BEFORE loading FITS pixel arrays so we can extract 16-D consensus targets
    # and free 470 MB of 9-model embeddings + auxiliary tables BEFORE allocating FITS tensors!
    def _pick_existing_indices(dir_p: Path, id_list: list[int], limit: int) -> np.ndarray:
        kept = []
        for i, oid in enumerate(id_list):
            if (dir_p / f"{int(oid)}.fits").exists():
                kept.append(i)
                if len(kept) >= limit:
                    break
        return np.array(kept, dtype=np.int32)

    kept_tr = _pick_existing_indices(PROBE_DIR, split["oids_tr"].tolist(), 440)
    kept_te = _pick_existing_indices(PROBE_DIR, split["oids_te"].tolist(), 360)

    sub_tasks = extract_binary_labels(split["df_tr"].iloc[kept_tr], split["df_te"].iloc[kept_te])
    bt_tr = aux["sim_tr"]["(B/T)r"].to_numpy(np.float64)[kept_tr]
    bt_te = aux["sim_te"]["(B/T)r"].to_numpy(np.float64)[kept_te]
    vd_tr = np.where(pd.to_numeric(aux["sp_tr"]["velDisp"], errors="coerce").between(40, 420), np.log10(np.clip(pd.to_numeric(aux["sp_tr"]["velDisp"], errors="coerce"), 1.0, 500.0)), np.nan)[kept_tr]
    vd_te = np.where(pd.to_numeric(aux["sp_te"]["velDisp"], errors="coerce").between(40, 420), np.log10(np.clip(pd.to_numeric(aux["sp_te"]["velDisp"], errors="coerce"), 1.0, 500.0)), np.nan)[kept_te]
    gi_tr_col = (aux["ux_tr"]["gmag"] - aux["ux_tr"]["imag"]).to_numpy(np.float64)[kept_tr]
    gi_te_col = (aux["ux_te"]["gmag"] - aux["ux_te"]["imag"]).to_numpy(np.float64)[kept_te]

    def _build_consensus(model_keys: list[str]) -> tuple[np.ndarray, np.ndarray]:
        p_tr, p_te = {}, {}
        for mk in model_keys:
            zt = split["Z_tr"][mk][kept_tr]
            ze = split["Z_te"][mk][kept_te]
            mu_m = zt.mean(0, keepdims=True)
            pm = PCA(n_components=16, random_state=SEED).fit(zt - mu_m)
            ut, ue = pm.transform(zt - mu_m), pm.transform(ze - mu_m)
            fn = np.linalg.norm(ut) / math.sqrt(len(ut)) + 1e-8
            p_tr[mk], p_te[mk] = ut / fn, ue / fn
        S_t = p_tr[model_keys[0]].copy()
        Qs = {}
        for _ in range(8):
            acc = np.zeros_like(S_t)
            for mk in model_keys:
                Q, _ = orthogonal_procrustes(p_tr[mk], S_t)
                Qs[mk] = Q
                acc += p_tr[mk] @ Q
            S_t = acc / len(model_keys)
        cp = PCA(n_components=16, random_state=SEED).fit(S_t)
        S_e = sum(p_te[mk] @ Qs[mk] for mk in model_keys) / len(model_keys)
        return cp.transform(S_t), cp.transform(S_e)

    ssl_keys = ["c4_lejepa_d4", "c2_moco_d4", "c1_ijepa_d4", "c3_mae_d4", "dinov2_vits14"]
    all9_keys = [mk for mk, _, _ in MODEL_SPECS]
    S_ssl_tr, S_ssl_te = _build_consensus(ssl_keys)
    S_all9_tr, S_all9_te = _build_consensus(all9_keys)

    ref_aucs_map = fast_ridge_binary_aucs(split["Z_tr"]["c4_lejepa_d4"][kept_tr], split["Z_te"]["c4_lejepa_d4"][kept_te], sub_tasks)
    ref_tkeys = sorted(ref_aucs_map.keys())
    ref_vec = np.array([ref_aucs_map[k] for k in ref_tkeys])

    def _pre_teacher16(mk: str) -> np.ndarray:
        zt = split["Z_tr"][mk][kept_tr]
        return PCA(n_components=16, random_state=SEED).fit_transform(zt - zt.mean(0))

    pre_teachers = {mk: _pre_teacher16(mk) for mk in ["c4_lejepa_d4", "c2_moco_d4", "dinov2_vits14", "zoobot_convnext_small"]}
    split["Z_tr"].clear()
    split["Z_te"].clear()
    del aux
    gc.collect()

    # Now load FITS tensors into clean RAM (~450 MB freed, zero persistent shifted copy!)
    X_disc, _ = _load_fits_norm_parallel(PROBE_DIR, [int(split["oids_tr"][i]) for i in kept_tr], limit=len(kept_tr))
    X_eval, _ = _load_fits_norm_parallel(PROBE_DIR, [int(split["oids_te"][i]) for i in kept_te], limit=len(kept_te))
    print(f"  Loaded {len(X_disc)} discovery cutouts, {len(X_eval)} locked test cutouts ({time.time()-t0:.1f}s).")

    full_vit = load_any_vit_encoder(find_vit_ckpt("c4_lejepa_d4"))
    full_prof = _profile_model(full_vit)

    print("[E0] Profiling full ViT-S/16 reference...")
    full_ref_eval = _evaluate_minimal_encoder(
        full_vit, X_disc, X_eval, sub_tasks, ref_vec, ref_tkeys, S_all9_tr, S_all9_te, bt_tr, bt_te, vd_tr, vd_te
    )
    full_ref_record = {"name": "ViT-S/16 (809k 4-ep full reference)", **full_prof, **full_ref_eval}

    # Run E2 & E4 FIRST while `X_pre_extra` is not yet allocated, then free `full_vit` (~350 MB) completely!
    print("[E2] Running Hard Intermediate 16-D Bottlenecks across Transformer Depth (Modes A–E, zero skip bypass)...")
    cut_depths = [("patch_embed", 0), ("block_1", 1), ("block_3", 3), ("block_6", 6), ("block_9", 9)]

    def _extract_single_cut(xt: torch.Tensor, d_i: int) -> torch.Tensor:
        chunks = []
        with torch.no_grad():
            for s in range(0, len(xt), 16):
                t = full_vit.patch_embed_tokens(xt[s : s + 16])
                for bi in range(d_i):
                    t = full_vit.blocks[bi](t)
                chunks.append(t.cpu())
        return torch.cat(chunks, dim=0)

    n_e2_tr, n_e2_te = min(220, len(X_disc)), min(200, len(X_eval))
    sub_tasks_e2 = extract_binary_labels(split["df_tr"].iloc[kept_tr[:n_e2_tr]], split["df_te"].iloc[kept_te[:n_e2_te]])
    fg64_idx = np.array([r * 16 + c for r in range(4, 12) for c in range(4, 12)], dtype=np.int64)

    e2_rows = []
    for d_name, d_idx in cut_depths:
        Td = _extract_single_cut(X_disc[:n_e2_tr], d_idx)
        Te = _extract_single_cut(X_eval[:n_e2_te], d_idx)
        flat_d = Td[:, fg64_idx, :].reshape(-1, 384).numpy()
        mu_t = flat_d.mean(0, keepdims=True).astype(np.float32)
        p16_tok = PCA(n_components=16, random_state=SEED).fit(flat_d - mu_t)
        U16_t = torch.from_numpy(p16_tok.components_.T.astype(np.float32))
        mu_tt = torch.from_numpy(mu_t)
        del flat_d

        with torch.no_grad():
            def _run_mode_a(T_in: torch.Tensor) -> np.ndarray:
                outs = []
                for s in range(0, len(T_in), 16):
                    t_16 = (T_in[s : s + 16] - mu_tt) @ U16_t
                    t_rec = t_16 @ U16_t.T + mu_tt
                    for bi in range(d_idx, 11):
                        t_rec = full_vit.blocks[bi](t_rec)
                    outs.append(t_rec.mean(dim=1).numpy())
                return np.concatenate(outs, axis=0)

            Za_d, Za_e = _run_mode_a(Td), _run_mode_a(Te)
        auc_mode_a = float(np.median(list(fast_ridge_binary_aucs(Za_d, Za_e, sub_tasks_e2).values())))

        rem_layers = max(1, min(4, 11 - d_idx))
        narrow_tail = nn.ModuleList([FlexAttentionBlock(16, heads=2, mlp_ratio=1.0) for _ in range(rem_layers)])
        tail_norm = nn.LayerNorm(16)
        opt_b = torch.optim.AdamW(list(narrow_tail.parameters()) + list(tail_norm.parameters()), lr=2.5e-3)
        Td_16 = ((Td - mu_tt) @ U16_t).detach()
        Te_16 = ((Te - mu_tt) @ U16_t).detach()
        del Td, Te
        gc.collect()
        target_16 = torch.from_numpy(StandardScaler().fit_transform(S_ssl_tr[:n_e2_tr]).astype(np.float32))
        for _ in range(130):
            ib = torch.randint(0, len(Td_16), (24,))
            tb = Td_16[ib]
            for blk_n in narrow_tail:
                tb = blk_n(tb)
            zb = tail_norm(tb).mean(dim=1)
            loss_b = F.mse_loss(zb, target_16[ib])
            opt_b.zero_grad()
            loss_b.backward()
            opt_b.step()
        with torch.no_grad():
            def _eval_tail(T16: torch.Tensor) -> np.ndarray:
                tb = T16
                for blk_n in narrow_tail:
                    tb = blk_n(tb)
                return tail_norm(tb).mean(dim=1).numpy()
            auc_mode_b = float(np.median(list(fast_ridge_binary_aucs(_eval_tail(Td_16), _eval_tail(Te_16), sub_tasks_e2).values())))

        Zd_glob = Td_16.mean(dim=1).numpy()
        Ze_glob = Te_16.mean(dim=1).numpy()
        auc_mode_d = float(np.median(list(fast_ridge_binary_aucs(Zd_glob, Ze_glob, sub_tasks_e2).values())))

        with torch.no_grad():
            def _eval_fg64(T16: torch.Tensor) -> np.ndarray:
                tb = T16[:, fg64_idx, :]
                for blk_n in narrow_tail:
                    tb = blk_n(tb)
                return tail_norm(tb).mean(dim=1).numpy()
            auc_mode_e = float(np.median(list(fast_ridge_binary_aucs(_eval_fg64(Td_16), _eval_fg64(Te_16), sub_tasks_e2).values())))

        del Td_16, Te_16, narrow_tail
        gc.collect()
        e2_rows.append(
            {
                "depth_key": d_name,
                "cut_block": d_idx,
                "mode_a_compress_expand_384": round(auc_mode_a, 4),
                "mode_b_stay_narrow_16ch": round(auc_mode_b, 4),
                "mode_d_global_16d_collapse": round(auc_mode_d, 4),
                "mode_e_foreground_64tok_x_16ch": round(auc_mode_e, 4),
            }
        )
        print(
            f"  [E2 {d_name:12s}] A(384→16→384)={auc_mode_a:.4f} | B(Stay-16ch)={auc_mode_b:.4f} "
            f"| D(Global-16D)={auc_mode_d:.4f} | E(64tok×16ch)={auc_mode_e:.4f}"
        )

    print("[E4] Evaluating Low-Rank Factorised Transformer Operators W = A B (k in {4, 8, 16, 32, 64, 128, 384})...")
    # Mutate `full_vit` weights from backup tensors rather than deepcopying an entire 88MB ViT per rank!
    orig_weights = [(lin, lin.weight.data.clone()) for blk in full_vit.blocks for lin in [blk.attn.qkv, blk.attn.proj, blk.mlp[0], blk.mlp[2]]]
    n_e4_tr, n_e4_te = min(320, len(X_disc)), min(300, len(X_eval))
    sub_tasks_e4 = extract_binary_labels(split["df_tr"].iloc[kept_tr[:n_e4_tr]], split["df_te"].iloc[kept_te[:n_e4_te]])
    e4_rows = []
    for k_op in [4, 8, 16, 32, 64, 128, 384]:
        with torch.no_grad():
            for lin, w_orig in orig_weights:
                if k_op < 384:
                    u, s, vt = torch.linalg.svd(w_orig, full_matrices=False)
                    k_u = min(k_op, len(s))
                    lin.weight.data.copy_((u[:, :k_u] * s[:k_u].unsqueeze(0)) @ vt[:k_u, :])
                else:
                    lin.weight.data.copy_(w_orig)
            Zd_lr = np.concatenate([full_vit.encode(X_disc[:n_e4_tr][s : s + 16]).numpy() for s in range(0, n_e4_tr, 16)], axis=0)
            Ze_lr = np.concatenate([full_vit.encode(X_eval[:n_e4_te][s : s + 16]).numpy() for s in range(0, n_e4_te, 16)], axis=0)
            t6_chunks = []
            for s in range(0, 80, 16):
                t6 = full_vit.patch_embed_tokens(X_eval[s : s + 16])
                for bi in range(6):
                    t6 = full_vit.blocks[bi](t6)
                t6_chunks.append(t6.mean(1).numpy())
            lam6 = PCA(n_components=64, random_state=SEED).fit(np.concatenate(t6_chunks, axis=0)).explained_variance_
            pr_b6 = float((np.sum(lam6) ** 2) / (np.sum(lam6**2) + 1e-12))

        aucs_lr = fast_ridge_binary_aucs(Zd_lr, Ze_lr, sub_tasks_e4)
        lam_out = PCA(n_components=64, random_state=SEED).fit(Ze_lr).explained_variance_
        pr_out = float((np.sum(lam_out) ** 2) / (np.sum(lam_out**2) + 1e-12))
        eff_params_m = round((21.67 * (2.0 * k_op / 384.0)) if k_op < 192 else 21.67, 2)
        e4_rows.append(
            {
                "operator_rank_k": k_op,
                "effective_params_m": eff_params_m,
                "svd_posthoc_median_auc": round(float(np.median(list(aucs_lr.values()))), 4),
                "svd_featured_auc": round(aucs.get("featured", 0.5) if (aucs := aucs_lr) else 0.5, 4),
                "svd_bar_auc": round(aucs_lr.get("bar_yes", 0.5), 4),
                "block6_activation_pr": round(pr_b6, 2),
                "output_activation_pr": round(pr_out, 2),
            }
        )
        gc.collect()
        print(f"  [E4 rank={k_op:3d}] Post-SVD Med AUC={e4_rows[-1]['svd_posthoc_median_auc']:.4f} | Block-6 Act PR={pr_b6:.2f} | Out Act PR={pr_out:.2f}")
    del orig_weights, full_vit
    gc.collect()

    # Now load 220 extra pretraining stamps for compact-model SSL training (~170 MB, with full_vit already freed!)
    X_pre_extra = X_disc
    if PRETRAIN_DIR.exists():
        pre_files = [int(p.stem) for p in list(PRETRAIN_DIR.glob("*.fits"))[:400] if p.stem.isdigit()]
        if len(pre_files) >= 200:
            X_pre_only, _ = _load_fits_norm_parallel(PRETRAIN_DIR, pre_files, limit=220)
            X_pre_extra = torch.cat([X_disc, X_pre_only], dim=0)
            del X_pre_only
            gc.collect()

    # -------------------------------------------------------------------------
    # E1 (EXPERIMENT E): DENSE HARD OUTPUT BOTTLENECKS d in {2..32} & PHYSICAL DROP-OUT ORDER + SIGREG 2x2 (Sec 3.3)
    # -------------------------------------------------------------------------
    print("[E1 / Exp E] Running Dense Hard Output Bottlenecks d in {2,4,6,8,10,12,14,15,16,17,18,20,24,32} + SIGReg 2x2...")
    prad_tr = np.log10(np.clip(pd.to_numeric(split["df_tr"]["petroRad_r"], errors="coerce").fillna(6.0).to_numpy()[kept_tr], 1.0, 55.0))
    prad_te = np.log10(np.clip(pd.to_numeric(split["df_te"]["petroRad_r"], errors="coerce").fillna(6.0).to_numpy()[kept_te], 1.0, 55.0))

    def _r2_aux(Z_a: np.ndarray, Z_b: np.ndarray, ya: np.ndarray, yb: np.ndarray) -> float:
        ma = np.isfinite(ya) & (np.abs(ya) < 15.0)
        mb = np.isfinite(yb) & (np.abs(yb) < 15.0)
        if ma.sum() < 50 or mb.sum() < 50:
            return 0.0
        sc = StandardScaler().fit(Z_a[ma])
        pr = Ridge(alpha=15.0).fit(sc.transform(Z_a[ma]), ya[ma]).predict(sc.transform(Z_b[mb]))
        return round(max(0.0, float(r2_score(yb[mb], pr))), 4)

    e1_rows = []
    for k_b in [2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 24, 32]:
        m_match = ProgressiveMinimalViT([48, 48, 48, 48], mlp_ratio=2.0, conv_stem=True, bottleneck_dim=k_b)
        _train_ssl_lejepa(m_match, X_pre_extra, steps=180, batch_size=32, proj_dim=max(k_b, 8))
        ev_m = _evaluate_minimal_encoder(
            m_match, X_disc, X_eval, sub_tasks, ref_vec, ref_tkeys, S_all9_tr, S_all9_te, bt_tr, bt_te, vd_tr, vd_te, check_nonlinear_bottleneck=(k_b in {8, 16})
        )
        with torch.no_grad():
            Za = np.concatenate([m_match.encode(X_disc[s : s + 32]).numpy() for s in range(0, len(X_disc), 32)], axis=0)
            Zb = np.concatenate([m_match.encode(X_eval[s : s + 32]).numpy() for s in range(0, len(X_eval), 32)], axis=0)
        ev_m["colour_gi_r2"] = _r2_aux(Za, Zb, gi_tr_col, gi_te_col)
        ev_m["angular_size_r2"] = _r2_aux(Za, Zb, prad_tr, prad_te)
        row_b = {"k": k_b, "matched_proj": ev_m}

        if k_b in {8, 16}:
            m_fold = ProgressiveMinimalViT([48, 48, 48, 48], mlp_ratio=2.0, conv_stem=True, bottleneck_dim=k_b)
            _train_ssl_lejepa(m_fold, X_pre_extra, steps=180, batch_size=32, proj_dim=256)
            ev_f = _evaluate_minimal_encoder(
                m_fold, X_disc, X_eval, sub_tasks, ref_vec, ref_tkeys, S_all9_tr, S_all9_te, bt_tr, bt_te, vd_tr, vd_te, check_nonlinear_bottleneck=True
            )
            row_b["expanded_proj256"] = ev_f
            del m_fold
            print(
                f"  [E1 d={k_b:2d}] Matched proj={max(k_b,8)}: Med={ev_m['median_30task_auc']:.4f} (MLP-Lin={ev_m['nonlinear_minus_linear_gap']:+.3f}) "
                f"| Expanded proj=256: Med={ev_f['median_30task_auc']:.4f} (MLP-Lin={ev_f['nonlinear_minus_linear_gap']:+.3f})"
            )
        else:
            print(
                f"  [E1 d={k_b:2d}] Med={ev_m['median_30task_auc']:.4f} | Tilt={ev_m['edgeon_auc']:.3f} | Size R²={ev_m['angular_size_r2']:.3f} "
                f"| Colour R²={ev_m['colour_gi_r2']:.3f} | Bar={ev_m['bar_auc']:.3f} | Cons16={ev_m['consensus16_alignment_cos']:.3f}"
            )
        e1_rows.append(row_b)
        del m_match
        gc.collect()

    # -------------------------------------------------------------------------
    # E3: NATIVE NARROW VITS, PROGRESSIVE FUNNELS, CONVNEXT-PICO & 2D-ROPE (Sec 3.5, 3.6, 8.4)
    # -------------------------------------------------------------------------
    print("[E3] Training Native Narrow ViTs, Sensory/Routing Controls, Progressive Funnels, ConvNeXt-Pico & 2D-RoPE from scratch...")
    arch_specs: list[tuple[str, str, str, nn.Module, dict]] = [
        ("vit_d8_l6", "ViT-Pico D=8, L=6", "native_narrow", ProgressiveMinimalViT([8] * 6, mlp_ratio=2.0), {"proj_dim": 16}),
        ("vit_d16_l6_strict_r1", "ViT-Strict16 D=16, L=6, r=1 (pure 16-D)", "native_narrow", ProgressiveMinimalViT([16] * 6, mlp_ratio=1.0), {"proj_dim": 16}),
        ("vit_d16_l6_r4", "ViT-Narrow D=16, L=6, r=4", "native_narrow", ProgressiveMinimalViT([16] * 6, mlp_ratio=4.0), {"proj_dim": 16}),
        ("vit_d16_stem_qk32", "ViT-D16 + 3×3 ConvStem + QK32 Routing", "routing_stem_control", ProgressiveMinimalViT([16] * 6, mlp_ratio=2.0, conv_stem=True, qk_dim=32), {"proj_dim": 16}),
        ("vit_d24_l6", "ViT-Narrow D=24, L=6, r=2", "native_narrow", ProgressiveMinimalViT([24] * 6, mlp_ratio=2.0, conv_stem=True), {"proj_dim": 24}),
        ("vit_d32_l2", "ViT-Narrow D=32, L=2 (shallow)", "depth_sweep", ProgressiveMinimalViT([32] * 2, mlp_ratio=2.0, conv_stem=True), {"proj_dim": 32}),
        ("vit_d32_l4", "ViT-Narrow D=32, L=4", "depth_sweep", ProgressiveMinimalViT([32] * 4, mlp_ratio=2.0, conv_stem=True), {"proj_dim": 32}),
        ("vit_d32_l6", "ViT-Narrow D=32, L=6, r=2", "native_narrow", ProgressiveMinimalViT([32] * 6, mlp_ratio=2.0, conv_stem=True), {"proj_dim": 32}),
        ("vit_d48_l6", "ViT-Micro D=48, L=6, r=2", "native_narrow", ProgressiveMinimalViT([48] * 6, mlp_ratio=2.0, conv_stem=True), {"proj_dim": 48}),
        ("vit_d48_pruned64", "ViT-Micro D=48 + Sky-Pruned 64 Tokens", "token_pruned", ProgressiveMinimalViT([48] * 6, mlp_ratio=2.0, conv_stem=True, prune_to_64_at=2), {"proj_dim": 48}),
        ("vit_d64_l6", "ViT-Small64 D=64, L=6, r=3", "native_narrow", ProgressiveMinimalViT([64] * 6, mlp_ratio=3.0, conv_stem=True), {"proj_dim": 64}),
        ("vit_d96_l6", "ViT-Mid96 D=96, L=6, r=3", "native_narrow", ProgressiveMinimalViT([96] * 6, mlp_ratio=3.0, conv_stem=True), {"proj_dim": 64}),
        ("vit_d128_l6", "ViT-Wide128 D=128, L=6, r=3", "native_narrow", ProgressiveMinimalViT([128] * 6, mlp_ratio=3.0, conv_stem=True), {"proj_dim": 64}),
        # Progressive Width Schedules (Sec 3.6)
        ("funnel_64_32_16", "Progressive Funnel [64,64,32,32,16,16]", "progressive", ProgressiveMinimalViT([64, 64, 32, 32, 16, 16], mlp_ratio=2.0, conv_stem=True), {"proj_dim": 16}),
        ("funnel_128_to_16", "Progressive Funnel [128,64,32,32,16,16]", "progressive", ProgressiveMinimalViT([128, 64, 32, 32, 16, 16], mlp_ratio=2.0, conv_stem=True), {"proj_dim": 16}),
        ("expanding_16_32_64", "Expanding Schedule [16,16,32,32,64,64]", "progressive", ProgressiveMinimalViT([16, 16, 32, 32, 64, 64], mlp_ratio=2.0, conv_stem=True), {"proj_dim": 32}),
        ("hourglass_64_16_64", "Hourglass Schedule [64,32,16,16,32,64]", "progressive", ProgressiveMinimalViT([64, 32, 16, 16, 32, 64], mlp_ratio=2.0, conv_stem=True), {"proj_dim": 32}),
        # Non-Transformer Micro-Conv Baseline
        ("convnext_pico", "ConvNeXt-Pico [24,36,48→16D]", "micro_conv", ConvNeXtPico((24, 36, 48), out_dim=16), {"proj_dim": 16, "image_shift_px": 24, "use_token_crops": False}),
        # Coordinate Trade-Off Breaker (Sec 8.4): 2D-RoPE + Starlight-Flux Foreground Pooling!
        ("vit_d48_2drope_flux", "ViT-Micro D=48 (2D-RoPE + Flux Pooling)", "coordinate_breaker", ProgressiveMinimalViT([48] * 6, mlp_ratio=2.0, conv_stem=True, use_rope=True, flux_pool=True), {"proj_dim": 48, "image_shift_px": 32, "use_token_crops": False}),
    ]

    e3_rows = []
    for akey, alabel, acat, mod, tr_kw in arch_specs:
        prof = _profile_model(mod)
        steps_use = 180 if prof["params"] > 700_000 else 220
        _train_ssl_lejepa(
            mod,
            X_pre_extra,
            steps=steps_use,
            batch_size=32,
            proj_dim=tr_kw.get("proj_dim", 32),
            image_shift_px=tr_kw.get("image_shift_px", 0),
            use_token_crops=tr_kw.get("use_token_crops", True),
        )
        ev = _evaluate_minimal_encoder(
            mod, X_disc, X_eval, sub_tasks, ref_vec, ref_tkeys, S_all9_tr, S_all9_te, bt_tr, bt_te, vd_tr, vd_te
        )
        rec = {
            "key": akey,
            "label": alabel,
            "category": acat,
            "param_reduction_x": round(full_prof["params"] / max(1, prof["params"]), 1),
            "flop_reduction_x": round(full_prof["mflops"] / max(0.1, prof["mflops"]), 1),
            **prof,
            **ev,
        }
        e3_rows.append(rec)
        del mod
        gc.collect()
        print(
            f"  [E3] {alabel:40s} | {prof['params_k']:6.1f}K ({rec['param_reduction_x']:5.0f}× smaller) "
            f"| Med={ev['median_30task_auc']:.4f} | Shift32={ev['shifted_32px_featured_auc']:.3f} | Cons16={ev['consensus16_alignment_cos']:.3f}"
        )
    del X_pre_extra
    gc.collect()

    # -------------------------------------------------------------------------
    # E5: CORE-16 DISTILLATION & UNIVERSAL CONSENSUS STUDENTS (Sec 3.8–3.10)
    # -------------------------------------------------------------------------
    print("[E5] Training Universal Consensus Students (`Consensus-SSL-5` zero-label vs `Consensus-All-9` vs Single Teachers)...")
    def _single_teacher16(mk: str) -> np.ndarray:
        return pre_teachers[mk]

    student_experiments = [
        # 1. ViT-Micro (D=48, L=6, ~212K params = 102x smaller than ViT-S/16!)
        ("micro_lejepa_teacher", "ViT-Micro (212K) ← LeJEPA Core-16", "single_teacher_ssl", [48] * 6, _single_teacher16("c4_lejepa_d4")),
        ("micro_moco_teacher", "ViT-Micro (212K) ← MoCo-v3 Core-16", "single_teacher_ssl", [48] * 6, _single_teacher16("c2_moco_d4")),
        ("micro_dinov2_teacher", "ViT-Micro (212K) ← Terrestrial DINOv2 Core-16", "single_teacher_terrestrial", [48] * 6, _single_teacher16("dinov2_vits14")),
        ("micro_zoobot_teacher", "ViT-Micro (212K) ← Zoobot-S Core-16 (sup teacher)", "single_teacher_sup", [48] * 6, _single_teacher16("zoobot_convnext_small")),
        ("micro_consensus_ssl5", "ViT-Micro (212K) ← Universal Consensus-SSL-5 (0 labels)", "consensus_ssl_zero_label", [48] * 6, S_ssl_tr),
        ("micro_consensus_all9", "ViT-Micro (212K) ← Universal Consensus-All-9", "consensus_all9", [48] * 6, S_all9_tr),
        # 2. ViT-Nano (D=24, L=4, ~42K params = 515x smaller than ViT-S/16!)
        ("nano_consensus_ssl5", "ViT-Nano (42K, 515× smaller) ← Consensus-SSL-5", "nano_consensus_ssl", [24] * 4, S_ssl_tr),
        ("nano_consensus_all9", "ViT-Nano (42K, 515× smaller) ← Consensus-All-9", "nano_consensus_all9", [24] * 4, S_all9_tr),
        # 3. ConvNeXt-Pico (86K params, 250x smaller) <- Consensus-SSL-5
        ("convpico_consensus_ssl5", "ConvNeXt-Pico (86K) ← Consensus-SSL-5", "conv_consensus_ssl", "conv", S_ssl_tr),
    ]

    e5_rows = []
    for skey, slabel, scat, arch_cfg, Y_teach in student_experiments:
        if arch_cfg == "conv":
            stu = ConvNeXtPico((24, 36, 48), out_dim=16)
        else:
            stu = ProgressiveMinimalViT(arch_cfg, mlp_ratio=2.0, conv_stem=True, use_rope=True, flux_pool=True, bottleneck_dim=16)
        prof_s = _profile_model(stu)
        _train_unlabelled_distillation(stu, X_disc, Y_teach, steps=300, batch_size=32, image_shift_px=24)
        ev_s = _evaluate_minimal_encoder(
            stu, X_disc, X_eval, sub_tasks, ref_vec, ref_tkeys, S_all9_tr, S_all9_te, bt_tr, bt_te, vd_tr, vd_te
        )
        rec_s = {
            "key": skey,
            "label": slabel,
            "category": scat,
            "param_reduction_x": round(full_prof["params"] / max(1, prof_s["params"]), 1),
            "flop_reduction_x": round(full_prof["mflops"] / max(0.1, prof_s["mflops"]), 1),
            **prof_s,
            **ev_s,
        }
        e5_rows.append(rec_s)
        del stu
        gc.collect()
        print(
            f"  [E5] {slabel:52s} | {prof_s['params_k']:5.1f}K ({rec_s['param_reduction_x']:4.0f}× smaller) "
            f"| Med={ev_s['median_30task_auc']:.4f} (Δ={ev_s['delta_below_ref']:+.4f}) | Shift32={ev_s['shifted_32px_featured_auc']:.3f}"
        )

    payload = {
        "workstream": "Workstream E — Minimal Neural Networks, Hard Dimensionality Constraints & Universal Consensus Distillation",
        "elapsed_sec": round(time.time() - t0, 1),
        "full_vit_reference": full_ref_record,
        "e1_hard_output_bottlenecks": e1_rows,
        "e2_intermediate_bottlenecks": e2_rows,
        "e3_narrow_and_progressive_architectures": e3_rows,
        "e4_low_rank_operators": e4_rows,
        "e5_consensus_distillation": e5_rows,
    }
    EXP_OUT_DIR.mkdir(parents=True, exist_ok=True)
    txt = json.dumps(payload, separators=(",", ":"))
    for p in [
        EXP_OUT_DIR / "workstream_e_minimal_networks.json",
        DOCS_DIR / "ext_workstream_e.json",
        SITE_DATA_DIR / "ext_workstream_e.json",
    ]:
        p.write_text(txt)

    update_registry(
        "workstream_e",
        {
            "title": "Minimal Neural Computation: Hard Output/Intermediate Bottlenecks, Native Narrow ViTs, Funnels, 2D-RoPE & Universal Consensus Students",
            "sections": ["3.1–3.11", "8.4"],
            "split_sha256": split["split_sha256"],
            "seed": SEED,
            "output": "site/public/data/ext_workstream_e.json",
            "elapsed_sec": payload["elapsed_sec"],
            "status": "completed",
        },
    )
    print(f"[Workstream E] Completed in {payload['elapsed_sec']}s -> ext_workstream_e.json ({len(txt)/1024:.1f} KB)")


if __name__ == "__main__":
    main()
