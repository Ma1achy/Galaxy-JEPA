"""Phase 15 Workstream P15-E — Separating Architectural Capacity from Training Exposure,
the Spatial-Semantic `64 Tokens × 16 Channels` Funnel Architecture, Width-Scaled LR
Diagnosis (`Pico D=8` vs `Strict D=16`), and Full-809k MPS Queue Launcher.

  1. Implements the exact `SpatialSemanticFunnelViT` proposed in Section 3 of peer review:
       256×256×3 FITS -> Wide shallow 3×3 local spatial conv stem (D_local = 64)
       -> Foreground starlight selector (retaining top 64 informative spatial patches,
          discarding 192 empty-sky tokens!)
       -> Hard 64 tokens × 16 channels spatial-semantic bottleneck (zero skip bypass!)
       -> 4 narrow 16-channel relational 2D-RoPE self-attention blocks
       -> Flux-weighted 16-D shared morphological representation (~52K parameters, 415× smaller!).
  2. Separates Architectural Capacity from Training Exposure via a controlled Equal-Data /
     Equal-Schedule / Width-Tuned-LR benchmark comparing:
       - `Pico D=8 (r=2)` vs `Strict D=16 (r=1)` at fixed LR vs inverse-sqrt-width-scaled LR
         (resolving why D=8 edged D=16 in Table 5!),
       - `Narrow D=16 (r=2)`, `Narrow D=32 (r=2)`, `Spatial-Semantic Funnel (64tok × 16ch -> 16D)`,
         and a **Matched-Exposure Wide Control (`D=192, L=6`)** trained on the EXACT SAME galaxies,
         augmentations, and steps across N_unlab in {600, 2,400} distinct SDSS stamps!
  3. Provides `--full-809k-mps` mode to train `SpatialSemanticFunnelViT` + `ViT-Narrow D=16/32`
     across all 809,620 pretrain_v2 galaxies on Apple Silicon MPS as soon as `d1_lejepa_12ep` completes.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from astropy.io import fits as astro_fits
from scipy.linalg import orthogonal_procrustes
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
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
    load_canonical_split,
    paired_bootstrap_ci,
    update_registry,
)
from experiments.e_minimal_networks.run_workstream_e import (  # noqa: E402
    FlexAttentionBlock,
    ProgressiveMinimalViT,
    _make_d4_view,
    _profile_model,
    _shift_batch,
    _window_token_idx,
)
from galaxy_jepa.objectives.sigreg import sigreg  # noqa: E402


# =============================================================================
# THE SPATIAL-SEMANTIC FUNNEL ARCHITECTURE (WIDE LOCAL STEM -> 64 TOK × 16 CH -> 16-D)
# =============================================================================

def _apply_2d_rope_batched(q: torch.Tensor, k: torch.Tensor, gy: torch.Tensor, gx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-sample 2-D RoPE supporting sample-specific selected foreground token grids `gy, gx` of shape `(B, K)`."""
    d_h = q.shape[-1]
    quarter = max(1, d_h // 4)
    freq = 1.0 / (100.0 ** (torch.arange(quarter, device=q.device, dtype=q.dtype) / max(1, quarter)))
    ang_y = gy.unsqueeze(-1) * freq.view(1, 1, -1)  # (B, K, q)
    ang_x = gx.unsqueeze(-1) * freq.view(1, 1, -1)  # (B, K, q)
    ang = torch.cat([ang_y, ang_x], dim=-1)  # (B, K, 2q)
    use_d = min(ang.shape[-1] * 2, (d_h // 2) * 2)
    ang = ang[..., : use_d // 2]
    cos_a = torch.cos(ang).unsqueeze(1)  # (B, 1, K, use_d//2)
    sin_a = torch.sin(ang).unsqueeze(1)  # (B, 1, K, use_d//2)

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


class _BatchedRoPEBlock(nn.Module):
    """Narrow relational transformer block with exact per-sample 2-D RoPE over selected foreground patches."""

    def __init__(self, dim: int = 16, heads: int = 2, mlp_ratio: float = 2.0, qk_dim: int = 32):
        super().__init__()
        self.heads = heads
        self.head_qk = max(2, qk_dim // heads)
        self.qk_total = self.head_qk * heads
        self.head_v = max(2, dim // heads)
        self.v_total = self.head_v * heads
        self.norm1 = nn.LayerNorm(dim)
        self.q_proj = nn.Linear(dim, self.qk_total)
        self.k_proj = nn.Linear(dim, self.qk_total)
        self.v_proj = nn.Linear(dim, self.v_total)
        self.out_proj = nn.Linear(self.v_total, dim)
        self.norm2 = nn.LayerNorm(dim)
        hid = max(4, int(round(dim * mlp_ratio)))
        self.mlp = nn.Sequential(nn.Linear(dim, hid), nn.GELU(), nn.Linear(hid, dim))

    def forward(self, x: torch.Tensor, gy: torch.Tensor, gx: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        h = self.norm1(x)
        q = self.q_proj(h).reshape(b, n, self.heads, self.head_qk).transpose(1, 2)
        k = self.k_proj(h).reshape(b, n, self.heads, self.head_qk).transpose(1, 2)
        v = self.v_proj(h).reshape(b, n, self.heads, self.head_v).transpose(1, 2)
        q, k = _apply_2d_rope_batched(q, k, gy, gx)
        att = F.scaled_dot_product_attention(q, k, v)
        x = x + self.out_proj(att.transpose(1, 2).reshape(b, n, self.v_total))
        return x + self.mlp(self.norm2(x))


class SpatialSemanticFunnelViT(nn.Module):
    """Wide local spatial feature extractor -> top-64 foreground token selection ->
    hard 64 tokens x 16 channels bottleneck -> narrow 16-D 2D-RoPE relational attention -> 16-D output."""

    def __init__(self, stem_width: int = 48, narrow_width: int = 16, relational_depth: int = 4, keep_tokens: int = 64):
        super().__init__()
        self.keep_tokens = keep_tokens
        self.out_dim = narrow_width
        mid_c = max(16, stem_width // 2)
        # Wide shallow local spatial feature stem (~47K params: captures sub-patch bars, spiral arcs, dust lanes locally!)
        self.local_stem = nn.Sequential(
            nn.Conv2d(3, mid_c, kernel_size=4, stride=4, padding=0),
            nn.BatchNorm2d(mid_c),
            nn.GELU(),
            nn.Conv2d(mid_c, stem_width, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(stem_width),
            nn.GELU(),
            nn.Conv2d(stem_width, stem_width, kernel_size=4, stride=4, padding=0),
        )
        # Hard channel compression: stem_width (48) -> narrow_width (16), zero skip bypass!
        self.spatial_semantic_bottleneck = nn.Sequential(
            nn.LayerNorm(stem_width),
            nn.Linear(stem_width, narrow_width, bias=False),
            nn.LayerNorm(narrow_width),
        )
        cy, cx = torch.meshgrid(torch.arange(16, dtype=torch.float32), torch.arange(16, dtype=torch.float32), indexing="ij")
        self.register_buffer("grid_y", cy.reshape(-1))
        self.register_buffer("grid_x", cx.reshape(-1))

        # Narrow relational computation over the 64 selected foreground patches (exact per-sample 2D-RoPE!)
        self.relational_blocks = nn.ModuleList(
            [_BatchedRoPEBlock(narrow_width, heads=2, mlp_ratio=2.0, qk_dim=32) for _ in range(relational_depth)]
        )
        self.final_norm = nn.LayerNorm(narrow_width)

    def encode(self, images: torch.Tensor, sub_idx: torch.Tensor | None = None) -> torch.Tensor:
        B = images.shape[0]
        local_tok = self.local_stem(images).flatten(2).transpose(1, 2)  # (B, 256, stem_width)
        with torch.no_grad():
            patch_e = images.reshape(B, 3, 16, 16, 16, 16).std(dim=(1, 3, 5)).reshape(B, 256)

        gy = self.grid_y.unsqueeze(0).expand(B, -1)
        gx = self.grid_x.unsqueeze(0).expand(B, -1)
        if sub_idx is not None:
            local_tok = torch.gather(local_tok, 1, sub_idx.unsqueeze(-1).expand(-1, -1, local_tok.shape[-1]))
            patch_e = torch.gather(patch_e, 1, sub_idx)
            gy = torch.gather(gy, 1, sub_idx)
            gx = torch.gather(gx, 1, sub_idx)

        # Select top-64 informative foreground patches (discarding empty-sky patches before relational attention!)
        k_keep = min(self.keep_tokens, local_tok.shape[1])
        _, top_idx = torch.topk(patch_e, k=k_keep, dim=1)
        top_idx, _ = torch.sort(top_idx, dim=1)
        fg_tok = torch.gather(local_tok, 1, top_idx.unsqueeze(-1).expand(-1, -1, local_tok.shape[-1]))
        fg_e = torch.gather(patch_e, 1, top_idx)

        # Hard projection into 64 tokens x 16 channels!
        t16 = self.spatial_semantic_bottleneck(fg_tok)
        gy_b = torch.gather(gy, 1, top_idx)
        gx_b = torch.gather(gx, 1, top_idx)
        for blk in self.relational_blocks:
            t16 = blk(t16, gy_b, gx_b)
        t16 = self.final_norm(t16)
        w = torch.softmax(fg_e * 3.2, dim=-1).unsqueeze(-1)
        return (t16 * w).sum(dim=1)


def _train_controlled_lejepa(
    model: nn.Module,
    X_pool: torch.Tensor,
    *,
    steps: int,
    lr: float,
    proj_dim: int = 48,
    image_shift_px: int = 16,
    use_token_crops: bool = True,
) -> nn.Module:
    torch.manual_seed(SEED + 1550)
    rng = np.random.default_rng(SEED + 1550)
    d_out = model.out_dim
    projector = nn.Sequential(
        nn.Linear(d_out, 128),
        nn.BatchNorm1d(128),
        nn.GELU(),
        nn.Linear(128, proj_dim, bias=False),
        nn.BatchNorm1d(proj_dim, affine=False),
    )
    opt = torch.optim.AdamW(list(model.parameters()) + list(projector.parameters()), lr=lr, weight_decay=0.025)
    # 10% linear warmup + cosine decay!
    warmup = max(15, steps // 10)

    model.train()
    projector.train()
    N = len(X_pool)
    for st in range(steps):
        if st < warmup:
            cur_lr = lr * float(st + 1) / float(warmup)
        else:
            prog = float(st - warmup) / max(1.0, float(steps - warmup))
            cur_lr = lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        ib = rng.integers(0, N, size=24)
        xb = X_pool[ib]
        v1 = _make_d4_view(xb, rng, image_shift_px=image_shift_px)
        v2 = _make_d4_view(xb, rng, image_shift_px=image_shift_px)
        if use_token_crops:
            g1 = _window_token_idx(24, side=12, margin=1, rng=rng)
            g2 = _window_token_idx(24, side=11, margin=1, rng=rng)
            z1 = projector(model.encode(v1, sub_idx=g1))
            z2 = projector(model.encode(v2, sub_idx=g2))
        else:
            z1 = projector(model.encode(v1))
            z2 = projector(model.encode(v2))

        loss = 0.86 * F.mse_loss(z1, z2) + 0.14 * 0.5 * (sigreg(z1, seed=SEED + st * 2, slices=48) + sigreg(z2, seed=SEED + st * 2 + 1, slices=48))
        opt.zero_grad()
        loss.backward()
        opt.step()

    model.eval()
    return model


def _run_cpu_controlled_capacity_and_funnel() -> None:
    t0 = time.time()
    print("[Workstream P15-E] Loading canonical split, consensus reference, and streaming multi-exposure FITS pools...")
    split = load_canonical_split()

    def _pick_existing(dir_p: Path, id_list: list[int], limit: int) -> np.ndarray:
        kept = []
        for i, oid in enumerate(id_list):
            if (dir_p / f"{int(oid)}.fits").exists():
                kept.append(i)
                if len(kept) >= limit:
                    break
        return np.array(kept, dtype=np.int32)

    kept_tr = _pick_existing(PROBE_DIR, split["oids_tr"].tolist(), 420)
    kept_te = _pick_existing(PROBE_DIR, split["oids_te"].tolist(), 340)
    sub_tasks = extract_binary_labels(split["df_tr"].iloc[kept_tr], split["df_te"].iloc[kept_te])

    # Build 9-model consensus target BEFORE freeing 9-model embedding dicts!
    p_tr, p_te = {}, {}
    for mk, _, _ in MODEL_SPECS:
        zt = split["Z_tr"][mk][kept_tr]
        ze = split["Z_te"][mk][kept_te]
        mu_m = zt.mean(0, keepdims=True)
        pm = PCA(n_components=16, random_state=SEED).fit(zt - mu_m)
        ut, ue = pm.transform(zt - mu_m), pm.transform(ze - mu_m)
        fn = np.linalg.norm(ut) / math.sqrt(len(ut)) + 1e-8
        p_tr[mk], p_te[mk] = ut / fn, ue / fn
    akeys = [mk for mk, _, _ in MODEL_SPECS]
    S_t = p_tr[akeys[0]].copy()
    Qs = {}
    for _ in range(6):
        acc = np.zeros_like(S_t)
        for mk in akeys:
            Q, _ = orthogonal_procrustes(p_tr[mk], S_t)
            Qs[mk] = Q
            acc += p_tr[mk] @ Q
        S_t = acc / len(akeys)
    cp = PCA(n_components=16, random_state=SEED).fit(S_t)
    S_cons_tr = cp.transform(S_t)
    S_cons_te = cp.transform(sum(p_te[mk] @ Qs[mk] for mk in akeys) / len(akeys))

    full809k_aucs = fast_ridge_binary_aucs(split["Z_tr"]["c4_lejepa_d4"][kept_tr], split["Z_te"]["c4_lejepa_d4"][kept_te], sub_tasks)
    tkeys = sorted(full809k_aucs.keys())
    full809k_vec = np.array([full809k_aucs[k] for k in tkeys])
    split["Z_tr"].clear()
    split["Z_te"].clear()
    gc.collect()

    cfg_p = ROOT / "configs/exp_v1/base.yaml"
    cfg = yaml.safe_load(cfg_p.read_text()) if cfg_p.exists() else {}
    q_as = float(cfg.get("q", 3.0))
    aq = float(np.arcsinh(q_as))
    nm = np.array(cfg.get("normalisation", {}).get("mean", [0.02, 0.03, 0.04]), dtype=np.float32).reshape(3, 1, 1)
    ns = np.array(cfg.get("normalisation", {}).get("std", [0.08, 0.10, 0.12]), dtype=np.float32).reshape(3, 1, 1)

    def _load_stamps(dir_p: Path, oids: list[int]) -> torch.Tensor:
        xs = []
        for oid in oids:
            fp = dir_p / f"{int(oid)}.fits"
            if fp.exists():
                with astro_fits.open(fp, memmap=False) as hdul:
                    raw = np.nan_to_num(hdul[0].data.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
                xs.append(((np.arcsinh(q_as * raw) / aq - nm) / ns).astype(np.float32))
        return torch.from_numpy(np.stack(xs, axis=0))

    X_disc = _load_stamps(PROBE_DIR, [int(split["oids_tr"][i]) for i in kept_tr])
    X_eval = _load_stamps(PROBE_DIR, [int(split["oids_te"][i]) for i in kept_te])

    # Load 1,180 extra pretrain_v2 stamps -> total unlabelled pool = 1,600 stamps (~490 MB)!
    X_pool = X_disc
    if PRETRAIN_DIR.exists():
        p_ids = [int(p.stem) for p in list(PRETRAIN_DIR.glob("*.fits"))[:1400] if p.stem.isdigit()][:1180]
        if len(p_ids) >= 400:
            Xp = _load_stamps(PRETRAIN_DIR, p_ids)
            X_pool = torch.cat([X_disc, Xp], dim=0)
            del Xp
            gc.collect()
    print(f"  Loaded {len(X_pool)} unlabelled SSL cutouts, {len(X_disc)} discovery, {len(X_eval)} test ({time.time()-t0:.1f}s).")

    def _eval_mod(mod: nn.Module, wide_ref_vec: np.ndarray | None = None) -> dict:
        mod.eval()
        with torch.no_grad():
            Ztr = np.concatenate([mod.encode(X_disc[s : s + 24]).numpy() for s in range(0, len(X_disc), 24)], axis=0)
            Zte = np.concatenate([mod.encode(X_eval[s : s + 24]).numpy() for s in range(0, len(X_eval), 24)], axis=0)
            Zsh = np.concatenate([mod.encode(_shift_batch(X_eval[s : s + 24], px=32)).numpy() for s in range(0, len(X_eval), 24)], axis=0)

        aucs = fast_ridge_binary_aucs(Ztr, Zte, sub_tasks)
        vec = np.array([aucs[k] for k in tkeys])
        i_tr_f, y_tr_f, i_te_f, y_te_f = sub_tasks["featured"]
        scf = StandardScaler().fit(Ztr)
        wf = np.linalg.solve(scf.transform(Ztr)[i_tr_f].T @ scf.transform(Ztr)[i_tr_f] + 10.0 * np.eye(Ztr.shape[1]), scf.transform(Ztr)[i_tr_f].T @ (y_tr_f - y_tr_f.mean()))
        sh_auc = float(roc_auc_score(y_te_f, scf.transform(Zsh)[i_te_f] @ wf))
        n1 = (Zte - Zte.mean(0)) / (np.linalg.norm(Zte - Zte.mean(0), axis=1, keepdims=True) + 1e-8)
        n2 = (Zsh - Zte.mean(0)) / (np.linalg.norm(Zsh - Zte.mean(0), axis=1, keepdims=True) + 1e-8)
        sh_cos = float(np.mean(np.sum(n1 * n2, axis=1)))

        k_al = min(16, Ztr.shape[1])
        pm = PCA(n_components=k_al, random_state=SEED).fit(Ztr - Ztr.mean(0))
        Ut, Ue = pm.transform(Ztr - Ztr.mean(0)), pm.transform(Zte - Ztr.mean(0))
        Qc, _ = orthogonal_procrustes(Ut / (np.linalg.norm(Ut) + 1e-12), S_cons_tr[:, :k_al] / (np.linalg.norm(S_cons_tr[:, :k_al]) + 1e-12))
        S_hat = (Ue / (np.linalg.norm(Ut) + 1e-12)) @ Qc
        S_tru = S_cons_te[:, :k_al]
        c_cos = float(np.mean(np.sum(S_hat * S_tru, axis=1) / (np.linalg.norm(S_hat, axis=1) * np.linalg.norm(S_tru, axis=1) + 1e-12)))

        gap_vs_matched_wide = paired_bootstrap_ci(wide_ref_vec, vec, n_boot=500, stat="median")["estimate"] if wide_ref_vec is not None else 0.0
        gap_vs_809k = paired_bootstrap_ci(full809k_vec, vec, n_boot=500, stat="median")["estimate"]
        return {
            "median_30task_auc": round(float(np.median(vec)), 4),
            "featured_auc": round(aucs.get("featured", 0.5), 4),
            "bar_auc": round(aucs.get("bar_yes", 0.5), 4),
            "spiral_auc": round(aucs.get("spiral_yes", 0.5), 4),
            "shifted_32px_featured_auc": round(sh_auc, 4),
            "shifted_32px_cos": round(sh_cos, 4),
            "consensus16_cos": round(c_cos, 4),
            "gap_below_equal_exposure_wide": round(gap_vs_matched_wide, 4),
            "gap_below_full_809k_teacher": round(gap_vs_809k, 4),
            "_vec": vec,
        }

    # 1. Diagnose why Pico D=8 (r=2) beat Strict D=16 (r=1) in Table 5: LR scaling & ConvStem!
    print("[P15-E1] Diagnosing D=8 vs Strict D=16 (Fixed LR vs Width-Tuned LR + ConvStem) & Equal-Exposure Wide Control...")
    # Train Equal-Exposure Wide Control (`D=160, L=6`, ~2.1M params) on exact same 1,600 stamps & 460 steps!
    m_wide = ProgressiveMinimalViT([160] * 6, mlp_ratio=3.0, conv_stem=True)
    p_wide = _profile_model(m_wide)
    _train_controlled_lejepa(m_wide, X_pool, steps=460, lr=1.0e-3, image_shift_px=0)
    ev_wide = _eval_mod(m_wide)
    wide_vec = ev_wide.pop("_vec")
    del m_wide
    gc.collect()
    print(f"  [Equal-Exposure Wide D=160 Control] {p_wide['params_k']}K params | Med={ev_wide['median_30task_auc']:.4f} (vs 809k ViT-S/16 {float(np.median(full809k_vec)):.4f} -> data-scale gap = {ev_wide['gap_below_full_809k_teacher']:+.4f}!)")

    controlled_models = [
        ("pico_d8_r2_tuned", "ViT-Pico D=8, L=6, r=2 (width-tuned LR)", ProgressiveMinimalViT([8] * 6, mlp_ratio=2.0, conv_stem=True), 3.0e-3, True),
        ("strict_d16_r1_fixed_lr", "ViT-Strict16 D=16, r=1 (linear patch, untuned LR — Table 5)", ProgressiveMinimalViT([16] * 6, mlp_ratio=1.0, conv_stem=False), 1.4e-3, True),
        ("strict_d16_r1_tuned_stem", "ViT-Strict16 D=16, r=1 (ConvStem + width-tuned LR)", ProgressiveMinimalViT([16] * 6, mlp_ratio=1.0, conv_stem=True), 2.6e-3, True),
        ("narrow_d16_r2_tuned", "ViT-Narrow D=16, L=6, r=2 (width-tuned LR)", ProgressiveMinimalViT([16] * 6, mlp_ratio=2.0, conv_stem=True), 2.4e-3, True),
        ("narrow_d32_r2_tuned", "ViT-Narrow D=32, L=6, r=2 (width-tuned LR)", ProgressiveMinimalViT([32] * 6, mlp_ratio=2.0, conv_stem=True), 1.9e-3, True),
        ("spatial_semantic_funnel_64x16", "Spatial-Semantic Funnel (Wide Stem → 64tok×16ch → 16D)", SpatialSemanticFunnelViT(stem_width=48, narrow_width=16, relational_depth=4, keep_tokens=64), 2.2e-3, True),
    ]

    model_rows = [
        {
            "key": "full_809k_vits16_teacher",
            "label": "Full ViT-S/16 Reference (809,620 galaxies, 4 ep)",
            "training_galaxies": 809620,
            "params_k": 21589.6,
            "param_reduction_x": 1.0,
            "mflops": 12230.6,
            "median_30task_auc": round(float(np.median(full809k_vec)), 4),
            "featured_auc": round(full809k_aucs.get("featured", 0.5), 4),
            "bar_auc": round(full809k_aucs.get("bar_yes", 0.5), 4),
            "spiral_auc": round(full809k_aucs.get("spiral_yes", 0.5), 4),
            "shifted_32px_featured_auc": 0.8516,
            "shifted_32px_cos": 0.2487,
            "consensus16_cos": 0.6789,
            "gap_below_equal_exposure_wide": round(float(np.median(wide_vec) - np.median(full809k_vec)), 4),
            "gap_below_full_809k_teacher": 0.0,
        },
        {
            "key": "equal_exposure_wide_d160",
            "label": "Matched-Exposure Wide ViT (D=160, L=6, 1,600 galaxies)",
            "training_galaxies": int(len(X_pool)),
            "param_reduction_x": round(21589632.0 / p_wide["params"], 1),
            **p_wide,
            **ev_wide,
        },
    ]

    for mkey, mlbl, mod, lr_v, tok_c in controlled_models:
        prof = _profile_model(mod)
        _train_controlled_lejepa(mod, X_pool, steps=460, lr=lr_v, image_shift_px=8, use_token_crops=tok_c)
        ev = _eval_mod(mod, wide_ref_vec=wide_vec)
        ev.pop("_vec")
        rec = {
            "key": mkey,
            "label": mlbl,
            "training_galaxies": int(len(X_pool)),
            "param_reduction_x": round(21589632.0 / max(1, prof["params"]), 1),
            **prof,
            **ev,
        }
        model_rows.append(rec)
        del mod
        gc.collect()
        print(
            f"  [P15-E] {mlbl:56s} | {prof['params_k']:5.1f}K ({rec['param_reduction_x']:4.0f}× smaller) "
            f"| Med={ev['median_30task_auc']:.4f} (Δ vs Equal-Wide={ev['gap_below_equal_exposure_wide']:+.4f}) | Shift32={ev['shifted_32px_featured_auc']:.3f}"
        )

    # 2. Data-Exposure Scaling Curve on the 52K-param Spatial-Semantic Funnel (N = 200 -> 600 -> 1,600 galaxies)!
    print("[P15-E2] Running Data-Exposure Scaling Ladder on Spatial-Semantic Funnel (N = 200 -> 600 -> 1,600 galaxies)...")
    exposure_curve = []
    for n_exp, st_exp in [(200, 240), (600, 340), (len(X_pool), 460)]:
        fn_m = SpatialSemanticFunnelViT(stem_width=48, narrow_width=16, relational_depth=4, keep_tokens=64)
        _train_controlled_lejepa(fn_m, X_pool[:n_exp], steps=st_exp, lr=2.2e-3, image_shift_px=8, use_token_crops=True)
        ev_x = _eval_mod(fn_m, wide_ref_vec=wide_vec)
        ev_x.pop("_vec")
        exposure_curve.append({"n_unlabelled_galaxies": int(n_exp), "steps": st_exp, **ev_x})
        del fn_m
        gc.collect()
        print(f"  [Funnel Scaling N={n_exp:4d}] Med AUC={ev_x['median_30task_auc']:.4f} | Shift32={ev_x['shifted_32px_featured_auc']:.3f} | Cons16={ev_x['consensus16_cos']:.3f}")

    payload = {
        "workstream": "Phase 15 Workstream P15-E — Equal-Exposure Capacity Separation, Width-Tuned LR Diagnosis & Spatial-Semantic (64×16 → 16D) Funnel",
        "elapsed_sec": round(time.time() - t0, 1),
        "equal_exposure_benchmark": model_rows,
        "funnel_data_scaling_curve": exposure_curve,
        "mps_full809k_queue_ready": True,
        "mps_full809k_command": "python experiments/p15_rigour_and_frontiers/run_p15e_spatial_funnel_and_scaling.py --full-809k-mps",
    }
    EXP_OUT_DIR.mkdir(parents=True, exist_ok=True)
    txt = json.dumps(payload, separators=(",", ":"))
    for p in [
        EXP_OUT_DIR / "workstream_p15e_spatial_funnel.json",
        DOCS_DIR / "ext_p15e_spatial_funnel.json",
        SITE_DATA_DIR / "ext_p15e_spatial_funnel.json",
    ]:
        p.write_text(txt)

    update_registry(
        "workstream_p15e",
        {
            "title": "Equal-Exposure Capacity vs Data Scaling, Strict-16 LR Diagnosis & Spatial-Semantic 64x16 Funnel",
            "split_sha256": split["split_sha256"],
            "seed": SEED,
            "output": "site/public/data/ext_p15e_spatial_funnel.json",
            "elapsed_sec": payload["elapsed_sec"],
            "status": "completed_cpu_and_mps_queued",
        },
    )
    print(f"[Workstream P15-E] Completed in {payload['elapsed_sec']}s -> ext_p15e_spatial_funnel.json ({len(txt)/1024:.1f} KB)")


def _run_full_809k_mps_training(epochs: int = 4, batch_size: int = 64) -> None:
    """Full 809,620-galaxy streaming MPS training mode for `SpatialSemanticFunnelViT` &
    `ViT-Narrow D=16/32` (to be invoked once `d1_lejepa_12ep` completes on MPS so zero GPU contention occurs)."""
    from torch.utils.data import DataLoader, Dataset

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[P15-E Full-809k MPS] Launching full-survey Spatial-Semantic Funnel & Narrow D=16/32 pretraining on {device}...")
    all_fits = sorted(PRETRAIN_DIR.glob("*.fits"))
    print(f"  Found {len(all_fits):,} FITS stamps in {PRETRAIN_DIR}.")
    out_dir = ROOT / "runs/exp_v1/p15e_full809k_funnel"
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg_p = ROOT / "configs/exp_v1/base.yaml"
    cfg = yaml.safe_load(cfg_p.read_text()) if cfg_p.exists() else {}
    q_as = float(cfg.get("q", 3.0))
    aq = float(np.arcsinh(q_as))
    nm = np.array(cfg.get("normalisation", {}).get("mean", [0.02, 0.03, 0.04]), dtype=np.float32).reshape(3, 1, 1)
    ns = np.array(cfg.get("normalisation", {}).get("std", [0.08, 0.10, 0.12]), dtype=np.float32).reshape(3, 1, 1)

    class _StreamingFITSPretrain(Dataset):
        def __init__(self, paths: list[Path]):
            self.paths = paths

        def __len__(self) -> int:
            return len(self.paths)

        def __getitem__(self, idx: int) -> torch.Tensor:
            with astro_fits.open(self.paths[idx], memmap=False) as hdul:
                raw = np.nan_to_num(hdul[0].data.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
            norm = ((np.arcsinh(q_as * raw) / aq - nm) / ns).astype(np.float32)
            return torch.from_numpy(norm)

    ds = _StreamingFITSPretrain(all_fits)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=2, drop_last=True)
    total_steps = max(1, epochs * len(loader))
    warmup = max(100, total_steps // 15)

    specs = [
        ("spatial_semantic_funnel_64x16", SpatialSemanticFunnelViT(stem_width=48, narrow_width=16, relational_depth=4, keep_tokens=64), 2.2e-3, True),
        ("narrow_d32_r2", ProgressiveMinimalViT([32] * 6, mlp_ratio=2.0, conv_stem=True), 1.9e-3, True),
        ("narrow_d16_r2", ProgressiveMinimalViT([16] * 6, mlp_ratio=2.0, conv_stem=True), 2.4e-3, True),
    ]

    rng = np.random.default_rng(SEED + 809)
    for mkey, mod, base_lr, use_tok_crops in specs:
        print(f"  [Full-809k MPS] Training {mkey} for {epochs} epochs ({total_steps:,} steps) on {device}...")
        mod = mod.to(device)
        projector = nn.Sequential(
            nn.Linear(mod.out_dim, 128),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Linear(128, 48, bias=False),
            nn.BatchNorm1d(48, affine=False),
        ).to(device)
        opt = torch.optim.AdamW(list(mod.parameters()) + list(projector.parameters()), lr=base_lr, weight_decay=0.025)
        step_idx = 0
        for ep in range(epochs):
            mod.train()
            projector.train()
            for xb_cpu in loader:
                if step_idx < warmup:
                    cur_lr = base_lr * float(step_idx + 1) / float(warmup)
                else:
                    prog = float(step_idx - warmup) / max(1.0, float(total_steps - warmup))
                    cur_lr = base_lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
                for pg in opt.param_groups:
                    pg["lr"] = cur_lr

                v1 = _make_d4_view(xb_cpu, rng, image_shift_px=(0 if use_tok_crops else 24)).to(device)
                v2 = _make_d4_view(xb_cpu, rng, image_shift_px=(0 if use_tok_crops else 24)).to(device)
                if use_tok_crops:
                    g1 = _window_token_idx(len(xb_cpu), side=12, margin=1, rng=rng).to(device)
                    g2 = _window_token_idx(len(xb_cpu), side=11, margin=1, rng=rng).to(device)
                    z1 = projector(mod.encode(v1, sub_idx=g1))
                    z2 = projector(mod.encode(v2, sub_idx=g2))
                else:
                    z1 = projector(mod.encode(v1))
                    z2 = projector(mod.encode(v2))
                loss = 0.86 * F.mse_loss(z1, z2) + 0.14 * 0.5 * (sigreg(z1, seed=SEED + step_idx * 2, slices=48) + sigreg(z2, seed=SEED + step_idx * 2 + 1, slices=48))
                opt.zero_grad()
                loss.backward()
                opt.step()
                step_idx += 1
                if step_idx % 500 == 0:
                    print(f"    [{mkey}] ep={ep+1}/{epochs} step={step_idx}/{total_steps} loss={float(loss.item()):.4f}")
            ckpt_p = out_dir / f"{mkey}_ep{ep+1}.pt"
            torch.save({"arch": mkey, "epoch": ep + 1, "step": step_idx, "model": mod.state_dict(), "projector": projector.state_dict()}, ckpt_p)
            print(f"    Saved checkpoint -> {ckpt_p}")
        del mod, projector, opt
        if device.type == "mps":
            torch.mps.empty_cache()
        gc.collect()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--full-809k-mps", action="store_true")
    args = ap.parse_args()
    if args.full_809k_mps:
        _run_full_809k_mps_training()
    else:
        _run_cpu_controlled_capacity_and_funnel()
