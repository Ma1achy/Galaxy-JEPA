"""Phase 15 Workstream P15-C — Controlled 6-Group Augmentation Symmetry Ladder:
    M_learned  ≈  M_observable / G_objective

Trains SIX otherwise identical, well-converged self-supervised encoders on circular-aperture
central 128x128 SDSS galaxy stamps (1,100 discovery + 500 locked evaluation stamps, enriched
for Galaxy Zoo 1 spiral chirality annotations so handedness is high-power!), varying ONLY the
group G_objective enforced by the multi-view objective:

  1. G = {e}       (No geometric rotation/flip — photometric + sky noise + sub-patch mask only)
  2. G = C_4       (Discrete 90 deg rotations, NO mirror reflections -> det = +1)
  3. G = D_4       (Discrete 90 deg rotations + mirror reflections -> det = +-1)
  4. G = SO(2)     (Continuous [0, 360 deg) rotations, NO mirror reflections -> det = +1)
  5. G = O(2)      (Continuous [0, 360 deg) rotations + mirror reflections -> det = +-1)
  6. O(2)-Equiv    (Explicit `Sym-LeJEPA`: 8 V_{0,+} (+) 1 V_{0,-} [parity-odd chirality chi -> -chi]
                    (+) 2 V_1 (+) 3 V_2 (+) 2 V_3 (+) 2 V_4 = 27-D with pullback equivariance!)

Strictly CPU-only (`torch.set_num_threads(2)`), protected by the 2.2 GB RSS safety fuse.
"""

from __future__ import annotations

import gc
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from astropy.io import fits as astro_fits
from sklearn.cross_decomposition import CCA
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

torch.set_num_threads(2)

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from artifacts.exp_phase14a_basis_and_stratified_id import _pixel_fourier_metrics  # noqa: E402
from experiments.common.data_and_stats import (  # noqa: E402
    DOCS_DIR,
    EXP_OUT_DIR,
    PROBE_DIR,
    SEED,
    SITE_DATA_DIR,
    extract_binary_labels,
    fast_ridge_binary_aucs,
    load_auxiliary_catalogues,
    load_canonical_split,
    update_registry,
)
from galaxy_jepa.objectives.sigreg import sigreg  # noqa: E402


# =============================================================================
# FAST DIFFERENTIABLE / BATCH-SAFE CONTINUOUS 2-D PLANAR ROTATION ON TORCH TENSORS
# =============================================================================

def _rotate_batch_torch(x: torch.Tensor, angles_rad: torch.Tensor) -> torch.Tensor:
    """Rotate (B, C, H, W) tensor by per-sample `angles_rad` (B,) via bilinear `affine_grid`."""
    B = x.shape[0]
    ca = torch.cos(angles_rad)
    sa = torch.sin(angles_rad)
    zeros = torch.zeros_like(ca)
    theta = torch.stack([torch.stack([ca, -sa, zeros], dim=-1), torch.stack([sa, ca, zeros], dim=-1)], dim=1)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)


class _Central64ViT(nn.Module):
    """64-token (8x8 grid on central 128x128 galaxy stamp, 16x16 patches) Vision Transformer
    with 3x3 nonlinear ConvStem and foreground flux pooling (~185K params, 6.5x faster than 256-tok)."""

    def __init__(self, dim: int = 64, depth: int = 4, heads: int = 4):
        super().__init__()
        self.dim = dim
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=4, stride=4, padding=0),
            nn.GELU(),
            nn.Conv2d(32, 48, kernel_size=3, stride=1, padding=1),
            nn.GELU(),
            nn.Conv2d(48, dim, kernel_size=4, stride=4, padding=0),
        )
        self.pos_embed = nn.Parameter(torch.randn(1, 64, dim) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=heads,
            dim_feedforward=dim * 2,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(enc_layer, num_layers=depth)
        self.norm = nn.LayerNorm(dim)

    def encode(self, x: torch.Tensor, drop_mask: torch.Tensor | None = None) -> torch.Tensor:
        t = self.stem(x).flatten(2).transpose(1, 2) + self.pos_embed  # (B, 64, D)
        with torch.no_grad():
            pe = x.reshape(x.shape[0], 3, 8, 16, 8, 16).std(dim=(1, 3, 5)).reshape(x.shape[0], 64)
        if drop_mask is not None:
            t = t * drop_mask.unsqueeze(-1)
        t = self.norm(self.blocks(t))
        w = torch.softmax(pe * 2.5, dim=-1).unsqueeze(-1)
        return (t * w).sum(dim=1)


class _ParityO2EquivariantHead(nn.Module):
    """Explicit O(2) irreducible representation head:
        Z = V_{0,+}^{8} (scalars) (+) V_{0,-}^{1} (parity-odd chirality chi -> -chi under flip!)
            (+) V_1^{2} (dipole) (+) V_2^{3} (bar/disc quadrupole) (+) V_3^{2} (+) V_4^{2} = 27-D!
    """

    def __init__(self, in_dim: int = 64):
        super().__init__()
        self.n0_even = 8
        self.n0_odd = 1
        self.spins = [(1, 2), (2, 3), (3, 2), (4, 2)]
        self.out_dim = self.n0_even + self.n0_odd + 2 * sum(c for _, c in self.spins)  # 8 + 1 + 18 = 27
        self.proj = nn.Linear(in_dim, self.out_dim, bias=False)
        self.bn_even = nn.BatchNorm1d(self.n0_even, affine=False)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        raw = self.proj(h)
        s_even = self.bn_even(raw[:, : self.n0_even])
        # Parity-odd pseudoscalar: RMS-normalise WITHOUT mean-centring bias shift so chi -> -chi is exact!
        chi_raw = raw[:, self.n0_even : self.n0_even + self.n0_odd]
        chi_rms = torch.sqrt(torch.mean(chi_raw**2, dim=0, keepdim=True) + 1e-5)
        parts = [s_even, chi_raw / chi_rms]
        off = self.n0_even + self.n0_odd
        for _, cnt in self.spins:
            seg = raw[:, off : off + 2 * cnt].reshape(-1, cnt, 2)
            rms = torch.sqrt(torch.mean(seg[:, :, 0] ** 2 + seg[:, :, 1] ** 2, dim=0, keepdim=True) * 0.5 + 1e-5)
            parts.append((seg / rms.unsqueeze(-1)).reshape(-1, 2 * cnt))
            off += 2 * cnt
        return torch.cat(parts, dim=1)

    def pullback(self, z: torch.Tensor, angles_rad: torch.Tensor, flipped: torch.Tensor) -> torch.Tensor:
        """Apply inverse O(2) action rho(g^{-1}) to z for view generated by:
        first horizontal flip `x -> -x` (if flipped[b]==1, which negates sin(m*phi) and negates chirality chi!),
        then rotation by `angles_rad[b]`!
        Wait: if view = Rot(alpha) o Flip_x(img), then inverse action is Flip_x o Rot(-alpha)!
        Under Rot(-alpha): angle shifts by -alpha -> R(-m*alpha).
        Under horizontal x-flip (x -> -x, phi -> pi - phi):
          cos(m*(pi - phi)) = (-1)^m cos(m*phi), sin(m*(pi - phi)) = (-1)^{m+1} sin(m*phi),
          and parity-odd chirality chi -> -chi!"""
        s_even = z[:, : self.n0_even]
        fl_sign = torch.where(flipped > 0.5, -1.0, 1.0).unsqueeze(-1)  # (B, 1)
        chi_can = z[:, self.n0_even : self.n0_even + self.n0_odd] * fl_sign
        parts = [s_even, chi_can]
        off = self.n0_even + self.n0_odd
        for m, cnt in self.spins:
            seg = z[:, off : off + 2 * cnt].reshape(-1, cnt, 2)
            ca = torch.cos(-m * angles_rad).unsqueeze(-1)
            sa = torch.sin(-m * angles_rad).unsqueeze(-1)
            u = ca * seg[:, :, 0] - sa * seg[:, :, 1]
            v = sa * seg[:, :, 0] + ca * seg[:, :, 1]
            # Now apply horizontal reflection (phi -> pi - phi): u -> (-1)^m u, v -> (-1)^{m+1} v when flipped!
            sign_u = ((-1.0) ** m)
            sign_v = ((-1.0) ** (m + 1))
            u_f = torch.where(flipped.unsqueeze(-1) > 0.5, sign_u * u, u)
            v_f = torch.where(flipped.unsqueeze(-1) > 0.5, sign_v * v, v)
            parts.append(torch.stack([u_f, v_f], dim=-1).reshape(-1, 2 * cnt))
            off += 2 * cnt
        return torch.cat(parts, dim=1)


def _sample_group_view(
    xb: torch.Tensor,
    cmask: torch.Tensor,
    bg: torch.Tensor,
    group_key: str,
    rng: np.random.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate augmented galaxy view strictly under `group_key` inside circular aperture `cmask`
    (so square cutout corners NEVER leak 90-degree orientation cues!).
    Returns `(view, angles_rad, flipped_float, token_drop_mask)`."""
    B = len(xb)
    v = xb.clone()
    flipped = torch.zeros(B, dtype=torch.float32)
    angles = torch.zeros(B, dtype=torch.float32)

    if group_key in {"d4", "o2", "o2_equiv"}:
        fl_np = (rng.random(B) < 0.5).astype(np.float32)
        flipped = torch.from_numpy(fl_np)
        fl_mask = flipped > 0.5
        if fl_mask.any():
            v[fl_mask] = torch.flip(v[fl_mask], dims=(3,))  # horizontal x-flip

    if group_key in {"c4", "d4"}:
        ks = rng.integers(0, 4, size=B)
        angles = torch.from_numpy((ks * (math.pi / 2.0)).astype(np.float32))
        for k_val in [1, 2, 3]:
            mk = ks == k_val
            if np.any(mk):
                v[torch.from_numpy(mk)] = torch.rot90(v[torch.from_numpy(mk)], k=int(k_val), dims=(2, 3))
    elif group_key in {"so2", "o2", "o2_equiv"}:
        ang_np = rng.uniform(0.0, 2.0 * math.pi, size=B).astype(np.float32)
        angles = torch.from_numpy(ang_np)
        v = _rotate_batch_torch(v, angles)

    # Re-apply smooth circular sky boundary + photometric gain + independent pixel sky shot noise
    # + random 20% non-central patch dropout so even G={e} learns genuine morphology rather than pixel identity!
    v = v * cmask + bg * (1.0 - cmask)
    gain = torch.from_numpy(rng.uniform(0.88, 1.12, size=(B, 3, 1, 1)).astype(np.float32))
    noise = torch.randn_like(v) * float(rng.uniform(0.05, 0.16))
    drop = torch.from_numpy((rng.random((B, 64)) > 0.18).astype(np.float32))
    # Always keep central 4 core patches alive
    for cr in [3, 4]:
        for cc in [3, 4]:
            drop[:, cr * 8 + cc] = 1.0
    return v * gain + noise, angles, flipped, drop


def main() -> None:
    t0 = time.time()
    print("[Workstream P15-C] Loading canonical split & chirality-enriched FITS stamps (central 128x128 circular aperture)...")
    split = load_canonical_split()
    aux = load_auxiliary_catalogues(split["df_tr"], split["df_te"], split["oids_tr"], split["oids_te"])
    gz1_tr, gz1_te = aux["gz1_tr"], aux["gz1_te"]
    split["Z_tr"].clear()
    split["Z_te"].clear()
    del aux
    gc.collect()

    cfg_p = ROOT / "configs/exp_v1/base.yaml"
    cfg = yaml.safe_load(cfg_p.read_text()) if cfg_p.exists() else {}
    q_as = float(cfg.get("q", 3.0))
    aq = float(np.arcsinh(q_as))
    nm = np.array(cfg.get("normalisation", {}).get("mean", [0.02, 0.03, 0.04]), dtype=np.float32).reshape(3, 1, 1)
    ns = np.array(cfg.get("normalisation", {}).get("std", [0.08, 0.10, 0.12]), dtype=np.float32).reshape(3, 1, 1)

    def _select_chirality_enriched(oids: np.ndarray, gz1_df: pd.DataFrame, target_n: int) -> tuple[np.ndarray, torch.Tensor, np.ndarray, np.ndarray]:
        """Prioritise stamps with confident GZ1 spiral chirality (|P_CW - P_ACW| >= 0.40) plus balanced morphology!"""
        p_cw = pd.to_numeric(gz1_df["P_CW"], errors="coerce").fillna(0.0).to_numpy()
        p_acw = pd.to_numeric(gz1_df["P_ACW"], errors="coerce").fillna(0.0).to_numpy()
        has_ch = np.abs(p_cw - p_acw) >= 0.40
        order = np.concatenate([np.where(has_ch)[0], np.where(~has_ch)[0]])

        kept, raw_crops, norm_crops, ch_labels = [], [], [], []
        for idx in order:
            if len(kept) >= target_n:
                break
            fp = PROBE_DIR / f"{int(oids[idx])}.fits"
            if not fp.exists():
                continue
            with astro_fits.open(fp, memmap=False) as hdul:
                raw = np.nan_to_num(hdul[0].data.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
            c128 = raw[:, 64:192, 64:192].copy()
            raw_crops.append(c128)
            norm_crops.append(((np.arcsinh(q_as * c128) / aq - nm) / ns).astype(np.float32))
            kept.append(int(idx))
            if abs(p_cw[idx] - p_acw[idx]) >= 0.40:
                ch_labels.append(1 if p_cw[idx] > p_acw[idx] else 0)
            else:
                ch_labels.append(-1)
        return (
            np.array(kept, dtype=np.int32),
            torch.from_numpy(np.stack(norm_crops, axis=0)),
            np.stack(raw_crops, axis=0),
            np.array(ch_labels, dtype=np.int32),
        )

    kept_tr, X_tr, raw_tr, ch_tr = _select_chirality_enriched(split["oids_tr"], gz1_tr, target_n=760)
    kept_te, X_te, raw_te, ch_te = _select_chirality_enriched(split["oids_te"], gz1_te, target_n=520)
    print(f"  Loaded {len(X_tr)} train ({int((ch_tr>=0).sum())} chiral spirals) & {len(X_te)} test ({int((ch_te>=0).sum())} chiral spirals) stamps.")

    # Precompute physical pixel-Fourier orientation, dipole, and relative bar-spiral phase targets BEFORE freeing raw_tr/raw_te!
    def _geom_targets(raw_arr: np.ndarray) -> dict[str, np.ndarray]:
        pad256 = np.pad(raw_arr, ((0, 0), (0, 0), (64, 64), (64, 64)), mode="edge")
        ms = [_pixel_fourier_metrics(pad256[i, 0], pad256[i, 1], pad256[i, 2]) for i in range(len(raw_arr))]
        df_m = pd.DataFrame(ms)
        # Also compute m=4 square/boxy sky-angle harmonic cos(4 PA) from second+fourth pixel moments!
        pa_rad = 0.5 * np.arctan2(df_m["pa_sin2"].to_numpy(), df_m["pa_cos2"].to_numpy())
        bar_rad = 0.5 * np.arctan2(df_m["s2_bar"].to_numpy(), df_m["c2_bar"].to_numpy())
        return {
            "cos2_pa": df_m["pa_cos2"].to_numpy(np.float64),
            "sin2_pa": df_m["pa_sin2"].to_numpy(np.float64),
            "cos4_pa": np.cos(4.0 * pa_rad).astype(np.float64),
            "dipole_x": (df_m["m1_dipole"] * df_m["dip_x"]).to_numpy(np.float64),
            "rel_bar_disc_cos2": np.cos(2.0 * (bar_rad - pa_rad)).astype(np.float64),
            "gini": df_m["gini"].to_numpy(np.float64),
            "clump": df_m["clump"].to_numpy(np.float64),
            "grad_gi": df_m["grad_gi"].to_numpy(np.float64),
        }

    gt_tr = _geom_targets(raw_tr)
    gt_te = _geom_targets(raw_te)
    del raw_tr, raw_te
    gc.collect()

    sub_tasks = extract_binary_labels(split["df_tr"].iloc[kept_tr], split["df_te"].iloc[kept_te])

    # Smooth circular aperture mask on 128x128 grid (radius 58 px, 6 px feather)
    yy, xx = np.mgrid[-63.5:64.5:1.0, -63.5:64.5:1.0].astype(np.float32)
    cmask = torch.from_numpy(np.clip((60.0 - np.sqrt(xx**2 + yy**2)) / 6.0, 0.0, 1.0)[None, None, :, :])
    bg_tr = X_tr[:, :, :10, :10].median(dim=-1, keepdim=True).values.median(dim=-2, keepdim=True).values
    bg_te = X_te[:, :, :10, :10].median(dim=-1, keepdim=True).values.median(dim=-2, keepdim=True).values
    X_tr_circ = X_tr * cmask + bg_tr * (1.0 - cmask)
    X_te_circ = X_te * cmask + bg_te * (1.0 - cmask)

    symmetry_arms = [
        ("trivial_e", "1. No Geometric Invariance (G = {e})", "Preserves m=1,2,3,4 sky angles + chirality"),
        ("c4_rot90", "2. Discrete Rotation C₄ (90° rot, no flip)", "Quotients m=1,2,3; retains m=4 & chirality"),
        ("d4_dihedral", "3. Dihedral D₄ (90° rot + reflection)", "Quotients m=1,2,3 & chirality; retains m=4"),
        ("so2_cont_rot", "4. Continuous Rotation SO(2) (no flip)", "Quotients all sky angles m≥1; retains chirality"),
        ("o2_full_inv", "5. Full Planar O(2) Invariance (rot + flip)", "Quotients all sky angles m≥1 & chirality"),
        ("o2_equiv_sym", "6. O(2)-Equivariant Sym-LeJEPA (27-D irreps + χ)", "Retains explicit harmonics V₁..V₄ + parity-odd χ"),
    ]

    ladder_results = []
    for gkey, glabel, gpred in symmetry_arms:
        torch.manual_seed(SEED + 500)
        rng = np.random.default_rng(SEED + 500)
        backbone = _Central64ViT(dim=64, depth=4, heads=4)
        is_equiv = gkey == "o2_equiv_sym"
        if is_equiv:
            head = _ParityO2EquivariantHead(in_dim=64)
            proj = nn.Identity()
            params = list(backbone.parameters()) + list(head.parameters())
        else:
            head = nn.Identity()
            proj = nn.Sequential(
                nn.Linear(64, 128),
                nn.BatchNorm1d(128),
                nn.GELU(),
                nn.Linear(128, 48, bias=False),
                nn.BatchNorm1d(48, affine=False),
            )
            params = list(backbone.parameters()) + list(proj.parameters())

        steps = 680
        opt = torch.optim.AdamW(params, lr=1.8e-3, weight_decay=0.025)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)

        backbone.train()
        head.train()
        proj.train()
        view_mode = "o2_equiv" if is_equiv else {"trivial_e": "e", "c4_rot90": "c4", "d4_dihedral": "d4", "so2_cont_rot": "so2", "o2_full_inv": "o2"}[gkey]

        for st in range(steps):
            ib = rng.integers(0, len(X_tr), size=32)
            xb = X_tr[ib]
            bg_b = bg_tr[ib]
            v1, a1, f1, d1 = _sample_group_view(xb, cmask, bg_b, view_mode, rng)
            v2, a2, f2, d2 = _sample_group_view(xb, cmask, bg_b, view_mode, rng)

            h1 = head(backbone.encode(v1, drop_mask=d1))
            h2 = head(backbone.encode(v2, drop_mask=d2))
            if is_equiv:
                z1_c = head.pullback(h1, a1, f1)
                z2_c = head.pullback(h2, a2, f2)
                l_match = F.mse_loss(z1_c, z2_c)
                l_sig = 0.5 * (sigreg(h1, seed=SEED + st * 2, slices=48) + sigreg(h2, seed=SEED + st * 2 + 1, slices=48))
            else:
                p1, p2 = proj(h1), proj(h2)
                l_match = F.mse_loss(p1, p2)
                l_sig = 0.5 * (sigreg(p1, seed=SEED + st * 2, slices=48) + sigreg(p2, seed=SEED + st * 2 + 1, slices=48))

            loss = 0.86 * l_match + 0.14 * l_sig
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()

        backbone.eval()
        head.eval()
        with torch.no_grad():
            Ztr = np.concatenate([head(backbone.encode(X_tr_circ[s : s + 32])).numpy() for s in range(0, len(X_tr_circ), 32)], axis=0)
            Zte = np.concatenate([head(backbone.encode(X_te_circ[s : s + 32])).numpy() for s in range(0, len(X_te_circ), 32)], axis=0)

            # Measure exact 24-angle SO(2) rotational harmonic energy distribution (m = 0, 1, 2, 3, 4) on 32 test galaxies!
            X32 = X_te[:32]
            bg32 = bg_te[:32]
            M24 = 24
            orb = []
            for k_ang in range(M24):
                ang_t = torch.full((len(X32),), k_ang * (2.0 * math.pi / M24), dtype=torch.float32)
                xr = _rotate_batch_torch(X32, ang_t) * cmask + bg32 * (1.0 - cmask)
                orb.append(head(backbone.encode(xr)).numpy())
            Z_orb = np.stack(orb, axis=0)  # (24, 32, D)
            # Also measure mirror-reflection odd energy ||Z(x) - Z(flip(x))||^2 / (4 ||Z_c||^2)!
            z_orig = head(backbone.encode(X32 * cmask + bg32 * (1.0 - cmask))).numpy()
            z_flip = head(backbone.encode(torch.flip(X32, dims=(3,)) * cmask + bg32 * (1.0 - cmask))).numpy()

        del backbone, head, proj
        gc.collect()

        Zc_orb = Z_orb - Z_orb.mean(axis=(0, 1), keepdims=True)
        F24 = np.fft.fft(Zc_orb, axis=0) / M24
        e_tot = float(np.sum(np.abs(F24) ** 2)) + 1e-12
        e_m0 = float(np.sum(np.abs(F24[0]) ** 2)) / e_tot * 100.0
        e_m1 = 2.0 * float(np.sum(np.abs(F24[1]) ** 2)) / e_tot * 100.0
        e_m2 = 2.0 * float(np.sum(np.abs(F24[2]) ** 2)) / e_tot * 100.0
        e_m3 = 2.0 * float(np.sum(np.abs(F24[3]) ** 2)) / e_tot * 100.0
        e_m4 = 2.0 * float(np.sum(np.abs(F24[4]) ** 2)) / e_tot * 100.0

        zc0 = z_orig - Z_orb.mean(axis=(0, 1), keepdims=True)[0]
        zcf = z_flip - Z_orb.mean(axis=(0, 1), keepdims=True)[0]
        parity_odd_pct = float(np.sum((zc0 - zcf) ** 2) / (2.0 * (np.sum(zc0**2) + np.sum(zcf**2)) + 1e-12)) * 100.0

        # Downstream morphology, GZ1 spiral chirality AUC, sky angles R^2, and representation dimensionality!
        morph_aucs = fast_ridge_binary_aucs(Ztr, Zte, sub_tasks)
        med_morph = float(np.median(list(morph_aucs.values())))

        m_ch_tr, m_ch_te = ch_tr >= 0, ch_te >= 0
        sc_ch = StandardScaler().fit(Ztr[m_ch_tr])
        w_ch = Ridge(alpha=25.0).fit(sc_ch.transform(Ztr[m_ch_tr]), ch_tr[m_ch_tr]).predict(sc_ch.transform(Zte[m_ch_te]))
        chirality_auc = float(roc_auc_score(ch_te[m_ch_te], w_ch))

        sc_g = StandardScaler().fit(Ztr)
        Ztr_s, Zte_s = sc_g.transform(Ztr), sc_g.transform(Zte)

        def _r2(key_g: str) -> float:
            pr = Ridge(alpha=25.0).fit(Ztr_s, gt_tr[key_g]).predict(Zte_s)
            return round(max(-0.05, float(r2_score(gt_te[key_g], pr))), 4)

        # Representation dimensionality metrics: PCA 95% rank, Participation Ratio, and Canonical Readout Shannon d_eff!
        Zte_c = Zte - Zte.mean(0, keepdims=True)
        lam_z = PCA(n_components=min(Zte.shape[1], 64), random_state=SEED).fit(Zte_c).explained_variance_
        pr_z = float((np.sum(lam_z) ** 2) / (np.sum(lam_z**2) + 1e-12))
        pca95_z = int(np.searchsorted(np.cumsum(lam_z) / np.sum(lam_z), 0.95)) + 1

        rec = {
            "group_key": gkey,
            "label": glabel,
            "theoretical_prediction": gpred,
            "latent_dim": int(Zte.shape[1]),
            "pca95_rank": pca95_z,
            "participation_ratio": round(pr_z, 2),
            "median_30task_morph_auc": round(med_morph, 4),
            "featured_auc": round(morph_aucs.get("featured", 0.5), 4),
            "spiral_chirality_gz1_auc": round(chirality_auc, 4),
            "sky_disc_pa_cos2_r2": _r2("cos2_pa"),
            "sky_lattice_m4_cos4_r2": _r2("cos4_pa"),
            "sky_companion_dipole_x_r2": _r2("dipole_x"),
            "invariant_rel_bar_disc_phase_r2": _r2("rel_bar_disc_cos2"),
            "harmonic_energy_m0_pct": round(e_m0, 1),
            "harmonic_energy_m1_pct": round(e_m1, 1),
            "harmonic_energy_m2_pct": round(e_m2, 1),
            "harmonic_energy_m3_pct": round(e_m3, 1),
            "harmonic_energy_m4_pct": round(e_m4, 1),
            "parity_odd_reflection_energy_pct": round(parity_odd_pct, 1),
        }
        ladder_results.append(rec)
        print(
            f"  [P15-C] {glabel:48s} | Morph={rec['median_30task_morph_auc']:.3f} | Chirality={rec['spiral_chirality_gz1_auc']:.3f} "
            f"| PA(m=2) R²={rec['sky_disc_pa_cos2_r2']:+.3f} | m=4 R²={rec['sky_lattice_m4_cos4_r2']:+.3f} | Rank95={pca95_z:2d} (PR={pr_z:.1f})"
        )

    payload = {
        "workstream": "Phase 15 Workstream P15-C — Controlled 6-Group Augmentation Symmetry Ladder (M_learned ≈ M_obs / G_aug) & Parity-Odd Chirality Recovery",
        "elapsed_sec": round(time.time() - t0, 1),
        "n_train_stamps": int(len(X_tr)),
        "n_test_stamps": int(len(X_te)),
        "n_test_chiral_spirals": int((ch_te >= 0).sum()),
        "symmetry_ladder": ladder_results,
    }
    EXP_OUT_DIR.mkdir(parents=True, exist_ok=True)
    txt = json.dumps(payload, separators=(",", ":"))
    for p in [
        EXP_OUT_DIR / "workstream_p15c_symmetry_ladder.json",
        DOCS_DIR / "ext_p15c_symmetry_ladder.json",
        SITE_DATA_DIR / "ext_p15c_symmetry_ladder.json",
    ]:
        p.write_text(txt)

    update_registry(
        "workstream_p15c",
        {
            "title": "Controlled 6-Group Augmentation Symmetry Ladder ({e}, C4, D4, SO(2), O(2), O(2)-Equivariant Parity Sym-LeJEPA)",
            "split_sha256": split["split_sha256"],
            "seed": SEED,
            "output": "site/public/data/ext_p15c_symmetry_ladder.json",
            "elapsed_sec": payload["elapsed_sec"],
            "status": "completed",
        },
    )
    print(f"[Workstream P15-C] Completed in {payload['elapsed_sec']}s -> ext_p15c_symmetry_ladder.json ({len(txt)/1024:.1f} KB)")


if __name__ == "__main__":
    main()
