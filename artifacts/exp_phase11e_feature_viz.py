"""Phase 11E — Synthetic Maximally Activating Images (Feature Visualisation via Fourier
Gradient Ascent) vs. Real Maximally Activating SDSS Galaxies for Individual Native Neurons
and Pure Concept Directions in True LeJEPA (c4_lejepa_d4).

Strictly CPU-only (safe alongside active MPS training).

Optimises a 2D Fourier-parameterised 3-channel (g, r, i) image with multi-scale frequency
decay (1 / f^alpha), random sub-patch jitter, and gentle total-variation regularisation to
maximise (+ pole) and minimise (- pole) individual native neurons in frozen c4_lejepa_d4.

Outputs:
  assets/exp_v1/fig24_neuron_feature_visualization.png
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from astropy.io import fits as astro_fits

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from galaxy_jepa.models.vit import load_frozen_encoder  # noqa: E402

PROBE_DIR = ROOT / "data/probe_v2"
OUT_FIG = ROOT / "assets/exp_v1/fig24_neuron_feature_visualization.png"
SEED = 20261218


def _lupton_rgb(raw: np.ndarray) -> np.ndarray:
    g, r, i_b = raw[0], raw[1], raw[2]
    g, r, i_b = g - np.median(g), r - np.median(r), i_b - np.median(i_b)
    intensity = np.maximum((i_b + r + g) / 3.0, 0.0)
    scale = float(np.percentile(intensity, 99.4)) + 1e-6
    q = 8.0
    fi = np.arcsinh(q * intensity / scale) / (q * np.maximum(intensity, 1e-8) / scale)
    rgb = np.stack(
        [np.maximum(i_b, 0.0) * fi, np.maximum(r, 0.0) * fi, np.maximum(g, 0.0) * fi * 1.15],
        axis=-1,
    )
    return np.clip(rgb / (float(np.percentile(rgb, 99.85)) + 1e-6), 0.0, 1.0)


def _synth_to_rgb(x_norm: np.ndarray, norm_mean: np.ndarray, norm_std: np.ndarray) -> np.ndarray:
    """Convert normalised (3, 256, 256) asinh tensor to viewable [0, 1] RGB (i, r, g)."""
    x = x_norm * norm_std + norm_mean
    # Map (g, r, i) -> (i, r, g) like Lupton RGB, soft percentile clip
    rgb = np.stack([x[2], x[1], x[0]], axis=-1)
    lo = float(np.percentile(rgb, 2))
    hi = float(np.percentile(rgb, 99.5)) + 1e-6
    return np.clip((rgb - lo) / (hi - lo), 0.0, 1.0)


def _optimise_fourier_image(
    enc: torch.nn.Module,
    target_vec: torch.Tensor,
    sign: float = 1.0,
    steps: int = 42,
    lr: float = 0.08,
    seed: int = 0,
) -> np.ndarray:
    """Synthesise a (3, 256, 256) normalised image maximising sign * (enc(x) . target_vec)
    using 2D Fourier parameterisation (1/f^1.2 spectral prior) + random roll jitter + TV reg."""
    torch.manual_seed(seed)
    H = W = 256
    # Precompute 2D frequency decay scale for rfft2 (H, W//2 + 1)
    fy = torch.fft.fftfreq(H)[:, None]
    fx = torch.fft.rfftfreq(W)[None, :]
    freqs = torch.sqrt(fx**2 + fy**2)
    scale = 1.0 / torch.clamp(freqs, min=1.0 / H) ** 1.15
    scale = scale / scale.mean()

    # Radial soft envelope so synthetic galaxy stays nicely centred like SDSS stamps
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, H), torch.linspace(-1, 1, W), indexing="ij")
    env = torch.exp(-(xx**2 + yy**2) / (2.0 * 0.42**2)).view(1, 1, H, W)

    # Complex Fourier parameters (real + imag)
    spec_re = torch.randn(1, 3, H, W // 2 + 1) * 0.08
    spec_im = torch.randn(1, 3, H, W // 2 + 1) * 0.08
    spec_re.requires_grad_(True)
    spec_im.requires_grad_(True)
    opt = torch.optim.Adam([spec_re, spec_im], lr=lr)

    tv_vec = target_vec.view(1, -1)
    for step in range(steps):
        opt.zero_grad()
        spec = torch.complex(spec_re, spec_im) * scale.view(1, 1, H, W // 2 + 1)
        img = torch.fft.irfft2(spec, s=(H, W), norm="ortho")
        # Gentle centre window + soft tanh range matching pretrain_v2 normalised distribution
        img_c = torch.tanh(img) * 3.0 * (0.25 + 0.75 * env)

        # Random small spatial jitter (+/- 4 px) to suppress ViT 16x16 patch-boundary grid artefacts
        dy = int(torch.randint(-4, 5, (1,)).item())
        dx = int(torch.randint(-4, 5, (1,)).item())
        img_j = torch.roll(img_c, shifts=(dy, dx), dims=(2, 3))

        emb = enc.encode(img_j)  # (1, 384)
        obj = (emb * tv_vec).sum() * sign
        # Total variation + mild L2 regularisation for crisp, non-noisy astronomy structure
        tv = (
            torch.abs(img_c[:, :, 1:, :] - img_c[:, :, :-1, :]).mean()
            + torch.abs(img_c[:, :, :, 1:] - img_c[:, :, :, :-1]).mean()
        )
        loss = -obj + 0.18 * tv + 0.03 * (img_c**2).mean()
        loss.backward()
        opt.step()

    with torch.no_grad():
        spec = torch.complex(spec_re, spec_im) * scale.view(1, 1, H, W // 2 + 1)
        img = torch.fft.irfft2(spec, s=(H, W), norm="ortho")
        img_c = torch.tanh(img) * 3.0 * (0.25 + 0.75 * env)
    return img_c[0].cpu().numpy().astype(np.float32)


def main() -> None:
    t0 = time.time()
    cfg = yaml.safe_load((ROOT / "configs/pretrain_v2.yaml").read_text())
    norm_mean = np.array(cfg["normalisation"]["mean"], dtype=np.float32).reshape(3, 1, 1)
    norm_std = np.array(cfg["normalisation"]["std"], dtype=np.float32).reshape(3, 1, 1)

    enc = load_frozen_encoder(ROOT / "runs/exp_v1/c4_lejepa_d4/encoder.pt", map_location="cpu")
    enc.eval()
    for p in enc.parameters():
        p.requires_grad_(False)

    # Load real neuron top-activating galaxy IDs from Phase 11B thumbnails JSON
    thumbs_data = json.loads((ROOT / "docs/exp_v1/phase11b_neuron_thumbs.json").read_text())
    z = np.load(ROOT / "runs/exp_v1/phase6_ladder/c4_lejepa_d4/o1_embeddings.npz")
    ids = z["ids"]
    rng = np.random.default_rng(SEED)
    te_sel = np.sort(39997 + rng.choice(len(ids) - 39997, size=5000, replace=False))
    te_ids = ids[te_sel]
    meta = pd.read_csv(PROBE_DIR / "metadata.csv", low_memory=False)
    id_col = "dr7objid" if int(ids[0]) in set(meta["dr7objid"].dropna().astype(int)) else "object_id"
    meta = meta.drop_duplicates(id_col).set_index(id_col)
    te_df_5k = meta.loc[te_ids].copy()
    oids_5k = te_df_5k["object_id"].to_numpy() if "object_id" in te_df_5k.columns else te_df_5k.index.to_numpy()

    # Reconstruct exact 512 valid FITS index mapping
    valid_oids = []
    for i in range(len(oids_5k)):
        fp = PROBE_DIR / f"{int(oids_5k[i])}.fits"
        if fp.exists():
            valid_oids.append(int(oids_5k[i]))
        if len(valid_oids) >= 512:
            break

    def _load_real_rgb(gidx: int) -> np.ndarray:
        with astro_fits.open(PROBE_DIR / f"{valid_oids[gidx]}.fits", memmap=False) as hdul:
            raw = np.asarray(hdul[0].data, dtype=np.float32)
        return _lupton_rgb(raw)[48:208, 48:208]

    # 5 standout native neurons from Phase 11B
    targets = [
        (45, "Neuron #45", "+ Edge-On Disc (0.927)", "− Bright Face-On Spiral (0.921)"),
        (317, "Neuron #317", "+ Featured / Disc (0.925)", "− Smooth Elliptical (0.920)"),
        (185, "Neuron #185", "+ Smooth Elliptical (0.926)", "− Featured / Disc (0.930)"),
        (242, "Neuron #242", "+ Large Extended (0.983)", "− Compact Core (0.983)"),
        (367, "Neuron #367", "+ Round Bulge (0.829)", "− Thin No-Bulge (0.901)"),
    ]

    fig = plt.figure(figsize=(15.2, 11.4), dpi=165)
    gs = fig.add_gridspec(len(targets), 7, width_ratios=[1.35, 1.05, 1, 1, 1.05, 1, 1], hspace=0.22, wspace=0.06)

    for ri, (nid, nlbl, pos_lbl, neg_lbl) in enumerate(targets):
        print(f"  Optimising synthetic + and - feature visualisations for {nlbl}...")
        vec = torch.zeros(384, dtype=torch.float32)
        vec[nid] = 1.0
        synth_pos = _optimise_fourier_image(enc, vec, sign=+1.0, steps=38, seed=100 + nid)
        synth_neg = _optimise_fourier_image(enc, vec, sign=-1.0, steps=38, seed=200 + nid)

        nt = thumbs_data["neuron_top"][str(nid)]

        # Col 0: Label card
        ax0 = fig.add_subplot(gs[ri, 0])
        ax0.axis("off")
        ax0.text(
            0.02, 0.5,
            f"{nlbl}\n\n{pos_lbl}\n\n{neg_lbl}",
            va="center", ha="left", fontsize=8.0, fontweight="bold",
            bbox={"boxstyle": "round,pad=0.45", "facecolor": "#f4f7fa", "edgecolor": "#005b96", "lw": 1.1},
        )

        # Col 1: Synthetic +Pole dream
        ax = fig.add_subplot(gs[ri, 1])
        ax.imshow(_synth_to_rgb(synth_pos, norm_mean, norm_std)[48:208, 48:208], origin="lower")
        for sp in ax.spines.values():
            sp.set_edgecolor("#005b96")
            sp.set_linewidth(2.2)
        if ri == 0:
            ax.set_title("Generated +Pole\n(Feature Viz)", fontsize=8.4, fontweight="bold", color="#005b96")
        ax.set_xticks([])
        ax.set_yticks([])

        # Col 2-3: Real +Pole #1, #2
        for ki in range(2):
            ax = fig.add_subplot(gs[ri, 2 + ki])
            ax.imshow(_load_real_rgb(nt["pos"][ki][0]), origin="lower")
            if ri == 0:
                ax.set_title(f"Real +Pole #{ki+1}", fontsize=8.2, fontweight="bold", color="#005b96")
            ax.set_xticks([])
            ax.set_yticks([])

        # Col 4: Synthetic -Pole dream
        ax = fig.add_subplot(gs[ri, 4])
        ax.imshow(_synth_to_rgb(synth_neg, norm_mean, norm_std)[48:208, 48:208], origin="lower")
        for sp in ax.spines.values():
            sp.set_edgecolor("#b83227")
            sp.set_linewidth(2.2)
        if ri == 0:
            ax.set_title("Generated −Pole\n(Feature Viz)", fontsize=8.4, fontweight="bold", color="#b83227")
        ax.set_xticks([])
        ax.set_yticks([])

        # Col 5-6: Real -Pole #1, #2
        for ki in range(2):
            ax = fig.add_subplot(gs[ri, 5 + ki])
            ax.imshow(_load_real_rgb(nt["neg"][ki][0]), origin="lower")
            if ri == 0:
                ax.set_title(f"Real −Pole #{ki+1}", fontsize=8.2, fontweight="bold", color="#b83227")
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle(
        "Phase 11E: Synthetic Maximally Activating Images (Fourier Feature Visualisation) vs. Real SDSS Galaxies",
        fontsize=12.2,
        fontweight="bold",
        y=0.985,
    )
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, bbox_inches="tight")
    plt.close(fig)
    print(f"[Phase 11E] Saved {OUT_FIG} ({OUT_FIG.stat().st_size // 1024} KB) in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
