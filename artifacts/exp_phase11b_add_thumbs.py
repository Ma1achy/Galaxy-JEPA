"""Add top-5 maximally activating (+ pole) and top-5 minimally activating (- pole) real SDSS
galaxy thumbnails for ALL 384 native neurons in c4_lejepa_d4, so Interactive Explorer 12 in
exp_v1_paper.html displays live maximally-activating images for every single neuron!

Strictly CPU-only (safe alongside active MPS training).

Outputs:
  docs/exp_v1/phase11b_neuron_thumbs.json
"""

from __future__ import annotations

import base64
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from astropy.io import fits as astro_fits
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from galaxy_jepa.models.vit import load_frozen_encoder  # noqa: E402

PROBE_DIR = ROOT / "data/probe_v2"
OUT_JSON = ROOT / "docs/exp_v1/phase11b_neuron_thumbs.json"
SEED = 20261218
N_EVAL = 512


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


def main() -> None:
    t0 = time.time()
    z = np.load(ROOT / "runs/exp_v1/phase6_ladder/c4_lejepa_d4/o1_embeddings.npz")
    ids = z["ids"]
    rng = np.random.default_rng(SEED)
    te_sel = np.sort(39997 + rng.choice(len(ids) - 39997, size=5000, replace=False))
    te_ids = ids[te_sel]

    meta = pd.read_csv(PROBE_DIR / "metadata.csv", low_memory=False)
    id_col = "dr7objid" if int(ids[0]) in set(meta["dr7objid"].dropna().astype(int)) else "object_id"
    meta = meta.drop_duplicates(id_col).set_index(id_col)
    te_df_5k = meta.loc[te_ids].copy()

    cfg = yaml.safe_load((ROOT / "configs/pretrain_v2.yaml").read_text())
    norm_mean = np.array(cfg["normalisation"]["mean"], dtype=np.float32).reshape(3, 1, 1)
    norm_std = np.array(cfg["normalisation"]["std"], dtype=np.float32).reshape(3, 1, 1)
    q = float(cfg["q"])
    asinh_q = float(np.arcsinh(q))

    oids_5k = te_df_5k["object_id"].to_numpy() if "object_id" in te_df_5k.columns else te_df_5k.index.to_numpy()
    raw_list, norm_imgs = [], []
    for i in range(len(oids_5k)):
        fp = PROBE_DIR / f"{int(oids_5k[i])}.fits"
        if not fp.exists():
            continue
        with astro_fits.open(fp, memmap=False) as hdul:
            raw = np.asarray(hdul[0].data, dtype=np.float32)
        if raw.shape != (3, 256, 256) or not np.all(np.isfinite(raw)):
            continue
        x = np.arcsinh(q * raw) / asinh_q
        raw_list.append(raw)
        norm_imgs.append(((x - norm_mean) / norm_std).astype(np.float32))
        if len(norm_imgs) >= N_EVAL:
            break

    X_img = torch.from_numpy(np.stack(norm_imgs, axis=0))
    enc = load_frozen_encoder(ROOT / "runs/exp_v1/c4_lejepa_d4/encoder.pt", map_location="cpu")
    enc.eval()

    pooled_l = []
    with torch.no_grad():
        for s in range(0, len(X_img), 32):
            pooled_l.append(enc.encode(X_img[s : s + 32]).cpu().numpy().astype(np.float32))
    P = np.concatenate(pooled_l, axis=0)  # (512, 384)

    # For every neuron j in 0..383, store top-5 +pole and top-5 -pole galaxy indices + z-scores
    Pz = (P - P.mean(axis=0, keepdims=True)) / (P.std(axis=0, keepdims=True) + 1e-6)
    needed_g = set()
    neuron_top = {}
    for j in range(384):
        col = Pz[:, j]
        pos5 = np.argsort(-col)[:5].tolist()
        neg5 = np.argsort(col)[:5].tolist()
        needed_g.update(pos5)
        needed_g.update(neg5)
        neuron_top[str(j)] = {
            "pos": [[int(g), round(float(col[g]), 2)] for g in pos5],
            "neg": [[int(g), round(float(col[g]), 2)] for g in neg5],
        }

    # Encode only the unique referenced galaxy thumbnails as crisp 84x84 WebP base64
    thumbs = {}
    for g in sorted(needed_g):
        rgb = _lupton_rgb(raw_list[g])[48:208, 48:208]  # 160x160 galaxy-centered crop
        u8 = (np.clip(rgb[::-1], 0.0, 1.0) * 255).astype(np.uint8)  # origin="lower" flip
        im = Image.fromarray(u8).resize((84, 84), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="WEBP", quality=82, method=4)
        thumbs[str(g)] = base64.b64encode(buf.getvalue()).decode("ascii")

    OUT_JSON.write_text(json.dumps({"thumbs": thumbs, "neuron_top": neuron_top}, separators=(",", ":")))
    print(
        f"[Phase 11B Thumbs] Encoded {len(thumbs)} unique 84x84 galaxy thumbnails for all 384 neurons -> "
        f"{OUT_JSON} ({OUT_JSON.stat().st_size / 1024:.1f} KB) in {time.time() - t0:.1f}s."
    )


if __name__ == "__main__":
    main()
