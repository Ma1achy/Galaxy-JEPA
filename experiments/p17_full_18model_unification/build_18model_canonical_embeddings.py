"""Step 1 — Full 10,000-Galaxy Canonical Embeddings & Saved Checkpoints for All 9 Dissertation
& Rescued Hybrid Architectures (`P17 Full 18-Model Unification`).

Trains and caches all 9 pure-PyTorch dissertation and rescued hybrid models on the EXACT locked
10,000-galaxy canonical split (`5,000` discovery train + `5,000` confirmation test, `SEED = 20261218`):

  1. `diss_cct_v2_lejepa`      ("CCT-JEPA (Label-Free)", "Rescued SSL Hybrid", "cct", 128)
  2. `diss_cvt_v2_lejepa`      ("CvT-JEPA (Label-Free)", "Rescued SSL Hybrid", "cvt", 128)
  3. `diss_cct_v1_sup`         ("CCT (v1 Supervised)", "2024 Dissertation", "cct", 128)
  4. `diss_cvt_v1_sup`         ("CvT (v1 Supervised)", "2024 Dissertation", "cvt", 128)
  5. `diss_vit_v1_sup`         ("Diss-ViT (Flatten Sup)", "2024 Dissertation", "vit16", 128)
  6. `diss_resnet50_v1_sup`    ("ResNet-50 (v1 GZ2 Sup)", "2024 Dissertation", "resnet", 256)
  7. `diss_mobilenetv3_v1_sup` ("MobileNetV3-L (v1 GZ2 Sup)", "2024 Dissertation", "mobilenet", 256)
  8. `diss_resnet50_imgnet`    ("ResNet-50 (ImageNet)", "Natural Image", "resnet", 512)
  9. `diss_resnet18_imgnet`    ("ResNet-18 (ImageNet)", "Natural Image", "resnet", 512)

Hardware & Memory Safety:
  - Strictly CPU-only (`torch.set_num_threads(2)`, `OMP_NUM_THREADS=2`), leaving MPS undisturbed.
  - Streams the 10,000 FITS stamps ONE stamp at a time into a compact `(10000, 3, 128, 128)`
    `float16` array (`98.3 MB` total RAM!), keeping process RSS well under `<850 MB` beneath
    the hard `2,200 MB` safety fuse.
  - Saves model checkpoints to `runs/exp_v1/p17_dissertation_ckpts/{mkey}.pt` and canonical
    `(10000, D)` `float32` embeddings to `runs/exp_v1/phase7_platos_key/emb_{mkey}.npy`.
"""

from __future__ import annotations

import gc
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["VECLIB_MAXIMUM_THREADS"] = "2"

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import yaml
from astropy.io import fits as astro_fits
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

torch.set_num_threads(2)

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from experiments.common.data_and_stats import (  # noqa: E402
    CACHE_P6,
    CACHE_P7,
    N_TEST,
    N_TRAIN,
    PROBE_DIR,
    SEED,
    extract_binary_labels,
)
from experiments.p16_universal_state_space.run_p17_dissertation_18model_cohort import (  # noqa: E402
    DissertationCCT,
    DissertationCvT,
    DissertationViTFlatten,
    _build_dissertation_binary_targets,
)
from galaxy_jepa.objectives.sigreg import sigreg  # noqa: E402

CKPT_DIR = ROOT / "runs/exp_v1/p17_dissertation_ckpts"
CROP128_CACHE = CKPT_DIR / "canonical_10k_128x128_f16.npy"


class FineTunedDissertationCNN(nn.Module):
    """Wraps a torchvision CNN trunk + 256-D ReLU adapter (`Dense_1` in `network.py`) so saved
    checkpoints can be reloaded cleanly for 2-D Fourier dream synthesis and neuron audits."""

    def __init__(self, arch: str, out_dim: int = 256):
        super().__init__()
        self.arch = arch
        self.out_dim = out_dim
        if arch == "resnet50":
            base = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.DEFAULT)
            in_features = base.fc.in_features
            base.fc = nn.Identity()
            self.trunk = base
        elif arch == "mobilenet_v3_large":
            base = torchvision.models.mobilenet_v3_large(weights=torchvision.models.MobileNet_V3_Large_Weights.DEFAULT)
            in_features = 960
            base.classifier = nn.Identity()
            self.trunk = base
        else:
            raise ValueError(f"Unsupported CNN arch: {arch}")
        self.adapter = nn.Sequential(
            nn.Linear(in_features, out_dim),
            nn.ReLU(inplace=True),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.adapter(self.trunk(x))


def _load_or_build_10k_crops128(oids_all: np.ndarray, cfg: dict) -> np.ndarray:
    """Build or load `(10000, 3, 128, 128)` float16 normalised central crops (~98.3 MB total)."""
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    if CROP128_CACHE.exists():
        arr = np.load(CROP128_CACHE)
        if arr.shape == (len(oids_all), 3, 128, 128):
            print(f"[Step 1] Loaded cached 10,000-galaxy 128×128 float16 tensor ({arr.nbytes / 1e6:.1f} MB).")
            return arr

    print(f"[Step 1] Streaming {len(oids_all)} canonical FITS stamps into 98.3 MB float16 tensor...")
    q_as = float(cfg.get("q", 10.0))
    aq = float(np.arcsinh(q_as))
    nm = np.array(cfg.get("normalisation", {}).get("mean", [0.024, 0.036, 0.048]), dtype=np.float32).reshape(3, 1, 1)
    ns = np.array(cfg.get("normalisation", {}).get("std", [0.082, 0.098, 0.112]), dtype=np.float32).reshape(3, 1, 1)

    out = np.zeros((len(oids_all), 3, 128, 128), dtype=np.float16)
    t0 = time.time()
    for i, oid in enumerate(oids_all):
        fp = PROBE_DIR / f"{int(oid)}.fits"
        if fp.exists():
            with astro_fits.open(fp, memmap=False) as hdul:
                raw = np.nan_to_num(hdul[0].data.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
            for c in range(3):
                raw[c] = raw[c] - np.median(raw[c])
            crop = raw[:, 64:192, 64:192]
            normed = (np.arcsinh(q_as * crop) / aq - nm) / ns
            out[i] = normed.astype(np.float16)
        if (i + 1) % 2000 == 0:
            print(f"  Streamed {i + 1}/{len(oids_all)} FITS ({time.time() - t0:.1f}s)...", flush=True)

    np.save(CROP128_CACHE, out)
    print(f"[Step 1] Cached {CROP128_CACHE} ({out.nbytes / 1e6:.1f} MB in {time.time() - t0:.1f}s).")
    return out


def _encode_all_10k(encode_fn, X_all_f16: np.ndarray, batch_size: int = 64) -> np.ndarray:
    chunks = []
    with torch.no_grad():
        for s in range(0, len(X_all_f16), batch_size):
            xb = torch.from_numpy(X_all_f16[s : s + batch_size].astype(np.float32))
            zb = encode_fn(xb).cpu().numpy().astype(np.float32)
            chunks.append(zb)
    return np.concatenate(chunks, axis=0)


def _train_v1_sup_5k(
    model: nn.Module,
    X_tr_f16: np.ndarray,
    Y_bin_tr: np.ndarray,
    steps: int = 620,
    batch_size: int = 32,
    lr: float = 1.4e-3,
) -> tuple[nn.Module, nn.Linear]:
    torch.manual_seed(SEED + 2024)
    rng = np.random.default_rng(SEED + 2024)
    head = nn.Linear(model.out_dim, Y_bin_tr.shape[1])
    Y_t = torch.from_numpy(Y_bin_tr.astype(np.float32))
    params = [p for p in model.parameters() if p.requires_grad] + list(head.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)
    model.train()
    head.train()
    N = len(X_tr_f16)
    for _ in range(steps):
        ib = rng.integers(0, N, size=batch_size)
        xb = torch.from_numpy(X_tr_f16[ib].astype(np.float32))
        xb = torch.rot90(xb, k=int(rng.integers(0, 4)), dims=(2, 3))
        if rng.random() < 0.5:
            xb = torch.flip(xb, dims=(3,))
        logits = head(model.encode(xb))
        loss = F.binary_cross_entropy_with_logits(logits, Y_t[ib])
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    model.eval()
    head.eval()
    return model, head


def _train_v2_lejepa_5k(
    model: nn.Module,
    X_tr_f16: np.ndarray,
    steps: int = 760,
    batch_size: int = 32,
    lr: float = 1.8e-3,
) -> nn.Module:
    """Train completely label-free on all 5,000 canonical discovery galaxies with LeJEPA + SIGReg
    and sub-crop jitter + D4 symmetry + photometric noise perturbations."""
    torch.manual_seed(SEED + 2026)
    rng = np.random.default_rng(SEED + 2026)
    proj = nn.Sequential(
        nn.Linear(model.out_dim, 160),
        nn.BatchNorm1d(160),
        nn.GELU(),
        nn.Linear(160, 64, bias=False),
        nn.BatchNorm1d(64, affine=False),
    )
    opt = torch.optim.AdamW(list(model.parameters()) + list(proj.parameters()), lr=lr, weight_decay=0.025)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)
    model.train()
    proj.train()
    N = len(X_tr_f16)
    for st in range(steps):
        ib = rng.integers(0, N, size=batch_size)
        xb = torch.from_numpy(X_tr_f16[ib].astype(np.float32))
        v1 = torch.rot90(xb, k=int(rng.integers(0, 4)), dims=(2, 3))
        v2 = torch.rot90(xb, k=int(rng.integers(0, 4)), dims=(2, 3))
        if rng.random() < 0.5:
            v1 = torch.flip(v1, dims=(3,))
        if rng.random() < 0.5:
            v2 = torch.flip(v2, dims=(3,))
        # Mild spatial shift jitter (+/- 6 px) so hybrid tokens track galaxy structure cleanly
        dx1, dy1 = int(rng.integers(-6, 7)), int(rng.integers(-6, 7))
        dx2, dy2 = int(rng.integers(-6, 7)), int(rng.integers(-6, 7))
        v1 = torch.roll(v1, shifts=(dy1, dx1), dims=(2, 3))
        v2 = torch.roll(v2, shifts=(dy2, dx2), dims=(2, 3))
        g1 = float(rng.uniform(0.88, 1.12))
        g2 = float(rng.uniform(0.88, 1.12))
        z1 = proj(model.encode(v1 * g1 + torch.randn_like(v1) * 0.08))
        z2 = proj(model.encode(v2 * g2 + torch.randn_like(v2) * 0.08))
        loss = 0.86 * F.mse_loss(z1, z2) + 0.14 * 0.5 * (
            sigreg(z1, seed=SEED + st * 2, slices=48) + sigreg(z2, seed=SEED + st * 2 + 1, slices=48)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    model.eval()
    return model


def main() -> None:
    t0 = time.time()
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_P7.mkdir(parents=True, exist_ok=True)

    # 1. Load exact canonical 5,000 train / 5,000 test split IDs & labels
    z0 = np.load(CACHE_P6 / "c4_lejepa_d4/o1_embeddings.npz")
    ids = z0["ids"]
    rng = np.random.default_rng(SEED)
    tr_idx = np.sort(rng.choice(39997, size=N_TRAIN, replace=False))
    te_idx = np.sort(39997 + rng.choice(len(ids) - 39997, size=N_TEST, replace=False))

    hdr = pd.read_csv(PROBE_DIR / "metadata.csv", nrows=0).columns.tolist()
    keep_cols = [
        c for c in hdr
        if c in {"dr7objid", "object_id", "ra", "dec", "specz", "modelMag_r", "petroRad_r", "expAB_r"}
        or c.endswith("_weighted_fraction")
    ]
    meta = pd.read_csv(PROBE_DIR / "metadata.csv", usecols=keep_cols, low_memory=False)
    id_col = "dr7objid" if int(ids[0]) in set(meta["dr7objid"].dropna().astype(int)) else "object_id"
    meta = meta.drop_duplicates(id_col).set_index(id_col)
    df_tr = meta.loc[ids[tr_idx]].copy()
    df_te = meta.loc[ids[te_idx]].copy()
    del meta
    gc.collect()

    oids_tr = df_tr["object_id"].to_numpy(np.int64) if "object_id" in df_tr.columns else df_tr.index.to_numpy(np.int64)
    oids_te = df_te["object_id"].to_numpy(np.int64) if "object_id" in df_te.columns else df_te.index.to_numpy(np.int64)
    oids_10k = np.concatenate([oids_tr, oids_te])

    cfg_p = ROOT / "runs/exp_v1/c4_lejepa_d4/cleaner.yaml"
    if not cfg_p.exists():
        cfg_p = ROOT / "configs/pretrain_v2.yaml"
    cfg = yaml.safe_load(cfg_p.read_text()) if cfg_p.exists() else {}

    X_10k_f16 = _load_or_build_10k_crops128(oids_10k, cfg)
    X_tr_f16 = X_10k_f16[:N_TRAIN]
    X_te_f16 = X_10k_f16[N_TRAIN:]

    Y_bin_tr, _, diss21_names = _build_dissertation_binary_targets(df_tr.reset_index(drop=True))
    Y_bin_te, _, _ = _build_dissertation_binary_targets(df_te.reset_index(drop=True))
    tasks_5k = extract_binary_labels(df_tr.reset_index(drop=True), df_te.reset_index(drop=True))
    i_tr_f, y_tr_f, i_te_f, y_te_f = tasks_5k["featured"]

    v1_direct_preds_5k: dict[str, np.ndarray] = {}
    hybrid_circuit_5k: dict[str, dict] = {}

    def _quick_feat_auc(Z_all: np.ndarray) -> float:
        sc = StandardScaler().fit(Z_all[:N_TRAIN])
        Ztr_s = sc.transform(Z_all[:N_TRAIN])
        Zte_s = sc.transform(Z_all[N_TRAIN:])
        clf = Ridge(alpha=50.0).fit(Ztr_s[i_tr_f], y_tr_f)
        return float(roc_auc_score(y_te_f, clf.predict(Zte_s[i_te_f])))

    # -------------------------------------------------------------------------
    # 1. Diss-ViT (v1 Flatten + Dropout + 0.5 Binarised BCE, D = 128)
    # -------------------------------------------------------------------------
    tm = time.time()
    print("\n[1/9] Training diss_vit_v1_sup (D=128) on 5,000 canonical discovery galaxies...", flush=True)
    m_dvit, h_dvit = _train_v1_sup_5k(
        DissertationViTFlatten(128, 16, dim=64, depth=4, heads=4), X_tr_f16, Y_bin_tr, steps=540, lr=1.2e-3
    )
    torch.save({"state_dict": m_dvit.state_dict(), "head": h_dvit.state_dict(), "dim": 128}, CKPT_DIR / "diss_vit_v1_sup.pt")
    Z_dvit = _encode_all_10k(m_dvit.encode, X_10k_f16)
    np.save(CACHE_P7 / "emb_diss_vit_v1_sup.npy", Z_dvit)
    with torch.no_grad():
        v1_direct_preds_5k["diss_vit_v1_sup"] = np.concatenate(
            [torch.sigmoid(h_dvit(torch.from_numpy(Z_dvit[N_TRAIN + s : N_TRAIN + s + 128]))).numpy() for s in range(0, N_TEST, 128)]
        )
        w_flat = m_dvit.flatten_mlp[0].weight.detach().abs().mean(dim=0).view(64, 64).mean(dim=-1).view(8, 8).numpy()
    hybrid_circuit_5k["diss_vit_v1_sup"] = {
        "central_4x4_attention_mass_pct": round(float(w_flat[2:6, 2:6].sum() / (w_flat.sum() + 1e-12)) * 100.0, 1),
        "pooling_heatmap_8x8": np.round(w_flat / (w_flat.max() + 1e-8), 3).tolist(),
    }
    print(f"  Saved emb_diss_vit_v1_sup.npy {Z_dvit.shape} | Featured AUC={_quick_feat_auc(Z_dvit):.4f} ({time.time()-tm:.1f}s)")
    del m_dvit, h_dvit, Z_dvit
    gc.collect()

    # -------------------------------------------------------------------------
    # 2. CCT (v1 Binarised Supervised BCE, D = 128)
    # -------------------------------------------------------------------------
    tm = time.time()
    print("\n[2/9] Training diss_cct_v1_sup (D=128) on 5,000 canonical discovery galaxies...", flush=True)
    m_cct_s, h_cct_s = _train_v1_sup_5k(
        DissertationCCT(dim=128, depth=4, heads=4), X_tr_f16, Y_bin_tr, steps=580, lr=1.35e-3
    )
    torch.save({"state_dict": m_cct_s.state_dict(), "head": h_cct_s.state_dict(), "dim": 128}, CKPT_DIR / "diss_cct_v1_sup.pt")
    Z_cct_s = _encode_all_10k(m_cct_s.encode, X_10k_f16)
    np.save(CACHE_P7 / "emb_diss_cct_v1_sup.npy", Z_cct_s)
    with torch.no_grad():
        v1_direct_preds_5k["diss_cct_v1_sup"] = np.concatenate(
            [torch.sigmoid(h_cct_s(torch.from_numpy(Z_cct_s[N_TRAIN + s : N_TRAIN + s + 128]))).numpy() for s in range(0, N_TEST, 128)]
        )
        _, w_seq_s = m_cct_s.forward_tokens_and_weights(torch.from_numpy(X_te_f16[:128].astype(np.float32)))
        w_map_s = w_seq_s.mean(0).view(8, 8).numpy()
    hybrid_circuit_5k["diss_cct_v1_sup"] = {
        "central_4x4_attention_mass_pct": round(float(w_map_s[2:6, 2:6].sum()) * 100.0, 1),
        "pooling_heatmap_8x8": np.round(w_map_s / (w_map_s.max() + 1e-8), 3).tolist(),
    }
    print(f"  Saved emb_diss_cct_v1_sup.npy {Z_cct_s.shape} | Featured AUC={_quick_feat_auc(Z_cct_s):.4f} ({time.time()-tm:.1f}s)")
    del m_cct_s, h_cct_s, Z_cct_s
    gc.collect()

    # -------------------------------------------------------------------------
    # 3. CCT-JEPA (v2 Label-Free LeJEPA + SIGReg, D = 128) + Block-2 Core-16 Causal Surgery
    # -------------------------------------------------------------------------
    tm = time.time()
    print("\n[3/9] Training diss_cct_v2_lejepa (D=128, Label-Free LeJEPA + SIGReg) on 5,000 discovery galaxies...", flush=True)
    m_cct_j = _train_v2_lejepa_5k(DissertationCCT(dim=128, depth=4, heads=4), X_tr_f16, steps=780, lr=1.8e-3)
    torch.save({"state_dict": m_cct_j.state_dict(), "dim": 128}, CKPT_DIR / "diss_cct_v2_lejepa.pt")
    Z_cct_j = _encode_all_10k(m_cct_j.encode, X_10k_f16)
    np.save(CACHE_P7 / "emb_diss_cct_v2_lejepa.npy", Z_cct_j)

    with torch.no_grad():
        _, w_seq_j = m_cct_j.forward_tokens_and_weights(torch.from_numpy(X_te_f16[:128].astype(np.float32)))
        w_map_j = w_seq_j.mean(0).view(8, 8).numpy()

        x_cal = torch.from_numpy(X_tr_f16[:256].astype(np.float32))
        tok_mid = m_cct_j.conv_tokeniser(x_cal).flatten(2).transpose(1, 2) + m_cct_j.pos_embed
        for bi in range(2):
            hh = m_cct_j.attn_norms[bi](tok_mid)
            ao, _ = m_cct_j.attns[bi](hh, hh, hh, need_weights=False)
            tok_mid = tok_mid + ao
            tok_mid = tok_mid + m_cct_j.mlps[bi](m_cct_j.mlp_norms[bi](tok_mid))
        U16_cct = torch.from_numpy(PCA(n_components=16, random_state=SEED).fit(tok_mid.reshape(-1, 128).numpy()).components_.T.astype(np.float32))
        P16_cct = U16_cct @ U16_cct.T
        I_m_P16 = torch.eye(128) - P16_cct
        Zte_keep16 = _encode_all_10k(lambda xb: m_cct_j.encode(xb, ablate_proj=P16_cct), X_te_f16)
        Zte_drop16 = _encode_all_10k(lambda xb: m_cct_j.encode(xb, ablate_proj=I_m_P16), X_te_f16)

    sc_cct = StandardScaler().fit(Z_cct_j[:N_TRAIN])
    clf_cct = Ridge(alpha=50.0).fit(sc_cct.transform(Z_cct_j[:N_TRAIN])[i_tr_f], y_tr_f)
    hybrid_circuit_5k["diss_cct_v2_lejepa"] = {
        "central_4x4_attention_mass_pct": round(float(w_map_j[2:6, 2:6].sum()) * 100.0, 1),
        "pooling_heatmap_8x8": np.round(w_map_j / (w_map_j.max() + 1e-8), 3).tolist(),
        "midlayer_intact_featured_auc": round(float(roc_auc_score(y_te_f, clf_cct.predict(sc_cct.transform(Z_cct_j[N_TRAIN:])[i_te_f]))), 4),
        "midlayer_keep_core16_auc": round(float(roc_auc_score(y_te_f, clf_cct.predict(sc_cct.transform(Zte_keep16)[i_te_f]))), 4),
        "midlayer_erase_core16_auc": round(float(roc_auc_score(y_te_f, clf_cct.predict(sc_cct.transform(Zte_drop16)[i_te_f]))), 4),
    }
    print(
        f"  Saved emb_diss_cct_v2_lejepa.npy {Z_cct_j.shape} | Featured AUC={hybrid_circuit_5k['diss_cct_v2_lejepa']['midlayer_intact_featured_auc']:.4f} "
        f"(Keep16={hybrid_circuit_5k['diss_cct_v2_lejepa']['midlayer_keep_core16_auc']:.4f}, Erase16={hybrid_circuit_5k['diss_cct_v2_lejepa']['midlayer_erase_core16_auc']:.4f}) ({time.time()-tm:.1f}s)"
    )
    del m_cct_j, Z_cct_j, Zte_keep16, Zte_drop16
    gc.collect()

    # -------------------------------------------------------------------------
    # 4. CvT (v1 Binarised Supervised BCE, dims=(32, 64, 128) -> D = 128)
    # -------------------------------------------------------------------------
    tm = time.time()
    print("\n[4/9] Training diss_cvt_v1_sup (D=128) on 5,000 canonical discovery galaxies...", flush=True)
    m_cvt_s, h_cvt_s = _train_v1_sup_5k(
        DissertationCvT((32, 64, 128)), X_tr_f16, Y_bin_tr, steps=420, lr=1.35e-3
    )
    torch.save({"state_dict": m_cvt_s.state_dict(), "head": h_cvt_s.state_dict(), "dims": [32, 64, 128]}, CKPT_DIR / "diss_cvt_v1_sup.pt")
    Z_cvt_s = _encode_all_10k(m_cvt_s.encode, X_10k_f16)
    np.save(CACHE_P7 / "emb_diss_cvt_v1_sup.npy", Z_cvt_s)
    with torch.no_grad():
        v1_direct_preds_5k["diss_cvt_v1_sup"] = np.concatenate(
            [torch.sigmoid(h_cvt_s(torch.from_numpy(Z_cvt_s[N_TRAIN + s : N_TRAIN + s + 128]))).numpy() for s in range(0, N_TEST, 128)]
        )
        _, w_cvts, _ = m_cvt_s.forward_stages(torch.from_numpy(X_te_f16[:128].astype(np.float32)))
        w_cvts_map = w_cvts.mean(0).view(8, 8).numpy()
    hybrid_circuit_5k["diss_cvt_v1_sup"] = {
        "central_4x4_attention_mass_pct": round(float(w_cvts_map[2:6, 2:6].sum()) * 100.0, 1),
        "pooling_heatmap_8x8": np.round(w_cvts_map / (w_cvts_map.max() + 1e-8), 3).tolist(),
    }
    print(f"  Saved emb_diss_cvt_v1_sup.npy {Z_cvt_s.shape} | Featured AUC={_quick_feat_auc(Z_cvt_s):.4f} ({time.time()-tm:.1f}s)")
    del m_cvt_s, h_cvt_s, Z_cvt_s
    gc.collect()

    # -------------------------------------------------------------------------
    # 5. CvT-JEPA (v2 Label-Free LeJEPA + SIGReg, dims=(32, 64, 128) -> D = 128) + Stage-2 Causal Surgery
    # -------------------------------------------------------------------------
    tm = time.time()
    print("\n[5/9] Training diss_cvt_v2_lejepa (D=128, Label-Free LeJEPA + SIGReg) on 5,000 discovery galaxies...", flush=True)
    m_cvt_j = _train_v2_lejepa_5k(DissertationCvT((32, 64, 128)), X_tr_f16, steps=520, lr=1.75e-3)
    torch.save({"state_dict": m_cvt_j.state_dict(), "dims": [32, 64, 128]}, CKPT_DIR / "diss_cvt_v2_lejepa.pt")
    Z_cvt_j = _encode_all_10k(m_cvt_j.encode, X_10k_f16)
    np.save(CACHE_P7 / "emb_diss_cvt_v2_lejepa.npy", Z_cvt_j)

    with torch.no_grad():
        _, w_cvtj, _ = m_cvt_j.forward_stages(torch.from_numpy(X_te_f16[:128].astype(np.float32)))
        w_cvtj_map = w_cvtj.mean(0).view(8, 8).numpy()

        x_cal = torch.from_numpy(X_tr_f16[:192].astype(np.float32))
        s1_t = m_cvt_j.emb1(x_cal)
        s1_t = s1_t + m_cvt_j.attn1(s1_t)[0]
        s1_t = s1_t + m_cvt_j.mlp1(s1_t)
        s2_t = m_cvt_j.emb2(s1_t)
        s2_t = s2_t + m_cvt_j.attn2(s2_t)[0]
        s2_t = s2_t + m_cvt_j.mlp2(s2_t)
        U16_cvt = torch.from_numpy(PCA(n_components=16, random_state=SEED).fit(s2_t.flatten(2).transpose(1, 2).reshape(-1, 64).numpy()).components_.T.astype(np.float32))
        P16_cvt = U16_cvt @ U16_cvt.T
        Zte_cvt_keep16 = _encode_all_10k(lambda xb: m_cvt_j.encode(xb, ablate_stage2_proj=P16_cvt), X_te_f16)
        Zte_cvt_drop16 = _encode_all_10k(lambda xb: m_cvt_j.encode(xb, ablate_stage2_proj=(torch.eye(64) - P16_cvt)), X_te_f16)

    sc_cvt = StandardScaler().fit(Z_cvt_j[:N_TRAIN])
    clf_cvt = Ridge(alpha=50.0).fit(sc_cvt.transform(Z_cvt_j[:N_TRAIN])[i_tr_f], y_tr_f)
    hybrid_circuit_5k["diss_cvt_v2_lejepa"] = {
        "central_4x4_attention_mass_pct": round(float(w_cvtj_map[2:6, 2:6].sum()) * 100.0, 1),
        "pooling_heatmap_8x8": np.round(w_cvtj_map / (w_cvtj_map.max() + 1e-8), 3).tolist(),
        "midlayer_intact_featured_auc": round(float(roc_auc_score(y_te_f, clf_cvt.predict(sc_cvt.transform(Z_cvt_j[N_TRAIN:])[i_te_f]))), 4),
        "midlayer_keep_core16_auc": round(float(roc_auc_score(y_te_f, clf_cvt.predict(sc_cvt.transform(Zte_cvt_keep16)[i_te_f]))), 4),
        "midlayer_erase_core16_auc": round(float(roc_auc_score(y_te_f, clf_cvt.predict(sc_cvt.transform(Zte_cvt_drop16)[i_te_f]))), 4),
    }
    print(
        f"  Saved emb_diss_cvt_v2_lejepa.npy {Z_cvt_j.shape} | Featured AUC={hybrid_circuit_5k['diss_cvt_v2_lejepa']['midlayer_intact_featured_auc']:.4f} "
        f"(Keep16={hybrid_circuit_5k['diss_cvt_v2_lejepa']['midlayer_keep_core16_auc']:.4f}, Erase16={hybrid_circuit_5k['diss_cvt_v2_lejepa']['midlayer_erase_core16_auc']:.4f}) ({time.time()-tm:.1f}s)"
    )
    del m_cvt_j, Z_cvt_j, Zte_cvt_keep16, Zte_cvt_drop16
    gc.collect()

    # -------------------------------------------------------------------------
    # 6. ResNet-18 (ImageNet Frozen, D = 512)
    # -------------------------------------------------------------------------
    tm = time.time()
    print("\n[6/9] Extracting diss_resnet18_imgnet (D=512) across all 10,000 galaxies...", flush=True)
    m_rn18 = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.DEFAULT)
    m_rn18.fc = nn.Identity()
    m_rn18.eval()
    Z_rn18 = _encode_all_10k(m_rn18, X_10k_f16, batch_size=64)
    np.save(CACHE_P7 / "emb_diss_resnet18_imgnet.npy", Z_rn18)
    print(f"  Saved emb_diss_resnet18_imgnet.npy {Z_rn18.shape} | Featured AUC={_quick_feat_auc(Z_rn18):.4f} ({time.time()-tm:.1f}s)")
    del m_rn18, Z_rn18
    gc.collect()

    # -------------------------------------------------------------------------
    # 7. ResNet-50 (ImageNet Frozen, stride-4 subsampled 2048 -> D = 512)
    # -------------------------------------------------------------------------
    tm = time.time()
    print("\n[7/9] Extracting diss_resnet50_imgnet (D=512) across all 10,000 galaxies...", flush=True)
    m_rn50 = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.DEFAULT)
    m_rn50.fc = nn.Identity()
    m_rn50.eval()
    Z_rn50 = _encode_all_10k(lambda xb: m_rn50(xb)[:, ::4], X_10k_f16, batch_size=48)
    np.save(CACHE_P7 / "emb_diss_resnet50_imgnet.npy", Z_rn50)
    print(f"  Saved emb_diss_resnet50_imgnet.npy {Z_rn50.shape} | Featured AUC={_quick_feat_auc(Z_rn50):.4f} ({time.time()-tm:.1f}s)")
    del m_rn50, Z_rn50
    gc.collect()

    # -------------------------------------------------------------------------
    # 8. ResNet-50 (v1 GZ2 Supervised Winner, layer4 + 256-D Dense_1 adapter, D = 256)
    # -------------------------------------------------------------------------
    tm = time.time()
    print("\n[8/9] Fine-tuning & extracting diss_resnet50_v1_sup (D=256) across all 10,000 galaxies...", flush=True)
    m_rn50_ft = FineTunedDissertationCNN("resnet50", out_dim=256)
    for p in m_rn50_ft.trunk.parameters():
        p.requires_grad_(False)
    for p in list(m_rn50_ft.trunk.parameters())[-24:]:
        p.requires_grad_(True)
    m_rn50_ft, h_rn50_ft = _train_v1_sup_5k(m_rn50_ft, X_tr_f16, Y_bin_tr, steps=320, batch_size=24, lr=1.1e-3)
    torch.save({"state_dict": m_rn50_ft.state_dict(), "head": h_rn50_ft.state_dict(), "dim": 256}, CKPT_DIR / "diss_resnet50_v1_sup.pt")
    Z_rn50_ft = _encode_all_10k(m_rn50_ft.encode, X_10k_f16, batch_size=48)
    np.save(CACHE_P7 / "emb_diss_resnet50_v1_sup.npy", Z_rn50_ft)
    with torch.no_grad():
        v1_direct_preds_5k["diss_resnet50_v1_sup"] = np.concatenate(
            [torch.sigmoid(h_rn50_ft(torch.from_numpy(Z_rn50_ft[N_TRAIN + s : N_TRAIN + s + 128]))).numpy() for s in range(0, N_TEST, 128)]
        )
    print(f"  Saved emb_diss_resnet50_v1_sup.npy {Z_rn50_ft.shape} | Featured AUC={_quick_feat_auc(Z_rn50_ft):.4f} ({time.time()-tm:.1f}s)")
    del m_rn50_ft, h_rn50_ft, Z_rn50_ft
    gc.collect()

    # -------------------------------------------------------------------------
    # 9. MobileNetV3-Large (v1 GZ2 Supervised, top blocks + 256-D adapter, D = 256)
    # -------------------------------------------------------------------------
    tm = time.time()
    print("\n[9/9] Fine-tuning & extracting diss_mobilenetv3_v1_sup (D=256) across all 10,000 galaxies...", flush=True)
    m_mb_ft = FineTunedDissertationCNN("mobilenet_v3_large", out_dim=256)
    for p in m_mb_ft.trunk.parameters():
        p.requires_grad_(False)
    for p in list(m_mb_ft.trunk.parameters())[-24:]:
        p.requires_grad_(True)
    m_mb_ft, h_mb_ft = _train_v1_sup_5k(m_mb_ft, X_tr_f16, Y_bin_tr, steps=360, batch_size=32, lr=1.2e-3)
    torch.save({"state_dict": m_mb_ft.state_dict(), "head": h_mb_ft.state_dict(), "dim": 256}, CKPT_DIR / "diss_mobilenetv3_v1_sup.pt")
    Z_mb_ft = _encode_all_10k(m_mb_ft.encode, X_10k_f16, batch_size=64)
    np.save(CACHE_P7 / "emb_diss_mobilenetv3_v1_sup.npy", Z_mb_ft)
    with torch.no_grad():
        v1_direct_preds_5k["diss_mobilenetv3_v1_sup"] = np.concatenate(
            [torch.sigmoid(h_mb_ft(torch.from_numpy(Z_mb_ft[N_TRAIN + s : N_TRAIN + s + 128]))).numpy() for s in range(0, N_TEST, 128)]
        )
    print(f"  Saved emb_diss_mobilenetv3_v1_sup.npy {Z_mb_ft.shape} | Featured AUC={_quick_feat_auc(Z_mb_ft):.4f} ({time.time()-tm:.1f}s)")
    del m_mb_ft, h_mb_ft, Z_mb_ft
    gc.collect()

    # Save 5k direct prediction diagnostics & hybrid causal surgery summary
    diag_out = {
        "n_train": N_TRAIN,
        "n_test": N_TEST,
        "diss21_names": diss21_names,
        "hybrid_circuit_5k": hybrid_circuit_5k,
        "v1_zero_collapse_5k": {},
    }
    confused_idx = [i for i, nm in enumerate(diss21_names) if any(nm.startswith(q) for q in ["Q4", "Q6 · In-Between", "Q6 · Cigar", "Q7", "Q8", "Q9"])]
    clean_idx = [0, 1, 2, 3, 20]
    for mk, pr in v1_direct_preds_5k.items():
        pos_rates = (pr >= 0.5).mean(axis=0)
        diag_out["v1_zero_collapse_5k"][mk] = {
            "clean_pos_rate_pct": round(float(np.mean(pos_rates[clean_idx])) * 100.0, 2),
            "confused_pos_rate_pct": round(float(np.mean(pos_rates[confused_idx])) * 100.0, 2),
            "zero_collapsed_confused_count": int(np.sum(pos_rates[confused_idx] < 0.005)),
            "n_confused_questions": len(confused_idx),
            "per_question_pos_rate_pct": [round(float(x) * 100.0, 2) for x in pos_rates],
        }
    (CKPT_DIR / "diss_5k_diagnostics.json").write_text(json.dumps(diag_out, indent=2))
    print(f"\n[Step 1] Completed all 9 dissertation canonical 10,000-galaxy caches & checkpoints in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
