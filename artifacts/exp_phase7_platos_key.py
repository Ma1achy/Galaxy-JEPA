"""Phase 7 — Plato's Key, Platonic Representation Hypothesis & External Galaxy Models.

Compares the 5 clean exp_v1 ViT-S/16 SSL encoders (c4_lejepa_d4, c2_moco_d4, b1_beta0,
c1_ijepa_d4, c3_mae_d4) against 4 external pretrained models:
  - Zoobot ConvNeXt-Nano (hf_hub:mwalmsley/zoobot-encoder-convnext_nano, 640-D)
  - Zoobot ConvNeXt-Small (hf_hub:mwalmsley/zoobot-encoder-convnext_small, 768-D)
  - Zoobot MaxViT-Small (hf_hub:mwalmsley/zoobot-encoder-maxvit_rmlp_small_rw_224, 768-D)
  - DINOv2 ViT-S/14 (vit_small_patch14_dinov2.lvd142m, 384-D, natural-image SSL control)

Outputs:
  - runs/exp_v1/phase7_platos_key/embeddings_<model>.npz
  - docs/exp_v1/phase7_platos_key.json
"""

from __future__ import annotations

import json
import pathlib
import time

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from astropy.io import fits
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from galaxy_jepa.models.vit import load_frozen_encoder

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "runs" / "exp_v1" / "phase7_platos_key"
OUT_JSON = ROOT / "docs" / "exp_v1" / "phase7_platos_key.json"
PROBE_DIR = ROOT / "data" / "probe_v2"

INTERNAL_MODELS = [
    "c4_lejepa_d4",
    "c2_moco_d4",
    "b1_beta0",
    "c1_ijepa_d4",
    "c3_mae_d4",
]

EXTERNAL_SPECS = {
    "zoobot_convnext_nano": ("hf_hub:mwalmsley/zoobot-encoder-convnext_nano", "zoobot", 224),
    "zoobot_convnext_small": ("hf_hub:mwalmsley/zoobot-encoder-convnext_small", "zoobot", 224),
    "zoobot_maxvit_small": (
        "hf_hub:mwalmsley/zoobot-encoder-maxvit_rmlp_small_rw_224",
        "zoobot",
        224,
    ),
    "dinov2_vits14": ("vit_small_patch14_dinov2.lvd142m", "imagenet", 224),
}

ALL_MODELS = [*INTERNAL_MODELS, *EXTERNAL_SPECS.keys()]

HEADLINE_TARGETS = [
    "t01_smooth_or_features_a01_smooth",
    "t01_smooth_or_features_a02_features_or_disk",
    "t02_edgeon_a04_yes",
    "t03_bar_a06_bar",
    "t04_spiral_a08_spiral",
    "t05_bulge_prominence_a10_no_bulge",
    "t07_rounded_a16_completely_round",
    "t08_odd_feature_a24_merger",
]

N_TRAIN = 5000
N_TEST = 5000
SEED = 20261218


def _device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _select_split() -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    """Select 5,000 train + 5,000 test galaxies from exact o1_embeddings.npz split."""
    z = np.load(ROOT / "runs/exp_v1/phase6_ladder/c4_lejepa_d4/o1_embeddings.npz")
    ids = z["ids"]  # 39,997 train followed by 34,828 test
    rng = np.random.default_rng(SEED)
    tr_idx = np.sort(rng.choice(39997, size=N_TRAIN, replace=False))
    te_idx = np.sort(39997 + rng.choice(len(ids) - 39997, size=N_TEST, replace=False))
    sel_idx = np.concatenate([tr_idx, te_idx])
    sel_ids = ids[sel_idx]

    df = pd.read_csv(PROBE_DIR / "metadata.csv", low_memory=False)
    df = df.drop_duplicates("dr7objid").set_index("dr7objid")
    # Also map object_id -> dr7objid in case ids are object_id
    if int(sel_ids[0]) not in df.index:
        df = pd.read_csv(PROBE_DIR / "metadata.csv", low_memory=False)
        df = df.drop_duplicates("object_id").set_index("object_id")
    sub_df = df.loc[sel_ids]
    return sel_idx, sel_ids, np.array([True] * N_TRAIN + [False] * N_TEST), sub_df


def _fits_to_lupton_rgb(img: np.ndarray) -> np.ndarray:
    """Convert native (3, 256, 256) g,r,i FITS stamp to [0, 1] float32 (3, 256, 256) RGB."""
    g, r, i_b = img[0], img[1], img[2]
    g = g - np.median(g)
    r = r - np.median(r)
    i_b = i_b - np.median(i_b)
    intensity = np.maximum((i_b + r + g) / 3.0, 0.0)
    scale = float(np.percentile(intensity, 99.4)) + 1e-6
    q = 8.0
    fi = np.arcsinh(q * intensity / scale) / (q * np.maximum(intensity, 1e-8) / scale)
    rgb = np.stack(
        [np.maximum(i_b, 0.0) * fi, np.maximum(r, 0.0) * fi, np.maximum(g, 0.0) * fi * 1.15],
        axis=0,
    )
    hi = float(np.percentile(rgb, 99.85)) + 1e-6
    return np.clip(rgb / hi, 0.0, 1.0).astype(np.float32)


def _extract_external_embeddings(
    sel_ids: np.ndarray, sub_df: pd.DataFrame
) -> dict[str, np.ndarray]:
    """Load or extract embeddings for all external models on the 10,000 galaxies."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results: dict[str, np.ndarray] = {}
    need = [k for k in EXTERNAL_SPECS if not (OUT_DIR / f"emb_{k}.npy").exists()]
    for k in EXTERNAL_SPECS:
        p = OUT_DIR / f"emb_{k}.npy"
        if p.exists():
            results[k] = np.load(p)

    if not need:
        return results

    # Pre-load Lupton RGB images in chunks to stay well under 18 GB RAM
    obj_ids = sub_df["object_id"].values if "object_id" in sub_df.columns else sub_df.index.values
    dev = _device()
    im_mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    im_std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

    # Cache 224x224 uint8 RGB once on disk so all 4 external models reuse it quickly!
    rgb_cache = OUT_DIR / "rgb224_u8.npy"
    if rgb_cache.exists():
        imgs_u8 = np.load(rgb_cache, mmap_mode="r")
    else:
        t0 = time.time()
        imgs_u8 = np.zeros((len(obj_ids), 3, 224, 224), dtype=np.uint8)
        for i, oid in enumerate(obj_ids):
            fp = PROBE_DIR / f"{int(oid)}.fits"
            with fits.open(fp) as hdul:
                raw = np.asarray(hdul[0].data, dtype=np.float32)
            rgb = _fits_to_lupton_rgb(raw)
            t = torch.from_numpy(rgb).unsqueeze(0)
            t = F.interpolate(t, size=(224, 224), mode="bilinear", align_corners=False)[0]
            imgs_u8[i] = (t.numpy() * 255.0).round().astype(np.uint8)
            if (i + 1) % 2000 == 0:
                print(f"  [rgb224] {i + 1}/{len(obj_ids)} ({time.time() - t0:.1f}s)", flush=True)
        np.save(rgb_cache, imgs_u8)
        imgs_u8 = np.load(rgb_cache, mmap_mode="r")
        print(f"  [rgb224] cached {rgb_cache} in {time.time() - t0:.1f}s", flush=True)

    for name in need:
        hf_id, norm_mode, size = EXTERNAL_SPECS[name]
        t0 = time.time()
        kwargs: dict = {"pretrained": True, "num_classes": 0}
        if "dinov2" in hf_id:
            kwargs["dynamic_img_size"] = True
        model = timm.create_model(hf_id, **kwargs).to(dev).eval()
        feats = []
        bs = 64
        with torch.no_grad():
            for i in range(0, len(imgs_u8), bs):
                batch = torch.from_numpy(np.array(imgs_u8[i : i + bs])).to(dev).float() / 255.0
                if norm_mode == "imagenet":
                    batch = (batch - im_mean) / im_std
                out = model(batch)
                feats.append(out.cpu().float().numpy())
        arr = np.concatenate(feats, axis=0).astype(np.float32)
        np.save(OUT_DIR / f"emb_{name}.npy", arr)
        results[name] = arr
        del model
        if dev.type == "mps":
            torch.mps.empty_cache()
        print(f"  [extract] {name}: shape={arr.shape} in {time.time() - t0:.1f}s", flush=True)
    return results


def _erank(x: np.ndarray) -> float:
    xc = x - x.mean(axis=0, keepdims=True)
    s = np.linalg.svd(xc, compute_uv=False)
    p = (s**2) / np.sum(s**2)
    p = p[p > 1e-12]
    return float(np.exp(-np.sum(p * np.log(p))))


def _linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    xc = x - x.mean(axis=0, keepdims=True)
    yc = y - y.mean(axis=0, keepdims=True)
    num = np.linalg.norm(xc.T @ yc, ord="fro") ** 2
    den = np.linalg.norm(xc.T @ xc, ord="fro") * np.linalg.norm(yc.T @ yc, ord="fro")
    return float(num / max(den, 1e-12))


def _mutual_knn(x: np.ndarray, y: np.ndarray, k: int = 10) -> float:
    """PRH mutual-kNN alignment (Huh et al. 2024) on cosine similarity of centred embeddings."""
    xc = x - x.mean(axis=0, keepdims=True)
    yc = y - y.mean(axis=0, keepdims=True)
    xn = xc / np.maximum(np.linalg.norm(xc, axis=1, keepdims=True), 1e-8)
    yn = yc / np.maximum(np.linalg.norm(yc, axis=1, keepdims=True), 1e-8)
    sx = xn @ xn.T
    sy = yn @ yn.T
    np.fill_diagonal(sx, -np.inf)
    np.fill_diagonal(sy, -np.inf)
    nx = np.argpartition(-sx, k, axis=1)[:, :k]
    ny = np.argpartition(-sy, k, axis=1)[:, :k]
    overlaps = [len(set(nx[i]).intersection(ny[i])) / k for i in range(len(x))]
    return float(np.mean(overlaps))


def _fit_procrustes(x_donor: np.ndarray, x_recip: np.ndarray, pca_dim: int | None = None) -> dict:
    """Closed-form Plato's Key: orthogonal Procrustes + global scale (zero labels)."""
    mu_d = x_donor.mean(axis=0, keepdims=True)
    mu_r = x_recip.mean(axis=0, keepdims=True)
    xd = x_donor - mu_d
    xr = x_recip - mu_r

    vd = None
    vr = None
    if pca_dim is not None:
        _, _, vt_d = np.linalg.svd(xd, full_matrices=False)
        _, _, vt_r = np.linalg.svd(xr, full_matrices=False)
        k = min(pca_dim, vt_d.shape[0], vt_r.shape[0])
        vd = vt_d[:k].T  # (d_d, k)
        vr = vt_r[:k].T  # (d_r, k)
        xd_p = xd @ vd
        xr_p = xr @ vr
        u, s, vt = np.linalg.svd(xd_p.T @ xr_p, full_matrices=False)
        rot = u @ vt  # (k, k)
        scale = float(np.sum(s) / max(np.sum(xd_p**2), 1e-12))
        return {
            "mu_d": mu_d,
            "mu_r": mu_r,
            "rot": rot,
            "scale": scale,
            "vd": vd,
            "vr": vr,
            "d_d": xd.shape[1],
            "d_r": xr.shape[1],
        }

    d_max = max(xd.shape[1], xr.shape[1])
    xd_pad = np.pad(xd, ((0, 0), (0, d_max - xd.shape[1])))
    xr_pad = np.pad(xr, ((0, 0), (0, d_max - xr.shape[1])))
    u, s, vt = np.linalg.svd(xd_pad.T @ xr_pad, full_matrices=False)
    rot = u @ vt
    scale = float(np.sum(s) / max(np.sum(xd_pad**2), 1e-12))
    return {
        "mu_d": mu_d,
        "mu_r": mu_r,
        "rot": rot,
        "scale": scale,
        "vd": None,
        "vr": None,
        "d_d": xd.shape[1],
        "d_r": xr.shape[1],
    }


def _apply_procrustes(x_donor: np.ndarray, key: dict) -> np.ndarray:
    xd = x_donor - key["mu_d"]
    if key["vd"] is not None:
        mapped = (key["scale"] * (xd @ key["vd"]) @ key["rot"]) @ key["vr"].T
        return mapped + key["mu_r"]
    d_max = key["rot"].shape[0]
    xd_pad = np.pad(xd, ((0, 0), (0, d_max - xd.shape[1])))
    mapped = (key["scale"] * (xd_pad @ key["rot"]))[:, : key["d_r"]]
    return mapped + key["mu_r"]


def _fit_probes(
    x_tr: np.ndarray, sub_df: pd.DataFrame, is_tr: np.ndarray, targets: list[str]
) -> dict[str, tuple[LogisticRegression, np.ndarray]]:
    """Fit standard binary linear probes on high-consensus (>=0.8 vs <=0.2) train galaxies."""
    probes: dict[str, tuple[LogisticRegression, np.ndarray]] = {}
    tr_df = sub_df.iloc[:N_TRAIN]
    for t in targets:
        col = f"{t}_fraction"
        if col not in tr_df.columns:
            continue
        frac = tr_df[col].values
        valid = np.isfinite(frac) & ((frac >= 0.8) | (frac <= 0.2))
        y = (frac[valid] >= 0.8).astype(int)
        if valid.sum() < 40 or y.sum() < 10 or (len(y) - y.sum()) < 10:
            continue
        clf = LogisticRegression(C=1.0, max_iter=500, solver="lbfgs")
        clf.fit(x_tr[valid], y)
        probes[t] = (clf, valid)
    return probes


def _eval_probes(
    x_te: np.ndarray,
    sub_df: pd.DataFrame,
    probes: dict[str, tuple[LogisticRegression, np.ndarray]],
) -> dict[str, float]:
    te_df = sub_df.iloc[N_TRAIN:]
    aucs: dict[str, float] = {}
    for t, (clf, _) in probes.items():
        frac = te_df[f"{t}_fraction"].values
        valid = np.isfinite(frac) & ((frac >= 0.8) | (frac <= 0.2))
        y = (frac[valid] >= 0.8).astype(int)
        if y.sum() < 10 or (len(y) - y.sum()) < 10:
            continue
        scores = clf.decision_function(x_te[valid])
        aucs[t] = float(roc_auc_score(y, scores))
    return aucs


def _run_midlayer_causal_patching(
    sel_ids: np.ndarray, sub_df: pd.DataFrame, native_embs: dict[str, np.ndarray]
) -> dict:
    """True mid-layer Plato's Key causal activation swap at ViT block 6 -> recipient b7..b12."""
    print("\n=== Part D: Mid-Layer (b6) Causal Activation Patching ===", flush=True)
    dev = _device()
    # Use 600 train anchors + 600 test galaxies from the exact split
    n_anc, n_ev = 600, 600

    cdir = pathlib.Path(
        "/Volumes/X10 Pro/galaxy-jepa/runs/m_v2/cache/"
        "eab81d179579f2f083f11b2301a662db781bd395e664f5ba5d71041163d5abfd"
    )
    # Load native FITS stamps for these 1,200 galaxies directly & apply pretrain_v2 norm
    cfg_text = (ROOT / "configs/pretrain_v2.yaml").read_text()
    import yaml

    cfg = yaml.safe_load(cfg_text)
    norm_mean = np.array(cfg["normalisation"]["mean"], dtype=np.float32).reshape(3, 1, 1)
    norm_std = np.array(cfg["normalisation"]["std"], dtype=np.float32).reshape(3, 1, 1)
    q = float(cfg["q"])

    obj_ids = sub_df["object_id"].values if "object_id" in sub_df.columns else sub_df.index.values
    anc_oids = obj_ids[:n_anc]
    ev_oids = obj_ids[N_TRAIN : N_TRAIN + n_ev]

    def load_norm_batch(oids: np.ndarray) -> torch.Tensor:
        arr = np.zeros((len(oids), 3, 256, 256), dtype=np.float32)
        asinh_q = float(np.arcsinh(q))
        for i, oid in enumerate(oids):
            with fits.open(PROBE_DIR / f"{int(oid)}.fits") as hdul:
                raw = np.asarray(hdul[0].data, dtype=np.float32)
            x = np.arcsinh(q * raw) / asinh_q
            arr[i] = (x - norm_mean) / norm_std
        return torch.from_numpy(arr)

    t0 = time.time()
    x_anc = load_norm_batch(anc_oids)
    x_ev = load_norm_batch(ev_oids)
    print(f"  loaded {n_anc}+{n_ev} normalised FITS stamps in {time.time() - t0:.1f}s", flush=True)

    pairs = [
        ("c4_lejepa_d4", "c2_moco_d4"),
        ("c2_moco_d4", "c4_lejepa_d4"),
        ("c4_lejepa_d4", "b1_beta0"),
        ("b1_beta0", "c4_lejepa_d4"),
        ("b1_beta0", "c1_ijepa_d4"),
        ("c4_lejepa_d4", "c3_mae_d4"),
    ]
    needed = sorted({m for p in pairs for m in p})

    # Extract b6 token states (N, 256, 384) and native b12 pooled states for each ViT
    b6_anc: dict[str, np.ndarray] = {}
    b6_ev: dict[str, np.ndarray] = {}
    native_ev_out: dict[str, np.ndarray] = {}
    models_loaded: dict[str, nn.Module] = {}

    def forward_to_b6(enc: nn.Module, x: torch.Tensor) -> np.ndarray:
        outs = []
        with torch.no_grad():
            for i in range(0, len(x), 32):
                xb = x[i : i + 32].to(dev)
                # Patch embed (B, 384, 16, 16) -> (B, 256, 384) + pos_embed + blocks[:6]
                pe = enc.patch_embed(xb)
                if pe.ndim == 4:
                    pe = pe.flatten(2).transpose(1, 2)
                tok = pe + enc.pos_embed
                for blk in enc.blocks[:6]:
                    tok = blk(tok)
                outs.append(tok.cpu().float().numpy())
        return np.concatenate(outs, axis=0)

    def forward_from_b6(enc: nn.Module, tok_b6: np.ndarray) -> np.ndarray:
        outs = []
        with torch.no_grad():
            for i in range(0, len(tok_b6), 32):
                tb = torch.from_numpy(tok_b6[i : i + 32]).to(dev)
                # Run blocks 6..10 -> block index 10 (DEFAULT_LAYER = -2, b11, no norm)
                for blk in enc.blocks[6:-1]:
                    tb = blk(tb)
                outs.append(tb.mean(dim=1).cpu().float().numpy())
        return np.concatenate(outs, axis=0)

    for m in needed:
        enc = load_frozen_encoder(ROOT / f"runs/exp_v1/{m}/encoder.pt").to(dev).eval()
        models_loaded[m] = enc
        b6_anc[m] = forward_to_b6(enc, x_anc)
        b6_ev[m] = forward_to_b6(enc, x_ev)
        native_ev_out[m] = forward_from_b6(enc, b6_ev[m])
        print(f"  [b6] {m}: b6_ev={b6_ev[m].shape}", flush=True)

    # Fit recipient native probes on the full 5,000 train embeddings (from o1_embeddings.npz)
    te_ev_df = sub_df.iloc[N_TRAIN : N_TRAIN + n_ev]
    recip_probes: dict[str, dict] = {}
    for m in needed:
        recip_probes[m] = _fit_probes(
            native_embs[m][:N_TRAIN], sub_df, np.zeros(N_TRAIN, dtype=bool), HEADLINE_TARGETS
        )

    def eval_ev(embs_600: np.ndarray, probes: dict) -> float:
        vals = []
        for t, (clf, _) in probes.items():
            frac = te_ev_df[f"{t}_fraction"].values
            valid = np.isfinite(frac) & ((frac >= 0.8) | (frac <= 0.2))
            y = (frac[valid] >= 0.8).astype(int)
            if y.sum() >= 5 and (len(y) - y.sum()) >= 5:
                vals.append(float(roc_auc_score(y, clf.decision_function(embs_600[valid]))))
        return float(np.median(vals))

    patch_results: dict[str, dict] = {}
    for donor, recip in pairs:
        # Subsample 25,600 token vectors across 600 anchor galaxies to fit b6 Procrustes key
        rng = np.random.default_rng(SEED)
        d_flat = b6_anc[donor].reshape(-1, 384)
        r_flat = b6_anc[recip].reshape(-1, 384)
        sub_i = rng.choice(len(d_flat), size=30000, replace=False)
        key_b6 = _fit_procrustes(d_flat[sub_i], r_flat[sub_i])

        # Apply Procrustes rotation to donor b6 tokens and inject into recipient b7..b12!
        d_ev_rot = (
            _apply_procrustes(b6_ev[donor].reshape(-1, 384), key_b6)
            .reshape(b6_ev[donor].shape)
            .astype(np.float32)
        )
        swapped_out = forward_from_b6(models_loaded[recip], d_ev_rot)
        unrot_out = forward_from_b6(models_loaded[recip], b6_ev[donor])

        auc_native = eval_ev(native_ev_out[recip], recip_probes[recip])
        auc_swap = eval_ev(swapped_out, recip_probes[recip])
        auc_unrot = eval_ev(unrot_out, recip_probes[recip])
        retention = (auc_swap - 0.5) / max(auc_native - 0.5, 1e-6)
        patch_results[f"{donor}->{recip}"] = {
            "recipient_native_auc": round(auc_native, 4),
            "procrustes_b6_swap_auc": round(auc_swap, 4),
            "unrotated_b6_swap_auc": round(auc_unrot, 4),
            "above_chance_retention": round(retention, 4),
            "b6_scale": round(key_b6["scale"], 4),
        }
        print(
            f"  [patch b6] {donor:12s} -> {recip:12s}: native={auc_native:.4f} "
            f"procrustes_swap={auc_swap:.4f} ({retention * 100:.1f}% ret) unrot={auc_unrot:.4f}",
            flush=True,
        )

    del models_loaded, cdir
    if dev.type == "mps":
        torch.mps.empty_cache()
    return patch_results


def _train_quick_topk_sae(
    x_tr: np.ndarray,
    x_te: np.ndarray,
    sub_df: pd.DataFrame,
    probes: dict,
    mult: int = 8,
    k: int = 32,
) -> dict:
    """Train a clean TopK SAE on frozen embeddings and evaluate VE, dead %, and AUC drop."""
    dev = _device()
    d = x_tr.shape[1]
    m = d * mult
    mu = x_tr.mean(axis=0, keepdims=True)
    xc_tr = x_tr - mu
    xc_te = x_te - mu
    scale = float(np.sqrt(d / np.mean(np.sum(xc_tr**2, axis=1))))
    xt = torch.from_numpy(xc_tr * scale).to(dev)
    xv = torch.from_numpy(xc_te * scale).to(dev)

    enc = nn.Linear(d, m, bias=True).to(dev)
    dec = nn.Linear(m, d, bias=False).to(dev)
    with torch.no_grad():
        dec.weight.copy_(F.normalize(dec.weight, dim=0))
    opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=1e-3)

    bs = 256
    for _ in range(40):
        perm = torch.randperm(len(xt), device=dev)
        for i in range(0, len(xt), bs):
            xb = xt[perm[i : i + bs]]
            pre = F.relu(enc(xb))
            vals, idx = torch.topk(pre, k=k, dim=-1)
            z = torch.zeros_like(pre).scatter_(-1, idx, vals)
            xhat = dec(z)
            loss = F.mse_loss(xhat, xb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                dec.weight.copy_(F.normalize(dec.weight, dim=0))

    with torch.no_grad():
        pre_v = F.relu(enc(xv))
        vals_v, idx_v = torch.topk(pre_v, k=k, dim=-1)
        z_v = torch.zeros_like(pre_v).scatter_(-1, idx_v, vals_v)
        xhat_v = (dec(z_v).cpu().numpy() / scale) + mu
        active_counts = (z_v > 0).sum(dim=0).cpu().numpy()
        dead_frac = float(np.mean(active_counts == 0))
        ve = float(1.0 - np.sum((x_te - xhat_v) ** 2) / np.sum((x_te - x_te.mean(0)) ** 2))

    orig_aucs = _eval_probes(x_te, sub_df, probes)
    recon_aucs = _eval_probes(xhat_v, sub_df, probes)
    drops = [orig_aucs[t] - recon_aucs[t] for t in orig_aucs]
    return {
        "dim": d,
        "latents": m,
        "k": k,
        "variance_explained": round(ve, 4),
        "dead_frac": round(dead_frac, 4),
        "mean_auc_drop": round(float(np.mean(drops)), 4),
        "max_auc_drop": round(float(np.max(drops)), 4),
        "orig_med_auc": round(float(np.median(list(orig_aucs.values()))), 4),
        "recon_med_auc": round(float(np.median(list(recon_aucs.values()))), 4),
    }


def main() -> None:
    t_start = time.time()
    print("=== Phase 7: Plato's Key & External Galaxy Models ===", flush=True)
    sel_idx, sel_ids, is_tr, sub_df = _select_split()

    # Load internal embeddings
    embs: dict[str, np.ndarray] = {}
    for m in INTERNAL_MODELS:
        z = np.load(ROOT / f"runs/exp_v1/phase6_ladder/{m}/o1_embeddings.npz")
        embs[m] = z["real"][sel_idx].astype(np.float32)

    # Extract external embeddings
    ext = _extract_external_embeddings(sel_ids, sub_df)
    embs.update(ext)

    # Exact 37 RAW GZ2 vote-fraction columns (never debiased/weighted)
    all_37 = sorted(
        c[: -len("_fraction")]
        for c in sub_df.columns
        if c.endswith("_fraction")
        and c.startswith("t")
        and "_debiased" not in c
        and "_weighted" not in c
    )
    print(f"Loaded {len(embs)} models; evaluating {len(all_37)} GZ2 answers.", flush=True)

    # Part B: Effective rank + Native Probes + PRH (CKA + Mutual-kNN)
    print("\n=== Part B: Native Probes & PRH Geometry (9x9) ===", flush=True)
    eranks: dict[str, float] = {}
    native_probes_8: dict[str, dict] = {}
    native_probes_37: dict[str, dict] = {}
    native_scores: dict[str, dict] = {}

    for m in ALL_MODELS:
        x_tr, x_te = embs[m][:N_TRAIN], embs[m][N_TRAIN:]
        eranks[m] = round(_erank(x_te), 2)
        p8 = _fit_probes(x_tr, sub_df, is_tr, HEADLINE_TARGETS)
        p37 = _fit_probes(x_tr, sub_df, is_tr, all_37)
        native_probes_8[m] = p8
        native_probes_37[m] = p37
        a8 = _eval_probes(x_te, sub_df, p8)
        a37 = _eval_probes(x_te, sub_df, p37)
        native_scores[m] = {
            "dim": int(x_tr.shape[1]),
            "erank": eranks[m],
            "headline_8_med_auc": round(float(np.median(list(a8.values()))), 4),
            "all_37_med_auc": round(float(np.median(list(a37.values()))), 4),
            "all_37_mean_auc": round(float(np.mean(list(a37.values()))), 4),
            "t01_smooth_auc": round(a8.get("t01_smooth_or_features_a01_smooth", 0.0), 4),
            "bar_auc": round(a8.get("t03_bar_a06_bar", 0.0), 4),
            "spiral_auc": round(a8.get("t04_spiral_a08_spiral", 0.0), 4),
            "merger_auc": round(a8.get("t08_odd_feature_a24_merger", 0.0), 4),
        }
        print(
            f"  {m:22s} dim={x_tr.shape[1]:3d} erank={eranks[m]:5.1f} "
            f"med8={native_scores[m]['headline_8_med_auc']:.4f} "
            f"med37={native_scores[m]['all_37_med_auc']:.4f} "
            f"bar={native_scores[m]['bar_auc']:.4f} merger={native_scores[m]['merger_auc']:.4f}",
            flush=True,
        )

    # 9x9 CKA and Mutual-kNN (on 2,000 test galaxies for fast exact kNN)
    cka_mat: dict[str, dict[str, float]] = {m: {} for m in ALL_MODELS}
    mknn10_mat: dict[str, dict[str, float]] = {m: {} for m in ALL_MODELS}
    mknn50_mat: dict[str, dict[str, float]] = {m: {} for m in ALL_MODELS}
    for i, m1 in enumerate(ALL_MODELS):
        x1 = embs[m1][N_TRAIN : N_TRAIN + 2000]
        for j, m2 in enumerate(ALL_MODELS):
            if j < i:
                cka_mat[m1][m2] = cka_mat[m2][m1]
                mknn10_mat[m1][m2] = mknn10_mat[m2][m1]
                mknn50_mat[m1][m2] = mknn50_mat[m2][m1]
            elif i == j:
                cka_mat[m1][m2] = 1.0
                mknn10_mat[m1][m2] = 1.0
                mknn50_mat[m1][m2] = 1.0
            else:
                x2 = embs[m2][N_TRAIN : N_TRAIN + 2000]
                cka_mat[m1][m2] = round(_linear_cka(x1, x2), 4)
                mknn10_mat[m1][m2] = round(_mutual_knn(x1, x2, k=10), 4)
                mknn50_mat[m1][m2] = round(_mutual_knn(x1, x2, k=50), 4)

    # Part C: Plato's Key Zero-Shot Probe Transfer (9x9)
    print("\n=== Part C: Plato's Key Zero-Shot Transfer (9x9) ===", flush=True)
    transfer_8: dict[str, dict[str, float]] = {m: {} for m in ALL_MODELS}
    transfer_37: dict[str, dict[str, float]] = {m: {} for m in ALL_MODELS}
    keys_cache: dict[tuple[str, str], dict] = {}
    for donor in ALL_MODELS:
        for recip in ALL_MODELS:
            if donor == recip:
                transfer_8[donor][recip] = native_scores[recip]["headline_8_med_auc"]
                transfer_37[donor][recip] = native_scores[recip]["all_37_med_auc"]
                continue
            key = _fit_procrustes(embs[donor][:N_TRAIN], embs[recip][:N_TRAIN])
            keys_cache[(donor, recip)] = key
            x_mapped = _apply_procrustes(embs[donor][N_TRAIN:], key)
            a8 = _eval_probes(x_mapped, sub_df, native_probes_8[recip])
            a37 = _eval_probes(x_mapped, sub_df, native_probes_37[recip])
            transfer_8[donor][recip] = round(float(np.median(list(a8.values()))), 4)
            transfer_37[donor][recip] = round(float(np.median(list(a37.values()))), 4)
        print(
            f"  donor={donor:22s} -> c4_lejepa={transfer_8[donor]['c4_lejepa_d4']:.4f} "
            f"zoobot_small={transfer_8[donor]['zoobot_convnext_small']:.4f} "
            f"dinov2={transfer_8[donor]['dinov2_vits14']:.4f}",
            flush=True,
        )

    # Sequential Chaining A -> B -> C
    chains = [
        ("c4_lejepa_d4", "c2_moco_d4", "b1_beta0"),
        ("zoobot_convnext_nano", "c4_lejepa_d4", "c2_moco_d4"),
        ("c4_lejepa_d4", "zoobot_convnext_nano", "zoobot_convnext_small"),
        ("zoobot_maxvit_small", "c4_lejepa_d4", "zoobot_convnext_small"),
        ("dinov2_vits14", "c4_lejepa_d4", "zoobot_convnext_small"),
    ]
    chaining_res: dict[str, dict] = {}
    for a, b, c in chains:
        x_ab = _apply_procrustes(embs[a][N_TRAIN:], keys_cache[(a, b)])
        x_abc = _apply_procrustes(x_ab, keys_cache[(b, c)])
        auc_chain = float(np.median(list(_eval_probes(x_abc, sub_df, native_probes_8[c]).values())))
        auc_direct = transfer_8[a][c]
        chaining_res[f"{a}->{b}->{c}"] = {
            "chained_auc": round(auc_chain, 4),
            "direct_auc": round(auc_direct, 4),
            "ratio_to_direct": round(auc_chain / max(auc_direct, 1e-6), 4),
        }

    # PCA Compression Sweep
    pca_pairs = [
        ("c4_lejepa_d4", "zoobot_convnext_small"),
        ("zoobot_convnext_small", "c4_lejepa_d4"),
        ("c4_lejepa_d4", "c2_moco_d4"),
        ("dinov2_vits14", "c4_lejepa_d4"),
    ]
    pca_dims = [8, 16, 32, 64, 128, 256]
    pca_res: dict[str, dict] = {}
    for donor, recip in pca_pairs:
        curve = {}
        for k in pca_dims:
            key_k = _fit_procrustes(embs[donor][:N_TRAIN], embs[recip][:N_TRAIN], pca_dim=k)
            xm = _apply_procrustes(embs[donor][N_TRAIN:], key_k)
            curve[str(k)] = round(
                float(np.median(list(_eval_probes(xm, sub_df, native_probes_8[recip]).values()))),
                4,
            )
        curve["full"] = transfer_8[donor][recip]
        pca_res[f"{donor}->{recip}"] = curve

    # Part D: Mid-Layer Causal Activation Patching (b6)
    patch_results = _run_midlayer_causal_patching(sel_ids, sub_df, embs)

    # Part E: TopK SAEs on Zoobot, DINOv2, and True LeJEPA (matched 5k protocol)
    print("\n=== Part E: Matched TopK SAEs (x8, K=32) on External vs Internal ===", flush=True)
    sae_res = {}
    for m in ["c4_lejepa_d4", "zoobot_convnext_nano", "zoobot_convnext_small", "dinov2_vits14"]:
        sae_res[m] = _train_quick_topk_sae(
            embs[m][:N_TRAIN], embs[m][N_TRAIN:], sub_df, native_probes_8[m], mult=8, k=32
        )
        print(f"  [SAE] {m:22s}: {sae_res[m]}", flush=True)

    payload = {
        "n_train": N_TRAIN,
        "n_test": N_TEST,
        "models": ALL_MODELS,
        "native_scores": native_scores,
        "cka": cka_mat,
        "mutual_knn_10": mknn10_mat,
        "mutual_knn_50": mknn50_mat,
        "platos_key_transfer_8": transfer_8,
        "platos_key_transfer_37": transfer_37,
        "chaining": chaining_res,
        "pca_compression": pca_res,
        "midlayer_b6_causal_patching": patch_results,
        "topk_sae_external_comparison": sae_res,
        "elapsed_seconds": round(time.time() - t_start, 1),
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2))
    print(f"\nDONE Phase 7 in {payload['elapsed_seconds']}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
