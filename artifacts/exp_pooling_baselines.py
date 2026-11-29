"""Phase 2 (PR #6): Cross-objective readout pooling ablation & floor/ceiling baselines.

Compares existing frozen ViT-S/16 encoders (``A1``, ``mae_s0``, ``moco_s0``, ``untrained_s0``) on
the identical canonical probe_v2 union split across spatial/layer readouts — testing whether
removing ~235 sky tokens via Petrosian galaxy masking, reading mid-layer block 6 (H2a's peak),
combining layers, or 1-layer attentive probing closes or flips the MoCo–JEPA gap — alongside:
  * Tabular SDSS photometry (+ statmorph) ridge & HistGradientBoosting floor
  * From-scratch Supervised ViT-S/16 multi-task ceiling on the exact same stamps & split

Zero historical artefacts are modified. Large scratch arrays live in
``runs/exp_v1/phase2_pooling/`` (gitignored) and the compact summary lands in
``docs/exp_v1/phase2_pooling_baselines.json``.

Usage:
    .venv/bin/python artifacts/exp_pooling_baselines.py --plan
    .venv/bin/python artifacts/exp_pooling_baselines.py --stage all
    .venv/bin/python artifacts/exp_pooling_baselines.py --stage extract --encoders a1,mae_s0
    .venv/bin/python artifacts/exp_pooling_baselines.py --stage probe
    .venv/bin/python artifacts/exp_pooling_baselines.py --stage tabular
    .venv/bin/python artifacts/exp_pooling_baselines.py --stage supervised
    .venv/bin/python artifacts/exp_pooling_baselines.py --stage report
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch import nn

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "artifacts") not in sys.path:
    sys.path.insert(0, str(REPO / "artifacts"))

from galaxy_jepa.data.bbox import petrosian_box  # noqa: E402
from galaxy_jepa.data.sources import NATIVE_PIXEL_SCALE  # noqa: E402
from galaxy_jepa.masking.blocks import box_to_token_mask  # noqa: E402
from galaxy_jepa.models.vit import VisionTransformer, load_frozen_encoder  # noqa: E402

OUT_RUN = REPO / "runs" / "exp_v1" / "phase2_pooling"
OUT_DOC = REPO / "docs" / "exp_v1" / "phase2_pooling_baselines.json"
MEASURES_PATH = REPO / "runs" / "almagest" / "axes_phys" / "b" / "measures.npz"
SDSS_CSV_PATH = REPO / "runs" / "almagest" / "axes_phys" / "b" / "sdss.csv"

SEED = 20261129
VAL_FRAC = 0.15
MAX_TRAIN = 40_000
STAMP_PX = 256
GRID_SIZE = 16
ALPHAS = np.logspace(-2, 4, 13)
ATTN_WDS = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1)

ENCODERS: dict[str, Path | None] = {
    "a1": REPO / "runs" / "m_v2" / "encoder.pt",
    "mae_s0": REPO / "runs" / "ladder_v2" / "encoders" / "mae_s0.pt",
    "moco_s0": REPO / "runs" / "ladder_v2" / "encoders" / "moco_s0.pt",
    "untrained_s0": None,
}

BINARY_TARGETS: tuple[str, ...] = (
    "t01_smooth_or_features_a02_features_or_disk",
    "t02_edgeon_a04_yes",
    "t03_bar_a06_bar",
    "t04_spiral_a08_spiral",
    "t06_odd_a14_yes",
    "t07_rounded_a16_completely_round",
    "t08_odd_feature_a24_merger",
    "t10_arms_winding_a28_tight",
)

PHYSICAL_TARGETS: tuple[str, ...] = (
    "Simard B/T r",
    "Simard disc inclination",
    "concentration R90/R50",
    "g-r, k-corrected z=0",
    "statmorph gini",
    "statmorph asymmetry",
)

STATIC_READOUTS: tuple[str, ...] = (
    "mean_b11",
    "mean_b6",
    "gmask25_b11",
    "gmask15_b11",
    "gmask25_b6",
    "last4_mean",
    "last4_gmask25",
    "b6_b11_gmask25",
)


# ── Pure, unit-tested helpers ────────────────────────────────────────────────────────────────────


def galaxy_token_mask(
    petro_rad_arcsec: float,
    *,
    pixel_scale: float = NATIVE_PIXEL_SCALE,
    stamp_px: int = STAMP_PX,
    grid_size: int = GRID_SIZE,
    k: float = 2.5,
    fallback_frac: float = 0.40,
) -> np.ndarray:
    """Boolean ``(grid_size * grid_size,)`` mask of tokens inside ``k * R_petro`` box.

    Always guarantees at least one True token (falls back to central 2×2 tokens if a tiny box
    misses every token centre).
    """
    box = petrosian_box(
        petro_rad_arcsec,
        pixel_scale,
        k=k,
        stamp_px=stamp_px,
        global_half_width_px=fallback_frac * stamp_px / 2.0,
    )
    mask2d = box_to_token_mask(box.half_width_px, stamp_px, grid_size)
    if not mask2d.any():
        c = grid_size // 2
        lo = max(0, c - 1)
        hi = min(grid_size, c + 1)
        mask2d[lo:hi, lo:hi] = True
    return mask2d.reshape(-1)


def pool_tokens_masked(tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean-pool ``tokens`` ``(B, N, D)`` over boolean/float ``mask`` ``(B, N)`` -> ``(B, D)``."""
    w = mask.to(dtype=tokens.dtype, device=tokens.device)
    denom = w.sum(dim=1, keepdim=True).clamp_min(1.0)
    return (tokens * w.unsqueeze(-1)).sum(dim=1) / denom


class MultiHeadAttentiveProbe(nn.Module):
    """Joint single-query attentive pooler over ``(B, N, D)`` tokens for ``M`` independent heads.

    Zero-initialised ``Q = 0`` so epoch 0 is **exact** unweighted mean pooling over tokens.
    """

    def __init__(self, n_heads: int, dim: int) -> None:
        super().__init__()
        self.Q = nn.Parameter(torch.zeros(n_heads, dim))
        self.W = nn.Parameter(torch.zeros(n_heads, dim))
        self.b = nn.Parameter(torch.zeros(n_heads))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        # tokens: (B, N, D) -> logits: (B, M)
        scores = torch.einsum("bnd,md->bnm", tokens, self.Q)
        attn = torch.softmax(scores, dim=1)
        return torch.einsum("bnm,bnd,md->bm", attn, tokens, self.W) + self.b


def fit_logistic_probe(
    x_tr: np.ndarray, y_tr: np.ndarray, x_te: np.ndarray, *, c: float = 1.0
) -> np.ndarray:
    """Fit standardised L2 logistic probe strictly on ``(x_tr, y_tr)``, return ``x_te`` logits."""
    sc = StandardScaler().fit(x_tr)
    clf = LogisticRegression(C=c, max_iter=5000).fit(sc.transform(x_tr), y_tr.astype(int))
    return clf.decision_function(sc.transform(x_te)).astype(np.float64)


def fit_ridge_probe(
    x_tr: np.ndarray, y_tr: np.ndarray, x_te: np.ndarray, *, alphas: np.ndarray = ALPHAS
) -> tuple[np.ndarray, float]:
    """Fit standardised GCV-Ridge strictly on ``(x_tr, y_tr)``, return ``(preds_te, alpha)``."""
    sc = StandardScaler().fit(x_tr)
    mdl = RidgeCV(alphas=alphas).fit(sc.transform(x_tr), y_tr.astype(np.float64))
    preds = mdl.predict(sc.transform(x_te)).astype(np.float64)
    return preds, float(mdl.alpha_)


def spearman_fast(a: np.ndarray, b: np.ndarray) -> float:
    return float(spearmanr(a, b).statistic)


def _atomic_write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def _sanitise(obj: object) -> object:
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, dict):
        return {str(k): _sanitise(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitise(v) for v in obj]
    return obj


# ── Canonical data & split loader ────────────────────────────────────────────────────────────────


def load_canonical_panel() -> dict[str, Any]:
    """Load canonical union IDs, train/val/test splits, binary & physical targets, and nuisances."""
    import axes_a_ordinal as A

    AXS, d = A.load()
    ids = np.asarray(d.union, dtype=np.int64)
    n = len(ids)
    tr_set = {int(i) for i in d.setup.train_ids}
    te_set = {int(i) for i in d.setup.test_ids}
    is_train = np.array([int(i) in tr_set for i in ids], dtype=bool)
    is_test = np.array([int(i) in te_set for i in ids], dtype=bool)
    rng = np.random.default_rng(SEED)
    tr_idx = np.flatnonzero(is_train)
    is_val = np.zeros(n, dtype=bool)
    is_val[rng.choice(tr_idx, int(round(VAL_FRAC * len(tr_idx))), replace=False)] = True
    is_fit = is_train & ~is_val

    # Petrosian radius per union galaxy (for galaxy-masked pooling)
    petro = np.asarray(d.lab.nuisance_value("size", ids), dtype=np.float64)

    # Binary GZ2 targets (eligible rows + binary label)
    bin_data: dict[str, dict[str, np.ndarray]] = {}
    for feat in BINARY_TARGETS:
        tr_rows, te_rows = d.rows(feat)
        rows = np.concatenate([tr_rows, te_rows])
        y, _ = d.yv(feat, rows)
        tr_mask = np.concatenate(
            [np.ones(len(tr_rows), dtype=bool), np.zeros(len(te_rows), dtype=bool)]
        )
        bin_data[feat] = {"rows": rows, "y": y.astype(np.int64), "is_tr": tr_mask}

    # Physical targets from measures.npz (exact same winsorisation & statmorph half-split as axes_b)
    meas = np.load(MEASURES_PATH)
    assert np.array_equal(meas["ids"], ids), "measures.npz IDs do not match canonical union"
    phys_data: dict[str, dict[str, np.ndarray]] = {}
    for pname in PHYSICAL_TARGETS:
        y_raw = np.asarray(meas[pname], dtype=np.float64)
        ok_fin = d.ok & np.isfinite(y_raw)
        if pname.startswith("statmorph"):
            te_all = np.flatnonzero(is_test & ok_fin)
            h = np.random.default_rng(20261125 + 1).permutation(len(te_all)) < len(te_all) // 2
            tr_r, te_r = te_all[h], te_all[~h]
        else:
            tr_r = np.flatnonzero(is_train & ok_fin)
            te_r = np.flatnonzero(is_test & ok_fin)
        lo, hi = np.percentile(y_raw[tr_r], [0.5, 99.5])
        yc = np.clip(y_raw, lo, hi)
        phys_data[pname] = {"tr": tr_r, "te": te_r, "y": yc}

    return {
        "AXS": AXS,
        "d": d,
        "ids": ids,
        "is_train": is_train,
        "is_fit": is_fit,
        "is_val": is_val,
        "is_test": is_test,
        "petro": petro,
        "nuisance_N": d.N,
        "binary": bin_data,
        "physical": phys_data,
    }


def _load_encoder(name: str, ref_ckpt: Path, device: str) -> VisionTransformer:
    ckpt = ENCODERS[name]
    if ckpt is not None:
        return load_frozen_encoder(ckpt, map_location="cpu").to(device).eval()
    ref = load_frozen_encoder(ref_ckpt, map_location="cpu")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        model = VisionTransformer(**dict(ref.config))
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model.to(device)


# ── Stage 1: Extract all static readouts + train attentive_b11 per encoder ───────────────────────


def _train_attentive_for_encoder(
    enc: str,
    tok_memmap: np.ndarray,
    panel: dict[str, Any],
    device: str,
    *,
    epochs: int = 18,
    batch_size: int = 128,
    lr: float = 3e-3,
) -> dict[str, Any]:
    """Train 1-layer attentive pooler on block-11 tokens (binary + full-split physical targets)."""
    import axes_b

    ids = panel["ids"]
    n_all = len(ids)
    is_fit, is_val = panel["is_fit"], panel["is_val"]

    # Build target list: 8 binary + 4 full-split physical targets (statmorph uses test half only)
    phys_full = [p for p in PHYSICAL_TARGETS if not p.startswith("statmorph")]
    n_bin = len(BINARY_TARGETS)
    t_names = [*BINARY_TARGETS, *phys_full]
    n_t = len(t_names)
    g = len(ATTN_WDS)
    m_heads = n_t * g

    # Dense lookup tables indexed by union row (0..n_all-1); -1 = ineligible
    bin_fit_y = np.full((n_all, n_bin), np.nan, dtype=np.float32)
    bin_val_y = np.full((n_all, n_bin), np.nan, dtype=np.float32)
    for ti, feat in enumerate(BINARY_TARGETS):
        bd = panel["binary"][feat]
        rows, y, is_tr = bd["rows"], bd["y"], bd["is_tr"]
        tr_rows = rows[is_tr]
        y_tr = y[is_tr].astype(np.float32)
        fit_m = is_fit[tr_rows]
        val_m = is_val[tr_rows]
        bin_fit_y[tr_rows[fit_m], ti] = y_tr[fit_m]
        bin_val_y[tr_rows[val_m], ti] = y_tr[val_m]

    phys_fit_y = np.full((n_all, len(phys_full)), np.nan, dtype=np.float32)
    phys_val_y = np.full((n_all, len(phys_full)), np.nan, dtype=np.float32)
    phys_stats: list[tuple[float, float]] = []
    for pj, pname in enumerate(phys_full):
        pd_ = panel["physical"][pname]
        tr_r, y = pd_["tr"], pd_["y"]
        fit_r = tr_r[is_fit[tr_r]]
        val_r = tr_r[is_val[tr_r]]
        mu = float(y[fit_r].mean())
        sd = max(float(y[fit_r].std()), 1e-6)
        phys_stats.append((mu, sd))
        phys_fit_y[fit_r, pj] = ((y[fit_r] - mu) / sd).astype(np.float32)
        phys_val_y[val_r, pj] = ((y[val_r] - mu) / sd).astype(np.float32)

    fit_rows = np.flatnonzero(is_fit)
    val_rows = np.flatnonzero(is_val)
    rng = np.random.default_rng(SEED + 10)

    # Token feature standardisation from a 1,500-galaxy sample of fit rows
    smp = np.sort(rng.choice(fit_rows, min(1500, len(fit_rows)), replace=False))
    smp_tok = np.asarray(tok_memmap[smp], dtype=np.float32)
    t_mu = torch.tensor(smp_tok.reshape(-1, 384).mean(0), dtype=torch.float32, device=device)
    t_sd = torch.tensor(
        np.maximum(smp_tok.reshape(-1, 384).std(0), 1e-6), dtype=torch.float32, device=device
    )

    torch.manual_seed(SEED + 11)
    model = MultiHeadAttentiveProbe(m_heads, 384).to(device)
    wd_vec = torch.tensor(np.tile(np.array(ATTN_WDS), n_t), dtype=torch.float32, device=device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.02)

    best_val = torch.full((m_heads,), float("inf"), device=device)
    best_q = model.Q.detach().clone()
    best_w = model.W.detach().clone()
    best_b = model.b.detach().clone()

    t0 = time.perf_counter()
    for _ep in range(epochs):
        perm = rng.permutation(fit_rows)
        for k0 in range(0, len(perm), batch_size):
            r = np.sort(perm[k0 : k0 + batch_size])
            xb = (
                torch.as_tensor(np.asarray(tok_memmap[r], np.float32), device=device) - t_mu
            ) / t_sd
            logits = model(xb)  # (B, n_t * g)

            loss_terms: list[torch.Tensor] = []
            by = torch.as_tensor(bin_fit_y[r], device=device)  # (B, n_bin)
            for ti in range(n_bin):
                valid = torch.isfinite(by[:, ti])
                if valid.any():
                    e = logits[valid, ti * g : (ti + 1) * g]
                    tgt = by[valid, ti : ti + 1].expand_as(e)
                    loss_terms.append(
                        torch.nn.functional.binary_cross_entropy_with_logits(
                            e, tgt, reduction="none"
                        )
                        .mean(dim=0)
                        .sum()
                    )
            py = torch.as_tensor(phys_fit_y[r], device=device)
            for pj in range(len(phys_full)):
                ti = n_bin + pj
                valid = torch.isfinite(py[:, pj])
                if valid.any():
                    e = logits[valid, ti * g : (ti + 1) * g]
                    tgt = py[valid, pj : pj + 1].expand_as(e)
                    loss_terms.append(((e - tgt) ** 2).mean(dim=0).sum())

            reg = 0.5 * (wd_vec[:, None] * (model.W**2 + model.Q**2)).sum()
            loss = torch.stack(loss_terms).sum() + reg
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()

        # Validation evaluation
        with torch.no_grad():
            val_sum = torch.zeros(m_heads, device=device)
            val_cnt = torch.zeros(m_heads, device=device)
            for k0 in range(0, len(val_rows), batch_size):
                r = val_rows[k0 : k0 + batch_size]
                xb = (
                    torch.as_tensor(np.asarray(tok_memmap[r], np.float32), device=device) - t_mu
                ) / t_sd
                logits = model(xb)
                by = torch.as_tensor(bin_val_y[r], device=device)
                for ti in range(n_bin):
                    valid = torch.isfinite(by[:, ti])
                    if valid.any():
                        e = logits[valid, ti * g : (ti + 1) * g]
                        tgt = by[valid, ti : ti + 1].expand_as(e)
                        val_sum[ti * g : (ti + 1) * g] += (
                            torch.nn.functional.binary_cross_entropy_with_logits(
                                e, tgt, reduction="none"
                            ).sum(dim=0)
                        )
                        val_cnt[ti * g : (ti + 1) * g] += float(valid.sum())
                py = torch.as_tensor(phys_val_y[r], device=device)
                for pj in range(len(phys_full)):
                    ti = n_bin + pj
                    valid = torch.isfinite(py[:, pj])
                    if valid.any():
                        e = logits[valid, ti * g : (ti + 1) * g]
                        tgt = py[valid, pj : pj + 1].expand_as(e)
                        val_sum[ti * g : (ti + 1) * g] += ((e - tgt) ** 2).sum(dim=0)
                        val_cnt[ti * g : (ti + 1) * g] += float(valid.sum())
            val_mean = val_sum / val_cnt.clamp_min(1.0)
            better = val_mean < best_val
            if better.any():
                best_val = torch.where(better, val_mean, best_val)
                best_q[better] = model.Q.detach()[better]
                best_w[better] = model.W.detach()[better]
                best_b[better] = model.b.detach()[better]

    # Pick best WD per target and score test set once
    chosen_heads: list[int] = []
    chosen_wds: dict[str, float] = {}
    bv_np = best_val.cpu().numpy()
    for ti, name in enumerate(t_names):
        best_j = int(np.argmin(bv_np[ti * g : (ti + 1) * g]))
        chosen_heads.append(ti * g + best_j)
        chosen_wds[name] = float(ATTN_WDS[best_j])

    sel = torch.tensor(chosen_heads, dtype=torch.long, device=device)
    q_sel = best_q[sel]
    w_sel = best_w[sel]
    b_sel = best_b[sel]

    test_rows = np.flatnonzero(panel["is_test"])
    preds_all = np.full((n_all, n_t), np.nan, dtype=np.float64)
    with torch.no_grad():
        for k0 in range(0, len(test_rows), batch_size):
            r = test_rows[k0 : k0 + batch_size]
            xb = (
                torch.as_tensor(np.asarray(tok_memmap[r], np.float32), device=device) - t_mu
            ) / t_sd
            s = torch.einsum("bnd,md->bnm", xb, q_sel)
            a = torch.softmax(s, dim=1)
            out = torch.einsum("bnm,bnd,md->bm", a, xb, w_sel) + b_sel
            preds_all[r] = out.cpu().numpy().astype(np.float64)

    res_bin: dict[str, dict[str, float]] = {}
    for ti, feat in enumerate(BINARY_TARGETS):
        bd = panel["binary"][feat]
        te_rows = bd["rows"][~bd["is_tr"]]
        y_te = bd["y"][~bd["is_tr"]]
        sc = preds_all[te_rows, ti]
        res_bin[feat] = {"auc": float(roc_auc_score(y_te, sc)), "wd": chosen_wds[feat]}

    res_phys: dict[str, dict[str, float]] = {}
    nuis = panel["nuisance_N"]
    for pj, pname in enumerate(phys_full):
        pd_ = panel["physical"][pname]
        te_r = pd_["te"]
        y_te = pd_["y"][te_r]
        sc = preds_all[te_r, n_bin + pj]
        res_phys[pname] = {
            "spearman": spearman_fast(sc, y_te),
            "partial_spearman": float(axes_b.partial(sc, y_te, nuis[te_r])),
            "wd": chosen_wds[pname],
        }

    dt = time.perf_counter() - t0
    print(f"  [attentive_b11] {enc}: done in {dt:.0f}s", file=sys.stderr, flush=True)
    return {"binary": res_bin, "physical": res_phys, "seconds": round(dt, 1)}


def stage_extract(enc_list: Sequence[str], panel: dict[str, Any]) -> None:
    """Single forward pass per encoder -> save all 8 static readouts + train attentive_b11."""
    import j4_spread_controls as J

    OUT_RUN.mkdir(parents=True, exist_ok=True)
    d = panel["d"]
    st = d.setup
    ids = panel["ids"]
    petro = panel["petro"]
    n = len(ids)

    # Precompute galaxy token masks for k=2.5 and k=1.5 once (shared across all encoders)
    mask25 = np.stack([galaxy_token_mask(float(p), k=2.5) for p in petro])  # (N, 256)
    mask15 = np.stack([galaxy_token_mask(float(p), k=1.5) for p in petro])  # (N, 256)
    print(
        f"Galaxy masks: k=2.5 mean {mask25.mean(1).mean() * 256:.1f}/256 tokens "
        f"({100 * mask25.mean():.1f}%), k=1.5 mean {mask15.mean(1).mean() * 256:.1f}/256 tokens "
        f"({100 * mask15.mean():.1f}%)",
        file=sys.stderr,
        flush=True,
    )

    ds = type(st.ds)(J.check(verbose=False)[1], st.rows, [int(i) for i in ids])
    assert np.array_equal(np.asarray(ds.object_ids, dtype=np.int64), ids)
    loader = torch.utils.data.DataLoader(ds, batch_size=64)
    device = st.device

    for enc in enc_list:
        t0 = time.perf_counter()
        model = _load_encoder(enc, st.ckpt, device)
        feats: dict[str, np.ndarray] = {
            "mean_b11": np.empty((n, 384), dtype=np.float16),
            "mean_b6": np.empty((n, 384), dtype=np.float16),
            "gmask25_b11": np.empty((n, 384), dtype=np.float16),
            "gmask15_b11": np.empty((n, 384), dtype=np.float16),
            "gmask25_b6": np.empty((n, 384), dtype=np.float16),
            "last4_mean": np.empty((n, 4 * 384), dtype=np.float16),
            "last4_gmask25": np.empty((n, 4 * 384), dtype=np.float16),
            "b6_b11_gmask25": np.empty((n, 2 * 384), dtype=np.float16),
        }
        tok_path = Path("/tmp/galaxy_jepa_phase2_tokens_b11.npy")
        tok_mm = np.lib.format.open_memmap(
            tok_path, mode="w+", dtype=np.float16, shape=(n, 256, 384)
        )

        try:
            i0 = 0
            with torch.inference_mode():
                for batch in loader:
                    x = batch["image"].float().to(device)
                    outs = model.layer_tokens(x)  # 12 x (B, 256, 384)
                    k = len(x)
                    m25 = torch.from_numpy(mask25[i0 : i0 + k]).to(device)
                    m15 = torch.from_numpy(mask15[i0 : i0 + k]).to(device)

                    b6 = outs[5]
                    b11 = outs[10]
                    last4 = outs[8:12]  # blocks 9, 10, 11, 12

                    feats["mean_b11"][i0 : i0 + k] = b11.mean(dim=1).half().cpu().numpy()
                    feats["mean_b6"][i0 : i0 + k] = b6.mean(dim=1).half().cpu().numpy()
                    g25_11 = pool_tokens_masked(b11, m25)
                    g25_6 = pool_tokens_masked(b6, m25)
                    feats["gmask25_b11"][i0 : i0 + k] = g25_11.half().cpu().numpy()
                    feats["gmask15_b11"][i0 : i0 + k] = (
                        pool_tokens_masked(b11, m15).half().cpu().numpy()
                    )
                    feats["gmask25_b6"][i0 : i0 + k] = g25_6.half().cpu().numpy()
                    feats["last4_mean"][i0 : i0 + k] = (
                        torch.cat([o.mean(dim=1) for o in last4], dim=-1).half().cpu().numpy()
                    )
                    feats["last4_gmask25"][i0 : i0 + k] = (
                        torch.cat([pool_tokens_masked(o, m25) for o in last4], dim=-1)
                        .half()
                        .cpu()
                        .numpy()
                    )
                    feats["b6_b11_gmask25"][i0 : i0 + k] = (
                        torch.cat([g25_6, g25_11], dim=-1).half().cpu().numpy()
                    )
                    tok_mm[i0 : i0 + k] = b11.half().cpu().numpy()
                    i0 += k
                    if i0 % 12800 < 64:
                        el = time.perf_counter() - t0
                        print(
                            f"  [extract] {enc}: {i0}/{n} ({i0 / el:.0f} img/s)",
                            file=sys.stderr,
                            flush=True,
                        )
            tok_mm.flush()
            np.savez(OUT_RUN / f"readouts_{enc}.npz", ids=ids, **feats)
            dt_ext = time.perf_counter() - t0
            print(
                f"  [extract] {enc}: saved readouts in {dt_ext:.0f}s", file=sys.stderr, flush=True
            )

            # Release encoder before attentive training
            del model
            if device.startswith("mps"):
                torch.mps.empty_cache()

            # Train attentive_b11 immediately while /tmp memmap holds this encoder's tokens
            attn_res = _train_attentive_for_encoder(enc, tok_mm, panel, device)
            _atomic_write_json(OUT_RUN / f"attentive_{enc}.json", _sanitise(attn_res))
        finally:
            del tok_mm
            tok_path.unlink(missing_ok=True)
            if device.startswith("mps"):
                torch.mps.empty_cache()


# ── Stage 2: Linear probes on all 8 static readouts ──────────────────────────────────────────────


def stage_probe(enc_list: Sequence[str], panel: dict[str, Any]) -> None:
    import axes_b

    nuis = panel["nuisance_N"]
    out: dict[str, Any] = {}
    for enc in enc_list:
        path = OUT_RUN / f"readouts_{enc}.npz"
        if not path.is_file():
            raise SystemExit(f"missing {path}; run --stage extract first")
        z = np.load(path)
        assert np.array_equal(z["ids"], panel["ids"])
        enc_res: dict[str, Any] = {}
        for ro in STATIC_READOUTS:
            t0 = time.perf_counter()
            X = np.asarray(z[ro], dtype=np.float64)
            ro_bin: dict[str, dict[str, float]] = {}
            for feat in BINARY_TARGETS:
                bd = panel["binary"][feat]
                rows, y, is_tr = bd["rows"], bd["y"], bd["is_tr"]
                sc = fit_logistic_probe(X[rows[is_tr]], y[is_tr], X[rows[~is_tr]], c=1.0)
                ro_bin[feat] = {"auc": float(roc_auc_score(y[~is_tr], sc))}

            ro_phys: dict[str, dict[str, float]] = {}
            for pname in PHYSICAL_TARGETS:
                pd_ = panel["physical"][pname]
                tr_r, te_r, y = pd_["tr"], pd_["te"], pd_["y"]
                preds, alpha = fit_ridge_probe(X[tr_r], y[tr_r], X[te_r])
                ro_phys[pname] = {
                    "spearman": spearman_fast(preds, y[te_r]),
                    "partial_spearman": float(axes_b.partial(preds, y[te_r], nuis[te_r])),
                    "alpha": alpha,
                }
            med_b = float(np.median([v["auc"] for v in ro_bin.values()]))
            med_p = float(np.median([v["spearman"] for v in ro_phys.values()]))
            dt = time.perf_counter() - t0
            print(
                f"  [probe] {enc:12s} | {ro:16s} | med_bin_AUC={med_b:.4f} "
                f"med_phys_rho={med_p:.4f} ({dt:.0f}s)",
                file=sys.stderr,
                flush=True,
            )
            enc_res[ro] = {"binary": ro_bin, "physical": ro_phys}
        attn_file = OUT_RUN / f"attentive_{enc}.json"
        if attn_file.is_file():
            enc_res["attentive_b11"] = json.loads(attn_file.read_text())
        out[enc] = enc_res
    _atomic_write_json(OUT_RUN / "probes.json", _sanitise(out))


# ── Stage 3: Tabular Photometry / statmorph Floor ────────────────────────────────────────────────


def stage_tabular(panel: dict[str, Any]) -> None:
    import axes_b
    import pandas as pd

    ids = panel["ids"]
    u = [str(i) for i in ids]
    t = (
        pd.read_csv(SDSS_CSV_PATH, dtype={"objID": str})
        .drop_duplicates("objID")
        .set_index("objID")
        .reindex(u)
    )

    def _num(col: str) -> np.ndarray:
        s = pd.to_numeric(t[col], errors="coerce").to_numpy(dtype=np.float64)
        return np.where(s > -9000.0, s, np.nan)

    g_mag = _num("modelMag_g") - _num("extinction_g")
    r_mag = _num("modelMag_r") - _num("extinction_r")
    i_mag = _num("modelMag_i") - _num("extinction_i")
    r50 = _num("petroR50_r")
    r90 = _num("petroR90_r")
    conc = np.where(r50 > 0, r90 / r50, np.nan)
    prad = _num("petroRad_r")
    log_prad = np.where(prad > 0, np.log10(prad), np.nan)

    feat_names = [
        "modelMag_g",
        "modelMag_r",
        "modelMag_i",
        "g_minus_r",
        "r_minus_i",
        "log10_petroRad_r",
        "petroR50_r",
        "petroR90_r",
        "R90_over_R50",
        "expAB_r",
        "deVAB_r",
        "fracDeV_r",
        "psfWidth_r",
        "snr_r",
        "specz",
    ]
    nuis = panel["nuisance_N"]
    X_phot = np.column_stack(
        [
            g_mag,
            r_mag,
            i_mag,
            g_mag - r_mag,
            r_mag - i_mag,
            log_prad,
            r50,
            r90,
            conc,
            _num("expAB_r"),
            _num("deVAB_r"),
            _num("fracDeV_r"),
            np.asarray(panel["d"].lab.nuisance_value("psf", ids), dtype=np.float64),
            np.asarray(panel["d"].lab.nuisance_value("snr", ids), dtype=np.float64),
            np.asarray(panel["d"].lab.nuisance_value("redshift", ids), dtype=np.float64),
        ]
    )

    def _impute_fit_transform(x_tr: np.ndarray, x_te: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        med = np.nanmedian(x_tr, axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        a = np.where(np.isfinite(x_tr), x_tr, med)
        b = np.where(np.isfinite(x_te), x_te, med)
        return a, b

    out: dict[str, Any] = {"features": feat_names, "linear": {}, "hgb": {}}
    lin_bin, hgb_bin = {}, {}
    for feat in BINARY_TARGETS:
        bd = panel["binary"][feat]
        rows, y, is_tr = bd["rows"], bd["y"], bd["is_tr"]
        x_tr_i, x_te_i = _impute_fit_transform(X_phot[rows[is_tr]], X_phot[rows[~is_tr]])
        sc_lin = fit_logistic_probe(x_tr_i, y[is_tr], x_te_i, c=1.0)
        clf = HistGradientBoostingClassifier(
            max_depth=6, max_iter=200, learning_rate=0.05, random_state=SEED
        ).fit(X_phot[rows[is_tr]], y[is_tr])
        sc_hgb = clf.predict_proba(X_phot[rows[~is_tr]])[:, 1]
        lin_bin[feat] = {"auc": float(roc_auc_score(y[~is_tr], sc_lin))}
        hgb_bin[feat] = {"auc": float(roc_auc_score(y[~is_tr], sc_hgb))}

    lin_phys, hgb_phys = {}, {}
    for pname in PHYSICAL_TARGETS:
        pd_ = panel["physical"][pname]
        tr_r, te_r, y = pd_["tr"], pd_["te"], pd_["y"]
        x_tr_i, x_te_i = _impute_fit_transform(X_phot[tr_r], X_phot[te_r])
        p_lin, alpha = fit_ridge_probe(x_tr_i, y[tr_r], x_te_i)
        reg = HistGradientBoostingRegressor(
            max_depth=6, max_iter=200, learning_rate=0.05, random_state=SEED
        ).fit(X_phot[tr_r], y[tr_r])
        p_hgb = reg.predict(X_phot[te_r])
        lin_phys[pname] = {
            "spearman": spearman_fast(p_lin, y[te_r]),
            "partial_spearman": float(axes_b.partial(p_lin, y[te_r], nuis[te_r])),
            "alpha": alpha,
        }
        hgb_phys[pname] = {
            "spearman": spearman_fast(p_hgb, y[te_r]),
            "partial_spearman": float(axes_b.partial(p_hgb, y[te_r], nuis[te_r])),
        }

    out["linear"] = {"binary": lin_bin, "physical": lin_phys}
    out["hgb"] = {"binary": hgb_bin, "physical": hgb_phys}
    print(
        f"  [tabular] linear med_bin={np.median([v['auc'] for v in lin_bin.values()]):.4f} "
        f"| HGB med_bin={np.median([v['auc'] for v in hgb_bin.values()]):.4f}",
        file=sys.stderr,
        flush=True,
    )
    _atomic_write_json(OUT_RUN / "tabular.json", _sanitise(out))


# ── Stage 4: From-Scratch Supervised ViT-S/16 Ceiling ────────────────────────────────────────────


def stage_supervised(panel: dict[str, Any], *, epochs: int = 12, batch_size: int = 64) -> None:
    """Train identical ViT-S/16 backbone from scratch on the 8 binary + 4 full physical targets."""
    import axes_b
    import j4_spread_controls as J

    d = panel["d"]
    st = d.setup
    device = st.device
    ids = panel["ids"]
    n_all = len(ids)
    is_fit, is_val, is_test = panel["is_fit"], panel["is_val"], panel["is_test"]

    phys_full = [p for p in PHYSICAL_TARGETS if not p.startswith("statmorph")]
    n_bin = len(BINARY_TARGETS)
    n_phys = len(phys_full)

    # Dense target arrays indexed by union row (NaN = ineligible / masked out of loss)
    y_bin = np.full((n_all, n_bin), np.nan, dtype=np.float32)
    for ti, feat in enumerate(BINARY_TARGETS):
        bd = panel["binary"][feat]
        y_bin[bd["rows"], ti] = bd["y"].astype(np.float32)

    y_phys = np.full((n_all, n_phys), np.nan, dtype=np.float32)
    for pj, pname in enumerate(phys_full):
        pd_ = panel["physical"][pname]
        tr_r, y = pd_["tr"], pd_["y"]
        fit_r = tr_r[is_fit[tr_r]]
        mu = float(y[fit_r].mean())
        sd = max(float(y[fit_r].std()), 1e-6)
        all_ok = np.concatenate([pd_["tr"], pd_["te"]])
        y_phys[all_ok, pj] = ((y[all_ok] - mu) / sd).astype(np.float32)

    cache = J.check(verbose=False)[1]
    fit_idx = np.flatnonzero(is_fit)
    val_idx = np.flatnonzero(is_val)
    te_idx = np.flatnonzero(is_test)

    class _IndexedStampDS(torch.utils.data.Dataset):
        def __init__(self, row_indices: np.ndarray) -> None:
            self.row_indices = row_indices

        def __len__(self) -> int:
            return len(self.row_indices)

        def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
            r = int(self.row_indices[i])
            img = torch.from_numpy(np.array(cache.get(int(ids[r]))))
            return img, r

    ref = load_frozen_encoder(st.ckpt, map_location="cpu")
    torch.manual_seed(SEED + 20)
    backbone = VisionTransformer(**dict(ref.config)).to(device)
    head = nn.Linear(int(ref.config["embed_dim"]), n_bin + n_phys).to(device)  # type: ignore[arg-type]

    # Galaxy-masked pooling inside forward so supervised ViT sees clean galaxy tokens too
    mask25 = np.stack([galaxy_token_mask(float(p), k=2.5) for p in panel["petro"]])

    opt = torch.optim.AdamW(
        [*backbone.parameters(), *head.parameters()], lr=3e-4, weight_decay=0.05
    )
    total_steps = epochs * math.ceil(len(fit_idx) / batch_size)
    warmup = min(500, total_steps // 10)

    def _lr_scale(step: int) -> float:
        if step < warmup:
            return float(step + 1) / max(warmup, 1)
        t = float(step - warmup) / max(total_steps - warmup, 1)
        return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * min(t, 1.0)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_scale)
    fit_loader = torch.utils.data.DataLoader(
        _IndexedStampDS(fit_idx), batch_size=batch_size, shuffle=True, drop_last=False
    )
    val_loader = torch.utils.data.DataLoader(
        _IndexedStampDS(val_idx), batch_size=batch_size, shuffle=False
    )
    te_loader = torch.utils.data.DataLoader(
        _IndexedStampDS(te_idx), batch_size=batch_size, shuffle=False
    )

    best_val_loss = float("inf")
    best_state: tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]] | None = None
    history: list[dict[str, float]] = []
    t0 = time.perf_counter()

    for ep in range(epochs):
        backbone.train()
        head.train()
        tr_loss_sum = 0.0
        n_batches = 0
        for imgs, rows_t in fit_loader:
            r_np = rows_t.numpy()
            x = imgs.float().to(device)
            m25 = torch.from_numpy(mask25[r_np]).to(device)
            by = torch.as_tensor(y_bin[r_np], device=device)
            py = torch.as_tensor(y_phys[r_np], device=device)

            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.split(":")[0], dtype=torch.bfloat16):
                tok = backbone.encode_tokens(x)
                pooled = pool_tokens_masked(tok, m25)
                out = head(pooled)
                b_out, p_out = out[:, :n_bin], out[:, n_bin:]
                b_mask = torch.isfinite(by)
                p_mask = torch.isfinite(py)
                loss = torch.zeros((), device=device)
                if b_mask.any():
                    loss = loss + torch.nn.functional.binary_cross_entropy_with_logits(
                        b_out[b_mask], by[b_mask]
                    )
                if p_mask.any():
                    loss = loss + 0.5 * torch.nn.functional.smooth_l1_loss(
                        p_out[p_mask], py[p_mask]
                    )
            loss.backward()
            torch.nn.utils.clip_grad_norm_([*backbone.parameters(), *head.parameters()], 1.0)
            opt.step()
            sched.step()
            tr_loss_sum += float(loss.item())
            n_batches += 1

        # Validation loss
        backbone.eval()
        head.eval()
        v_sum = 0.0
        v_cnt = 0
        with torch.inference_mode():
            for imgs, rows_t in val_loader:
                r_np = rows_t.numpy()
                x = imgs.float().to(device)
                m25 = torch.from_numpy(mask25[r_np]).to(device)
                by = torch.as_tensor(y_bin[r_np], device=device)
                py = torch.as_tensor(y_phys[r_np], device=device)
                with torch.autocast(device_type=device.split(":")[0], dtype=torch.bfloat16):
                    out = head(pool_tokens_masked(backbone.encode_tokens(x), m25))
                    b_out, p_out = out[:, :n_bin], out[:, n_bin:]
                    b_mask = torch.isfinite(by)
                    p_mask = torch.isfinite(py)
                    vl = torch.zeros((), device=device)
                    if b_mask.any():
                        vl = vl + torch.nn.functional.binary_cross_entropy_with_logits(
                            b_out[b_mask], by[b_mask]
                        )
                    if p_mask.any():
                        vl = vl + 0.5 * torch.nn.functional.smooth_l1_loss(
                            p_out[p_mask], py[p_mask]
                        )
                v_sum += float(vl.item())
                v_cnt += 1
        val_loss = v_sum / max(v_cnt, 1)
        tr_loss = tr_loss_sum / max(n_batches, 1)
        history.append({"epoch": ep + 1, "train_loss": tr_loss, "val_loss": val_loss})
        print(
            f"  [supervised ViT] ep {ep + 1:2d}/{epochs} train={tr_loss:.4f} val={val_loss:.4f} "
            f"({time.perf_counter() - t0:.0f}s)",
            file=sys.stderr,
            flush=True,
        )
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = (
                {k: v.detach().cpu().clone() for k, v in backbone.state_dict().items()},
                {k: v.detach().cpu().clone() for k, v in head.state_dict().items()},
            )
        if device.startswith("mps"):
            torch.mps.empty_cache()

    assert best_state is not None
    backbone.load_state_dict({k: v.to(device) for k, v in best_state[0].items()})
    head.load_state_dict({k: v.to(device) for k, v in best_state[1].items()})
    backbone.eval()
    head.eval()

    # Score test set
    preds = np.full((n_all, n_bin + n_phys), np.nan, dtype=np.float64)
    with torch.inference_mode():
        for imgs, rows_t in te_loader:
            r_np = rows_t.numpy()
            x = imgs.float().to(device)
            m25 = torch.from_numpy(mask25[r_np]).to(device)
            out = head(pool_tokens_masked(backbone.encode_tokens(x), m25))
            preds[r_np] = out.float().cpu().numpy().astype(np.float64)

    res_bin: dict[str, dict[str, float]] = {}
    for ti, feat in enumerate(BINARY_TARGETS):
        bd = panel["binary"][feat]
        te_rows = bd["rows"][~bd["is_tr"]]
        y_te = bd["y"][~bd["is_tr"]]
        res_bin[feat] = {"auc": float(roc_auc_score(y_te, preds[te_rows, ti]))}

    res_phys: dict[str, dict[str, float]] = {}
    nuis = panel["nuisance_N"]
    for pj, pname in enumerate(phys_full):
        pd_ = panel["physical"][pname]
        te_r = pd_["te"]
        y_te = pd_["y"][te_r]
        sc = preds[te_r, n_bin + pj]
        res_phys[pname] = {
            "spearman": spearman_fast(sc, y_te),
            "partial_spearman": float(axes_b.partial(sc, y_te, nuis[te_r])),
        }

    dt = time.perf_counter() - t0
    torch.save(
        {"backbone": best_state[0], "head": best_state[1], "config": ref.config},
        OUT_RUN / "supervised_vit_s16.pt",
    )
    _atomic_write_json(
        OUT_RUN / "supervised.json",
        _sanitise(
            {
                "epochs": epochs,
                "best_val_loss": best_val_loss,
                "seconds": round(dt, 1),
                "history": history,
                "binary": res_bin,
                "physical": res_phys,
            }
        ),
    )


# ── Stage 5: Assemble consolidated JSON report ───────────────────────────────────────────────────


def stage_report() -> None:
    probes = (
        json.loads((OUT_RUN / "probes.json").read_text())
        if (OUT_RUN / "probes.json").is_file()
        else {}
    )
    tabular = (
        json.loads((OUT_RUN / "tabular.json").read_text())
        if (OUT_RUN / "tabular.json").is_file()
        else {}
    )
    sup = (
        json.loads((OUT_RUN / "supervised.json").read_text())
        if (OUT_RUN / "supervised.json").is_file()
        else {}
    )

    summary_rows: list[dict[str, object]] = []
    for enc, ros in probes.items():
        for ro, rec in ros.items():
            b_vals = [v["auc"] for v in rec["binary"].values()]
            p_vals = [v["spearman"] for v in rec["physical"].values()]
            pp_vals = [
                v["partial_spearman"]
                for v in rec["physical"].values()
                if v["partial_spearman"] is not None
            ]
            summary_rows.append(
                {
                    "model": enc,
                    "readout": ro,
                    "headline_featured_auc": rec["binary"][BINARY_TARGETS[0]]["auc"],
                    "median_binary_auc": float(np.median(b_vals)),
                    "mean_binary_auc": float(np.mean(b_vals)),
                    "median_physical_spearman": float(np.median(p_vals)),
                    "median_physical_partial": float(np.median(pp_vals)) if pp_vals else None,
                }
            )
    for kind in ("linear", "hgb"):
        if kind in tabular:
            rec = tabular[kind]
            b_vals = [v["auc"] for v in rec["binary"].values()]
            p_vals = [v["spearman"] for v in rec["physical"].values()]
            pp_vals = [v["partial_spearman"] for v in rec["physical"].values()]
            summary_rows.append(
                {
                    "model": f"tabular_photometry_{kind}",
                    "readout": "sdss_15feat",
                    "headline_featured_auc": rec["binary"][BINARY_TARGETS[0]]["auc"],
                    "median_binary_auc": float(np.median(b_vals)),
                    "mean_binary_auc": float(np.mean(b_vals)),
                    "median_physical_spearman": float(np.median(p_vals)),
                    "median_physical_partial": float(np.median(pp_vals)),
                }
            )
    if sup:
        b_vals = [v["auc"] for v in sup["binary"].values()]
        p_vals = [v["spearman"] for v in sup["physical"].values()]
        pp_vals = [v["partial_spearman"] for v in sup["physical"].values()]
        summary_rows.append(
            {
                "model": "supervised_vit_s16",
                "readout": "gmask25_b11_e2e",
                "headline_featured_auc": sup["binary"][BINARY_TARGETS[0]]["auc"],
                "median_binary_auc": float(np.median(b_vals)),
                "mean_binary_auc": float(np.mean(b_vals)),
                "median_physical_spearman": float(np.median(p_vals)),
                "median_physical_partial": float(np.median(pp_vals)),
            }
        )

    payload = {
        "seed": SEED,
        "binary_targets": list(BINARY_TARGETS),
        "physical_targets": list(PHYSICAL_TARGETS),
        "summary_table": summary_rows,
        "probes": probes,
        "tabular": tabular,
        "supervised": sup,
    }
    _atomic_write_json(OUT_DOC, _sanitise(payload))
    print(f"Wrote {OUT_DOC} ({len(summary_rows)} summary rows)", file=sys.stderr, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 2 readout pooling & floor/ceiling benchmark.")
    ap.add_argument(
        "--stage",
        choices=("extract", "probe", "tabular", "supervised", "report", "all"),
        default="all",
    )
    ap.add_argument("--encoders", default="a1,mae_s0,moco_s0,untrained_s0")
    ap.add_argument("--sup-epochs", type=int, default=12)
    ap.add_argument("--plan", action="store_true")
    args = ap.parse_args()

    enc_list = [e.strip() for e in args.encoders.split(",") if e.strip()]
    for e in enc_list:
        if e not in ENCODERS:
            raise SystemExit(f"unknown encoder {e!r}; expected one of {sorted(ENCODERS)}")

    if args.plan:
        print(
            json.dumps(
                {
                    "encoders": enc_list,
                    "static_readouts": list(STATIC_READOUTS),
                    "learned_readout": "attentive_b11",
                    "binary_targets": list(BINARY_TARGETS),
                    "physical_targets": list(PHYSICAL_TARGETS),
                    "out_run": str(OUT_RUN),
                    "out_doc": str(OUT_DOC),
                },
                indent=2,
            )
        )
        return

    panel = load_canonical_panel()
    if args.stage in ("extract", "all"):
        stage_extract(enc_list, panel)
    if args.stage in ("probe", "all"):
        stage_probe(enc_list, panel)
    if args.stage in ("tabular", "all"):
        stage_tabular(panel)
    if args.stage in ("supervised", "all"):
        stage_supervised(panel, epochs=args.sup_epochs)
    if args.stage in ("report", "all"):
        stage_report()


if __name__ == "__main__":
    main()
