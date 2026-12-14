"""Phase 6 Stage 6A: Cross-family Axes H2a (12-block emergence & EFIGI OOD) and
12-layer representation geometry / circuit comparison (effective rank, Linear CKA,
principal subspace alignment) across all five clean exp_v1 encoders:
    c4_lejepa_d4, b1_beta0, c1_ijepa_d4, c2_moco_d4, c3_mae_d4
compared against historical A1 and untrained-s{0,1,2} from runs/almagest/axes_phys/h/.

Never modifies any pinned historical files (runs/almagest/axes_phys/h/ is read-only).
All outputs go to runs/exp_v1/phase6_axes/ and docs/exp_v1/phase6_axes_h2a_and_circuits.json.

Usage:
    GJ_CONFIG=configs/pretrain_v2.yaml F0_CACHE_BASE="/Volumes/X10 Pro/galaxy-jepa/runs/m_v2/cache" \
      F0_NORM_PREFIX=246d8de6ba9a .venv/bin/python artifacts/exp_phase6_axes_and_circuits.py extract --enc c4_lejepa_d4
    .venv/bin/python artifacts/exp_phase6_axes_and_circuits.py h2a --enc c4_lejepa_d4
    .venv/bin/python artifacts/exp_phase6_axes_and_circuits.py report
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "artifacts") not in sys.path:
    sys.path.insert(0, str(ROOT / "artifacts"))

import axes_a_ordinal as A  # noqa: E402
import axes_h as HMOD  # noqa: E402

H_HIST = A.OUT / "h"
OUT = ROOT / "runs" / "exp_v1" / "phase6_axes"
DOC_OUT = ROOT / "docs" / "exp_v1" / "phase6_axes_h2a_and_circuits.json"

EXP_ENCODERS = (
    "c4_lejepa_d4",
    "b1_beta0",
    "c1_ijepa_d4",
    "c2_moco_d4",
    "c3_mae_d4",
)
UNTRAINED = ("untrained-s0", "untrained-s1", "untrained-s2")
CKA_N = 8000
CKA_SEED = 20261213


def ckpt_for(enc: str) -> Path:
    p = ROOT / "runs" / "exp_v1" / enc / "encoder.pt"
    if not p.exists():
        raise FileNotFoundError(f"Missing encoder checkpoint: {p}")
    return p


def step_extract(enc: str, force: bool = False, batch_size: int = 64) -> None:
    import torch
    from f0_preconditions import check
    from galaxy_jepa.data.dataset import StampDataset
    from galaxy_jepa.harness import _probe_rows
    from galaxy_jepa.models.vit import load_frozen_encoder

    OUT.mkdir(parents=True, exist_ok=True)
    out_npy = OUT / f"layers_{enc}.npy"
    out_meta = OUT / f"extract_{enc}.json"
    if not force and out_npy.exists() and out_meta.exists():
        print(f"[extract] {enc}: already exists ({out_npy}), skipping (use --force to overwrite)")
        return

    z = np.load(H_HIST / "targets.npz", allow_pickle=False)
    ids = z["ids"]
    cfg, cache = check(verbose=False)
    device = cfg.runtime.resolved_device()
    rows, _ = _probe_rows(cache, cfg.paths.probe_dir)

    ckpt = ckpt_for(enc)
    model = load_frozen_encoder(ckpt, map_location="cpu")
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    ds = StampDataset(cache, rows, [int(i) for i in ids])
    assert np.array_equal(np.asarray(ds.object_ids, dtype=np.int64), ids), "dataset order mismatch"

    n = len(ids)
    layers = np.lib.format.open_memmap(out_npy, mode="w+", dtype=np.float32, shape=(n, 12, 384))
    loader = torch.utils.data.DataLoader(ds, batch_size=batch_size, num_workers=0)

    t0, i0 = time.perf_counter(), 0
    with torch.inference_mode():
        for b in loader:
            x = b["image"].float().to(device)
            outs = model.layer_tokens(x)
            k = len(x)
            layers[i0 : i0 + k] = torch.stack([o.mean(1) for o in outs], 1).float().cpu().numpy()
            i0 += k
            if i0 % 6400 < batch_size:
                el = time.perf_counter() - t0
                A.log(f"extract {enc} {i0}/{n} ({i0 / el:.0f} img/s)")

    layers.flush()
    dt = time.perf_counter() - t0
    meta = {
        "encoder": enc,
        "checkpoint": str(ckpt),
        "n": int(n),
        "shape": [int(n), 12, 384],
        "seconds": float(dt),
        "img_per_sec": float(n / max(dt, 1e-6)),
    }
    out_meta.write_text(json.dumps(meta, indent=2))
    print(f"[extract] {enc}: done {n} galaxies in {dt:.1f}s ({meta['img_per_sec']:.0f} img/s)")


def step_h2a(enc: str, force: bool = False) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    out_npz = OUT / f"h2a_{enc}.npz"
    if not force and out_npz.exists():
        print(f"[h2a] {enc}: already exists ({out_npz}), skipping (use --force to overwrite)")
        return

    z = np.load(H_HIST / "targets.npz", allow_pickle=False)
    targets, _ = HMOD.load_targets(z)
    layers_path = OUT / f"layers_{enc}.npy"
    if not layers_path.exists():
        raise FileNotFoundError(f"Missing extracted layers: {layers_path}")
    L = np.load(layers_path, mmap_mode="r")
    C = float(json.loads((H_HIST / "probe_c.json").read_text())["c"])

    out: dict[str, np.ndarray] = {}
    t_start = time.perf_counter()
    for block_idx in range(12):
        tb = time.perf_counter()
        Xall = np.asarray(L[:, block_idx], dtype=np.float64)
        for t in targets:
            rows, tr, te = t.rows, t.fit | t.val, t.te
            X = Xall[rows]
            mu = X[tr].mean(0)
            sd = np.maximum(X[tr].std(0), 1e-9)
            X = (X - mu) / sd
            if t.kind == "binary":
                w, b = HMOD.newton_logistic(X[tr], t.y[tr].astype(float), C)
                s = X[te] @ w + b
            else:
                fitrows, val = t.fit, t.val
                best = None
                mdl = A.Model("ord", X[fitrows], np.zeros(fitrows.sum()), t.p[fitrows], t.n[fitrows])
                for lam in 10.0 ** np.arange(1, -5.25, -0.5):
                    m = mdl.fit(lam)
                    ll = float(t.n[val] @ (t.p[val] * A.logp("ord", m, X[val], np.zeros(val.sum()))).sum(1)) / t.n[val].sum()
                    if best is None or ll > best[0]:
                        best = (ll, lam)
                mdl = A.Model("ord", X[tr], np.zeros(tr.sum()), t.p[tr], t.n[tr])
                for lam in 10.0 ** np.arange(1, -5.25, -0.5):
                    m = mdl.fit(lam)
                    if lam == best[1]:
                        break
                s = X[te] @ m["w"]
            out[f"{block_idx + 1}|{t.name}"] = s.astype(np.float32)
        A.log(f"H2a {enc} block {block_idx + 1}/12 done ({time.perf_counter() - tb:.1f}s)")
    np.savez(out_npz, **out)
    print(f"[h2a] {enc}: all 12 blocks done in {time.perf_counter() - t_start:.1f}s -> {out_npz}")


def _effective_rank(X: np.ndarray) -> float:
    Xc = X.astype(np.float64) - X.mean(axis=0, keepdims=True)
    s = np.linalg.svd(Xc, full_matrices=False, compute_uv=False)
    e = s ** 2
    tot = float(e.sum())
    if tot <= 0.0:
        return 0.0
    p = e / tot
    p = p[p > 1e-15]
    return float(np.exp(-np.sum(p * np.log(p))))


def _linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    Xc = X.astype(np.float64) - X.mean(axis=0, keepdims=True)
    Yc = Y.astype(np.float64) - Y.mean(axis=0, keepdims=True)
    xy = Xc.T @ Yc
    xx = Xc.T @ Xc
    yy = Yc.T @ Yc
    num = float(np.sum(xy * xy))
    den = float(np.sqrt(np.sum(xx * xx) * np.sum(yy * yy)))
    return num / max(den, 1e-15)


def _top_k_basis(X: np.ndarray, k: int = 16) -> np.ndarray:
    Xc = X.astype(np.float64) - X.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(Xc, full_matrices=False)
    return vt[:k].T  # (D, k)


def _subspace_overlap(U: np.ndarray, V: np.ndarray) -> float:
    # Mean squared cosine of principal angles = ||U^T V||_F^2 / k
    M = U.T @ V
    return float(np.sum(M * M) / U.shape[1])


def step_report() -> None:
    from scipy.stats import kendalltau
    import almagest_axes as AXS

    z = np.load(H_HIST / "targets.npz", allow_pickle=False)
    targets, metas = HMOD.load_targets(z)
    label_map = {m["name"]: m["label"] for m in metas}

    h2: dict[str, np.lib.npyio.NpzFile] = {}
    for e in UNTRAINED + ("A1",):
        p = H_HIST / f"h2a_{e}.npz"
        if p.exists():
            h2[e] = np.load(p, allow_pickle=False)
    for e in EXP_ENCODERS:
        p = OUT / f"h2a_{e}.npz"
        if p.exists():
            h2[e] = np.load(p, allow_pickle=False)

    avail_models = [e for e in (*EXP_ENCODERS, "A1") if e in h2]
    avail_untrained = [e for e in UNTRAINED if e in h2]
    print(f"[report] H2a models: {avail_models} | untrained: {avail_untrained}")

    targets_out: dict[str, dict] = {}
    summary_by_kind: dict[str, dict[str, dict[str, list[float]]]] = {
        k: {e: {str(b): [] for b in range(1, 13)} for e in (*avail_models, "untrained_max")}
        for k in ("binary", "ordinal", "efigi")
    }

    for t in targets:
        te_ = t.te
        n = int(te_.sum())
        rng = np.random.default_rng(HMOD.SEED + 7)
        idx = [rng.integers(0, n, n) for _ in range(200)]
        yt = (
            t.y[te_]
            if t.kind == "binary"
            else (t.raw_y[te_] if getattr(t, "raw_y", None) is not None else t.p[te_] @ np.arange(1, t.K + 1))
        )

        def met(eta: np.ndarray, i: np.ndarray | None = None) -> float:
            e, y = (eta, yt) if i is None else (eta[i], yt[i])
            return float(AXS.fast_auc(y, e)) if t.kind == "binary" else float(kendalltau(e, y)[0])

        metric_by_block: dict[str, list[float]] = {}
        for e in h2:
            vals = [met(h2[e][f"{k + 1}|{t.name}"]) for k in range(12)]
            metric_by_block[e] = vals

        un_max = (
            np.column_stack([metric_by_block[u] for u in avail_untrained]).max(axis=1).tolist()
            if avail_untrained
            else [0.0] * 12
        )
        for b in range(12):
            summary_by_kind[t.kind]["untrained_max"][str(b + 1)].append(float(un_max[b]))

        # Precompute bootstrap max-untrained per block once per target
        u_boot = None
        if avail_untrained:
            u_boot = [
                np.column_stack([[met(h2[u][f"{k + 1}|{t.name}"], i) for i in idx] for u in avail_untrained]).max(axis=1)
                for k in range(12)
            ]

        emergence: dict[str, int | None] = {}
        peak_block: dict[str, int] = {}
        peak_metric: dict[str, float] = {}
        b11_metric: dict[str, float] = {}
        b12_metric: dict[str, float] = {}
        for e in avail_models:
            arr = np.asarray(metric_by_block[e], dtype=float)
            peak_block[e] = int(arr.argmax()) + 1
            peak_metric[e] = float(arr.max())
            b11_metric[e] = float(arr[10])
            b12_metric[e] = float(arr[11])
            for b in range(12):
                summary_by_kind[t.kind][e][str(b + 1)].append(float(arr[b]))

            emer = None
            if u_boot is not None:
                for k in range(12):
                    eb = np.array([met(h2[e][f"{k + 1}|{t.name}"], i) for i in idx])
                    lo = float(np.percentile(eb - u_boot[k], 2.5))
                    if lo > 0.05:
                        emer = k + 1
                        break
            emergence[e] = emer

        targets_out[t.name] = {
            "kind": t.kind,
            "label": label_map[t.name],
            "n_test": n,
            "n_train": int((t.fit | t.val).sum()),
            "metric_by_block": metric_by_block,
            "untrained_max_by_block": un_max,
            "emergence_block": emergence,
            "peak_block": peak_block,
            "peak_metric": peak_metric,
            "b11_metric": b11_metric,
            "b12_metric": b12_metric,
        }

    # Aggregate median curves per kind
    medians_by_kind: dict[str, dict[str, list[float]]] = {}
    for kind, enc_dict in summary_by_kind.items():
        medians_by_kind[kind] = {}
        for e, bdict in enc_dict.items():
            medians_by_kind[kind][e] = [float(np.median(bdict[str(b)])) for b in range(1, 13)]

    # --- 12-layer Representation Geometry & Circuit Comparison ---
    is_test = np.flatnonzero(z["is_test"])
    rng = np.random.default_rng(CKA_SEED)
    sub_idx = np.sort(rng.choice(is_test, min(CKA_N, len(is_test)), replace=False))

    layer_paths: dict[str, Path] = {}
    for e in EXP_ENCODERS:
        p = OUT / f"layers_{e}.npy"
        if p.exists():
            layer_paths[e] = p
    if (H_HIST / "layers_A1.npy").exists():
        layer_paths["A1"] = H_HIST / "layers_A1.npy"

    print(f"[report] Geometry/CKA on {len(sub_idx)} test galaxies across: {list(layer_paths.keys())}")
    sub_feats: dict[str, np.ndarray] = {}
    erank: dict[str, list[float]] = {}
    top16_bases: dict[str, list[np.ndarray]] = {}
    for e, p in layer_paths.items():
        mm = np.load(p, mmap_mode="r")
        arr = np.asarray(mm[sub_idx], dtype=np.float32)  # (N, 12, 384)
        sub_feats[e] = arr
        erank[e] = [_effective_rank(arr[:, b]) for b in range(12)]
        top16_bases[e] = [_top_k_basis(arr[:, b], k=16) for b in range(12)]

    cka_vs_lejepa_12x12: dict[str, list[list[float]]] = {}
    cka_b11_pairwise: dict[str, dict[str, float]] = {}
    cka_diag_vs_lejepa: dict[str, list[float]] = {}
    subspace_vs_lejepa_b11: dict[str, list[float]] = {}

    encs_geom = list(sub_feats.keys())
    for e1 in encs_geom:
        cka_b11_pairwise[e1] = {}
        for e2 in encs_geom:
            cka_b11_pairwise[e1][e2] = _linear_cka(sub_feats[e1][:, 10], sub_feats[e2][:, 10])

    if "c4_lejepa_d4" in sub_feats:
        ref = sub_feats["c4_lejepa_d4"]
        ref_b11_u = top16_bases["c4_lejepa_d4"][10]
        for e in encs_geom:
            mat = [[_linear_cka(ref[:, i], sub_feats[e][:, j]) for j in range(12)] for i in range(12)]
            cka_vs_lejepa_12x12[e] = mat
            cka_diag_vs_lejepa[e] = [mat[i][i] for i in range(12)]
            subspace_vs_lejepa_b11[e] = [_subspace_overlap(ref_b11_u, top16_bases[e][j]) for j in range(12)]

    report = {
        "models": avail_models,
        "untrained": avail_untrained,
        "n_targets": len(targets),
        "medians_by_kind": medians_by_kind,
        "targets": targets_out,
        "geometry": {
            "n_test_sample": int(len(sub_idx)),
            "effective_rank_by_block": erank,
            "cka_b11_pairwise": cka_b11_pairwise,
            "cka_diag_vs_lejepa": cka_diag_vs_lejepa,
            "cka_12x12_vs_lejepa": cka_vs_lejepa_12x12,
            "top16_subspace_overlap_vs_lejepa_b11": subspace_vs_lejepa_b11,
        },
    }
    DOC_OUT.parent.mkdir(parents=True, exist_ok=True)
    DOC_OUT.write_text(json.dumps(report, indent=2))
    print(f"[report] Wrote {DOC_OUT}")
    # Print quick summary table
    for kind in ("binary", "ordinal", "efigi"):
        print(f"\n=== {kind.upper()} MEDIAN (b11 / peak) ===")
        for e in (*avail_models, "untrained_max"):
            curve = medians_by_kind[kind][e]
            print(f"  {e:16s}  b11={curve[10]:.4f}  b12={curve[11]:.4f}  peak={max(curve):.4f} (b{int(np.argmax(curve)) + 1})")
    print("\n=== EFFECTIVE RANK (b1 / b6 / b11 / b12) ===")
    for e, r in erank.items():
        print(f"  {e:16s}  b1={r[0]:6.1f}  b6={r[5]:6.1f}  b11={r[10]:6.1f}  b12={r[11]:6.1f}")
    if "c4_lejepa_d4" in cka_b11_pairwise:
        print("\n=== LINEAR CKA vs c4_lejepa_d4 (b11) ===")
        for e, val in cka_b11_pairwise["c4_lejepa_d4"].items():
            print(f"  {e:16s}  CKA(b11)={val:.4f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_ext = sub.add_parser("extract")
    p_ext.add_argument("--enc", required=True, choices=EXP_ENCODERS)
    p_ext.add_argument("--force", action="store_true")
    p_ext.add_argument("--batch-size", type=int, default=64)

    p_h2 = sub.add_parser("h2a")
    p_h2.add_argument("--enc", required=True, choices=EXP_ENCODERS)
    p_h2.add_argument("--force", action="store_true")

    sub.add_parser("report")

    args = ap.parse_args()
    if args.cmd == "extract":
        step_extract(args.enc, force=args.force, batch_size=args.batch_size)
    elif args.cmd == "h2a":
        step_h2a(args.enc, force=args.force)
    elif args.cmd == "report":
        step_report()


if __name__ == "__main__":
    main()
