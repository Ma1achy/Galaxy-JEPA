"""Erratum helper for Brief DD Part 4 density chunk over-count (REG-018, 2026-11-27).

Why this exists:
    ``artifacts/dd_part4.py`` (pinned by SHA-1 ``e7a769c4df7b5bfe9c38d3d226237f9d7e27539c`` in
    ``docs/ladder_v2/manifest.yaml`` and ``docs/ladder_v2/audit.md``) computes latent firing
    densities via::

        for a in range(0, min(len(tok), 256 * 1000), 65536):
            dens += (sae.encode(tok[a:a + 65536]) > 0).float().sum(0)
        dens /= min(len(tok), 256 * 1000)

    Because ``256 * 1000 = 256_000`` is not a multiple of ``65536``, when ``len(tok) >= 262_144``
    the final slice ``tok[196608:262144]`` sums **262,144** tokens while dividing by **256,000**.
    For an always-firing latent this inflates density to ``262144 / 256000 = 1.024`` (+2.4%),
    and when firing rates differ between the 256,000-token prefix and the extra 6,144-token tail,
    old ``(a_j + b_j) / 256000`` vs corrected ``a_j / 256000`` can shift absolute densities by up
    to ``0.024`` (2.4 percentage points), potentially changing latent rankings and ±25%-density
    control pools.

This module keeps ``artifacts/dd_part4.py`` byte-identical so every historical manifest SHA-1
pin remains intact, while providing the corrected :func:`capped_token_density` implementation
and a CLI comparison helper.

    .venv/bin/python artifacts/erratum_dd_part4.py --synthetic-check
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

REPO = Path(__file__).resolve().parents[1]
LIVE_THRESHOLD = 1e-4


def load_sae_checkpoint(ckpt_path: Path, *, device: str = "cpu") -> torch.nn.Module:
    """Load a ``dd_sae.TopKSAE`` checkpoint without importing heavy run drivers."""
    if str(Path(__file__).resolve().parent) not in sys.path:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    from dd_sae import TopKSAE

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    d = int(ck["state"]["b_pre"].shape[0])
    sae = TopKSAE(d, int(ck["n"]), int(ck["k"]))
    sae.load_state_dict(ck["state"])
    return sae.to(device).eval()


@torch.no_grad()
def compare_store_densities(
    sae: torch.nn.Module,
    tok: np.ndarray,
    *,
    max_tokens: int = 256 * 1000,
    chunk: int = 65536,
    latent: int = 328,
    live_threshold: float = LIVE_THRESHOLD,
    control_rel_tol: float = 0.25,
    device: str = "cpu",
) -> dict[str, object]:
    """Compare legacy uncapped vs corrected capped firing densities on a real or synthetic store."""
    legacy = legacy_uncapped_token_density(
        sae, tok, max_tokens=max_tokens, chunk=chunk, device=device
    )
    capped = capped_token_density(sae, tok, max_tokens=max_tokens, chunk=chunk, device=device)
    diff = legacy - capped
    abs_diff = np.abs(diff)
    nz = capped > 0.0
    rel_diff = np.zeros_like(capped)
    rel_diff[nz] = abs_diff[nz] / capped[nz]

    live_legacy = legacy >= live_threshold
    live_capped = capped >= live_threshold
    crossed_live = np.flatnonzero(live_legacy != live_capped).tolist()

    # Compare rankings on latents that fire at least once in either estimate
    active = (legacy > 0.0) | (capped > 0.0)
    if int(active.sum()) >= 2:
        rho = float(spearmanr(legacy[active], capped[active]).statistic)
    else:
        rho = float("nan")

    k_top = min(100, len(capped))
    top_legacy = np.argsort(-legacy)[:k_top].tolist()
    top_capped = np.argsort(-capped)[:k_top].tolist()
    top_set_overlap = len(set(top_legacy) & set(top_capped))
    top_exact_order_matches = sum(int(a == b) for a, b in zip(top_legacy, top_capped, strict=True))

    # Check ±25% density control pool around the target latent (dd_part4.py:79)
    pool_info: dict[str, object] | None = None
    if 0 <= latent < len(capped):
        near_legacy = {
            int(j)
            for j in np.where(np.abs(legacy - legacy[latent]) <= control_rel_tol * legacy[latent])[
                0
            ]
            if int(j) != latent
        }
        near_capped = {
            int(j)
            for j in np.where(np.abs(capped - capped[latent]) <= control_rel_tol * capped[latent])[
                0
            ]
            if int(j) != latent
        }
        union = near_legacy | near_capped
        inter = near_legacy & near_capped
        ctrl_legacy = (
            int(np.random.default_rng(20260926).choice(sorted(near_legacy)))
            if near_legacy
            else None
        )
        ctrl_capped = (
            int(np.random.default_rng(20260926).choice(sorted(near_capped)))
            if near_capped
            else None
        )
        pool_info = {
            "latent": int(latent),
            "density_legacy": float(legacy[latent]),
            "density_capped": float(capped[latent]),
            "abs_diff": float(abs_diff[latent]),
            "rel_diff": float(rel_diff[latent]) if capped[latent] > 0.0 else None,
            "pool_size_legacy": len(near_legacy),
            "pool_size_capped": len(near_capped),
            "pool_jaccard": float(len(inter) / len(union)) if union else 1.0,
            "pool_only_in_legacy": sorted(near_legacy - near_capped),
            "pool_only_in_capped": sorted(near_capped - near_legacy),
            "seeded_control_legacy": ctrl_legacy,
            "seeded_control_capped": ctrl_capped,
            "seeded_control_changed": ctrl_legacy != ctrl_capped,
        }

    return {
        "n_tokens_total": int(len(tok)),
        "max_tokens": int(max_tokens),
        "chunk": int(chunk),
        "legacy_tokens_actually_summed": int(
            sum(min(len(tok), a + chunk) - a for a in range(0, min(len(tok), max_tokens), chunk))
        ),
        "n_latents": int(len(capped)),
        "n_live_legacy": int(live_legacy.sum()),
        "n_live_capped": int(live_capped.sum()),
        "n_crossed_live_threshold": len(crossed_live),
        "crossed_live_latents": crossed_live[:50],
        "n_gt_1_legacy": int((legacy > 1.0).sum()),
        "n_gt_1_capped": int((capped > 1.0).sum()),
        "max_abs_diff": float(abs_diff.max()) if len(abs_diff) else 0.0,
        "median_abs_diff_active": float(np.median(abs_diff[active])) if active.any() else 0.0,
        "max_rel_diff_active": float(rel_diff[nz].max()) if nz.any() else 0.0,
        "median_rel_diff_active": float(np.median(rel_diff[nz])) if nz.any() else 0.0,
        "spearman_rank_corr_active": rho,
        "top100_set_overlap": top_set_overlap,
        "top100_exact_position_matches": top_exact_order_matches,
        "target_latent_control_pool": pool_info,
    }


@torch.no_grad()
def capped_token_density(
    sae: torch.nn.Module,
    tok: np.ndarray,
    *,
    max_tokens: int = 256 * 1000,
    chunk: int = 65536,
    device: str = "cpu",
) -> np.ndarray:
    """Exact per-latent firing density over the first ``min(len(tok), max_tokens)`` tokens.

    Caps every slice at ``min(a + chunk, lim)`` so numerator and denominator always span the
    identical token count, including non-multiple chunk sizes and empty/short token stores.
    """
    if chunk <= 0:
        raise ValueError(f"chunk must be positive, got {chunk!r}")
    if max_tokens < 0:
        raise ValueError(f"max_tokens must be >= 0, got {max_tokens!r}")
    n_latents = int(sae.W_enc.shape[0])
    lim = min(len(tok), max_tokens)
    if lim == 0:
        return np.zeros(n_latents, dtype=np.float64)

    counts = np.zeros(n_latents, dtype=np.float64)
    seen = 0
    for a in range(0, lim, chunk):
        b = min(a + chunk, lim)
        batch = torch.from_numpy(np.asarray(tok[a:b], dtype=np.float32)).to(device)
        counts += (sae.encode(batch) > 0).float().sum(0).cpu().numpy().astype(np.float64)
        seen += b - a
    assert seen == lim
    return counts / float(lim)


@torch.no_grad()
def legacy_uncapped_token_density(
    sae: torch.nn.Module,
    tok: np.ndarray,
    *,
    max_tokens: int = 256 * 1000,
    chunk: int = 65536,
    device: str = "cpu",
) -> np.ndarray:
    """Isolated reproduction of the historical ``dd_part4.py:75-77`` uncapped chunk bug."""
    n_latents = int(sae.W_enc.shape[0])
    lim = min(len(tok), max_tokens)
    if lim == 0:
        return np.zeros(n_latents, dtype=np.float64)
    counts = np.zeros(n_latents, dtype=np.float64)
    for a in range(0, lim, chunk):
        batch = torch.from_numpy(np.asarray(tok[a : a + chunk], dtype=np.float32)).to(device)
        counts += (sae.encode(batch) > 0).float().sum(0).cpu().numpy().astype(np.float64)
    return counts / float(lim)


DEFAULT_STORE_CASES: tuple[dict[str, object], ...] = (
    {
        "name": "M_b11_x8",
        "sae_ckpt": REPO / "runs" / "dd" / "sae" / "M_b11_x8.pt",
        "tokens": REPO / "runs" / "dd" / "sae_tokens" / "M_b11_sae_eval.npy",
        "latent": 328,
    },
    {
        "name": "A1_b11_x8",
        "sae_ckpt": REPO / "runs" / "ladder_v2" / "a1" / "dd" / "sae" / "A1_b11_x8.pt",
        "tokens": REPO / "runs" / "ladder_v2" / "a1" / "dd" / "sae_tokens" / "A1_b11_sae_eval.npy",
        "latent": 328,
    },
)


def main() -> None:
    ap = argparse.ArgumentParser(description="Quantify REG-018 density bias in dd_part4.py.")
    ap.add_argument("--synthetic-check", action="store_true")
    ap.add_argument(
        "--check-store",
        action="store_true",
        help="Quantify REG-018 on real on-disk SAE checkpoints and sae_eval token stores.",
    )
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional JSON output path (atomic write).",
    )
    args = ap.parse_args()
    if args.synthetic_check:
        if str(Path(__file__).resolve().parent) not in sys.path:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
        from dd_sae import TopKSAE

        sae = TopKSAE(d=8, n=4, k=4)
        with torch.no_grad():
            sae.b_enc.fill_(10.0)  # always fires -> true density is 1.0
        tok = np.zeros((300, 8), dtype=np.float32)
        buggy = legacy_uncapped_token_density(sae, tok, max_tokens=250, chunk=64)
        fixed = capped_token_density(sae, tok, max_tokens=250, chunk=64)
        print(
            json.dumps(
                {
                    "lim": 250,
                    "chunk": 64,
                    "true_density": 1.0,
                    "legacy_uncapped_density": buggy.tolist(),
                    "capped_density": fixed.tolist(),
                    "legacy_inflation_ratio": float(buggy[0] / fixed[0]),
                    "dd_part4_scale_inflation_ratio": 262144.0 / 256000.0,
                },
                indent=2,
            )
        )
    if args.check_store:
        results: dict[str, object] = {}
        for case in DEFAULT_STORE_CASES:
            name = str(case["name"])
            ckpt_path = Path(str(case["sae_ckpt"]))
            tok_path = Path(str(case["tokens"]))
            latent = int(case["latent"])  # type: ignore[arg-type]
            if not ckpt_path.is_file() or not tok_path.is_file():
                results[name] = {
                    "skipped": True,
                    "reason": f"missing {ckpt_path} or {tok_path}",
                }
                continue
            sae = load_sae_checkpoint(ckpt_path, device=args.device)
            tok = np.load(tok_path, mmap_mode="r")
            results[name] = {
                "sae_ckpt": str(ckpt_path.relative_to(REPO)),
                "tokens": str(tok_path.relative_to(REPO)),
                **compare_store_densities(sae, tok, latent=latent, device=args.device),
            }
        payload = {
            "defect": "REG-018",
            "pinned_dd_part4_preserved": True,
            "device": args.device,
            "stores": results,
        }
        text = json.dumps(payload, indent=2) + "\n"
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            tmp = args.out.with_suffix(args.out.suffix + ".tmp")
            tmp.write_text(text)
            tmp.replace(args.out)
        print(text, end="")


if __name__ == "__main__":
    main()
