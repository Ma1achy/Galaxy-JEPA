"""Deterministic sky-symmetry augmentations and outlier-stamp helpers for pretraining hygiene.

Provides strictly opt-in primitives for local/GPU pretraining runs:
* :func:`apply_d4_batch` and :func:`d4_batch_transform` — exact 8-element dihedral ($D_4$)
  flips and 90-degree rotations applied per image in a batch with zero interpolation artefacts,
  seeded deterministically by ``step`` so checkpoint/resume parity (``REG-016``) stays exact.
* :func:`extreme_energy_outlier_ids` — identifies the top ``trim_frac`` heaviest-energy stamps
  in a baked :class:`~galaxy_jepa.data.cache.TensorCache` (matching ``e5_fit_normalisation``'s
  bad-imaging-run outlier trim so those corrupted stamps can also be excluded from training).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from galaxy_jepa.data.cache import TensorCache

__all__ = ["apply_d4_batch", "d4_batch_transform", "extreme_energy_outlier_ids"]

_D4_TAG = 0xD4D4D4D4


def apply_d4_batch(images: torch.Tensor, *, seed: int) -> torch.Tensor:
    """Apply an independent uniform random $D_4$ transform to each image in ``(B, C, H, W)``.

    Uses exact 90-degree rotations (``k in {0, 1, 2, 3}``) and optional horizontal reflection
    (``flip in {0, 1}``) — zero interpolation, exact pixel multiset & norm preservation, and
    invariant centred Petrosian boxes.
    """
    if images.ndim != 4 or images.shape[-1] != images.shape[-2]:
        raise ValueError(f"apply_d4_batch requires square (B, C, H, W) tensor, got {images.shape}")
    b = int(images.shape[0])
    if b == 0:
        return images.clone()
    rng = np.random.default_rng([int(seed), _D4_TAG])
    ks = rng.integers(0, 4, size=b)
    flips = rng.integers(0, 2, size=b)
    out = torch.empty_like(images)
    for i in range(b):
        x = images[i]
        if flips[i]:
            x = torch.flip(x, dims=(-1,))
        k = int(ks[i])
        if k:
            x = torch.rot90(x, k=k, dims=(-2, -1))
        out[i] = x
    return out


def d4_batch_transform(batch: dict[str, Any], seed: int) -> dict[str, Any]:
    """``train_objective`` ``batch_transform`` hook applying deterministic per-step $D_4$."""
    updated = dict(batch)
    updated["image"] = apply_d4_batch(batch["image"], seed=seed)
    return updated


def extreme_energy_outlier_ids(
    cache: TensorCache,
    *,
    trim_frac: float = 0.001,
    chunk: int = 512,
    device: str | None = None,
    progress_every: int = 0,
) -> tuple[list[int], float]:
    """Return ``(outlier_ids, threshold)`` for the top ``trim_frac`` stamps by sum-of-squares."""
    if not (0.0 <= trim_frac < 1.0):
        raise ValueError(f"trim_frac must be in [0, 1), got {trim_frac!r}")
    n = len(cache)
    if n == 0 or trim_frac == 0.0:
        return [], float("inf")
    dev = device if device is not None else ("mps" if torch.backends.mps.is_available() else "cpu")
    mm = cache.data
    energies = np.empty(n, dtype=np.float64)
    with torch.inference_mode():
        for start in range(0, n, chunk):
            end = min(start + chunk, n)
            blk = torch.from_numpy(np.array(mm[start:end], copy=True)).to(dev, dtype=torch.float32)
            energies[start:end] = blk.square().sum(dim=(1, 2, 3)).cpu().numpy().astype(np.float64)
            if progress_every and (end % progress_every < chunk or end == n):
                print(f"  [outliers] {end:,}/{n:,}", flush=True)
    threshold = float(np.quantile(energies, 1.0 - trim_frac))
    bad_idx = np.flatnonzero(energies > threshold)
    ids_arr = np.asarray(cache.object_ids, dtype=np.int64)
    return [int(ids_arr[i]) for i in bad_idx], threshold
