"""Unit tests for Phase 3 opt-in pretraining hygiene (grad_clip, D4 symmetry, outlier filtering)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from galaxy_jepa.callbacks.checkpoint import TrainCheckpointer
from galaxy_jepa.data.augment import (
    apply_d4_batch,
    d4_batch_transform,
    extreme_energy_outlier_ids,
)
from galaxy_jepa.data.cache import TensorCache, bake_cache, fit_normalise, write_scalars
from galaxy_jepa.data.dataset import ResumableShuffle, StampDataset
from galaxy_jepa.data.sources import DirectorySource
from galaxy_jepa.data.transforms import AsinhStretch, Pipeline
from galaxy_jepa.masking.blocks import MaskConfig
from galaxy_jepa.models.vit import VisionTransformer
from galaxy_jepa.objectives.jepa import Jepa, JepaConfig
from galaxy_jepa.objectives.loop import train_objective


def test_apply_d4_batch_group_coverage_norm_invariance_and_determinism() -> None:
    """D4 visits all 8 exact symmetries, preserves pixel multisets, and is deterministic."""
    # Asymmetric 4x4 single-channel pattern whose 8 D4 images are all distinct
    base = torch.arange(16, dtype=torch.float32).reshape(1, 1, 4, 4)
    batch = base.repeat(128, 1, 1, 1)

    a = apply_d4_batch(batch, seed=123)
    b = apply_d4_batch(batch, seed=123)
    c = apply_d4_batch(batch, seed=124)
    assert torch.equal(a, b)
    assert not torch.equal(a, c)

    # Every transformed sample has the identical sorted pixel multiset & L2 norm
    ref_sorted = torch.sort(base.reshape(-1)).values
    unique_imgs: set[tuple[float, ...]] = set()
    for i in range(batch.shape[0]):
        assert torch.equal(torch.sort(a[i].reshape(-1)).values, ref_sorted)
        unique_imgs.add(tuple(float(v) for v in a[i].reshape(-1)))
    assert len(unique_imgs) == 8, f"expected all 8 D4 elements, got {len(unique_imgs)}"


def test_grad_clip_bounds_step_and_rejects_invalid_values() -> None:
    """grad_clip must validate inputs and cap gradient norm cleanly during train_objective."""
    torch.manual_seed(0)
    enc = VisionTransformer(img_size=32, patch_size=8, embed_dim=16, depth=2, heads=2)
    cfg = JepaConfig(
        steps=2,
        batch_size=4,
        lr=1e-2,
        warmup_steps=1,
        pred_dim=16,
        pred_depth=1,
        pred_heads=2,
        mask=MaskConfig(beta=0.5),
        monitor_every=10,
        seed=0,
    )
    obj = Jepa(enc, cfg)
    batch = {
        "image": torch.randn(4, 3, 32, 32) * 50.0,
        "petro_rad_arcsec": torch.full((4,), 4.0),
        "pixel_scale": torch.full((4,), 0.396),
    }

    with pytest.raises(ValueError, match="grad_clip"):
        train_objective(obj, [batch], device="cpu", grad_clip=0.0)
    with pytest.raises(ValueError, match="grad_clip"):
        train_objective(obj, [batch], device="cpu", grad_clip=-1.0)

    # Compare step-1 weight displacement with aggressive grad_clip=0.01 vs unclipped
    torch.manual_seed(1)
    enc_u = VisionTransformer(img_size=32, patch_size=8, embed_dim=16, depth=2, heads=2)
    obj_u = Jepa(enc_u, cfg)
    init_w = obj_u.encoder.patch_embed.weight.detach().clone()
    train_objective(obj_u, [batch], device="cpu", grad_clip=None)
    disp_unclipped = float((obj_u.encoder.patch_embed.weight.detach() - init_w).norm())

    torch.manual_seed(1)
    enc_c = VisionTransformer(img_size=32, patch_size=8, embed_dim=16, depth=2, heads=2)
    obj_c = Jepa(enc_c, cfg)
    train_objective(obj_c, [batch], device="cpu", grad_clip=0.01)
    disp_clipped = float((obj_c.encoder.patch_embed.weight.detach() - init_w).norm())
    assert disp_clipped > 0.0 and disp_clipped < disp_unclipped


@pytest.mark.integration
def test_deterministic_resume_parity_with_d4_and_grad_clip(
    pretraining_corpus: Path, tmp_path: Path
) -> None:
    """REG-016 parity must hold with both grad_clip=1.0 and deterministic D4 enabled."""
    source = DirectorySource(pretraining_corpus)
    stretch = AsinhStretch(q=4.0)
    norm = fit_normalise(source, stretch, n_sample=1000, seed=0).valid
    baked = bake_cache(
        source, Pipeline((stretch, norm)), tmp_path / "cache", normalisation_hash="h"
    )
    write_scalars(
        baked.cache_dir, {int(r["object_id"]): float(r["petroRad_r"]) for r in source.rows}
    )
    cache = TensorCache(baked.cache_dir)

    # Also test exclude_ids + extreme_energy_outlier_ids on the same cache
    outliers, thresh = extreme_energy_outlier_ids(cache, trim_frac=0.10)
    assert len(outliers) >= 1 and np.isfinite(thresh)
    ds_all = StampDataset(cache, {}, list(cache.object_ids), scalars=cache.scalars)
    ds_filt = StampDataset(
        cache, {}, list(cache.object_ids), scalars=cache.scalars, exclude_ids=outliers
    )
    assert len(ds_filt) == len(ds_all) - len(outliers)
    assert set(ds_filt.object_ids).isdisjoint(set(outliers))
    # Verify _petro stays aligned after exclusion
    assert ds_filt._petro is not None and len(ds_filt._petro) == len(ds_filt)

    cfg = JepaConfig(
        steps=6,
        batch_size=4,
        lr=5e-4,
        lr_final=5e-6,
        warmup_steps=2,
        pred_dim=16,
        pred_depth=1,
        pred_heads=2,
        mask=MaskConfig(beta=0.5),
        monitor_every=3,
        seed=7,
    )

    def _build() -> tuple[Jepa, DataLoader, ResumableShuffle]:
        torch.manual_seed(7)
        enc = VisionTransformer(img_size=64, patch_size=16, embed_dim=16, depth=2, heads=2)
        obj = Jepa(enc, cfg)
        sampler = ResumableShuffle(len(ds_filt), seed=7)
        loader = DataLoader(ds_filt, batch_size=4, sampler=sampler, drop_last=True)
        return obj, loader, sampler

    obj_full, loader_full, sampler_full = _build()
    res_full = train_objective(
        obj_full,
        loader_full,
        device="cpu",
        sampler=sampler_full,
        grad_clip=1.0,
        batch_transform=d4_batch_transform,
    )

    ck = TrainCheckpointer(
        tmp_path / "ckpts",
        every=3,
        keep=4,
        config_hash="hygiene-test",
        normalisation_hash="h",
        schedule={"steps": cfg.steps, "warmup_steps": cfg.warmup_steps, "lr": cfg.lr},
    )
    obj_a, loader_a, sampler_a = _build()
    res_a = train_objective(
        obj_a,
        loader_a,
        device="cpu",
        checkpointer=ck,
        sampler=sampler_a,
        stop_after=3,
        grad_clip=1.0,
        batch_transform=d4_batch_transform,
    )
    assert res_a.steps_completed == 3

    obj_b, loader_b, sampler_b = _build()
    res_b = train_objective(
        obj_b,
        loader_b,
        device="cpu",
        checkpointer=ck,
        sampler=sampler_b,
        resume=True,
        grad_clip=1.0,
        batch_transform=d4_batch_transform,
    )
    assert res_b.steps_completed == 6
    assert np.allclose(res_b.losses, res_full.losses, rtol=1e-6, atol=1e-6)
    for (k1, v1), (k2, v2) in zip(
        obj_b.encoder.state_dict().items(), obj_full.encoder.state_dict().items(), strict=True
    ):
        assert k1 == k2 and torch.allclose(v1, v2, rtol=1e-6, atol=1e-6)
