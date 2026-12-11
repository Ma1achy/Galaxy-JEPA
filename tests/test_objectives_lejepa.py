"""Tests for True LeJEPA (no EMA, no predictor, multi-view invariance + SIGReg)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from galaxy_jepa.callbacks.checkpoint import TrainCheckpointer
from galaxy_jepa.data.dataset import ResumableShuffle
from galaxy_jepa.models.vit import VisionTransformer
from galaxy_jepa.objectives.lejepa import Lejepa, LejepaConfig
from galaxy_jepa.objectives.loop import train_objective


class _SyntheticStamps(Dataset[dict[str, torch.Tensor]]):
    def __init__(self, n: int = 32, size: int = 64, seed: int = 0):
        g = torch.Generator().manual_seed(seed)
        self.images = torch.randn(n, 3, size, size, generator=g)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {"image": self.images[idx]}


def _tiny_vit() -> VisionTransformer:
    return VisionTransformer(
        img_size=64,
        patch_size=8,
        in_chans=3,
        embed_dim=48,
        depth=2,
        heads=4,
    )


def _tiny_cfg(**overrides: object) -> LejepaConfig:
    base: dict[str, object] = {
        "steps": 6,
        "batch_size": 8,
        "lr": 1e-3,
        "lr_final": 1e-5,
        "warmup_steps": 2,
        "proj_hidden": 64,
        "proj_dim": 16,
        "n_global_views": 2,
        "n_local_views": 2,
        "global_window_min": 5,
        "global_window_max": 7,
        "local_window_min": 3,
        "local_window_max": 4,
        "sigreg_lambda": 0.05,
        "sigreg_slices": 64,
        "sigreg_quad_points": 9,
        "monitor_every": 2,
        "checkpoint_every": 3,
        "seed": 7,
    }
    base.update(overrides)
    return LejepaConfig(**base)  # type: ignore[arg-type]


def test_lejepa_has_no_ema_or_predictor_and_trains_finitely() -> None:
    torch.manual_seed(0)
    enc = _tiny_vit()
    obj = Lejepa(enc, _tiny_cfg())
    assert not hasattr(obj, "target_encoder")
    assert not hasattr(obj, "key_encoder")
    assert not hasattr(obj, "predictor")
    assert set(obj.checkpoint_modules()) == {"encoder", "projector"}

    batch = {"image": torch.randn(8, 3, 64, 64)}
    parts = obj.loss_parts(batch, seed=11)
    assert parts.sigreg is not None
    assert torch.isfinite(parts.total)
    assert torch.isfinite(parts.prediction)
    assert torch.isfinite(parts.sigreg)
    expected = 0.95 * parts.prediction + 0.05 * parts.sigreg
    assert torch.allclose(parts.total, expected, atol=1e-6)

    parts.total.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in obj.encoder.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in obj.projector.parameters())


def test_lejepa_views_are_deterministic_and_invalid_cfg_refused() -> None:
    torch.manual_seed(0)
    obj = Lejepa(_tiny_vit(), _tiny_cfg())
    x = torch.randn(4, 3, 64, 64)
    g1, l1 = obj.views(x, seed=42)
    g2, l2 = obj.views(x, seed=42)
    assert len(g1) == 2 and len(l1) == 2
    for a, b in zip(g1 + l1, g2 + l2, strict=True):
        assert torch.equal(a, b)

    with pytest.raises(ValueError, match="n_global_views"):
        Lejepa(_tiny_vit(), _tiny_cfg(n_global_views=1))
    with pytest.raises(ValueError, match="sigreg_lambda"):
        Lejepa(_tiny_vit(), _tiny_cfg(sigreg_lambda=0.0))


def test_lejepa_resumes_bit_identically_through_train_objective(tmp_path: Path) -> None:
    ds = _SyntheticStamps(n=24, size=64, seed=1)
    mon = {"image": ds.images[:8]}
    cfg = _tiny_cfg(steps=6, checkpoint_every=3)

    # Full uninterrupted run
    torch.manual_seed(123)
    obj_full = Lejepa(_tiny_vit(), cfg)
    res_full = train_objective(
        obj_full,
        DataLoader(ds, batch_size=8, sampler=ResumableShuffle(len(ds), seed=5), drop_last=True),
        device="cpu",
        monitor_batch=mon,
        grad_clip=1.0,
    )

    # Split 3 + 3 steps via TrainCheckpointer
    ckpt = TrainCheckpointer(
        tmp_path / "ckpts",
        every=3,
        keep=4,
        config_hash="lejepa-test",
        normalisation_hash="norm-test",
        schedule={"steps": 6},
    )
    torch.manual_seed(123)
    obj_a = Lejepa(_tiny_vit(), cfg)
    s_a = ResumableShuffle(len(ds), seed=5)
    train_objective(
        obj_a,
        DataLoader(ds, batch_size=8, sampler=s_a, drop_last=True),
        device="cpu",
        monitor_batch=mon,
        checkpointer=ckpt,
        sampler=s_a,
        resume=True,
        stop_after=3,
        grad_clip=1.0,
    )

    torch.manual_seed(999)  # deliberately different init; resume must restore exact state
    obj_b = Lejepa(_tiny_vit(), cfg)
    s_b = ResumableShuffle(len(ds), seed=5)
    res_b = train_objective(
        obj_b,
        DataLoader(ds, batch_size=8, sampler=s_b, drop_last=True),
        device="cpu",
        monitor_batch=mon,
        checkpointer=ckpt,
        sampler=s_b,
        resume=True,
        stop_after=3,
        grad_clip=1.0,
    )

    assert len(res_b.losses) == len(res_full.losses) == 6
    assert res_b.losses == pytest.approx(res_full.losses, abs=1e-6)
    for k, v in obj_full.encoder.state_dict().items():
        assert torch.allclose(obj_b.encoder.state_dict()[k], v, atol=1e-6)
