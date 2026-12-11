"""True LeJEPA objective — No EMA, No Predictor, Multi-View Invariance + SIGReg only.

Implements Balestriero & LeCun (*LeJEPA: Provable and Scalable Self-Supervised Learning Without
the Heuristics*, arXiv:2511.08544, Algorithm 1) on Galaxy-JEPA's ViT-S/16 backbone:

* **No EMA target encoder and no predictor.** Only a single online :class:`VisionTransformer`
  plus a lightweight MLP projector are trained.
* **Multi-view astro-safe crops on the fixed sin-cos grid.** For each stamp, ``n_global_views``
  large token windows (``global_window_min..global_window_max``) and ``n_local_views`` smaller
  central-biased token windows (``local_window_min..local_window_max``) are generated with
  independent deterministic $D_4$ symmetries (when ``view_d4=True``) and MoCo's sky-calibrated
  photometric / blur / noise augmentations (``objectives/moco.py``).
* **Exact LeJEPA objective (Eq. 7 / Algorithm 1):**

      z̄_global = (1 / V_g) Σ_{v=1..V_g} z_v
      L_pred   = (1 / V)   Σ_{v=1..V}   MSE(z_v, z̄_global)
      L_sigreg = (1 / V)   Σ_{v=1..V}   SIGReg(z_v)
      L_total  = (1 − λ) · L_pred + λ · L_sigreg

  Unlike bolting SIGReg onto EMA I-JEPA's penultimate layer (which caused "isotropic-but-empty"
  failure in Phase 4 Arm B3), SIGReg here operates in **projector space** as the sole
  anti-collapse regulariser, leaving the penultimate encoder layer (``DEFAULT_LAYER = -2``)
  free to organise semantic morphology directions.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import torch
from torch import nn

from galaxy_jepa.callbacks.collapse import CollapseFloorFreeze
from galaxy_jepa.data.augment import apply_d4_batch
from galaxy_jepa.models.vit import VisionTransformer
from galaxy_jepa.objectives.loop import LossParts
from galaxy_jepa.objectives.moco import Projector, blur
from galaxy_jepa.objectives.sigreg import (
    DEFAULT_DOMAIN,
    DEFAULT_QUAD_POINTS,
    DEFAULT_SLICES,
    sigreg,
)


@dataclasses.dataclass
class LejepaConfig:
    """Hyperparameters for True LeJEPA (no EMA, no predictor, multi-view + SIGReg)."""

    steps: int = 101_200
    batch_size: int = 32
    lr: float = 1.25e-4
    lr_final: float | None = 1.25e-7
    weight_decay: float = 0.05
    warmup_steps: int = 1250
    proj_hidden: int = 2048
    proj_dim: int = 256
    n_global_views: int = 2
    n_local_views: int = 2
    global_window_min: int = 10
    global_window_max: int = 14
    local_window_min: int = 6
    local_window_max: int = 8
    view_d4: bool = True
    gain_global: float = 0.1
    gain_band: float = 0.02
    blur_sigma: tuple[float, float] = (0.1, 2.0)
    blur_p: float = 0.5
    sky_sigma: tuple[float, float, float] = (0.395, 0.466, 0.598)
    noise_u_max: float = 1.0
    sigreg_lambda: float = 0.05
    sigreg_slices: int = DEFAULT_SLICES
    sigreg_quad_points: int = DEFAULT_QUAD_POINTS
    sigreg_domain: float = DEFAULT_DOMAIN
    monitor_every: int = 100
    checkpoint_every: int = 6325
    seed: int = 0


class Lejepa(nn.Module):
    """Single online encoder + projector trained with multi-view invariance and SIGReg."""

    name = "lejepa"

    def __init__(self, encoder: VisionTransformer, config: LejepaConfig):
        super().__init__()
        if config.n_global_views < 2:
            raise ValueError(f"n_global_views must be >= 2, got {config.n_global_views}")
        if config.n_local_views < 0:
            raise ValueError(f"n_local_views must be >= 0, got {config.n_local_views}")
        if not (0.0 < config.sigreg_lambda < 1.0):
            raise ValueError(f"sigreg_lambda must be in (0, 1), got {config.sigreg_lambda}")
        self.encoder = encoder
        self.config = config
        self.projector = Projector(encoder.embed_dim, config.proj_hidden, config.proj_dim)

    def _augment_view(
        self,
        images: torch.Tensor,
        *,
        g: torch.Generator,
        gd: torch.Generator,
        sky: torch.Tensor,
        side: int,
        central_margin: int,
        d4_seed: int,
    ) -> torch.Tensor:
        """Create one augmented token-window view ``(B, side², D)`` on the fixed sin-cos grid."""
        cfg = self.config
        b, c = images.shape[:2]
        grid = self.encoder.grid_size

        x = apply_d4_batch(images, seed=d4_seed) if cfg.view_d4 else images
        gain = (1.0 + cfg.gain_global * (2.0 * torch.rand(b, 1, 1, 1, generator=g) - 1.0)) * (
            1.0 + cfg.gain_band * (2.0 * torch.rand(b, c, 1, 1, generator=g) - 1.0)
        )
        sd = cfg.noise_u_max * torch.rand(b, 1, 1, 1, generator=g) * sky
        on = torch.rand(b, generator=g) < cfg.blur_p
        lo, hi = cfg.blur_sigma
        sig = torch.where(on, lo + (hi - lo) * torch.rand(b, generator=g), torch.zeros(b))

        x = x * gain.to(images.device)
        if bool(on.any()):
            x = blur(x, sig.to(images.device))
        x = x + sd.to(x.device) * torch.randn(x.shape, generator=gd, device=x.device)

        lo_pos = min(central_margin, grid - side)
        hi_pos = max(lo_pos, grid - side - central_margin)
        y0 = torch.randint(lo_pos, hi_pos + 1, (b,), generator=g)
        x0 = torch.randint(lo_pos, hi_pos + 1, (b,), generator=g)
        r = torch.arange(side)
        idx = (
            (y0[:, None, None] + r[None, :, None]) * grid + (x0[:, None, None] + r[None, None, :])
        ).reshape(b, side * side)
        tokens = self.encoder.patch_embed_tokens(x)
        idx = idx.to(images.device)
        return torch.gather(tokens, 1, idx.unsqueeze(-1).expand(-1, -1, tokens.shape[-1]))

    def views(
        self, images: torch.Tensor, seed: int
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """Generate ``(global_views, local_views)`` deterministically from ``seed``."""
        cfg = self.config
        c = images.shape[1]
        if len(cfg.sky_sigma) != c:
            raise ValueError(f"sky_sigma has {len(cfg.sky_sigma)} bands, the images {c}")
        sky = torch.tensor(cfg.sky_sigma, dtype=images.dtype).view(1, c, 1, 1)
        grid = self.encoder.grid_size

        g = torch.Generator().manual_seed(int(seed))
        gd = torch.Generator(device=images.device).manual_seed(int(seed) + 1)

        g_side = int(
            torch.randint(cfg.global_window_min, cfg.global_window_max + 1, (1,), generator=g)
        )
        globals_out = [
            self._augment_view(
                images,
                g=g,
                gd=gd,
                sky=sky,
                side=g_side,
                central_margin=0,
                d4_seed=int(seed) * 17 + 3 + v,
            )
            for v in range(cfg.n_global_views)
        ]

        locals_out: list[torch.Tensor] = []
        if cfg.n_local_views > 0:
            l_side = int(
                torch.randint(cfg.local_window_min, cfg.local_window_max + 1, (1,), generator=g)
            )
            # Keep local crops overlapping the central galaxy region rather than empty sky corners.
            margin = max(0, (grid - l_side) // 4)
            locals_out = [
                self._augment_view(
                    images,
                    g=g,
                    gd=gd,
                    sky=sky,
                    side=l_side,
                    central_margin=margin,
                    d4_seed=int(seed) * 17 + 101 + v,
                )
                for v in range(cfg.n_local_views)
            ]
        return globals_out, locals_out

    def loss_parts(self, batch: dict[str, Any], *, seed: int | None = None) -> LossParts:
        """One LeJEPA step: multi-view MSE to global-view mean + projector-space SIGReg."""
        step_seed = 0 if seed is None else int(seed)
        images = batch["image"].float()
        global_views, local_views = self.views(images, step_seed)
        all_views = [*global_views, *local_views]

        proj_views = [self.projector(self.encoder.run_tokens(tok).mean(dim=1)) for tok in all_views]
        n_g = len(global_views)

        # Compute invariance MSE and SIGReg in fp32 so bf16 never distorts means or cos/sin.
        with torch.autocast(device_type=images.device.type, enabled=False):
            zs = [z.float() for z in proj_views]
            global_mean = torch.stack(zs[:n_g], dim=0).mean(dim=0)
            pred_loss = torch.stack(
                [(z - global_mean).square().mean() for z in zs],
                dim=0,
            ).mean()
            sigreg_loss = torch.stack(
                [
                    sigreg(
                        z,
                        seed=step_seed * 31 + 7 + v,
                        slices=self.config.sigreg_slices,
                        quad_points=self.config.sigreg_quad_points,
                        domain=self.config.sigreg_domain,
                    )
                    for v, z in enumerate(zs)
                ],
                dim=0,
            ).mean()
            lam = self.config.sigreg_lambda
            total = (1.0 - lam) * pred_loss + lam * sigreg_loss

        return LossParts(total=total, prediction=pred_loss, sigreg=sigreg_loss)

    def make_optimiser(self) -> torch.optim.Optimizer:
        return torch.optim.AdamW(
            [*self.encoder.parameters(), *self.projector.parameters()],
            lr=self.config.lr,
            weight_decay=self.config.weight_decay,
        )

    @torch.no_grad()
    def momentum_update(self, step: int) -> None:
        # True LeJEPA has no EMA target encoder.
        return None

    @property
    def soft_rank_floor(self) -> bool:
        return False

    def soft_floor_note(self, floor: CollapseFloorFreeze) -> str:
        return (
            f"LeJEPA: M's soft rank floor ({floor.min_effective_rank:.2f}) is reported, not "
            f"gating (SIGReg enforces projector-space isotropy). The hard floor "
            f"({floor.hard_floor:.2f}) and the std floor still apply."
        )

    def checkpoint_modules(self) -> dict[str, nn.Module]:
        return {"encoder": self.encoder, "projector": self.projector}
