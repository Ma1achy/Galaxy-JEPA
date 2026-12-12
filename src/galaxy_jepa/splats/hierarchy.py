"""4-ary tetrahedral splat hierarchy (``L0 -> L2``, optional ``L3`` or ``L4``) for Python twin.

Implements the exact math of ``photoreal/src/photometric/lod-cache.ts`` and
``photoreal/src/shaders/photometric/splat-lod.wgsl``:
* 22-bit root indices with historical low 24 bits of the RNG key retained.
* Weighted tetrahedral offsets preserve intrinsic multi-band luminosity, centroid and
  covariance in each parent's local ellipsoid frame, including for unequal child shares.
* Continuous ``smoothstep(r_split_px, r_fade_px, r_px)`` parent-to-child cross-fade with
  parent culling (``weight = 0``) once ``r_px >= r_fade_px``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from galaxy_jepa.splats import _generated_config as cfg
from galaxy_jepa.splats._generated_abi import LOD_ROOT_BITS
from galaxy_jepa.splats.renderer import quat_to_rotmat
from galaxy_jepa.splats.structs import (
    SPLAT_FLAG_FOREGROUND_STAR,
    STREAM_PHOTO_LOD,
    CameraView,
    RadiativeSplat3D,
    SplatArchetype,
    SplatComponent,
    SplatProvenance,
    SplatResidual,
    SplatScene,
    rand_f32,
    splat_archetype,
    with_hierarchy_level,
)


def encode_node_key32(root_idx: int, parent_level: int, path6: int) -> int:
    """Preserve legacy keys. Reserved zero bits 27..28 exclude the empty sentinel."""
    if not 0 <= root_idx < 1 << LOD_ROOT_BITS or not 0 <= parent_level <= 3 or not 0 <= path6 <= 63:
        raise ValueError(f"Invalid hierarchy key ({root_idx}, {parent_level}, {path6})")
    return (
        ((root_idx & 0xFFFF) << 8)
        | (parent_level << 6)
        | path6
        | (((root_idx >> 16) & 7) << 29)
        | ((root_idx >> 19) << 24)
    )


def _smoothstep(e0: float, e1: float, x: float) -> float:
    t = min(max((x - e0) / max(e1 - e0, 1e-6), 0.0), 1.0)
    return t * t * (3.0 - 2.0 * t)


def _softplus_scalar(x: float) -> float:
    return x if x > 20.0 else math.log1p(math.exp(x))


def _inv_softplus_scalar(y: float) -> float:
    ys = max(y, 1e-37)
    return ys if ys > 20.0 else math.log(math.expm1(ys))


@dataclass
class HierarchyEvalResult:
    """Expanded ``SplatScene`` and per-splat ``lod_weights`` for a given camera view."""

    scene: SplatScene
    lod_weights: torch.Tensor  # (N_total,) float32 weights in [0, 1]
    counts_by_level: tuple[int, ...]  # legacy L0..L3, plus L4 when enabled


class FourArySplatHierarchy:
    """Deterministic ``L0 -> L2`` (up to ``L4``) 4-ary tetrahedral splat hierarchy."""

    def __init__(
        self,
        *,
        max_level: int = cfg.TWIN_MAX_LEVEL,
        r_split_px: float = cfg.TWIN_R_SPLIT_PX,
        r_fade_px: float = cfg.TWIN_R_FADE_PX,
        eta_spread: float = cfg.TWIN_ETA_SPREAD,
    ) -> None:
        if not (0 <= max_level <= 4):
            raise ValueError(f"max_level must be in 0..4 for u32 node keys, got {max_level}")
        self.max_level = int(max_level)
        self.r_split_px = float(r_split_px)
        self.r_fade_px = float(r_fade_px)
        self.eta_spread = float(np.clip(eta_spread, 0.20, 0.80))

    def synthesize_children_single(
        self,
        *,
        seed: int,
        key32: int,
        parent_pos: np.ndarray,
        parent_scale: np.ndarray,
        parent_quat: np.ndarray,
        parent_rotmat: np.ndarray,
        parent_log_amp: float,
        parent_u_spec: np.ndarray,
        parent_dn: float,
        parent_cls: int,
        parent_comp: int,
        parent_flags: int,
        parent_global_idx: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Isolated 4-child synthesis mirror of WGSL ``synthesize_child_splat``.

        Returns ``(child_pos (4,3), child_scale (4,3), child_quat (4,4), child_log_amp (4,))``.
        """
        # Component-dependent sub-cluster brightness variance (0 for smooth bulge/halo)
        if parent_comp == int(SplatComponent.CLUMP):
            c_var = 0.65
        elif parent_comp in (int(SplatComponent.DISC), int(SplatComponent.RING)):
            c_var = 0.34 if parent_cls == 1 else 0.14
        else:
            c_var = 0.0

        raw_w = np.array(
            [
                1.0 + c_var * (rand_f32(seed, STREAM_PHOTO_LOD, key32, 1 + j) - 0.5)
                for j in range(4)
            ],
            dtype=np.float64,
        )
        shares = raw_w / raw_w.sum()

        left, right = shares[0] + shares[1], shares[2] + shares[3]
        offsets = np.empty((4, 3), dtype=np.float64)
        for j, share in enumerate(shares):
            is_left = j < 2
            pair = left if is_left else right
            between = math.sqrt(right / left) if is_left else -math.sqrt(left / right)
            inner = math.sqrt(0.5 * shares[j ^ 1] / (share * pair))
            if j & 1:
                inner = -inner
            offsets[j] = (between, inner, inner if is_left else -inner)

        dust_arch = splat_archetype(parent_flags) == SplatArchetype.FRACTAL_DUST
        if dust_arch:
            eta = np.array([0.42, 0.20, 0.20])
        else:
            phi = 2.0 * math.pi * rand_f32(seed, STREAM_PHOTO_LOD, key32, 0)
            c, s = math.cos(phi), math.sin(phi)
            offsets[:, :2] = offsets[:, :2] @ np.array([[c, s], [-s, c]])
            eta = self.eta_spread
        delta_local = offsets * parent_scale * np.sqrt(eta)
        delta_gal = delta_local @ parent_rotmat.T
        mean_shift = shares @ delta_gal
        child_pos = (parent_pos + delta_gal - mean_shift).astype(np.float32)
        child_scale = np.tile(parent_scale * np.sqrt(1.0 - eta), (4, 1)).astype(np.float32)
        child_quat = parent_quat[None, :].repeat(4, axis=0).astype(np.float32)

        l_parent = _softplus_scalar(parent_log_amp)
        child_log_amp = np.array(
            [_inv_softplus_scalar(l_parent * float(shares[j])) for j in range(4)],
            dtype=np.float32,
        )
        del parent_u_spec, parent_dn, parent_flags, parent_global_idx
        return child_pos, child_scale, child_quat, child_log_amp

    def evaluate(self, scene: SplatScene, camera: CameraView) -> HierarchyEvalResult:
        """Expand ``scene`` up to ``max_level`` for ``camera`` with smooth cross-fade weights."""
        sp = scene.splats
        dev, dt = sp.pos.device, sp.pos.dtype
        n_base = sp.num_splats
        level_counts = [0] * max(4, self.max_level + 1)
        if self.max_level and n_base > 1 << LOD_ROOT_BITS:
            raise ValueError(f"Too many roots for {LOD_ROOT_BITS}-bit hierarchy indices")
        if self.max_level == 0 or n_base == 0:
            level_counts[0] = n_base
            ones = torch.ones((n_base,), dtype=dt, device=dev)
            return HierarchyEvalResult(
                scene=scene, lod_weights=ones, counts_by_level=tuple(level_counts)
            )

        pos_np = sp.pos.detach().cpu().numpy().astype(np.float32)
        scale_np = sp.scale.detach().cpu().numpy().astype(np.float32)
        quat_np = sp.quat.detach().cpu().numpy().astype(np.float32)
        rot_np = quat_to_rotmat(sp.quat.detach().cpu()).numpy().astype(np.float32)
        amp_np = sp.log_amp.detach().cpu().numpy().astype(np.float32)
        u_np = sp.u_spec.detach().cpu().numpy().astype(np.float32)
        dn_np = sp.dust_or_neb.detach().cpu().numpy().astype(np.float32)
        cls_np = sp.cls_id.detach().cpu().numpy()
        comp_np = sp.component.detach().cpu().numpy()
        flags_np = sp.flags.detach().cpu().numpy()

        r_cam = camera.rotation_matrix(dtype=torch.float32).numpy()
        pan = np.asarray(camera.pan_gal, dtype=np.float32)
        scale_px = float(camera.scale_px)
        persp_abs = abs(float(camera.persp))

        def _proj_major_radius_px(p3: np.ndarray, s3: np.ndarray, rq3: np.ndarray) -> float:
            p_rel = p3 - pan
            zv = float(r_cam[2, 0] * p_rel[0] + r_cam[2, 1] * p_rel[1] + r_cam[2, 2] * p_rel[2])
            kp = 1.0 if persp_abs == 0.0 else 1.0 / max(1.0 - zv * persp_abs, 0.25)
            m = (r_cam @ rq3) * s3[None, :]
            cov2 = (m[:2, :] @ m[:2, :].T) * ((scale_px * kp) ** 2)
            tr = float(cov2[0, 0] + cov2[1, 1])
            det = float(cov2[0, 0] * cov2[1, 1] - cov2[0, 1] ** 2)
            disc = math.sqrt(max(0.25 * tr * tr - det, 0.0))
            lam_max = max(0.5 * tr + disc, 0.0)
            return math.sqrt(lam_max)

        base_weights = np.ones(n_base, dtype=np.float32)
        c_pos: list[np.ndarray] = []
        c_scale: list[np.ndarray] = []
        c_quat: list[np.ndarray] = []
        c_amp: list[np.ndarray] = []
        c_u: list[np.ndarray] = []
        c_dn: list[np.ndarray] = []
        c_cls: list[int] = []
        c_comp: list[int] = []
        c_parent: list[int] = []
        c_flags: list[int] = []
        c_weights: list[float] = []

        def _visit(
            root_i: int,
            level: int,
            path6: int,
            global_idx: int,
            w_in: float,
            p3: np.ndarray,
            s3: np.ndarray,
            q4: np.ndarray,
            rq3: np.ndarray,
            amp: float,
            u4: np.ndarray,
            dn: float,
            cls_i: int,
            comp_i: int,
            fl_i: int,
        ) -> None:
            is_fg = (fl_i & SPLAT_FLAG_FOREGROUND_STAR) != 0
            arch_i = splat_archetype(fl_i)
            r_px = _proj_major_radius_px(p3, s3, rq3)
            if (
                is_fg
                or arch_i == SplatArchetype.POINT_STAR
                or level >= self.max_level
                or r_px <= self.r_split_px
            ):
                if level == 0:
                    base_weights[root_i] = w_in
                else:
                    c_weights[global_idx - n_base] = w_in
                if w_in > 1e-6:
                    level_counts[level] += 1
                return

            alpha = _smoothstep(self.r_split_px, self.r_fade_px, r_px)
            w_self = w_in * (1.0 - alpha)
            w_child = w_in * alpha
            if level == 0:
                base_weights[root_i] = w_self
            else:
                c_weights[global_idx - n_base] = w_self
            if w_self > 1e-6:
                level_counts[level] += 1

            key32 = encode_node_key32(root_i, level, path6)
            ch_pos, ch_sc, ch_q, ch_amp = self.synthesize_children_single(
                seed=scene.seed,
                key32=key32,
                parent_pos=p3,
                parent_scale=s3,
                parent_quat=q4,
                parent_rotmat=rq3,
                parent_log_amp=amp,
                parent_u_spec=u4,
                parent_dn=dn,
                parent_cls=cls_i,
                parent_comp=comp_i,
                parent_flags=fl_i,
                parent_global_idx=global_idx,
            )
            child_flags = with_hierarchy_level(fl_i, level + 1)
            base_slot = len(c_weights)
            for j in range(4):
                c_pos.append(ch_pos[j])
                c_scale.append(ch_sc[j])
                c_quat.append(ch_q[j])
                c_amp.append(ch_amp[j : j + 1])
                c_u.append(u4)
                c_dn.append(np.array([dn], dtype=np.float32))
                c_cls.append(cls_i)
                c_comp.append(comp_i)
                c_parent.append(global_idx)
                c_flags.append(child_flags)
                c_weights.append(0.0)

            for j in range(4):
                child_gidx = n_base + base_slot + j
                next_path = (path6 << 2) | j if level > 0 else j
                _visit(
                    root_i,
                    level + 1,
                    next_path,
                    child_gidx,
                    w_child,
                    ch_pos[j],
                    ch_sc[j],
                    ch_q[j],
                    rq3,
                    float(ch_amp[j]),
                    u4,
                    dn,
                    cls_i,
                    comp_i,
                    child_flags,
                )

        for i in range(n_base):
            _visit(
                i,
                0,
                0,
                i,
                1.0,
                pos_np[i],
                scale_np[i],
                quat_np[i],
                rot_np[i],
                float(amp_np[i]),
                u_np[i],
                float(dn_np[i]),
                int(cls_np[i]),
                int(comp_np[i]),
                int(flags_np[i]),
            )

        n_children = len(c_weights)
        if n_children == 0:
            w_t = torch.from_numpy(base_weights).to(device=dev, dtype=dt)
            return HierarchyEvalResult(
                scene=scene,
                lod_weights=w_t,
                counts_by_level=tuple(level_counts),
            )

        child_splats = RadiativeSplat3D(
            pos=torch.from_numpy(np.stack(c_pos, axis=0)).to(device=dev, dtype=dt),
            scale=torch.from_numpy(np.stack(c_scale, axis=0)).to(device=dev, dtype=dt),
            quat=torch.from_numpy(np.stack(c_quat, axis=0)).to(device=dev, dtype=dt),
            log_amp=torch.from_numpy(np.concatenate(c_amp, axis=0)).to(device=dev, dtype=dt),
            u_spec=torch.from_numpy(np.stack(c_u, axis=0)).to(device=dev, dtype=dt),
            dust_or_neb=torch.from_numpy(np.concatenate(c_dn, axis=0)).to(device=dev, dtype=dt),
            cls_id=torch.tensor(c_cls, dtype=torch.int64, device=dev),
            component=torch.tensor(c_comp, dtype=torch.int64, device=dev),
            provenance=torch.full(
                (n_children,),
                int(SplatProvenance.PROCEDURAL_SUB_PSF_LOD),
                dtype=torch.int64,
                device=dev,
            ),
            parent_id=torch.tensor(c_parent, dtype=torch.int64, device=dev),
            flags=torch.tensor(c_flags, dtype=torch.int64, device=dev),
        )

        merged_splats = RadiativeSplat3D(
            pos=torch.cat([sp.pos, child_splats.pos], dim=0),
            scale=torch.cat([sp.scale, child_splats.scale], dim=0),
            quat=torch.cat([sp.quat, child_splats.quat], dim=0),
            log_amp=torch.cat([sp.log_amp, child_splats.log_amp], dim=0),
            u_spec=torch.cat([sp.u_spec, child_splats.u_spec], dim=0),
            dust_or_neb=torch.cat([sp.dust_or_neb, child_splats.dust_or_neb], dim=0),
            cls_id=torch.cat([sp.cls_id, child_splats.cls_id], dim=0),
            component=torch.cat([sp.component, child_splats.component], dim=0),
            provenance=torch.cat([sp.provenance, child_splats.provenance], dim=0),
            parent_id=torch.cat([sp.parent_id, child_splats.parent_id], dim=0),
            flags=torch.cat([sp.flags, child_splats.flags], dim=0),
        )
        res_base = scene.residual or SplatResidual.zeros_like(sp)
        res_child = SplatResidual.zeros_like(child_splats)
        merged_res = SplatResidual(
            dpos=torch.cat([res_base.dpos, res_child.dpos], dim=0),
            dlog_amp=torch.cat([res_base.dlog_amp, res_child.dlog_amp], dim=0),
            dlog_scale=torch.cat([res_base.dlog_scale, res_child.dlog_scale], dim=0),
            ddust_or_neb=torch.cat([res_base.ddust_or_neb, res_child.ddust_or_neb], dim=0),
            dquat=torch.cat([res_base.dquat, res_child.dquat], dim=0),
            du_spec=torch.cat([res_base.du_spec, res_child.du_spec], dim=0),
            confidence=torch.cat([res_base.confidence, res_child.confidence], dim=0),
        )
        all_w = np.concatenate([base_weights, np.asarray(c_weights, dtype=np.float32)], axis=0)
        expanded_scene = SplatScene(
            splats=merged_splats,
            residual=merged_res,
            dust_volume=scene.dust_volume,
            dust_bounds_xy=scene.dust_bounds_xy,
            dust_bounds_z=scene.dust_bounds_z,
            seed=scene.seed,
            absorbed_bol_1e6_lsun=scene.absorbed_bol_1e6_lsun,
            emitted_ir_1e6_lsun=scene.emitted_ir_1e6_lsun,
        )
        return HierarchyEvalResult(
            scene=expanded_scene,
            lod_weights=torch.from_numpy(all_w).to(device=dev, dtype=dt),
            counts_by_level=tuple(level_counts),
        )
