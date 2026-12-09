"""Forward-model multi-band observation operator.

Compiles rest-frame spectra + ``(1+z)`` redshift + Fitzpatrick99 Milky Way extinction +
photon/energy filter quadrature into a single ``(C, L)`` bandpass matrix, renders on an
integer ``s×`` oversampled native grid, convolves with the band's oversampled PSF, bins
by exact ``s×s`` ``AreaAvg``, and applies structured ``uint16`` masking strictly post-PSF.

Enforces ``grad_geometry = False`` (detaching splat positions/scales/quaternions) for
coarse bands (``GALEX``, ``WISE``, ``Herschel``) so ``6"–36"`` beams never corrupt
``0.03"`` JWST/HST geometry.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from galaxy_jepa.core.config import Configurable
from galaxy_jepa.observation.band_spec import BandSpec, MaskBit, ObservationContext
from galaxy_jepa.splats.spectra import (
    DEFAULT_WAVELENGTH_GRID_UM,
    attenuation_curve_k_lambda,
)
from galaxy_jepa.splats.structs import (
    CameraView,
    ObsUniform,
    RadiativeSplat3D,
    SplatResidual,
    SplatScene,
)


def _gauss_legendre_nodes_weights(n: int) -> tuple[np.ndarray, np.ndarray]:
    nodes, weights = np.polynomial.legendre.leggauss(max(1, int(n)))
    return nodes.astype(np.float64), weights.astype(np.float64)


def compile_band_projection_row(
    band: BandSpec,
    wavelength_grid_um: np.ndarray = DEFAULT_WAVELENGTH_GRID_UM,
    *,
    redshift_z: float = 0.0,
    galactic_ebv: float = 0.0,
    r_v_mw: float = 3.1,
) -> tuple[np.ndarray, float]:
    """Compile a single :class:`BandSpec` into ``(row_L, eff_k_internal)``.

    Uses exact photon (``T(λ) dλ / λ``) vs bolometer energy (``T(λ) dλ``) weighting and
    ``band.n_quad_nodes`` passband quadrature for wide-band internal extinction accuracy.
    """
    lam_rest = np.asarray(wavelength_grid_um, dtype=np.float64)
    lam_obs = lam_rest * (1.0 + redshift_z)
    lam0 = float(band.effective_wavelength_um)
    bw = max(float(band.bandwidth_um), 1e-4)

    # Smooth flat-topped super-Gaussian filter transmission model (exact SVO curve hook ready)
    half_w = 0.5 * bw
    t_curve = np.exp(-0.5 * ((lam_obs - lam0) / max(half_w * 0.85, 1e-4)) ** 4)

    # Observed-frame Milky Way foreground extinction (Fitzpatrick99-like k_MW(lam_obs))
    if galactic_ebv > 0.0:
        k_mw = attenuation_curve_k_lambda(lam_obs, r_v=r_v_mw)
        assert isinstance(k_mw, np.ndarray)
        a_mw = r_v_mw * galactic_ebv * k_mw
        mw_trans = 10.0 ** (-0.4 * a_mw)
    else:
        mw_trans = np.ones_like(lam_obs)

    # Detector weighting: photon-counting (CCD/HgCdTe/MIRI) integrates dλ/λ;
    # bolometers (Herschel PACS/SPIRE) integrate energy dλ directly.
    dlam = np.gradient(lam_obs)
    if band.detector_type == "photon":
        det_w = t_curve * mw_trans * (dlam / np.maximum(lam_obs, 1e-6))
    else:
        det_w = t_curve * mw_trans * dlam

    total = float(det_w.sum())
    if total <= 1e-30:
        # Fallback to nearest wavelength grid bin if filter lies outside grid edge
        row = np.zeros_like(lam_rest)
        row[int(np.argmin(np.abs(lam_obs - lam0)))] = 1.0
    else:
        row = det_w / total

    # Wide-band n_quad_nodes quadrature for effective rest-frame internal dust extinction k_eff
    nodes, q_weights = _gauss_legendre_nodes_weights(band.n_quad_nodes)
    lam_q_obs = np.clip(lam0 + half_w * nodes, 0.09, 2000.0)
    lam_q_rest = lam_q_obs / (1.0 + redshift_z)
    k_q = attenuation_curve_k_lambda(lam_q_rest)
    assert isinstance(k_q, np.ndarray)
    # Weight quadrature nodes by detector type
    t_q = np.exp(-0.5 * ((lam_q_obs - lam0) / max(half_w * 0.85, 1e-4)) ** 4)
    w_q = q_weights * t_q * ((1.0 / lam_q_obs) if band.detector_type == "photon" else 1.0)
    k_eff = float(np.sum(w_q * k_q) / max(float(np.sum(w_q)), 1e-30))
    return row.astype(np.float32), k_eff


def _make_gaussian_psf(fwhm_px: float, oversample: int) -> torch.Tensor:
    sigma_os = max((fwhm_px / 2.354820045) * oversample, 0.35)
    radius = max(3, int(math.ceil(4.0 * sigma_os)))
    coords = torch.arange(-radius, radius + 1, dtype=torch.float32)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    k = torch.exp(-0.5 * (xx * xx + yy * yy) / (sigma_os * sigma_os))
    return k / torch.clamp(k.sum(), min=1e-12)


@dataclass
class ObservationOutput:
    """Forward-modelled native-grid image + post-PSF valid mask & beam weight."""

    image_native: torch.Tensor  # (H, W) linear flux in band's native pixel grid
    valid_mask: torch.Tensor  # (H, W) bool mask strictly post-PSF
    n_eff_beams: float  # effective independent resolution elements for resolution-fair weighting
    k_internal: float  # passband-integrated internal extinction factor


class ForwardObservationOperator(Configurable):
    """Differentiable forward-model operator comparing model sky in each band's native space."""

    def __init__(self, r_v_mw: float = 3.1) -> None:
        self.r_v_mw = float(r_v_mw)

    def _detach_geometry_if_needed(self, scene: SplatScene, grad_geometry: bool) -> SplatScene:
        if grad_geometry:
            return scene
        sp = scene.splats
        detached_sp = RadiativeSplat3D(
            pos=sp.pos.detach(),
            scale=sp.scale.detach(),
            quat=sp.quat.detach(),
            log_amp=sp.log_amp,
            u_spec=sp.u_spec,
            dust_or_neb=sp.dust_or_neb,
            cls_id=sp.cls_id,
            component=sp.component,
            provenance=sp.provenance,
            parent_id=sp.parent_id,
            flags=sp.flags,
        )
        res = scene.residual
        if res is not None:
            detached_res = SplatResidual(
                dpos=res.dpos.detach(),
                dlog_amp=res.dlog_amp,
                dlog_scale=res.dlog_scale.detach(),
                ddust_or_neb=res.ddust_or_neb,
                dquat=res.dquat.detach(),
                du_spec=res.du_spec,
                confidence=res.confidence,
            )
        else:
            detached_res = None
        return SplatScene(
            splats=detached_sp,
            residual=detached_res,
            dust_volume=scene.dust_volume,
            dust_bounds_xy=scene.dust_bounds_xy,
            dust_bounds_z=scene.dust_bounds_z,
            seed=scene.seed,
        )

    def forward_band(
        self,
        renderer: object,
        scene: SplatScene,
        camera_native: CameraView,
        ctx: ObservationContext,
    ) -> ObservationOutput:
        """Render ``scene`` into band ``ctx.band``'s native pixel grid & PSF space."""
        from galaxy_jepa.splats.renderer import RadiativeSplatRenderer

        if not isinstance(renderer, RadiativeSplatRenderer):
            raise TypeError(f"Expected RadiativeSplatRenderer, got {type(renderer).__name__}")

        band = ctx.band
        safe_scene = self._detach_geometry_if_needed(scene, band.grad_geometry)
        os_fac = max(1, int(band.psf_oversampling))

        row_np, k_eff = compile_band_projection_row(
            band,
            DEFAULT_WAVELENGTH_GRID_UM,
            redshift_z=ctx.redshift_z,
            galactic_ebv=ctx.galactic_ebv,
            r_v_mw=self.r_v_mw,
        )
        dev = safe_scene.splats.pos.device
        dt = safe_scene.splats.pos.dtype
        row_t = torch.as_tensor(row_np, dtype=dt, device=dev)
        bw3 = torch.stack([row_t, row_t, row_t], dim=0)  # (3, L)

        # Render on integer-s× oversampled detector-aligned grid with negligible pre-PSF blur
        cam_os = CameraView(
            incl_deg=camera_native.incl_deg,
            az_deg=camera_native.az_deg,
            pa_deg=camera_native.pa_deg,
            winding=camera_native.winding,
            zoom=camera_native.zoom,
            width=camera_native.width * os_fac,
            height=camera_native.height * os_fac,
            base_scale_256=camera_native.base_scale_256,
            persp=camera_native.persp,
        )
        use_native_svo = band.band_id in renderer.spectra.bands
        obs_os = ObsUniform(
            band_names=(band.band_id, band.band_id, band.band_id),
            band_wavelengths_um=(
                band.effective_wavelength_um,
                band.effective_wavelength_um,
                band.effective_wavelength_um,
            ),
            psf_sigma_px=0.0,
            present_mode=0,
            enable_dust=True,
            redshift_z=ctx.redshift_z,
        )
        res_os = renderer.render(
            safe_scene,
            cam_os,
            obs_os,
            band_weights=None if use_native_svo else bw3,
        )
        img_os = res_os.image_linear[0:1].unsqueeze(0)  # (1, 1, H*s, W*s)
        if use_native_svo and ctx.galactic_ebv > 0.0:
            k_mw_arr = attenuation_curve_k_lambda(
                np.array([band.effective_wavelength_um]), r_v=self.r_v_mw
            )
            assert isinstance(k_mw_arr, np.ndarray)
            mw_tr = float(10.0 ** (-0.4 * self.r_v_mw * ctx.galactic_ebv * float(k_mw_arr[0])))
            img_os = img_os * mw_tr

        # Convolve with position-sampled oversampled PSF
        if ctx.local_psf_kernel is not None:
            psf = ctx.local_psf_kernel.to(dtype=dt, device=dev)
            psf = psf / torch.clamp(psf.sum(), min=1e-12)
        else:
            fwhm_px = band.typical_psf_fwhm_arcsec / max(band.pixel_scale_arcsec, 1e-4)
            psf = _make_gaussian_psf(fwhm_px, os_fac).to(dtype=dt, device=dev)

        pad_h = psf.shape[0] // 2
        pad_w = psf.shape[1] // 2
        conv_os = F.conv2d(img_os, psf[None, None, :, :], padding=(pad_h, pad_w))

        # Exact s×s integer AreaAvg onto band's native pixel grid (conserves surface brightness!)
        if os_fac > 1:
            img_native = (
                F.avg_pool2d(conv_os, kernel_size=os_fac, stride=os_fac).squeeze(0).squeeze(0)
            )
        else:
            img_native = conv_os.squeeze(0).squeeze(0)

        img_native = img_native * float(band.to_nmgy_scale)

        # Structured uint16 MaskBit applied strictly AFTER PSF convolution
        if ctx.bitmask is not None:
            valid_mask = ctx.bitmask.to(device=dev) == int(MaskBit.CLEAR)
        else:
            valid_mask = torch.ones_like(img_native, dtype=torch.bool)

        # Effective independent resolution elements N_eff = sum_valid (dx / FWHM)^2
        beam_ratio = (band.pixel_scale_arcsec / max(band.typical_psf_fwhm_arcsec, 1e-4)) ** 2
        n_eff = float(valid_mask.sum().item()) * beam_ratio

        return ObservationOutput(
            image_native=img_native,
            valid_mask=valid_mask,
            n_eff_beams=max(n_eff, 1e-6),
            k_internal=k_eff,
        )

    def multiscale_correlated_residual(
        self,
        pred: ObservationOutput,
        target_native: torch.Tensor,
        ctx: ObservationContext,
    ) -> torch.Tensor:
        """Mask-safe ``multiscale_corr`` residual (scales s ∈ {1, 2, 4}, zero FFT edge ringing)."""
        valid = pred.valid_mask
        ivar = (
            ctx.noise_ivar.to(dtype=pred.image_native.dtype, device=pred.image_native.device)
            if ctx.noise_ivar is not None
            else torch.ones_like(pred.image_native)
        )
        eta1, eta2, eta4 = ctx.noise_corr_factors
        r = (pred.image_native - target_native.to(pred.image_native.dtype)) * valid.to(
            pred.image_native.dtype
        )

        # Scale s = 1
        w1 = (ivar / max(eta1, 1e-4)) * valid.to(pred.image_native.dtype)
        loss = (w1 * r * r).sum() / torch.clamp(valid.sum().to(pred.image_native.dtype), min=1.0)

        # Scales s = 2 and s = 4 (strictly over fully valid binned cells!)
        r4d = r[None, None, :, :]
        v4d = valid.to(pred.image_native.dtype)[None, None, :, :]
        i4d = ivar[None, None, :, :]
        for s_fac, eta_s in ((2, eta2), (4, eta4)):
            if pred.image_native.shape[0] >= s_fac and pred.image_native.shape[1] >= s_fac:
                v_bin = F.avg_pool2d(v4d, kernel_size=s_fac, stride=s_fac)
                full_bin = (v_bin > 0.999).to(pred.image_native.dtype)
                r_bin = F.avg_pool2d(r4d, kernel_size=s_fac, stride=s_fac)
                i_bin = F.avg_pool2d(i4d, kernel_size=s_fac, stride=s_fac)
                w_bin = (i_bin / max(eta_s, 1e-4)) * full_bin
                loss = loss + 0.5 * (w_bin * r_bin * r_bin).sum() / torch.clamp(
                    full_bin.sum(), min=1.0
                )
        return loss / max(pred.n_eff_beams, 1.0)
