"""Run the preregistered ACS WFC post-SM4 F814W calibration diagnostic on CPU."""
from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path
import hashlib
import inspect
import json
import math
import warnings

from astropy.io import fits
from astropy.io.fits.verify import VerifyWarning
import numpy as np
from scipy.ndimage import convolve

from tools.realism_loop import forward_model as model
from tools.realism_loop.detector_psf_reference import integrate_detector_pixels

FIELD_SHA = "d09d51358aa69f8adf85d180a3c6a8eb18d770812cd9db6f0bba5c243836c503"
PIXEL_ARCSEC = 0.05
HALF = 11
AXIS = np.arange(-HALF, HALF + 1)
PHASES = np.array(list(product((-.50, -.25, 0.0, .25), repeat=2)))
TAB = np.array([[.02, .07, .02], [.07, .64, .07], [.02, .07, .02]])
DELTA = np.eye(3) * 0.0
DELTA[1, 1] = 1.0
ALPHAS = np.linspace(0.0, 1.5, 61)
EE_RADII = np.array([.075, .10, .15, .25, .35, .50])
NY, NX = 5, 9

PHASE_CODE = """        if phase != (0., 0.):
            phase_fine = (gx * phase[0] + gy * phase[1]) * oversamp
            pupil_c *= np.exp((2j * math.pi / n) * phase_fine)

"""

AREA_REBIN_OLD = """            # Block-bin oversampled centre region back onto requested dtheta_arcsec grid
            psf_m /= max(float(np.sum(psf_m)), 1e-18)
            psf_resamp = nd_zoom(psf_m, 1.0 / oversamp, order=1, prefilter=False)
            out_m = np.zeros((n, n), dtype=np.float64)
            mh, mw = psf_resamp.shape
            y0 = (n - mh) // 2
            x0 = (n - mw) // 2
            out_m[y0 : y0 + mh, x0 : x0 + mw] = np.maximum(psf_resamp, 0.0)
            psf_m = out_m
"""
AREA_REBIN_NEW = """            psf_m = integrate_detector_pixels(psf_m, float(oversamp))
"""


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def normalize(stamps):
    assert np.isfinite(stamps).all()
    assert float(np.min(stamps)) >= -2e-14
    stamps = np.maximum(stamps, 0.0)
    total = stamps.sum(axis=(-1,-2), keepdims=True)
    assert np.all(total > 0.0)
    return stamps / total


def crop(img):
    c = img.shape[-1] // 2
    return img[..., c-HALF:c+HALF+1, c-HALF:c+HALF+1]


def calibrated_fields(reference):
    assert digest(reference) == FIELD_SHA
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", VerifyWarning)
        with fits.open(reference) as hdus:
            hdus.verify("silentfix")
            h = hdus[0].header
            assert h["NXPSFS"] == 9 and h["NYPSFS"] == 10
            coords_x = [h[f"IPSFX{j+1:02d}"] for j in range(9)]
            coords_y = [h[f"JPSFY{j+1:02d}"] for j in range(10)]
            f = hdus[0].data.astype(np.float64).copy()
    assert f.shape == (90, 101, 101)
    assert coords_y[4] == coords_y[5] == 2048
    result = []
    for phase_x, phase_y in PHASES:
        ii = np.rint(50.0 + 4.0 * (AXIS - phase_y)).astype(int)
        jj = np.rint(50.0 + 4.0 * (AXIS - phase_x)).astype(int)
        result.append(f[:, ii[:, None], jj])
    return normalize(np.stack(result, axis=1)), coords_x, coords_y


def optical_pixel_basis(stride, band, profile):
    pupil = model.PUPIL_SPECS_BY_SPIDER[profile.spider_type]
    assert pupil.seeing_fwhm_arcsec == 0.0
    img, fwhm, area = model.compute_fourier_pupil_psf(
        pupil, band["effective_wavelength_um"], angular_step_arcsec=PIXEL_ARCSEC / stride,
        grid_size=1024, num_sub_lambdas=5,
    )
    assert np.isclose(img.sum(dtype=np.float64), 1.0, atol=1e-7)
    uncharged, tabulated = [], []
    for phase_x, phase_y in PHASES:
        detector = integrate_detector_pixels(img, stride, (-phase_x * stride, -phase_y * stride))
        assert np.isclose(detector.sum(), img.sum(dtype=np.float64), atol=2e-13)
        tab = convolve(detector, TAB, mode="constant", cval=0)
        assert np.isclose(tab.sum(), detector.sum(), atol=4e-13)
        uncharged.append(crop(detector))
        tabulated.append(crop(tab))
    # Before normalization, so a mixture remains a flux-redistributing pixel response.
    return np.array(uncharged), np.array(tabulated), {"optical_fwhm_arcsec": fwhm, "area_m2": area}


def model_for_alpha(basis, alpha):
    uncharged, tabulated = basis
    kernel = DELTA + alpha * (TAB - DELTA)
    assert np.all(kernel >= 0.0) and abs(kernel.sum() - 1.0) < 1e-14
    return normalize(uncharged + alpha * (tabulated - uncharged))


def production_baselines(band, profile):
    original = model.compute_fourier_pupil_psf
    src = inspect.getsource(original)
    assert src.count(AREA_REBIN_OLD) == 1
    scope_base = dict(vars(model), integrate_detector_pixels=integrate_detector_pixels)
    all_variants = {}
    for label, variant in (("production", src),
                           ("centred_rebin", src.replace(AREA_REBIN_OLD, AREA_REBIN_NEW))):
        loc = variant.index("        field = np.fft.")
        source = variant[:loc] + PHASE_CODE + variant[loc:]
        stamps = []
        for xy in PHASES:
            scope = dict(scope_base, phase=tuple(xy))
            exec(compile(source, "<EXP-0051 paired production PSF>", "exec"), scope)
            model.compute_fourier_pupil_psf = scope["compute_fourier_pupil_psf"]
            model._FOURIER_PSF_CACHE.clear()
            try:
                psf = model.build_instrument_psf_kernel(
                    band, PIXEL_ARCSEC, profile.spider_type, profile.moffat_beta, profile.spike_energy_frac,
                )
            finally:
                model.compute_fourier_pupil_psf = original
                model._FOURIER_PSF_CACHE.clear()
            stamps.append(crop(psf.astype(np.float64)))
        all_variants[label] = normalize(np.stack(stamps))
    return all_variants


def weights_and_coords():
    """Generate phase-aware circle fractions around the imposed source location."""
    xy = np.array([np.meshgrid(AXIS - x, AXIS - y, indexing="xy") for x, y in PHASES])
    sub = ((np.arange(13) + 0.5) / 13.0 - .5)
    R2 = (xy[:, 0, :, :, None, None] + sub[None, None, None, None, :])**2
    R2 = R2 + (xy[:, 1, :, :, None, None] + sub[None, None, None, :, None])**2
    area = np.stack([(R2 <= (r / PIXEL_ARCSEC)**2).mean(axis=(-2, -1)) for r in EE_RADII])
    return area, xy


def residuals(stamp, reference, area, xy):
    diff = stamp - reference
    abs_diff = np.abs(diff)
    aperture = lambda img: np.einsum("rpij,...pij->...pr", area, img, optimize=True)
    center_res = diff[..., HALF, HALF]
    peak_res = np.max(stamp, axis=(-2, -1)) - np.max(reference, axis=(-2, -1))
    pred_ee, ref_ee = aperture(stamp), aperture(reference)
    core = area[2-1]
    wing = area[-1] - area[3]
    core_l1 = (abs_diff * core).sum(axis=(-2, -1))
    wing_l1 = (abs_diff * wing).sum(axis=(-2, -1))
    core_light = (reference * core).sum(axis=(-2, -1))
    wing_light = (reference * wing).sum(axis=(-2, -1))
    cx = (diff * xy[:, 0]).sum(axis=(-2, -1))
    cy = (diff * xy[:, 1]).sum(axis=(-2, -1))

    def e12(img):
        xx, yy = xy[:, 0], xy[:, 1]
        support = area[2]
        denom = np.sum(img * support * (xx*xx+yy*yy), axis=(-2,-1))
        e1 = np.sum(img * support * (xx*xx-yy*yy), axis=(-2,-1)) / denom
        e2 = np.sum(img * support * (2.0*xx*yy), axis=(-2,-1)) / denom
        return np.stack((e1,e2), axis=-1)

    return {
        "l1": abs_diff.sum(axis=(-2, -1)),
        "core_l1": core_l1,
        "wing_l1": wing_l1,
        "core_l1_fraction_of_reference_core": core_l1 / core_light,
        "wing_l1_fraction_of_reference_wing": wing_l1 / wing_light,
        "peak_signed": peak_res,
        "peak_abs": np.abs(peak_res),
        "central_pixel_signed": center_res,
        "central_pixel_abs": np.abs(center_res),
        "ee_signed": pred_ee - ref_ee,
        "ee_abs": np.abs(pred_ee - ref_ee),
        "centroid_rms_native_px": np.hypot(cx,cy),
        "ellipticity_abs_015_arcsec": np.linalg.norm(e12(stamp)-e12(reference), axis=-1),
    }


def summarize(residual, mask):
    def quantile(x):
        return np.quantile(x, [.05, .5, .95], axis=0).tolist()

    # Average phases within each field before comparing field-to-field spread.
    return {"fields": int(mask.sum()), "phase_count_per_field": len(PHASES),
            **{k: quantile(v[mask].mean(axis=1)) for k, v in residual.items()}}


def phase_summary(residual, mask):
    return {"l1_field_medians": np.median(residual["l1"][mask], axis=0).tolist(),
            "peak_signed_field_medians": np.median(residual["peak_signed"][mask], axis=0).tolist(),
            "ee_015_abs_field_medians": np.median(residual["ee_abs"][mask, :, 2], axis=0).tolist()}


def fit(grid, reference, mask):
    errors = np.array([np.abs(candidate - reference[mask]).sum(axis=(-2,-1)).mean() for candidate in grid])
    j = int(np.argmin(errors))
    return j, float(errors[j])


def run(reference_path):
    assert np.all(TAB >= 0.0) and np.isclose(TAB.sum(), 1.0)
    ref, xgrid, ygrid = calibrated_fields(reference_path)
    area, xy = weights_and_coords()
    # Direct geometry witness: at positive source X phase, box-integrated
    # symmetric PSF centroid is positive in detector index coordinates.
    xfine = np.arange(-32, 33)
    g = np.exp(-0.5 * (xfine / 4.0)**2)
    iso = np.outer(g, g)
    out = crop(integrate_detector_pixels(iso, 4.0, (-1.0, 1.0)))
    assert .249 < np.sum(out * AXIS[None, :]) / out.sum() < .251
    assert -.251 < np.sum(out * AXIS[:, None]) / out.sum() < -.249

    band = model.load_band_specs()["hst.acs.f814w"]
    profile = model.SURVEY_PROFILES["hst_archival"]
    fixed_variants = production_baselines(band, profile)
    chip1 = np.arange(len(ref)) >= NX*NY
    chip2 = ~chip1
    row, col = np.divmod(np.arange(len(ref)) % (NX*NY), NX)
    inner = (row >= 1) & (row <= 3) & (col >= 2) & (col <= 6)
    out = {
        "protocol_sha256": digest(Path(__file__).with_name("protocol.md")),
        "source_sha256": digest(model.__file__), "reference_sha256": digest(reference_path),
        "native_pixel_arcsec": PIXEL_ARCSEC, "phase_xy": PHASES.tolist(),
        "chip_fits_axis_order": ["WFC2", "WFC1"], "grid_x": xgrid, "grid_y": ygrid,
        "lens_effective_um": band["effective_wavelength_um"],
        "band_nominal_fwhm_arcsec": band["typical_psf_fwhm_arcsec"],
        "stamp_shape": list(ref.shape[-2:]), "ee_radii_arcsec": EE_RADII.tolist(),
        "reference_chip_inner_template_indexes": {
            "WFC1": np.flatnonzero(chip1 & inner).tolist(),
            "WFC2": np.flatnonzero(chip2 & inner).tolist(),
        },
        "fixed_kernel_tabulated": TAB.tolist(), "alpha_grid": ALPHAS.tolist(), "fine_grid_checks": {},
    }
    masks = {"all": chip1 | chip2, "WFC1_inner": chip1 & inner, "WFC2_inner": chip2 & inner,
             "WFC1_perimeter": chip1 & ~inner, "WFC2_perimeter": chip2 & ~inner}
    # Reference template variation is useful context for what a global scalar can fit.
    ref_ee = np.einsum("rpij,fpij->fpr", area, ref, optimize=True)
    ref_peak = ref.max(axis=(-2,-1))
    out["reference_empirical"] = {
        name: {"peak_phase_mean_p05_p50_p95": np.quantile(ref_peak[mask].mean(axis=1), [.05,.5,.95]).tolist(),
               "ee_phase_mean_p05_p50_p95": np.quantile(ref_ee[mask].mean(axis=1), [.05,.5,.95], axis=0).tolist()}
        for name, mask in masks.items()
    }

    for stride in (8, 4):
        uncharged, tabulated, opt = optical_pixel_basis(stride, band, profile)
        basis = uncharged, tabulated
        grid = np.stack([model_for_alpha(basis, a) for a in ALPHAS])
        np.testing.assert_array_equal(grid[0], normalize(uncharged))
        np.testing.assert_allclose(grid[40], normalize(tabulated), rtol=4e-16, atol=2e-18)
        fits_by_group = {
            name: fit(grid, ref, mask) for name, mask in
            {"global_inner": inner, "global_perimeter": ~inner, **{
                name: mask for name, mask in masks.items() if name != "all"
            }}.items()
        }
        models = {"optics_plus_pixel_box": grid[0], "fixed_8000a": grid[40],
                  **{f"alpha_fit_{name}": grid[j] for name, (j, _) in fits_by_group.items()}}
        if stride == 8:
            models.update(fixed_variants)
        per_model = {}
        for label, candidate in models.items():
            scores = residuals(candidate, ref, area, xy)
            i = int(np.flatnonzero(np.all(PHASES == [0,0], axis=1))[0])
            per_model[label] = {
                "variants_by_field_split": {name: summarize(scores, mask) for name, mask in masks.items()},
                "phase_summary": {name: phase_summary(scores, mask) for name, mask in masks.items()},
                "phase00_abs_to_empirical_l1_p05_p50_p95": np.quantile(scores["l1"][:, i], [.05,.5,.95]).tolist(),
                "phase00_peak": float(candidate[i].max()),
                "phase00_ee": aperture_at_phase(candidate, area, i),
                "l1_by_field": scores["l1"].mean(axis=1).tolist(),
            }
        out["fine_grid_checks"][str(stride)] = {**opt, "model_fits": {
            name: {"alpha": float(ALPHAS[j]), "objective_training_l1_mean": score}
            for name, (j, score) in fits_by_group.items()
        }, "models": per_model}
    return out


def aperture_at_phase(candidate, area, phase):
    return np.sum(area[:, phase] * candidate[phase][None,:,:], axis=(-2,-1)).tolist()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("reference", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.reference), indent=2, allow_nan=False))
