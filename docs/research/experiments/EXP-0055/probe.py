"""Isolated CPU integration probe for an ACS/WFC F814W native expectation.

The primary test executes the real Mode B function, with a narrowly injected
native monochrome expectation around the existing no-noise optics/detector
boundary. Existing profiles and their stochastic path are preserved exactly.
"""
from dataclasses import replace
from functools import lru_cache
from itertools import product
from pathlib import Path
import hashlib
import importlib.util
import inspect
import json
import math
import sys

import numpy as np
from scipy.ndimage import convolve
from scipy.signal import fftconvolve

# Pin the replay to the recorded operator while live development continues.
HERE = Path(__file__).resolve().parent
ARCHIVED_MODULE = importlib.util.spec_from_file_location(
    "_acs_native_archived_mode_b", HERE / "forward_model.py",
)
assert ARCHIVED_MODULE is not None and ARCHIVED_MODULE.loader is not None
production = importlib.util.module_from_spec(ARCHIVED_MODULE)
sys.modules[ARCHIVED_MODULE.name] = production
ARCHIVED_MODULE.loader.exec_module(production)

ACS_BAND = "hst.acs.f814w"
ACS_NATIVE = "acs_wfc_f814w_native_expectation"
ACS_PIXEL = 0.05
NATIVE_SIZE = 64
TOLERANCE = 2.5e-7
TABLE = np.array([[.02, .07, .02], [.07, .64, .07], [.02, .07, .02]])
REGISTRY = production.load_band_specs(HERE / "bands-registry.yaml")
HST = production.SURVEY_PROFILES["hst_archival"]
PROTOTYPE_PROFILES = dict(production.SURVEY_PROFILES)
PROTOTYPE_PROFILES[ACS_NATIVE] = replace(
    HST, survey_id=ACS_NATIVE, cutout_px=NATIVE_SIZE, band_ids=(ACS_BAND,),
    nmgy_to_survey_unit=(1.0,), sky_sigma=(0.0,), sky_pedestal=(0.0,),
    target_lag1_r=0.0,
)

STAGE_GUARD = """
    if native_detector_window is not None:
        if native_detector_window not in {"physical_detector_edge", "interior_roi"}:
            raise ValueError("Unsupported native detector window")
        band = bands_db.get(prof.band_ids[0]) if len(prof.band_ids) == 1 else None
        if (survey_id != ACS_NATIVE or prof.band_ids != (ACS_BAND,) or band is None
            or band.get("instrument") != "ACS_WFC" or band.get("filter_name") != "F814W"
            or not math.isclose(prof.pixel_scale_arcsec, ACS_PIXEL)
            or not math.isclose(float(band["pixel_scale_arcsec"]), ACS_PIXEL)):
            raise ValueError("Native charge requires a verified ACS/WFC F814W detector")
        if input_stage != "scene_linear" or src.shape[0] != 1:
            raise ValueError("Native expected signal requires one pristine linear scene channel")
    elif survey_id == ACS_NATIVE:
        raise ValueError("Native calibration requires an explicit detector boundary")

"""

NATIVE_STEP = """
        if native_detector_window is not None:
            expected = native_expected_plane(
                src_plane, mode_a_pixel_scale_arcsec, prof.cutout_px, native_detector_window,
            )
            converted = expected.astype(np.float64) * prof.nmgy_to_survey_unit[b_idx]
            out_planes.append(converted.astype(np.float32))
            continue

"""


def read_native_probe():
    if not math.isclose(TABLE.sum(), 1.0) or np.any(TABLE < 0):
        raise ValueError("Invalid handbook PRF")
    source = inspect.getsource(production.apply_mode_b_forward_model)
    sig = ") -> np.ndarray:"
    assert source.count(sig) == 1
    source = source.replace(sig, """    *,
    native_detector_window: str | None = None,
    input_stage: str | None = None,
) -> np.ndarray:""")
    pos = source.index("    n_bands = len(prof.band_ids)")
    source = source[:pos] + STAGE_GUARD + source[pos:]
    pos = source.index("        # 1. Oversampled 2D instrument PSF")
    source = source[:pos] + NATIVE_STEP + source[pos:]
    environment = dict(vars(production), native_expected_plane=native_expected_plane,
                       ACS_NATIVE=ACS_NATIVE, ACS_BAND=ACS_BAND, ACS_PIXEL=ACS_PIXEL,
                       SURVEY_PROFILES=PROTOTYPE_PROFILES)
    # Reads the archived canonical band registry when caller does not supply one.
    environment["load_band_specs"] = lambda: REGISTRY
    exec(compile(source, "<isolated ACS/WFC native Mode B expectation>", "exec"), environment)
    return environment["apply_mode_b_forward_model"], source


def overlap(input_size, native_size, step):
    """Independent centred area intersection on a continuous input-cell grid."""
    fine_left = np.arange(input_size, dtype=np.float64) - input_size / 2
    target_left = step * (np.arange(native_size, dtype=np.float64) - native_size / 2)
    lo = np.maximum(fine_left[None, :], target_left[:, None])
    hi = np.minimum(fine_left[None, :] + 1.0, target_left[:, None] + step)
    return np.maximum(hi - lo, 0.0)


def exact_integrator(src, native_size, fine_scale):
    step = ACS_PIXEL / fine_scale
    return overlap(src.shape[0], native_size, step) @ src @ overlap(src.shape[1], native_size, step).T


def sample_native_plane(angular, fine_scale, native_size):
    """Re-use actual Mode B area integration for its exact supported geometry.

    Fractional *congruent* output is deliberately routed around the existing
    response-preserving interpolation, by one-pixel detector padding/crop.
    """
    step = ACS_PIXEL / fine_scale
    congruent_fractional = (
        not math.isclose(step, round(step))
        and all(math.isclose(n, native_size * step) for n in angular.shape)
    )
    if congruent_fractional:
        padded = production._integrate_detector_image(
            angular.astype(np.float32), native_size + 2, fine_scale, ACS_PIXEL,
        )
        return padded[1:-1, 1:-1]
    return production._integrate_detector_image(
        angular.astype(np.float32), native_size, fine_scale, ACS_PIXEL,
    )


@lru_cache(maxsize=4)
def optical_kernel(fine_scale):
    pupil = production.PUPIL_SPECS_BY_SPIDER[HST.spider_type]
    assert pupil.seeing_fwhm_arcsec == 0.0
    effective = REGISTRY[ACS_BAND]
    angular, _, _ = production.compute_fourier_pupil_psf(
        pupil, effective["effective_wavelength_um"], fine_scale, grid_size=1024, num_sub_lambdas=5,
    )
    # No effective seeing nor arbitrary aureole. Keep fixed 1.20″ square
    # half-width across fine sampling choices; register discarded kernel tails.
    half = min(math.ceil(1.20 / fine_scale), angular.shape[0]//2-1)
    c = angular.shape[0]//2
    patch = angular[c-half:c+half+1, c-half:c+half+1].astype(np.float64)
    total = float(patch.sum())
    return patch / total, total


def angular_expectation(src, kernel, *, full=True):
    source = np.maximum(np.asarray(src, dtype=np.float64), 0.0)
    return np.maximum(fftconvolve(source, kernel, mode="full" if full else "same"), 0.0)


def scatter_pixels(native, kernel=TABLE):
    return convolve(native.astype(np.float64), kernel, mode="constant", cval=0)


def independent_scatter(native):
    """Express discrete charge sharing as indexed deposits, not convolution."""
    out = np.zeros_like(native, dtype=np.float64)
    for dy, dx in product((-1,0,1), repeat=2):
        x0, x1 = max(0,-dx), min(native.shape[1],native.shape[1]-dx)
        y0, y1 = max(0,-dy), min(native.shape[0],native.shape[0]-dy)
        out[y0+dy:y1+dy, x0+dx:x1+dx] += TABLE[dy+1,dx+1] * native[y0:y1,x0:x1]
    return out


def native_expected_plane(src, fine_scale, native_size, boundary):
    angular = angular_expectation(src, optical_kernel(fine_scale)[0])
    pad = 1 if boundary == "interior_roi" else 0
    detector = sample_native_plane(angular, fine_scale, native_size + 2*pad)
    charge = scatter_pixels(detector)
    return charge[1:-1,1:-1] if pad else charge


def point_input(size, fine_scale, phase_x, phase_y, amp=1.0):
    """Deposit a known source with exact flux/centroid on the fine lattice."""
    src = np.zeros((size, size), np.float64)
    c = (size-1)/2
    x, y = c + phase_x / fine_scale, c + phase_y / fine_scale
    xi, yi = int(np.floor(x)), int(np.floor(y))
    fx, fy = x-xi, y-yi
    src[yi:yi+2,xi:xi+2] = amp * np.outer([1.-fy, fy],[1.-fx,fx])
    assert abs(src.sum() - amp) < 2e-15
    return src.astype(np.float32)


def centroid(stamp, scale=ACS_PIXEL):
    h,w = stamp.shape
    yy,xx = np.ogrid[-(h-1)/2:(h-1)/2:h*1j, -(w-1)/2:(w-1)/2:w*1j]
    total = stamp.sum(dtype=np.float64)
    return np.array([(stamp*xx).sum()/total*scale, (stamp*yy).sum()/total*scale])


def comparison(candidate, oracle):
    return {"absolute_l1": float(np.abs(candidate - oracle).sum()),
            "max_absolute": float(np.abs(candidate - oracle).max()),
            "flux": float(candidate.sum(dtype=np.float64)),
            "peak": float(candidate.max())}


def phase_matrix(apply):
    rows = []
    for fine_scale in (.00625, .02):
        n = round(NATIVE_SIZE * ACS_PIXEL / fine_scale)
        kernel, mass = optical_kernel(fine_scale)
        for fx, fy in product((-.50,-.25,0.,.25), repeat=2):
            # Phase relative to the central detector pixel centred at +.5.
            location = (np.array([fx,fy]) + .5) * ACS_PIXEL
            src = point_input(n, fine_scale, *location)
            snapshot = src.copy()
            result = apply(
                src[None], fine_scale, ACS_NATIVE, native_detector_window="interior_roi", input_stage="scene_linear",
            )[0]
            np.testing.assert_array_equal(src, snapshot)
            assert result.dtype == np.float32
            angular = angular_expectation(src, kernel)
            expected_halo = exact_integrator(angular, NATIVE_SIZE+2, fine_scale)
            ref = independent_scatter(expected_halo)[1:-1,1:-1]
            np.testing.assert_allclose(result, ref, atol=TOLERANCE, rtol=5e-8)
            assert abs(result.sum(dtype=np.float64)-1.0) < 1e-7
            detector = exact_integrator(angular, NATIVE_SIZE, fine_scale)
            wrong_native = sample_native_plane(scatter_pixels(angular), fine_scale, NATIVE_SIZE)
            # A native shift expressed on an exactly aligned 8× fine grid
            # commutes away from boundaries. A fine-neighbour shift does not.
            commute_error = None
            step = ACS_PIXEL / fine_scale
            if math.isclose(step, round(step)):
                stride = int(round(step))
                native_offsets_on_fine = np.zeros((2*stride+1,2*stride+1))
                native_offsets_on_fine[::stride, ::stride] = TABLE
                commute = exact_integrator(scatter_pixels(angular, native_offsets_on_fine), NATIVE_SIZE, fine_scale)
                commute_error = float(np.abs(commute - ref).sum())
                assert commute_error < 1e-12
            rows.append({"fine_scale_arcsec": fine_scale, "phase_xy_native_px":[fx,fy],
                         "point_error_arcsec": (centroid(result) - location).tolist(),
                         "charge_centroid_shift_arcsec": (centroid(result)-centroid(detector)).tolist(),
                         "finite_optical_kernel_mass_before_norm": mass,
                         "normal_order": comparison(result, ref),
                         "uncharged_detector": comparison(detector, ref),
                         "wrong_fine_cell_charge": comparison(wrong_native, ref),
                         "aligned_native_offsets_on_fine_l1": commute_error})
    return rows


def finite_fields(apply):
    fine = .00625
    rows = []
    for case, size, coord in [
        ("physical_detector_edge", 544, (1.575, 0.025)),
        ("roi_center_on_physical_inner_edge", 544, (1.575, 0.025)),
        ("roi_just_outside", 544, (1.625, 0.025)),
        ("source_crop_inside_detector", 480, (1.48125, 0.025)),
        ("cropped_input_edge_far_inside_detector", 384, (1.18125, 0.025)),
    ]:
        src = point_input(size, fine, *coord)
        angular = angular_expectation(src, optical_kernel(fine)[0])
        pix = exact_integrator(angular, NATIVE_SIZE, fine)
        pix_halo = exact_integrator(angular, NATIVE_SIZE+2, fine)
        edge_ref = independent_scatter(pix)
        roi_ref = independent_scatter(pix_halo)[1:-1,1:-1]
        slot = "physical_detector_edge" if case == "physical_detector_edge" else "interior_roi"
        expected = edge_ref if slot == "physical_detector_edge" else roi_ref
        out = apply(src[None], fine, ACS_NATIVE, native_detector_window=slot, input_stage="scene_linear")[0]
        np.testing.assert_allclose(out, expected, atol=TOLERANCE, rtol=5e-8)
        same_blur = angular_expectation(src, optical_kernel(fine)[0], full=False)
        same_roi = independent_scatter(exact_integrator(same_blur, NATIVE_SIZE+2, fine))[1:-1,1:-1]
        assert edge_ref.sum() <= pix.sum() + 1e-12
        rows.append({"case": case, "input_size":size, "xy_arcsec":coord,
                     "blurred_flux":float(angular.sum()), "collected_flux_before_charge":float(pix.sum()),
                     "physical_edge_charge_loss":float(pix.sum() - edge_ref.sum()),
                     "roi_vs_physical_edge_flux_delta":float(roi_ref.sum()-edge_ref.sum()),
                     "same_vs_full_angular_retained_roi_delta":float(same_roi.sum()-roi_ref.sum()),
                     "candidate":comparison(out, expected)})
    return rows


def unsafe_dispatch_checks(apply):
    src = np.ones((3,64,64), np.float32)*.003
    checks = {}
    for label in ("hst_archival","hst_phat","sdss_dr17"):
        actual = production.apply_mode_b_forward_model(src, .04, label, rng=87654, registry_bands=REGISTRY)
        checked = apply(src, .04, label, rng=87654)
        np.testing.assert_array_equal(actual, checked)
        checks[label + "_default_bytes_unchanged"] = hashlib.sha256(checked.tobytes()).hexdigest()
        try:
            apply(src, .04, label, native_detector_window="interior_roi")
        except ValueError as exc:
            assert "requires a verified ACS" in str(exc)
            checks[label + "_native_admission_rejected"] = str(exc)
        else:
            raise AssertionError("Native charge admitted unsupported mode")
    for label, options, registry in [
        ("missing_scene_provenance", {}, REGISTRY),
        ("detector_effective", {"input_stage":"detector_effective"}, REGISTRY),
        ("already_drizzled", {"input_stage":"drizzled"}, REGISTRY),
        ("unverified_instrument", {}, {**REGISTRY, ACS_BAND:{**REGISTRY[ACS_BAND], "instrument":"WFC3_UVIS"}}),
        ("unverified_filter", {}, {**REGISTRY, ACS_BAND:{**REGISTRY[ACS_BAND], "filter_name":"F475W"}}),
    ]:
        try:
            apply(src[:1], .04, ACS_NATIVE, registry_bands=registry,
                  native_detector_window="interior_roi", **options)
        except ValueError as exc:
            checks[label+"_rejected"] = str(exc)
        else:
            raise AssertionError("Native charge failed to reject invalid source")
    return checks


def noisy_order_counterexample():
    # Even the simplest deterministic-sharing Poisson example cannot be
    # represented by drawing independent counts at a diffused expectation.
    raw_photon_mean = 1000.0
    return {"raw_mean":raw_photon_mean, "charge_centroid_mean":TABLE[1,1]*raw_photon_mean,
            "deterministic_sharing_centre_var":TABLE[1,1]**2*raw_photon_mean,
            "independent_poisson_at_diffused_mean_var":TABLE[1,1]*raw_photon_mean,
            "deterministic_sharing_centre_to_axial_covariance":TABLE[1,1]*TABLE[1,0]*raw_photon_mean}


def point_pair(apply):
    fine = .00625
    src = point_input(544,fine,-.45,-.025,amp=1.0)+point_input(544,fine,.45,.025,amp=.8)
    direct = apply(src[None], fine, ACS_NATIVE, native_detector_window="interior_roi", input_stage="scene_linear")[0]
    separately = sum(apply(point_input(544,fine,x,y,amp)[None], fine, ACS_NATIVE,
                            native_detector_window="interior_roi", input_stage="scene_linear")[0]
                     for x,y,amp in ((-.45,-.025,1.0),(.45,.025,.8)))
    np.testing.assert_allclose(direct, separately, atol=TOLERANCE, rtol=1e-7)
    y1,x1 = np.unravel_index(np.argmax(direct[:,:32]),direct[:,:32].shape)
    y2,x2 = np.unravel_index(np.argmax(direct[:,32:]),direct[:,32:].shape)
    separation = (x2+32-x1)*ACS_PIXEL
    assert abs(separation - .90) < 2e-10
    return {"input_total":float(src.sum(dtype=np.float64)),
            "output_total":float(direct.sum(dtype=np.float64)), "measured_x_separation_arcsec":separation,
            "superposition_max_absolute":float(np.abs(direct-separately).max())}


def congruent_fractional_control():
    fine = .020
    n = int(round(NATIVE_SIZE*ACS_PIXEL/fine))
    cases = []
    for fx,fy in product((0.0,.0125,.025,.0375), repeat=2):
        src = point_input(n, fine, fx, fy)
        true = exact_integrator(src, NATIVE_SIZE, fine)
        established = production._integrate_detector_image(src, NATIVE_SIZE, fine, ACS_PIXEL)
        fixed = sample_native_plane(src, fine, NATIVE_SIZE)
        np.testing.assert_allclose(fixed, true, atol=TOLERANCE, rtol=1e-7)
        cases.append({"xy_arcsec":[fx,fy], "prototype":comparison(fixed,true),
                      "calibrated_compatibility":comparison(established,true)})
    assert max(r["calibrated_compatibility"]["absolute_l1"] for r in cases) > .05
    return cases



def main():
    out = Path(__file__).parent
    apply, source = read_native_probe()
    (out/"isolated_mode_b_function.py").write_text(source)
    result = {
        "production_sha256":hashlib.sha256(Path(production.__file__).read_bytes()).hexdigest(),
        "phase_matrix":phase_matrix(apply),
        "finite_fields":finite_fields(apply),
        "gating_and_byte_parity":unsafe_dispatch_checks(apply),
        "point_pair":point_pair(apply),
        "fractional_congruent_compatibility":congruent_fractional_control(),
        "noise_order_witness":noisy_order_counterexample(),
    }
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__ == "__main__":
    main()
