"""Offline validation using manufactured arrays, independent of observations."""
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from profiles import offset, profile_cut

base = Path(__file__).resolve().parent
design = json.loads((base/"design.json").read_text())
y = np.linspace(-1.3,1.3,27)
support = np.ones(y.size,dtype=bool)
truth = {"H2_fwhm":.46, "F770W_fwhm":.65, "H2_centre":-.18, "F770W_centre":.21}
native_sampling = {"F212N":.03123,"F210M":.03123,"F770W":.10988}

def gaussian(x, sigma, centre):
    return np.exp(-.5*((x-centre)/sigma)**2)

def native_profile(band, true_fwhm, centre, target, shift=0.):
    native = design["native_fwhm_arcsec"][band] / 2.35482
    tick = native_sampling[band]
    x = np.arange(-2.2,2.2,tick)+.37*tick
    native_sigma = np.hypot(native,true_fwhm/2.35482)
    k = gaussian(x,native_sigma,centre+shift)
    matched_sigma = np.sqrt((target/2.35482)**2-native**2)
    k = gaussian_filter1d(k,matched_sigma/tick,truncate=5,mode="nearest")
    return np.interp(y,x,k)

def scalar(arr,mask=support):
    return profile_cut(y, arr, mask, design)

buffer = []
for target in design["common_psf_fwhm_arcsec"]:
    nominal_truth = np.array([np.hypot(truth["H2_fwhm"],target),np.hypot(truth["F770W_fwhm"],target)])
    for leak in design["manufactured_f210m_to_f212n_line_response"]:
        continuum = 2 + .11*y
        h2 = native_profile("F212N",truth["H2_fwhm"],truth["H2_centre"],target)
        medium = native_profile("F210M",truth["H2_fwhm"],truth["H2_centre"],target)
        f770 = native_profile("F770W",truth["F770W_fwhm"],truth["F770W_centre"],target)
        bright = h2 + continuum
        broad = leak * medium + continuum
        a,b = scalar(bright-broad),scalar(f770+.77+.17*y)
        assert a["status"] == b["status"] == "ok"
        widths = np.array([a["observed_fwhm_arcsec"],b["observed_fwhm_arcsec"]])
        assert max(abs(widths-nominal_truth)) < .04
        assert abs(offset(a,b) - .39) < .025
        buffer.append({"target_fwhm":target,"manufactured_medium_line_leak":leak,
                       "matched_observed_fwhm_arcsec":widths.tolist(),
                       "analytic_matched_observed_fwhm_arcsec":nominal_truth.tolist(),
                       "observed_positive_f770w_relative_offset_arcsec":offset(a,b)})
shifted = scalar(native_profile("F770W",truth["F770W_fwhm"],truth["F770W_centre"],.30,.10))
unshifted = scalar(native_profile("F770W",truth["F770W_fwhm"],truth["F770W_centre"],.30))
assert abs(offset(unshifted,shifted) - .1) < .025
partial = support.copy()
partial[11] = False
assert scalar(h2,partial)["status"] == "incomplete common support"
assert scalar(gaussian(y,.10,-.4)+gaussian(y,.1,.4))["status"] == "multiple comparable ridges"
unresolved = scalar(native_profile("F212N",0,0,.30))
assert unresolved["observed_fwhm_arcsec"] < .33

coloured = continuum + .8*gaussian(y,.28,.48)
contrast_cases = []
for alpha in design["alpha_sensitivity_nominal_first"]:
    contrast = scalar(h2+1.08*coloured-alpha*(.1*medium+coloured))
    assert contrast["status"] == "ok"
    contrast_cases.append({"alpha":alpha,**contrast})
width_sensitivity = np.ptp([row["observed_fwhm_arcsec"] for row in contrast_cases])
assert width_sensitivity > .02

rng = np.random.default_rng(208)
signals = np.array([h2-.1*medium, f770])
xx = np.array(design["cut_centres_relative_x_arcsec"])
x1,y1 = np.meshgrid(xx,y,indexing="ij")
coordinates = np.column_stack((x1.ravel(),y1.ravel()))
dr = coordinates[:,None,:]-coordinates[None,:,:]
cov_yx = np.exp(-.5*np.sum((dr / [.60,.18])**2,axis=-1))
n = cov_yx.shape[0]
root = np.linalg.cholesky(cov_yx+np.eye(n)*1e-10)
shared_cuts = np.exp(-.5 * (dr[:,:,0]/.60)**2) * (np.abs(dr[:,:,1]) < 1e-9)
root_shared_cuts = np.linalg.cholesky(shared_cuts+np.eye(n)*1e-10)
z = rng.normal(0,.024,(800,2,n))
measurements = {}
for kind,transform in (("independent_samples",np.eye(n)),("correlated_y_and_cuts",root),("same_y_correlated_between_cuts",root_shared_cuts)):
    all_samples = []
    for draw in z @ transform.T:
        pair = draw.reshape((2,3,27)) + signals[:,None,:]
        cuts = [offset(scalar(a), scalar(b)) for a,b in zip(*pair)]
        valid = [val for val in cuts if val is not None]
        if len(valid) >= design["support_requirements"]["minimum_complete_cuts_for_template_summary"]:
            all_samples.append(float(np.median(valid)))
    measurements[kind] = {"usable_draws":len(all_samples),
                          "offset_percentiles_2_5_50_97_5":np.percentile(all_samples,[2.5,50,97.5]).tolist(),
                          "offset_standard_deviation":float(np.std(all_samples,ddof=1))}
assert len(all_samples)>760
assert measurements["same_y_correlated_between_cuts"]["offset_standard_deviation"] > 1.10*measurements["independent_samples"]["offset_standard_deviation"]
print(json.dumps({"state":"manufactured only; no observational arrays",
                  "tests":buffer,"plus_point_one_arcsec_registration_recovers_arcsec":offset(unshifted,shifted),
                  "masked_cut":"rejected", "double_peak":"rejected",
                  "beam_only_width_arcsec":unresolved["observed_fwhm_arcsec"],
                  "continuum_color_tests":contrast_cases,"color_case_width_range_arcsec":float(width_sensitivity),
                  "noise_assumption": "same marginal sample sigma in all cases; correlation may raise or lower a nonlinear estimator dispersion",
                  "manufactured_noise":measurements},indent=2))
