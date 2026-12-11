"""Compare the native SDSS field model to Rosse's forward PSF."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

from tools.realism_loop.forward_model import (
    SURVEY_PROFILES,
    _integrate_detector_image,
    build_instrument_psf_kernel,
    load_band_specs,
)

archive = Path(sys.argv[1])
module_path = Path(sys.argv[2]) if len(sys.argv) >= 3 and sys.argv[2] != "-" else None
if module_path:
    name = "tools.realism_loop.forward_model_candidate"
    spec = importlib.util.spec_from_file_location(name, module_path)
    candidate = importlib.util.module_from_spec(spec)
    sys.modules[name] = candidate
    spec.loader.exec_module(candidate)
    build_instrument_psf_kernel = candidate.build_instrument_psf_kernel
meta = json.loads((archive/'reconstruction.json').read_text())
gate = json.loads((archive/'exact_gate.json').read_text())
arrays = archive/'local-raw/reconstructed_psfs.npz'
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(archive/'exact_gate.json') == meta['exact_gate_sha256']
assert sha(arrays) == '97811d5e05b299b62c7623d39c0b0c91ba541a6d091d195bf4bcdef4ea4cb85b'
assert meta['no_frame_pixels_decoded']
profile = SURVEY_PROFILES['sdss_dr17']
bands = load_band_specs()
sizes = (1, 2, 4)

def summary(observed, candidate, radius):
    absolute = np.abs(candidate-observed)
    core = radius <= 2.38
    return {
        'signed_full_l1':float(absolute.sum()),
        'signed_core_l1':float(absolute[core].sum()),
        'central_sample_fraction':float(candidate[25,25]),
        'encircled_fraction':{str(k):float(candidate[radius<=k].sum()) for k in (1.19,2.38,3.96,7.92)},
    }

def model(band, area_scale, factor):
    hi = build_instrument_psf_kernel(
        band, area_scale/factor, spider_type=profile.spider_type,
        moffat_beta=profile.moffat_beta, spike_energy_frac=profile.spike_energy_frac,
    )
    native = _integrate_detector_image(hi, 51, area_scale/factor, area_scale,
                                       preserve_congruent_response=False,
                                       area_dtype=np.float64)
    assert np.isfinite(native).all() and np.all(native >= 0)
    captured = float(native.sum(dtype=np.float64))
    return native.astype(np.float64)/captured, captured

rows = []
witnesses = {}
with np.load(arrays) as data:
    for oid, field in meta['fields'].items():
        assert gate['verified'][oid]['eligible']
        plate = gate['verified'][oid]['native_pixel_scale_arcsec']
        axis = (np.arange(51)-25)*plate
        radius = np.hypot(axis[:, None], axis)
        seeing = field['psField_QA']['ugriz_catalogue_PSF_width_arcsec']
        for filter_id, index in zip('gri',(1,2,3)):
            observed = data[f'{oid}_{filter_id}_galaxy']
            assert observed.shape == (51,51) and np.isfinite(observed).all()
            assert abs(float(observed.sum())-1) < 1e-12
            witnesses[f'{oid}_{filter_id}_empirical'] = observed
            band = bands[f'sdss.{filter_id}']
            widths = field['positions'][filter_id]['galaxy']['native_FWHM_row_column_arcsec']
            report = {
                'dev_object':oid,'field':field['sdss_field'],'band':filter_id,'scale_arcsec':plate,
                'negative_integral_abs':float(-observed[observed < 0].sum()),
                'native_axis_fwhm_arcsec':widths,
                'registry_fwhm_arcsec':float(band['typical_psf_fwhm_arcsec']),
                'field_qa_width_arcsec':float(seeing[index]),
                'empirical':summary(observed,observed,radius),
                'variants':{},
            }
            for label, width in [('registry',band['typical_psf_fwhm_arcsec']),
                                 ('field_qa',seeing[index]),
                                 ('sampled_geometric_fwhm',np.sqrt(np.prod(widths)))]:
                report['variants'][label] = {}
                for factor in sizes:
                    candidate, retained = model({**band,'typical_psf_fwhm_arcsec':float(width)},plate,factor)
                    if factor == 1:
                        witnesses[f'{oid}_{filter_id}_{label}'] = candidate
                    report['variants'][label][factor] = {
                        **summary(observed,candidate,radius),'simulated_fraction_in_51px':retained,
                    }
            rows.append(report)
if len(sys.argv) == 4:
    np.savez_compressed(Path(sys.argv[3]), **witnesses)
print(json.dumps({'calibration_array_sha256':sha(arrays),'reconstruction_sha256':sha(archive/'reconstruction.json'),'outcomes':rows},indent=2))
