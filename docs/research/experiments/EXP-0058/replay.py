"""Compare optical-wing footprint handling with the previous Mode B implementation."""
import argparse
from dataclasses import replace
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from tools.realism_loop import forward_model as candidate


def baseline(path):
    name = "tools.realism_loop._boundary_baseline"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    module.__file__ = candidate.__file__
    sys.modules[name] = module
    spec.loader.exec_module(module)
    module.__file__ = candidate.__file__
    return module


def observe(module, survey, source, pixel):
    profile = module.SURVEY_PROFILES[survey]
    quiet = replace(
        profile, sky_pedestal=(0.0,) * len(profile.band_ids), ccd_full_well=None,
        nmgy_to_survey_unit=(1.0,) * len(profile.band_ids),
    )
    with (
        patch.dict(module.SURVEY_PROFILES,{survey:quiet}),
        patch.object(module,"generate_correlated_sky_noise",lambda **kw: np.zeros(kw["shape"],dtype=np.float32)),
    ):
        return module.apply_mode_b_forward_model(source,pixel,survey)


def main(path):
    old = baseline(path)
    results = {}
    for survey in ("hst_archival","sdss_dr17"):
        profile = candidate.SURVEY_PROFILES[survey]
        n = profile.cutout_px
        for label, (h,w,step) in {
            "matched_native":(n,n,1), "matched_double":(n*2,n*2,.5),
            "matched_fractional":(n+n//2,n+n//2,2/3),
            "smaller_detector":(320,320,1.1), "wider_detector":(145,145,1.1),
            "wider_detector_x":(320,145,1.1),
        }.items():
            pixel = profile.pixel_scale_arcsec*step
            src = np.zeros((1,h,w),dtype=np.float32)
            src[0,h//2,w-2] = 1
            a = observe(old,survey,src,pixel)
            b = observe(candidate,survey,src,pixel)
            exact = bool(np.array_equal(a,b))
            if label.startswith("matched") or label == "smaller_detector":
                assert exact
            elif label.startswith("wider"):
                assert np.all(np.sum(b,axis=(1,2),dtype=np.float64) > np.sum(a,axis=(1,2),dtype=np.float64))
            results[f"{survey}_{label}"] = dict(shape=[h,w],pixel_arcsec=pixel,exact=exact,
                baseline_sum=np.sum(a,axis=(1,2),dtype=np.float64).tolist(),
                candidate_sum=np.sum(b,axis=(1,2),dtype=np.float64).tolist())
    print(json.dumps(dict(baseline_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),cases=results),indent=2))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument("baseline",type=Path)
    main(parser.parse_args().baseline)
