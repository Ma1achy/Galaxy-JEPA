"""Exercise the public native observation API against EXP-0055's archived oracle."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

from tools.realism_loop.acs_native import observe_acs_f814w_native


def main(path):
    spec = importlib.util.spec_from_file_location("frozen_native_probe", path)
    oracle = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = oracle
    spec.loader.exec_module(oracle)
    direct = []
    def public_api(source, fine_scale, detector, *, native_detector_window, input_stage):
        assert detector == oracle.ACS_NATIVE
        result = observe_acs_f814w_native(
            source[0], fine_scale, oracle.NATIVE_SIZE,
            boundary=native_detector_window, source_stage=input_stage,
        )
        halo = int(native_detector_window == "interior_roi")
        angular = oracle.angular_expectation(source[0], oracle.optical_kernel(fine_scale)[0])
        expected = oracle.independent_scatter(
            oracle.exact_integrator(angular, oracle.NATIVE_SIZE + 2 * halo, fine_scale)
        )
        if halo:
            expected = expected[1:-1, 1:-1]
        direct.append(oracle.comparison(result, expected))
        np.testing.assert_allclose(result, expected, atol=1e-14, rtol=1e-13)
        return result[None].astype(np.float32)
    phases = oracle.phase_matrix(public_api)
    finite_fields = oracle.finite_fields(public_api)
    point_pair = oracle.point_pair(public_api)
    fields = {
        "phase_count":len(phases), "edge_count":len(finite_fields),
        "direct_float64_case_count":len(direct),
        "direct_float64_max_l1":max(r["absolute_l1"] for r in direct),
        "direct_float64_max_pixel_error":max(r["max_absolute"] for r in direct),
        "maximum_phase_l1":max(p["normal_order"]["absolute_l1"] for p in phases),
        "maximum_phase_pixel_error":max(p["normal_order"]["max_absolute"] for p in phases),
        "maximum_edge_l1":max(f["candidate"]["absolute_l1"] for f in finite_fields),
        "maximum_fully_contained_flux_error":max(abs(p["normal_order"]["flux"] - 1) for p in phases),
        "physical_edge_flux":finite_fields[0]["candidate"]["flux"],
        "same_source_as_interior_flux":finite_fields[1]["candidate"]["flux"],
        "pair":point_pair,
    }
    print(json.dumps(fields,indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("frozen_probe",type=Path)
    main(parser.parse_args().frozen_probe)
