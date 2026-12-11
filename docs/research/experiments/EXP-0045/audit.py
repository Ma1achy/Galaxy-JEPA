"""Independent float64 validation of projected continuous Gaussian transport."""
import argparse
import json
import math
import struct
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr


def projected_parameters(row, camera):
    packed = row["analytic"]["packed"]
    raw = np.asarray(packed, dtype=np.uint32).view(np.float32).reshape(2, 16).astype(np.float64)
    raw_tau = struct.unpack("<e", (packed[16 + 14] & 0xffff).to_bytes(2, "little"))[0]
    pinhole = camera["mode"] == "fly"
    eye = np.float32(camera["flyPos"][2]) if pinhole else 0.
    near = float(np.float32(camera.get("nearClip", .012)))
    projected = []
    for item in raw:
        scales = item[4:7]
        depth = float(eye) - item[2]
        if pinhole:
            scale_px = max(.5 * camera["height"] / math.tan(.5 * math.radians(camera["fovYDeg"])), 16.)
            scale_px /= max(depth, near, .42 * max(scales))
        else:
            scale_px = camera["baseScale256"] * min(camera["width"], camera["height"]) / 256 * camera["zoom"]
        smooth_scales = np.sqrt(scales**2 + .09 / scale_px**2)
        projected.append((scales, smooth_scales, depth))
    (_, emitter, emitter_centre), (dust_raw, dust, dust_centre) = projected
    kappa = float(np.float16(raw_tau * np.prod(dust_raw) / (dust_raw.min() * np.prod(dust))))
    return np.array([emitter_centre, emitter[2], dust_centre, dust[2], near if pinhole else -1e8, kappa * dust[2], kappa])


def exact(start, e, s, d, w, tau):
    u_start = max(-12., (start - e) / s)
    visible = ndtr((e - start) / s)
    origin = (start - d) / w
    def kernel(u):
        z = (e + s * u - d) / w
        column = ndtr(-origin) - ndtr(-z) if origin > 0 else ndtr(z) - ndtr(origin)
        return math.exp(-.5 * u*u - tau*column) / math.sqrt(2 * math.pi)
    value = quad(kernel, u_start, 12., epsabs=5e-15, epsrel=2e-11, limit=120)[0]
    return value / visible


def audit(report):
    rows = []
    for entry in report["rows"]:
        gpu = np.array(entry["analytic"]["result"], dtype=float)
        if not (gpu[4] > 0 and gpu[7] > 0):
            raise ValueError(f"Missing projection in {entry['view']}/{entry['widthRatio']}/{entry['offset']}/{entry['tau']}")
        assert np.array_equal(gpu, entry["analyticReversed"]["result"])
        clearr = np.array(entry["clear"]["result"])
        e, es, d, ds, start, tau = gpu[8:14]
        params = np.r_[gpu[8:14], gpu[19]]
        camera = report["cameras"]["ortho" if entry["view"] == "external" else "close"]
        expected_params = projected_parameters(entry, camera)
        np.testing.assert_allclose(params, expected_params, rtol=2e-6, atol=3e-7)
        np.testing.assert_allclose(gpu[:3], clearr, rtol=1e-6, atol=1e-12)
        k = gpu[16:19]
        truth = np.array([exact(start, e, es, d, ds, tau * band) for band in k])
        assert abs(gpu[3] - ndtr((e - start)/es)) < 5e-7
        assert abs(gpu[7] - tau * ndtr((d - start)/ds)) < 5e-6
        closed = None
        if entry["widthRatio"] == 1 and entry["offset"] == 0:
            visible_tau = tau * k * ndtr((d - start)/ds)
            closed = -np.expm1(-visible_tau) / visible_tau
            np.testing.assert_allclose(truth, closed, rtol=1e-10, atol=1e-10)
        rows.append({
            **{k: entry[k] for k in ("view", "widthRatio", "offset", "tau")},
            "analytic": (gpu[4:7]/gpu[:3]).tolist(), "truth": truth.tolist(),
            "legacyBefore": (np.array(entry["baseline"]["result"])/clearr).tolist(),
            "legacyAfter": (np.array(entry["baselineReversed"]["result"])/clearr).tolist(),
            "clearRelativeError": abs(gpu[:3]/clearr-1.).tolist(),
            "projectedParametersError": abs(params-expected_params).tolist(),
            "projectedParametersF32": params.tolist(),
            "foldedTauV": gpu[7],
            "coSpatialExact": closed.tolist() if closed is not None else None,
        })
    groups = {}
    for label, group in [("all", rows), ("external", [r for r in rows if r["view"] == "external"]),
                          ("finite", [r for r in rows if r["view"] == "finite"])]:
        q = lambda key: np.array([row[key] for row in group])
        target = q("truth")
        wgpu = abs(q("analytic") - target)
        legacy = np.maximum(abs(q("legacyBefore")- target), abs(q("legacyAfter")-target))
        groups[label] = {
            "cases": len(group), "analyticAbsoluteP95": np.percentile(wgpu, 95, axis=0).tolist(),
            "analyticAbsoluteMax": wgpu.max(axis=0).tolist(),
            "legacyWorstOrderAbsoluteP95": np.percentile(legacy, 95, axis=0).tolist(),
            "legacyWorstOrderAbsoluteMax": legacy.max(axis=0).tolist(),
            "legacyMaxOrderDelta": abs(q("legacyBefore")-q("legacyAfter")).max(axis=0).tolist(),
            "clearRelativeErrorMax": q("clearRelativeError").max(axis=0).tolist(),
            "packedProjectionFieldAbsoluteMaxError": q("projectedParametersError").max(axis=0).tolist(),
        }
    if max(groups["all"]["analyticAbsoluteMax"]) > .004:
        raise ValueError(f"Conditional overlap quadrature mismatch: {groups['all']}")
    return {"version": 1, "bands": report["bands"], "bounds": groups, "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(audit(json.loads(args.raw.read_text())), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
