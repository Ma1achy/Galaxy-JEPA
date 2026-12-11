"""Numerical diffuse admission and opacity exit diagnostics."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np

source = Path(__file__).with_name("analyse-diffuse.py")
spec = importlib.util.spec_from_file_location("diffuse_profile", source)
profiles = importlib.util.module_from_spec(spec)
spec.loader.exec_module(profiles)


def rel_l1(reference, candidate):
    return profiles.relative_l1(reference, candidate)


def read_fixture(path):
    fixture = json.loads(path.read_text())
    clear = np.asarray(fixture["clear"]["control"])
    assert np.all(clear > 0)
    cases = []
    for row in fixture["cases"]:
        assert row["normal"] == row["reversedInput"]
        variants = {}
        for arm in ("normal", "openRay"):
            values = row[arm]
            control = np.asarray(values["control"])
            delta = np.asarray(values["rescued"])
            tau_fuv = np.asarray(values["tauV"]) * fixture["kFuv"]
            oracle = np.exp(-tau_fuv)
            variants[arm] = dict(measured_tau_fuv=float(tau_fuv.mean()),
                                 baseline_fraction=float((control / clear).mean()),
                                 rescued_fraction=float((delta / clear).mean()),
                                 predicted_fraction=float(oracle.mean()),
                                 max_absolute_error=float(np.abs((control + delta) / clear - oracle).max()))
        if row["tau"] <= 6.3 and variants["normal"]["max_absolute_error"] > 2e-6:
            raise ValueError(f"Diffuse gate candidate drifts from measured Beer-Lambert at {row['tau']}")
        if variants["openRay"]["max_absolute_error"] > 2e-6:
            raise ValueError(f"Open-ray candidate drifts from measured Beer-Lambert at {row['tau']}")
        cases.append(dict(nominal_tau_fuv=row["tau"], **variants))
    assert np.array_equal(fixture["physicalReverse"]["control"], clear)
    assert sum(fixture["physicalReverse"]["rescued"]) == 0
    return dict(calibration=fixture["calibration"], cases=cases, order_invariant=True, physical_reverse_clear=True)


def profile_rgb(bands):
    image = bands.sum(axis=0, dtype=np.float64)
    return profiles.profile(image, profiles.CROPS["midplane"][0].start)


def compact_window(data):
    y, x = profiles.CROPS["midplane"]
    return data[:, y, x]


def analyse_scenes(root):
    manifest = json.loads((root / "ablation.json").read_text())
    images, digests = {}, {}
    for item in manifest["results"]:
        name = item["filename"]
        blob = (root / name).read_bytes()
        array = np.frombuffer(blob, dtype="<f4").reshape(item["shape"])
        assert np.isfinite(array).all()
        images.setdefault((item["view_id"], item["enableDust"]), {})[item["key"]] = array
        digests[name] = hashlib.sha256(blob).hexdigest()
    captures = {}
    for (view, dust), arr in images.items():
        control, opened = arr["components"], arr["openRay"]
        original_total = control[:3]
        np.testing.assert_array_equal(original_total, arr["before"])
        np.testing.assert_array_equal(original_total, arr["after"])
        delta = control[21:24]
        delta_opened = opened[21:24]
        count = control[25]
        tau = control[24]
        if not dust:
            np.testing.assert_array_equal(tau, 0)
            np.testing.assert_array_equal(delta, 0)
            np.testing.assert_array_equal(control, opened)
        assert (delta >= 0).all()
        assert (count >= 0).all()
        fast_diffuse = control[6:9]
        fast_diffuse_open = opened[6:9]
        y, x = profiles.CROPS["midplane"]
        counts = count[y, x]
        mean_bright_tau = tau[y, x][counts > 0].mean() if np.any(counts > 0) else None
        def result_crop(data):
            return profile_rgb(compact_window(data))
        key = f"{view}/{'dust' if dust else 'clear'}"
        captures[key] = {
            "standard_bookends_match_exact": True,
            "absolute_scene_rescue_fraction": rel_l1(original_total, original_total.astype(np.float64) + delta),
            "absolute_scene_open_ray_fraction": rel_l1(original_total, opened[:3]),
            "absolute_diffuse_rescue_fraction": rel_l1(fast_diffuse, fast_diffuse.astype(np.float64) + delta),
            "absolute_diffuse_open_ray_fraction": rel_l1(fast_diffuse, fast_diffuse_open),
            "midplane_diffuse_rescue_fraction": rel_l1(compact_window(fast_diffuse), compact_window(fast_diffuse + delta)),
            "midplane_diffuse_open_ray_fraction": rel_l1(compact_window(fast_diffuse), compact_window(fast_diffuse_open)),
            "rescue_extra_evaluations": int(count.sum(dtype=np.float64)),
            "rescue_extra_evaluations_per_frame_pixel": float(count.mean(dtype=np.float64)),
            "rescue_extra_evaluations_open_ray": int(opened[25].sum(dtype=np.float64)),
            "rescue_fraction_pixels_in_midplane": float(np.mean(counts > 0)),
            "mean_cumulative_tau_v_at_rescued_pixels_in_midplane": float(mean_bright_tau) if mean_bright_tau is not None else None,
            "tau_v_open_vs_baseline_relative_l1": rel_l1(tau, opened[24]),
            "full_midplane": dict(control=result_crop(original_total), rescue=result_crop(original_total + delta),
                                  open_ray=result_crop(opened[:3]), combined=result_crop(opened[:3] + delta_opened)),
            "diffuse_midplane": dict(control=result_crop(fast_diffuse), rescue=result_crop(fast_diffuse + delta),
                                     open_ray=result_crop(fast_diffuse_open), combined=result_crop(fast_diffuse_open + delta_opened)),
        }
    return dict(captures=captures, image_sha256=digests)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fixture", type=Path)
    p.add_argument("capture", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    a.output.write_text(json.dumps(dict(fixture=read_fixture(a.fixture), scenes=analyse_scenes(a.capture)),
                                        indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
