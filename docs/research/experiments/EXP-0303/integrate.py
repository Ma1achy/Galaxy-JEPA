"""Compare native linear raster captures after a preregistered 3×3 flux sum."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

from tools.realism_loop.verify_native_capture import load_capture, read_words, verify_pair


PAIRS = {"off": "restore", "dust-only": "dust-only-repeat", "emitters": "emitters-repeat",
         "combined": "combined-repeat"}
PRODUCER_FIELDS = ("macroHash", "baseHash", "residualHash", "lutHash", "weightsHash",
                   "activeSlots", "macroCount", "baseCount", "budget", "obs", "params")
BANDS = ["F814W", "F657N", "F555W"]
BAND_IDS = ["hst.acs.f814w", "hst.wfc3.f657n", "hst.wfc3.f555w"]


def block_reduce(data, n, size, operation):
    """Group detector rows and columns with aligned pixel footprints."""
    layout = (*data.shape[:-2], n, size, n, size)
    return operation(data.reshape(layout), axis=(-3, -1))


def integration_checks():
    fine = np.ones((2, 6, 6), dtype=np.float64) / 9
    np.testing.assert_allclose(block_reduce(fine, 2, 3, np.sum), np.ones((2, 2, 2)))
    pattern = np.arange(36).reshape(6, 6)
    np.testing.assert_array_equal(block_reduce(pattern, 2, 3, np.sum), [[63, 90], [225, 252]])
    valid = np.ones((6, 6), dtype=bool)
    valid[2, 3] = False
    np.testing.assert_array_equal(block_reduce(valid, 2, 3, np.all), [[True, False], [True, True]])


def valid_pixels(n, tiles):
    mask = np.ones((n, n), dtype=bool)
    for tile in tiles:
        y, x = divmod(tile, n // 16)
        mask[16 * y:16 * (y + 1), 16 * x:16 * (x + 1)] = False
    return mask


def strict_support(mask, xy):
    lo = np.floor(xy).astype(int)
    hi = np.ceil(xy).astype(int)
    valid = (lo >= 0).all(axis=-1) & (hi < np.array(mask.shape[::-1])).all(axis=-1)
    x0, y0 = lo[valid].T
    x1, y1 = hi[valid].T
    valid[valid] = mask[y0, x0] & mask[y0, x1] & mask[y1, x0] & mask[y1, x1]
    return valid


def flux_arrays(root, n, frames):
    arrays = {}
    tiles = set()
    for arm, repeat in PAIRS.items():
        proof = verify_pair(root, arm, root, repeat, required_buffers=("foreground", "transmission"))
        if not proof["exact_replay"]:
            raise ValueError(f"Failed native repeat: {root}/{arm}")
        tiles.update(proof["excluded_tiles"])
        arrays[arm] = read_words(root, frames[arm], "file", "rasterSha256", 3*n*n).view("<f4")
        arrays[arm] = arrays[arm].reshape(3, n, n).astype(np.float64)
    return arrays, tiles


def radial_contrast(profile, offsets):
    return float((profile[:3].mean() - .5 * (
        profile[3:3+offsets].mean() + profile[3+offsets:].mean())))


def compare_windows(low, integrated, common, old_mask, layout):
    theta = np.linspace(0, 2*np.pi, 720, endpoint=False)
    rotation = np.array(layout["rotation"]).reshape(3, 3)[:2]
    basis = np.array([layout["gals"][0]["e1"], layout["gals"][0]["e2"]]).T
    ray = np.column_stack([np.cos(theta), np.sin(theta)]) @ (rotation @ basis).T
    physical_center = np.array(layout["screen_core"])
    radial_grid = np.arange(16, 225, dtype=float)
    p = physical_center + radial_grid[:, None, None] * ray[None, :, :]
    above_cutoff = p[..., 1] >= 164
    original = (strict_support(old_mask, p) & above_cutoff).all(axis=0)
    assert int(original.sum()) == 404
    indices = original & (strict_support(common, p) & above_cutoff).all(axis=0)
    if not np.any(indices):
        raise ValueError("No common support for the fixed radial grid")
    p = p[:, indices]
    chosen_rays = ray[indices]
    floors = [
        max(float(np.median(f[(f > 0) & common])) * 1e-6, 1e-30) for f in low["off"]
    ]
    frames = {"low_native": low, "fine_integrated": integrated}
    grid_profiles = {}
    for sampler, arrays in frames.items():
        grid_profiles[sampler] = {}
        for arm, bands in arrays.items():
            profiles = []
            for band, floor in zip(bands, floors):
                values = map_coordinates(band, [p[..., 1], p[..., 0]], order=1)
                profiles.append(np.median(np.log(np.maximum(values, floor)), axis=1))
            grid_profiles[sampler][arm] = profiles
    radii = layout["radii_eq_px"]
    targets = {"midpoint": (radii[1] + radii[2])/2, "outer": radii[7]}
    targets.update({f"ring_{i+1}": radius for i, radius in enumerate(radii[1:9])})
    windows = {}
    for name, radius in targets.items():
        w = radius + np.r_[[-1, 0, 1], np.arange(-9, -4), np.arange(5, 10)]
        windows[name] = {
            sampler: {arm: [radial_contrast(np.interp(w, radial_grid, profile), 5)
                            for profile in profiles] for arm, profiles in legs.items()}
            for sampler, legs in grid_profiles.items()
        }
    collar_r = np.r_[radii[0]+np.arange(-1., 2.),[4.,5.,6.,11.,12.,13.]]
    collar_p = physical_center + collar_r[:, None, None] * chosen_rays[None, :, :]
    covered = strict_support(common, collar_p).all(axis=0)
    windows["collar"] = {"fully_supported": bool(covered.all()) and int(indices.sum())==404,
                         "supported_directions": int(covered.sum())}
    if windows["collar"]["fully_supported"]:
        for sampler, arrays in frames.items():
            windows["collar"][sampler] = {}
            for arm, bands in arrays.items():
                profiles = []
                for band, floor in zip(bands, floors):
                    values = map_coordinates(band, [collar_p[..., 1], collar_p[..., 0]], order=1)
                    profiles.append(radial_contrast(np.median(np.log(np.maximum(values, floor)), axis=1), 3))
                windows["collar"][sampler][arm] = profiles
    return {"common_rays": int(indices.sum()), "windows": windows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("low", type=Path)
    parser.add_argument("fine", type=Path)
    parser.add_argument("layout", type=Path)
    args = parser.parse_args()
    integration_checks()
    n, bands, low_frames = load_capture(args.low)
    size, fine_bands, fine_frames = load_capture(args.fine)
    if (n, size) != (448, 1344) or bands != BAND_IDS or fine_bands != BAND_IDS:
        raise ValueError("Unexpected detector sizes or ordered band IDs")
    for arm in PAIRS:
        a, b = low_frames[arm], fine_frames[arm]
        if any(a[k]!=b[k] for k in PRODUCER_FIELDS):
            raise ValueError(f"Cross-resolution producer mismatch: {arm}")
        if {**a["camera"], "width":size, "height":size}!=b["camera"]:
            raise ValueError(f"Cross-resolution camera mismatch: {arm}")
    low, low_tiles = flux_arrays(args.low,n,low_frames)
    fine, fine_tiles = flux_arrays(args.fine,size,fine_frames)
    assert low_tiles=={41,69,71,713}
    old_mask=valid_pixels(n,low_tiles)
    common=old_mask & block_reduce(valid_pixels(size,fine_tiles),n,3,np.all)
    integrated={}
    errors={}
    sums={}
    for arm in PAIRS:
        output=block_reduce(fine[arm],n,3,np.sum)
        integrated[arm]=output
        raw_totals=fine[arm].sum(axis=(1,2))
        errors[arm]=np.abs(output.sum(axis=(1,2))-raw_totals).tolist()
        np.testing.assert_allclose(output.sum(axis=(1,2)),raw_totals,rtol=1e-13,atol=1e-13)
        before,after=low[arm][:,common],output[:,common]
        den=before.sum(axis=1)
        sums[arm]={"signed_flux_change_vs_low":((after-before).sum(axis=1)/den).tolist(),
                   "relative_l1_vs_low":(np.abs(after-before).sum(axis=1)/den).tolist()}
    report={"band_order":BANDS,"low_pressure_tiles":sorted(low_tiles),"fine_pressure_tiles":sorted(fine_tiles),
            "common_pixels":int(common.sum()),"area_sum_absolute_closure":errors,"matched_aperture":sums}
    report.update(compare_windows(low,integrated,common,old_mask,json.loads(args.layout.read_text())))
    print(json.dumps(report,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
