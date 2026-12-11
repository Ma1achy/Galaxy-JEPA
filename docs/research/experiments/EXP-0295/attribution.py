"""Replay EXP-0294 byte checks and a matched smooth macro-radiation reference."""
from __future__ import annotations

import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.integrate import simpson
from scipy.ndimage import map_coordinates
from scipy.special import ndtr
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
GROUPS = ["dust_emission", "other_extended", "point"]
REPEATS = [("off", "restore"), ("dust-only", "dust-only-repeat"),
           ("combined", "combined-repeat"), ("active-off", "active-on")]


def verified(path, digest, dtype):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f"Digest mismatch: {path}")
    return np.frombuffer(raw, dtype=dtype)


def exclude_tiles(size, tiles):
    mask = np.ones((size, size), dtype=bool)
    for tile in tiles:
        y, x = divmod(tile, size // 16)
        mask[16*y:16*y+16, 16*x:16*x+16] = False
    return mask


def read_native(root):
    capture = root / "capture"
    meta = json.loads((capture / "result.json").read_text())
    assert meta["runnerComplete"] and not meta["errors"]
    size = meta["size"]
    n = (size // 16) ** 2
    frames = {frame["tag"]: frame for frame in meta["frames"]}
    assert len(frames) == 8
    ims, pressure = {}, {}
    thinned = set()
    for name, frame in frames.items():
        ims[name] = verified(capture / frame["file"], frame["rasterSha256"], "<f4").reshape(3, size, size)
        words = verified(capture / frame["censusFile"], frame["metaHash"], "<u4")
        counts, caps = words[3*n:4*n], words[2*n:3*n]
        assert len(words) == 5*n and np.array_equal(caps >> 13, np.minimum(caps & 8191, counts))
        pressure[name] = np.flatnonzero(counts > (caps & 8191)).tolist()
        assert pressure[name] == frame["pressure"] and np.all(np.isfinite(ims[name]))
        if frame["time"] == 0:
            multi, single = words[:2*n].reshape(n, 2).T
            cap = caps & 8191
            reserve = np.minimum(single, np.minimum(1024, cap >> 1))
            kept_multi = np.minimum(multi, cap-reserve)
            kept_single = np.minimum(single, np.minimum(cap-kept_multi, 1024))
            thinned.update(np.flatnonzero((kept_multi < multi) | (kept_single < single)).tolist())
    for a, b in REPEATS:
        paired = exclude_tiles(size, set(pressure[a]) | set(pressure[b]))
        assert np.array_equal(ims[a][:, paired], ims[b][:, paired])
        for key in ("metaHash", "weightsHash", "obsHash", "macroHash", "residualHash", "baseHash"):
            assert frames[a][key] == frames[b][key], (a, b, key)
    union = sorted(set().union(*(pressure[name] for name in frames if frames[name]["time"] == 0)))
    published = json.loads((root / "annular-results.json").read_text())
    assert union == published["excluded_pressure_union"] == [41, 69, 71, 713]
    return frames, ims, exclude_tiles(size, union), union, sorted(thinned | set(union)), published


def fixed_geometry(root):
    layout = json.loads((root / "evidence/annular-layout.json").read_text())
    rotation = np.array(layout["rotation"]).reshape(3, 3)
    axes = np.array([layout["gals"][0]["e1"], layout["gals"][0]["e2"]]).T
    return (layout, rotation, rotation[:2] @ axes, np.array(layout["screen_core"]),
            np.array(layout["radii_eq_px"])[1:9])


def fixed_regions(mask, projection, core, radii):
    y, x = np.indices(mask.shape)
    in_plane = (np.stack([x, y], axis=-1) - core) @ np.linalg.inv(projection).T
    radius = np.linalg.norm(in_plane, axis=-1)
    distance = np.abs(radius[..., None] - radii)
    low = (y >= 164) & (radius <= 224)
    crest = low & (distance <= 1.5).any(axis=-1)
    shoulder = low & ((distance >= 4.5) & (distance <= 9.5)).any(axis=-1) & ~crest
    nucleus = low & (radius < 16)
    other = low & ~(crest | shoulder | nucleus)
    remainder = ~(crest | shoulder | nucleus | other)
    regions = {key: mask & value for key, value in
               zip(["ring_crests", "ring_shoulders", "inner_core", "other_lower_host", "remainder"],
                   [crest, shoulder, nucleus, other, remainder])}
    assert np.array_equal(sum(tile.astype(int) for tile in regions.values()), mask)
    return regions


def fixed_rays(mask, projection, core, radii):
    theta = np.linspace(0, 2 * np.pi, 720, endpoint=False)
    xy = np.stack([np.cos(theta), np.sin(theta)], axis=-1) @ projection.T
    dense = core + np.arange(16, 225)[:, None, None] * xy[None, :, :]
    visible = map_coordinates(mask.astype(float), [dense[:, :, 1], dense[:, :, 0]],
                              order=1, cval=0.0) > .99999
    keep = (visible & (dense[:, :, 1] >= 164)).all(axis=0)
    angles = theta[keep]
    assert len(angles) == 404
    angle_indices = np.rint(np.array([0.25, 0.50, 0.75]) * (len(angles) - 1)).astype(int)
    xy = xy[keep][angle_indices]
    offset = np.array([-7.0, 0, 7.0])
    positions = core + (radii[:, None] + offset)[..., None, None] * xy
    pixels = np.rint(positions).astype(int).reshape(-1, 2)
    assert all(mask[y, x] for x, y in pixels)
    return pixels, angles[angle_indices]


def changes(base, altered, mask, regions):
    a = base.astype(np.float64)
    b = altered.astype(np.float64)
    delta = b - a
    denominator = (np.abs(a[:, mask]) + np.abs(b[:, mask])).sum(axis=1) / 2
    def stats(window):
        raw = delta[:, window]
        total = raw.sum(axis=1)
        up = np.maximum(raw, 0.0).sum(axis=1)
        down = np.minimum(raw, 0.0).sum(axis=1)
        return {"pixels": int(window.sum()), "baseline_flux": a[:, window].sum(axis=1).tolist(),
                "net": (total / denominator).tolist(), "gain": (up / denominator).tolist(),
                "loss": (down / denominator).tolist(), "l1": ((up-down) / denominator).tolist()}

    whole = stats(mask)
    parts = {key: stats(window) for key, window in regions.items()}
    for name in ("baseline_flux", "net", "gain", "loss", "l1"):
        np.testing.assert_allclose(sum(np.array(p[name]) for p in parts.values()), whole[name],
                                   rtol=2e-12, atol=2e-14)
    return {"denominator": denominator.tolist(), "whole": whole, "regions": parts}


def eval_lut(floats, words, flags, lut):
    packed = np.ascontiguousarray(words[:, 13:15]).view("<f2").reshape(-1, 4).astype(float)
    amp = np.where(floats[:, 12] < -16, 0, np.logaddexp(floats[:, 12].astype(float), 0))
    mix = np.clip(floats[:, 7], 0, 1)[:, None]
    dust = flags & 1 != 0

    def bilinear(a, b, g1, g2, base):
        def interval(x, grid):
            lo = np.clip(np.searchsorted(grid, x, side="right") - 1, 0, len(grid)-2)
            w = np.clip((x-grid[lo]) / (grid[lo+1]-grid[lo]), 0.0, 1.0)
            return lo, w
        ia, wa = interval(a, g1)
        ib, wb = interval(b, g2)
        n = len(g2)
        def row(i, j):
            return lut.reshape(-1, 4)[base+i*n+j, :3]
        return ((1-wa)[:, None]*((1-wb)[:, None]*row(ia, ib)+wb[:, None]*row(ia, ib+1))
                +wa[:, None]*((1-wb)[:, None]*row(ia+1, ib)+wb[:, None]*row(ia+1, ib+1)))

    flux = np.empty((len(amp), 3))
    for selection, grids, bases in [
        (dust, (lut[27:32], lut[32:42]), (231, 281)),
        (~dust, (lut[:5], lut[5:27]), (11, 121)),
    ]:
        a, b = packed[selection, :2].T
        if not np.any(selection):
            continue
        if bases[0] == 11:
            a, b = b, a
        f0, f1 = [bilinear(a, b, *grids, base) for base in bases]
        combined = ((1-mix[selection])*f0+mix[selection]*f1 if bases[0] == 231
                    else f0 + mix[selection]*f1)
        flux[selection] = amp[selection, None] * combined
    taus = np.where(flags & 4 != 0, np.maximum(packed[:, 2], 0.0), 0.0)
    return flux, taus


def load_macros(root, frames, rotation, layout, lut_path):
    a, b = [verified(root / name, frames[tag]["macroHash"], "<f4").reshape(-1, 16)
            for name, tag in [("macro-0-off.f32", "off"), ("macro-0-dust.f32", "dust-only")]]
    assert len(a) == len(b) == frames["off"]["macroCount"]
    assert sha256(bytes(a.nbytes)).hexdigest() == frames["off"]["residualHash"] == frames["dust-only"]["residualHash"]
    wa, wb = (matrix.view("<u4") for matrix in (a, b))
    assert np.array_equal(wa[:, 3:], wb[:, 3:])
    moved = (wa[:, :3] != wb[:, :3]).any(axis=1)
    flags = wa[:, 3] >> 14
    arch = (flags >> 6) & 7
    assert np.sum(moved) == 4193 and np.all(arch[moved] == 1)
    lut_data = json.loads(lut_path.read_text())
    lut = np.array(lut_data["lut"], dtype="<f4")
    assert sha256(lut.tobytes()).hexdigest() == lut_data["sha256"] == frames["off"]["lutHash"]
    flux, tau = eval_lut(a, wa, flags, lut.astype(float))
    assert np.all(np.isfinite(flux)) and np.all(flux >= 0)
    assert np.array_equal(flux[moved], np.zeros((int(moved.sum()), 3)))
    assert np.all(tau[moved] > 0) and np.all(flags[moved] & 1 != 0)
    group = np.where(flags & 1 != 0, 0, np.where(arch == 4, 2, 1))
    camera = layout["camera"]
    screen_scale = camera["baseScale256"] * min(camera["width"], camera["height"]) * camera["zoom"] / 256
    assert camera["persp"] == 0 and camera["panGal"] == [0, 0, 0]
    scale = np.maximum(a[:, 4:7], 0.008)
    expanded = np.sqrt(scale**2 + 0.09/screen_scale**2)
    bases = rotation @ Rotation.from_quat(a[:, 8:12]).as_matrix()
    opa_strength = tau * np.prod(scale/expanded, axis=1) / scale.min(axis=1)
    emission_strength = flux / (2*np.pi * camera["baseScale256"]**2 * np.prod(expanded, axis=1)[:, None])
    view_a, view_b = (matrix[:, :3] @ rotation.T for matrix in (a, b))
    return {
        "view_A": view_a, "view_B": view_b, "flux": flux, "tau": tau,
        "opacity": opa_strength, "emission": emission_strength,
        "axes": bases/expanded[:, None, :], "scale_px": screen_scale,
        "base_scale": camera["baseScale256"], "screen_wh": [camera["width"], camera["height"]],
        "group": group, "kext": np.asarray(lut_data["kExt"]), "moved": moved,
    }


def row_totals(values, group):
    return np.stack([values[group == kind].sum(axis=0) for kind in range(3)])


def gaussian_profiles(macro, view, pixel):
    xy = (np.array(pixel) + 0.5 - 0.5*np.array(macro["screen_wh"])) / macro["scale_px"]
    delta = np.array([xy[0], xy[1], 0.0]) - view
    bias = np.einsum("ni,nij->nj", delta, macro["axes"])
    v = macro["axes"][:, 2]
    rate_squared = np.einsum("nj,nj->n", v, v)
    mu = -np.einsum("nj,nj->n", v, bias)/rate_squared
    local = bias + mu[:, None]*v
    q = np.einsum("nj,nj->n", local, local)
    sigma = 1/np.sqrt(rate_squared)
    chord = sigma * np.exp(-q/2)
    tau = macro["opacity"] * chord
    lsum = macro["emission"] * chord[:, None]
    group = macro["group"]
    point = group == 2
    dx = delta[point, :2] * macro["scale_px"]
    aperture = ndtr((dx+0.5)/np.sqrt(0.13)) - ndtr((dx-0.5)/np.sqrt(0.13))
    lsum[point] = macro["flux"][point] * np.prod(aperture, axis=1)[:, None] * (
        macro["scale_px"]/macro["base_scale"])**2
    mu[point] = view[point, 2]
    include = ((q <= 36) | point) & ((tau > 1e-12) | (lsum.max(axis=1) > 1e-14))
    native_key = np.clip(np.floor(np.clip(16-view[:, 2], 0, 32)*255.8+0.5), 1, 8189).astype(int)
    return mu[include], sigma[include], tau[include], lsum[include], group[include], native_key[include]


def slabs(tau, flux, group, depth, kext):
    order = np.argsort(depth, kind="stable")
    tau = tau[order]
    prefix = np.cumsum(tau)-tau
    t = tau[:, None]*kext
    phi = np.divide(-np.expm1(-t), t, out=np.ones_like(t), where=t != 0)
    return row_totals(flux[order] * np.exp(-prefix[:, None]*kext) * phi, group[order])


def continuous(mu, sigma, tau, emission, group, kext, intervals):
    dust = tau > 0
    point = group == 2
    support = (emission.max(axis=1) > 0) | dust
    depth = np.linspace(np.min((mu-9*sigma)[support]), np.max((mu+9*sigma)[support]), intervals+1)
    attenuation = ndtr((mu[dust, None] - depth[None, :]) / sigma[dust, None]).T @ tau[dust]
    transmittance = np.exp(-attenuation[:, None]*kext)
    out = np.zeros((3, 3))
    coarse = out.copy()
    for kind in (0, 1):
        jj = (group == kind) & (emission.max(axis=1) > 0)
        if not np.any(jj):
            continue
        w = (depth[None, :]-mu[jj, None])/sigma[jj, None]
        eta = (np.exp(-0.5*w*w)/((np.sqrt(2*np.pi)*sigma[jj, None]))).T @ emission[jj]
        observed = eta * transmittance
        out[kind] = simpson(observed, x=depth, axis=0)
        coarse[kind] = simpson(observed[::2], x=depth[::2], axis=0)
    pcol = ndtr((mu[dust, None]-mu[point][None, :])/sigma[dust, None]).T @ tau[dust]
    out[2] = (emission[point]*np.exp(-pcol[:, None]*kext)).sum(axis=0)
    coarse[2] = out[2]
    return out, coarse


def run_transport(macro, pixels):
    points, strata = {}, {}
    for x, z in product(("A", "B"), repeat=2):
        vector = np.column_stack([macro["view_"+x][:, :2], macro["view_"+z][:, 2]])
        results = {kind: [] for kind in ("thin", "slabs", "continuous", "coarse")}
        columns, ids = [], []
        for pixel in pixels:
            mu, sigma, tau, flux, group, depth = gaussian_profiles(macro, vector, pixel)
            columns.append(float(tau.sum()))
            ids.append(len(mu))
            results["thin"].append(row_totals(flux, group))
            results["slabs"].append(slabs(tau, flux, group, depth, macro["kext"]))
            high, coarse = continuous(mu, sigma, tau, flux, group, macro["kext"], 8192)
            results["continuous"].append(high)
            results["coarse"].append(coarse)
        key = x+z
        points[key] = {name: np.stack(rows) for name, rows in results.items()}
        strata[key] = {"total_v_columns_by_ray": columns, "included_macro_count_range": [min(ids), max(ids)]}
    return points, strata


def effects(points):
    result = {}
    max_error = 0.0
    for key, q in points.items():
        p, c = q["continuous"], q["coarse"]
        totals = p.sum(axis=1)
        absolute = np.abs((p-c).sum(axis=1))
        active = np.maximum(totals, 1e-20)
        max_error = max(max_error, float(np.max(absolute/active)))
    if max_error > 1e-4:
        raise ValueError(f"Ray integration error {max_error:.6g} exceeds predeclared threshold")
    result["max_per_ray_band_grid_relative_difference"] = max_error

    for kind in ("thin", "slabs", "continuous"):
        q = {key: choices[kind].sum(axis=0) for key, choices in points.items()}
        base = q["AA"].sum(axis=0)
        exact = (q["BB"]-q["AA"])/base
        xy = (q["BA"]-q["AA"])/base
        depth = (q["AB"]-q["AA"])/base
        interaction = exact-xy-depth
        np.testing.assert_allclose(xy+depth+interaction, exact, atol=2e-15, rtol=2e-12)
        by_aperture = {state: {label: trials[kind].reshape(-1, 3, 3, 3, 3)[:, i].sum(axis=(0, 1, 2)).tolist()
                               for i, label in enumerate(["inner_shoulder", "crest", "outer_shoulder"])}
                       for state, trials in points.items()}
        result[kind] = {"groups": GROUPS, "baseline_per_group": q["AA"].tolist(),
                        "relative_full_to_A_per_group": exact.tolist(),
                        "relative_full_to_A_total": exact.sum(axis=0).tolist(),
                        "relative_xy_to_A_per_group": xy.tolist(),
                        "relative_depth_to_A_per_group": depth.tolist(),
                        "relative_interaction_to_A_per_group": interaction.tolist(),
                        "relative_xy_averaged_per_group": (xy+interaction/2).tolist(),
                        "relative_depth_averaged_per_group": (depth+interaction/2).tolist(),
                        "sums_by_fixed_radial_location": by_aperture}
    np.testing.assert_allclose(result["thin"]["relative_depth_to_A_per_group"], 0, rtol=0, atol=1e-14)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exp0294", type=Path, help="Existing manufactured EXP-0294 archive")
    parser.add_argument("--lut", type=Path, default=HERE / "spectral-lut.json")
    args = parser.parse_args()
    root = args.exp0294
    frames, images, mask, union, thinned, ref = read_native(root)
    layout, rotation, disc, core, radii = fixed_geometry(root)
    regions = fixed_regions(mask, disc, core, radii)
    pixels, angles = fixed_rays(mask, disc, core, radii)
    native = {"pressure_tiles": union, "eligible_pixels": int(mask.sum()),
              "dust_only_vs_off": changes(images["off"], images["dust-only"], mask, regions),
              "combined_vs_off": changes(images["off"], images["combined"], mask, regions),
              "combined_vs_dust_only": changes(images["dust-only"], images["combined"], mask, regions)}
    strict_mask = exclude_tiles(mask.shape[0], thinned)
    strict = changes(images["off"], images["dust-only"], strict_mask,
                     fixed_regions(strict_mask, disc, core, radii))
    native["exploratory_exclude_budget_thinning"] = {"excluded_tiles": thinned, **strict}
    for kind, label in (("dust-only", "dust_only_vs_off"), ("combined", "combined_vs_off")):
        exact = [ref["treatment_deltas"][kind][k]["unmasked_relative_flux"] for k in ("F814W", "F657N", "F555W")]
        np.testing.assert_allclose(native[label]["whole"]["net"], exact, rtol=2e-12, atol=2e-14)
    macro = load_macros(root, frames, rotation, layout, args.lut)
    points, stats = run_transport(macro, pixels)
    displacement = (macro["view_B"]-macro["view_A"])[macro["moved"]]
    result = {"bands": ["F814W", "F657N", "F555W"], "native": native,
              "macro_only": {"macros": len(macro["tau"]), "moved_dust": int(macro["moved"].sum()),
                             "macro_groups": np.bincount(macro["group"], minlength=3).tolist(),
                             "moved_optical_band_integrated_intrinsic_flux": macro["flux"][macro["moved"]].sum(axis=0).tolist(),
                             "dust_emitter_optical_intrinsic_flux_all": macro["flux"][macro["group"] == 0].sum(axis=0).tolist(),
                             "moved_dust_projected_displacement_rms_px": float(np.sqrt(np.mean(np.sum(displacement[:, :2]**2, axis=1))))*macro["scale_px"],
                             "moved_dust_los_displacement_rms_world": float(np.sqrt(np.mean(displacement[:, 2]**2))),
                             "transport_max_screen_scale": macro["scale_px"], "kExt": macro["kext"].tolist(),
                             "LUT": frames["off"]["lutHash"],
                             "fixed_rays": pixels.tolist(), "angular_rad": angles.tolist(),
                             "unique_fixed_rays": len(set(map(tuple, pixels))),
                             "radii_px": radii.tolist(), "geometry_states": stats, "effects": effects(points)}}
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
