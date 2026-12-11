"""CPU-only reference diagnostics. Run with PYTHONPATH=<worktree>/tools."""
from dataclasses import replace
import inspect
import json
import math
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation

from realism_loop import mcrt_reference as current
from realism_loop.gaussian_transport_reference import gaussian_ray_optical_depth

BAND = "jwst.miri.f770w"
XY, Z = 4.2, 1.2
SED = current.FspsDl07Lookup()
OLD_MASK = "(~scene.is_dust_ext) & (~scene.is_fg_star) & (flux_all > 1e-12)"
NEW_MASK = "(scene.is_dust_emit | ~scene.is_dust_ext) & (~scene.is_fg_star) & (flux_all > 1e-12)"

def emit_mask_candidate():
    candidate_scope = dict(vars(current))
    source = inspect.getsource(current.run_peeloff_mcrt_band)
    assert source.count(OLD_MASK) == 1
    exec(compile(source.replace(OLD_MASK, NEW_MASK), "<isolated source-mask candidate>", "exec"), candidate_scope)
    return candidate_scope["run_peeloff_mcrt_band"]

def scene(scale, rotation=(0, 0, 0, 1), tau=0, lum=0, emit=False, ext=False, fg=False):
    return current.DecodedSplatScene(
        pos=np.zeros((1, 3)), scale=np.asarray([scale], np.float64),
        quat=np.asarray([rotation], np.float64), lum_1e6=np.asarray([lum], np.float64),
        u0=np.asarray([3.19]), u1=np.zeros(1), tau_v0=np.asarray([tau], np.float64),
        micro_detail=np.zeros(1), dust_or_neb=np.zeros(1),
        component=np.zeros(1, np.int32), archetype=np.zeros(1, np.int32),
        is_dust_emit=np.asarray([emit]), is_dust_ext=np.asarray([ext]), is_fg_star=np.asarray([fg]),
    )

def check_emission():
    candidate = emit_mask_candidate()
    s = scene((.001, .001, .001), lum=100, emit=True, ext=True)
    f0, k, _ = SED.eval_band_z0(BAND, s.lum_1e6, s.u0, s.u1, s.dust_or_neb, s.is_dust_emit)
    no_grid = np.zeros((8, 8, 8))
    screen_grid = np.full_like(no_grid, 10.)
    options = dict(band_id=BAND, incl_deg=0, az_deg=0, img_px=32, n_photons=16384)
    values = []
    for name, fn, cloud, dens in [
        ("clear/old/dual", current.run_peeloff_mcrt_band, s, no_grid),
        ("clear/new/dual", candidate, s, no_grid),
        ("clear/new/emit_only", candidate, replace(s, is_dust_ext=np.array([False])), no_grid),
        ("clear/new/opacity_only", candidate, replace(s, is_dust_emit=np.array([False])), no_grid),
        ("clear/new/foreground", candidate, replace(s, is_fg_star=np.array([True])), no_grid),
        ("screen/new/dual", candidate, s, screen_grid),
    ]:
        t = perf_counter()
        out = fn(cloud, dens, SED, **options)
        values.append(dict(case=name, direct_nmgy=out["direct_flux_nmgy"], image_sum=float(out["image"].sum(dtype=np.float64)),
            unattenuated_nmgy=out["unattenuated_flux_nmgy"], scattered_nmgy=out["scattered_flux_nmgy"],
            wall_ms=1000 * (perf_counter() - t)))
    return dict(clear_exact_nmgy=float(f0[0]), screen_exact_center_nmgy=float(f0[0] * math.exp(-10 * Z * k)), cases=values)

def candidate_grid(s, shape):
    sigma = s.scale[0]
    rotation = Rotation.from_quat(s.quat[0]).as_matrix()
    covariance = (rotation * sigma**2) @ rotation.T
    sizes = np.asarray(shape)
    half = np.asarray([XY, XY, Z])
    step = 2 * half / sizes
    axes = [-b + (np.arange(n) + .5) * h for b, n, h in zip(half, sizes, step)]
    bound = 5. * np.sqrt(np.diag(covariance))
    bounds = [slice(np.searchsorted(axis, p - r), np.searchsorted(axis, p + r, side="right"))
              for axis, p, r in zip(axes, s.pos[0], bound)]
    coords = np.meshgrid(*[axis[sl] - p for axis, sl, p in zip(axes, bounds, s.pos[0])], indexing="ij")
    q = np.zeros(coords[0].shape)
    for local_axis in range(3):
        d = sum(coords[j] * rotation[j, local_axis] for j in range(3)) / sigma[local_axis]
        q += d * d
    weighted = np.exp(-.5 * q)
    # Keep the old grid's z-chord normalization to isolate only orientation.
    mass = 2 * math.pi * sigma[0] * sigma[1] * s.tau_v0[0]
    grid = np.zeros(shape, dtype=np.float32)
    grid[tuple(bounds)] = weighted * (mass / (weighted.sum() * step.prod()))
    return grid, step

def central_rays(res, origin, dirs, steps):
    return np.array([current._integrate_optical_depth_rays(res, np.asarray([origin]), d, XY, Z, n_steps=steps)[0] for d in dirs])

def angular_samples(order):
    mu, weight = np.polynomial.legendre.leggauss(order)
    phi = (np.arange(2 * order) + .5) * math.pi / order
    mu, phi = np.meshgrid(mu, phi, indexing='ij')
    st = np.sqrt(1 - mu**2)
    return np.stack([st*np.cos(phi), st*np.sin(phi), mu], axis=-1).reshape(-1, 3), np.repeat(weight / (4 * order), 2 * order)

def sliced_rays(grid, pos, directions, steps):
    # Same ray midpoint rule and nearest voxel reads as the live direct-ray integrator.
    box = np.array([XY, XY, Z])
    safe = np.where(abs(directions) < 1e-9, 1e-9, directions)
    enter = np.maximum(np.minimum((-box - pos) / safe, (box - pos) / safe).max(axis=1), 0.)
    leave = np.maximum(np.minimum(np.maximum((-box - pos) / safe, (box - pos) / safe).min(axis=1), np.inf), enter)
    ds = (leave - enter) / steps
    ts = enter[:, None] + ds[:, None] * (np.arange(steps) + .5)
    xyz = pos + directions[:, None, :] * ts[..., None]
    ind = np.clip(((xyz + box) / (2 * box) * grid.shape).astype(int), 0, np.asarray(grid.shape)-1)
    values = grid[ind[..., 0], ind[..., 1], ind[..., 2]].astype(np.float64)
    return np.sum(values, axis=-1) * ds

def fractions(tau, angular_w):
    quantities = {}
    for band in ("galex.fuv", "sdss.g", "jwst.nircam.f200w"):
        spec = SED.bands[band]
        k = spec["k_ext_by_z"][0]
        omega, _ = current.draine_albedo_and_g(spec["effective_wavelength_um"])
        quantities[band] = float(angular_w @ ((1-omega) * -np.expm1(-k * tau)))
    return quantities

def check_orientation():
    axes = np.eye(3)
    dirs, w = angular_samples(32)
    dirs_fine, w_fine = angular_samples(64)
    s0 = scene((.54, .18, .14), tau=2, ext=True)
    sigma = s0.scale[0]
    kappa = s0.tau_v0[0] / (math.sqrt(2*math.pi) * sigma[2])
    report = []
    for rot in (0., 45., 90.):
        rotation = Rotation.from_euler("y", rot, degrees=True)
        cloud = replace(s0, quat=np.asarray([rotation.as_quat()]))
        old_t0 = perf_counter()
        old, *old_step = current.build_3d_dust_extinction_grid(cloud)
        old_ms = (perf_counter() - old_t0) * 1000
        builds = [dict(label="old_default", samples=44, grid=old, step=old_step, build_ms=old_ms)]
        for shape, steps in (((80, 80, 48), 44), ((160, 160, 96), 176)):
            start = perf_counter()
            grid, step = candidate_grid(cloud, shape)
            builds.append(dict(label=f"rotated_{shape[0]}", samples=steps, grid=grid, step=step, build_ms=(perf_counter()-start)*1000))
        truth_axes = gaussian_ray_optical_depth(np.zeros(3), axes, np.zeros(3), sigma, rotation.as_matrix(), kappa)
        item = dict(angle_y_deg=rot, exact_half_chord_tau_v=truth_axes.tolist(), variants=[])
        origin = np.array([.65, .05, 0.])
        analytic = gaussian_ray_optical_depth(origin, dirs, np.zeros(3), sigma, rotation.as_matrix(), kappa)
        analytic_fine = gaussian_ray_optical_depth(origin, dirs_fine, np.zeros(3), sigma, rotation.as_matrix(), kappa)
        item["exact_heat_fraction_off_axis"] = fractions(analytic_fine, w_fine)
        item["exact_heat_fraction_off_axis_32mu"] = fractions(analytic, w)
        for case in builds:
            g = case.pop("grid")
            ds = case.pop("step")
            steps = case.pop("samples")
            test_start = perf_counter()
            tau = sliced_rays(g, origin, dirs, steps)
            rays_ms = 1000 * (perf_counter() - test_start)
            # Basic consistency with live integrator without relying on it as ground truth.
            np.testing.assert_allclose(tau[:8], central_rays(g, origin, dirs[:8], steps), rtol=3e-7, atol=1e-12)
            item["variants"].append(case | dict(integrated_opacity=float(g.sum(dtype=np.float64) * np.prod(ds)),
                half_chord_tau_v=central_rays(g, np.zeros(3), axes, steps).tolist(), rays_ms=rays_ms,
                heat_fraction_off_axis=fractions(tau, w)))
        report.append(item)
    return dict(exact_integrated_opacity=2 * math.pi * sigma[0] * sigma[1] * s0.tau_v0[0], ray_count=len(dirs), rotations=report)

if __name__ == "__main__":
    print(json.dumps(dict(emission=check_emission(), orientation=check_orientation()), indent=2))
