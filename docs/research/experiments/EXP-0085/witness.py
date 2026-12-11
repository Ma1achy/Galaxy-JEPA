"""Private source-owned regional gas/dust fixture for EXP-0085."""
from dataclasses import dataclass
from pathlib import Path
import argparse
import json
import math

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial.transform import Rotation
from tools.realism_loop.ionizing_photon_reference import trace_ionizing_photons


@dataclass(frozen=True)
class Donor:
    source_id: str
    xyz: tuple
    log_age_yr: float
    log_z_solar: float
    lr_solar: float


@dataclass(frozen=True)
class Birth:
    owner: str
    gas: float
    dust: float


@dataclass(frozen=True)
class Box:
    lo: tuple
    hi: tuple


@dataclass(frozen=True)
class Region:
    name: str
    box: Box
    exclusion: Box | None
    gas_per_kpc: float
    dust_per_kpc: float


DONORS = (
    Donor("young-west", (-.33, -.18, .005), 6.42, -.15, 2.2e6),
    Donor("young-east", (.44, .19, .02), 6.72, -.35, 4.6e6),
    Donor("mature-north", (-.21, .56, .08), 8.35, .0, 1.25e7),
)
BIRTHS = (Birth("young-west", .63, .12), Birth("young-east", .46, .10), Birth("mature-north", 0., .015))
VOLUME = Box((-1.5, -1.3, -.75), (1.5, 1.3, .75))
HOLE = Box((-.43, -.29, -.75), (-.22, -.07, .75))
REGIONS = (
    Region("warm-disc", Box((-1.5, -1.3, -.093), (1.5, 1.3, .093)), HOLE, 1.1, .60),
    Region("west-wall", Box((-.57, -.42, -.20), (-.1, .09, .24)), HOLE, 2.4, .73),
    Region("east-cloud", Box((.34, .06, -.18), (.68, .44, .19)), None, 2.1, .45),
    Region("north-filament", Box((-.59, .32, -.078), (.53, .62, .14)), None, 1.7, .38),
    Region("high-layer", Box((-.58, -.6, .24), (.93, .84, .43)), None, .69, .11),
)


def directions(count, variant):
    seq = np.arange(count) + 0.5
    z = 1 - 2 * seq / count
    rho = np.sqrt(1-z*z)
    angle = seq * (np.pi * (3 - np.sqrt(5)))
    points = np.column_stack((rho*np.cos(angle), rho*np.sin(angle), z))
    rotations = [(0., 0., 0.), (.65, 1.21, .34), (-.88, .46, .88)]
    return Rotation.from_euler("xyz", rotations[variant]).apply(points)


def ray_box(origin, direction, box):
    """Return exact intersection [entry, exit] for each positive-coordinate ray."""
    lo0, hi0 = np.asarray(box.lo), np.asarray(box.hi)
    origin = np.asarray(origin)
    with np.errstate(divide="ignore", invalid="ignore"):
        t0 = (lo0 - origin) / direction
        t1 = (hi0 - origin) / direction
    lo = np.minimum(t0, t1)
    hi = np.maximum(t0, t1)
    parallel_inside = (origin >= lo0) & (origin <= hi0)
    lo = np.where(direction == 0, np.where(parallel_inside, -np.inf, np.inf), lo)
    hi = np.where(direction == 0, np.where(parallel_inside, np.inf, -np.inf), hi)
    near = np.maximum(lo.max(axis=1), 0)
    far = hi.min(axis=1)
    valid = far > near
    return np.where(valid, near, 0), np.where(valid, far, 0)


def intersect(a, b):
    lo, hi = np.maximum(a[0], b[0]), np.minimum(a[1], b[1])
    valid = hi > lo
    return np.where(valid, lo, 0), np.where(valid, hi, 0)


def measure_interval(edges, interval):
    return np.maximum(np.minimum(edges[:, 1:], interval[1][:, None])
                      - np.maximum(edges[:, :-1], interval[0][:, None]), 0)


def depth_arrays(source, rays, holes, radial):
    domain = ray_box(source, rays, VOLUME)
    assert np.all(domain[0] == 0)
    intervals = [intersect(domain, ray_box(source, rays, region.box)) for region in REGIONS]
    holes_in_regions = [
        intersect(interval, ray_box(source, rays, region.exclusion))
        if holes and region.exclusion is not None else (interval[0] * 0, interval[1] * 0)
        for region, interval in zip(REGIONS, intervals)
    ]
    if radial is None:
        edges = np.sort(np.column_stack([*domain,
            *(edge for interval in intervals + holes_in_regions for edge in interval)]), axis=1)
    else:
        edges = domain[1][:, None] * np.linspace(0, 1, radial + 1)[None, :]
    spans = [np.maximum(measure_interval(edges, outer) - measure_interval(edges, hole), 0)
             for outer, hole in zip(intervals, holes_in_regions)]
    gas = [region.gas_per_kpc * span for region, span in zip(REGIONS, spans)]
    dust = sum(region.dust_per_kpc * span for region, span in zip(REGIONS, spans))
    return gas, dust


def allocate(scene_q, birth, rays, positions=None, holes=True, radial=None):
    if positions is None:
        positions = next(d.xyz for d in DONORS if d.source_id == birth.owner)
    region_gas, dust = depth_arrays(positions, rays, holes, radial)
    gas = sum(region_gas)
    budget = trace_ionizing_photons(scene_q, np.full(len(rays), 1/len(rays)), gas, dust,
                                   birth_gas_fraction=birth.gas, birth_dust_fraction=birth.dust)
    accepted = {
        region.name: float(np.sum(budget.diffuse_gas * np.divide(depth, gas,
            out=np.zeros_like(gas), where=gas > 0)))
        for region, depth in zip(REGIONS, region_gas)
    }
    term = dict(compact_gas=budget.birth_gas, compact_dust=budget.birth_dust,
                diffuse_dust=float(np.sum(budget.diffuse_dust)), escaped=float(np.sum(budget.escaped)),
                **accepted)
    assert min(term.values()) >= 0
    closure = math.fsum(term.values()) / scene_q - 1
    assert abs(closure) < 5e-15
    return {key: value / scene_q for key, value in term.items()}, closure


def connect(donors, births):
    roots = {donor.source_id: donor for donor in donors}
    compact = {birth.owner: birth for birth in births}
    if len(roots) != len(donors) or len(compact) != len(births) or roots.keys() != compact.keys():
        raise ValueError("Birth table must join exactly one record to every explicit donor")
    return [(donor, compact[name]) for name, donor in sorted(roots.items())]


def q_table(path):
    j = json.loads(path.read_text())
    axes = j["native_axes"]
    evaluate = RegularGridInterpolator(
        (axes["log10_z_solar"], axes["log10_age_yr"]), np.log10(j["native_Q_H_per_s_per_lsun_r"])
    )
    return {source.source_id: source.lr_solar * 10**float(evaluate(
                [(source.log_z_solar, source.log_age_yr)]).item()) for source in DONORS}


def evaluate(q, rays, donors=DONORS, births=BIRTHS, holes=True, radial=None):
    term_by_source = {}
    fractions = {}
    residuals = {}
    for d, b in connect(donors, births):
        f, delta = allocate(q[d.source_id], b, rays, d.xyz, holes, radial)
        fractions[d.source_id] = f
        residuals[d.source_id] = delta
        term_by_source[d.source_id] = {k: v*q[d.source_id] for k, v in f.items()}
    total_q = math.fsum(q.values())
    total = {k: math.fsum(values[k] for values in term_by_source.values())
             for k in next(iter(term_by_source.values()))}
    full_closure = math.fsum(total.values()) / total_q - 1
    assert abs(full_closure) < 5e-15
    return dict(by_source_fraction=fractions, by_source_rate=term_by_source,
                scene_fraction={k: v/total_q for k, v in total.items()}, total_q=total_q,
                max_source_closure=max(abs(v) for v in residuals.values()), scene_closure=full_closure)


def analytic_shell():
    # A source at the centre of a uniform spherical shell. Two empty polar
    # caps of |cos(theta)| >= .625 give an exact 3/8 clear solid angle.
    dirs = directions(256, 0)
    clear = np.abs(dirs[:,2]) >= .625
    assert np.count_nonzero(clear) == 96
    full_tau = 1.75
    outside = .30
    absorbed = outside*.625*(-math.expm1(-full_tau))
    expected = dict(birth_gas=.55, birth_dust=.15, gas=.8*absorbed,
                    dust=.2*absorbed, escaped=outside*(.375+.625*math.exp(-full_tau)))
    observed = []
    for segment in [1, 3, 19]:
        tau = np.tile(np.where(clear, 0., full_tau/segment)[:,None], (1, segment))
        b = trace_ionizing_photons(1., np.full(256, 1/256), .8*tau, .2*tau,
                                  birth_gas_fraction=.55, birth_dust_fraction=.15)
        actual = dict(birth_gas=b.birth_gas, birth_dust=b.birth_dust,
                      gas=b.diffuse_gas.sum(), dust=b.diffuse_dust.sum(), escaped=b.escaped.sum())
        delta = max(abs(actual[k]-v) for k, v in expected.items())
        assert delta < 5e-16
        observed.append(dict(segment=segment, max_error=delta))
    return dict(expected=expected, observed=observed)


def ray_geometry_control():
    box = Box((-1., -1., -1.), (1., 1., 1.))
    directions = np.array([[1., 0., 0.], [-1., 0., 0.], [0., 0., 1.]])
    near, far = ray_box((-2., 0., 0.), directions, box)
    np.testing.assert_array_equal(near, [1., 0., 0.])
    np.testing.assert_array_equal(far, [3., 0., 0.])
    source = DONORS[0].xyz
    up = directions[-1:]
    arrays = {}
    for open_hole in [True, False]:
        gas, dust = depth_arrays(source, up, open_hole, None)
        arrays[open_hole] = [float(x.sum()) for x in [*gas, dust]]
    # At the west source's exact vertical ray, only local slab + western
    # wall are removed. The high layer remains on the ray in both variants.
    expected_open = [0., 0., 0., 0., .69 * (.43 - .24), .11 * (.43 - .24)]
    expected_closed = [1.1 * (.093 - .005), 2.4 * (.24 - .005), 0., 0., expected_open[-2],
                       .60 * (.093 - .005) + .73 * (.24 - .005) + expected_open[-1]]
    np.testing.assert_allclose(arrays[True], expected_open, rtol=0, atol=1e-15)
    np.testing.assert_allclose(arrays[False], expected_closed, rtol=0, atol=1e-15)
    return {"open_depths": arrays[True], "closed_depths": arrays[False]}


def maxdiff(a, b):
    return max(abs(a[k]-b[k]) for k in a)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ssp", type=Path, default=Path("exp0075.json"))
    args = parser.parse_args()
    q = q_table(args.ssp)
    rays = directions(6144, 0)
    best = evaluate(q, rays)
    assert best == evaluate(q, rays, donors=DONORS[::-1], births=BIRTHS[::-1])
    try:
        connect(DONORS, BIRTHS + (BIRTHS[0],))
    except ValueError:
        identity_control = True
    else:
        raise AssertionError("duplicated birth owner was accepted")
    plugged = evaluate(q, rays, holes=False)
    assert best["scene_fraction"]["escaped"] > plugged["scene_fraction"]["escaped"]
    assert best["scene_fraction"]["west-wall"] < plugged["scene_fraction"]["west-wall"]
    radial = []
    for n in [8, 16, 32, 64, 128]:
        probe = evaluate(q, rays, radial=n)
        radial.append(dict(segments=n, scene_max_abs_error=maxdiff(probe["scene_fraction"], best["scene_fraction"]),
                           largest_source_max_abs_error=max(maxdiff(val, best["by_source_fraction"][key])
                               for key, val in probe["by_source_fraction"].items())))
    angular = []
    reference = evaluate(q, directions(24576, 0))
    for n in [96, 384, 1536, 6144, 24576]:
        for orientation in range(3):
            probe = evaluate(q, directions(n, orientation))
            angular.append(dict(directions=n, orientation=orientation,
                scene_max_abs_error=maxdiff(probe["scene_fraction"], reference["scene_fraction"]),
                largest_source_max_abs_error=max(maxdiff(val, reference["by_source_fraction"][key])
                    for key, val in probe["by_source_fraction"].items())))
    print(json.dumps(dict(shell=analytic_shell(), geometry=ray_geometry_control(), duplicate_rejected=identity_control, rates=q,
        open_holes=best, plugged_holes=plugged, angular=angular, radial=radial), indent=2))


if __name__ == "__main__":
    main()
