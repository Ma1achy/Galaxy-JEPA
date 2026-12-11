"""Test view-independent Gaussian surrogates for the EXP-0125 positive H II field."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.stats import qmc

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("reference", type=Path)
parser.add_argument("texture", type=Path)
parser.add_argument("--power", type=int, default=19)
parser.add_argument("--reference-power", type=int, default=20)
parser.add_argument("--images", type=Path)
args = parser.parse_args()
sys.path.insert(0, str(args.reference.resolve()))
from quadrature import R_MAX, orbit_axes, sampled_shape, source_witnesses

BINS = 32
HALF_WIDTH = 4.8
EDGES = np.linspace(-HALF_WIDTH, HALF_WIDTH, BINS + 1)
PIXEL = EDGES[1] - EDGES[0]
DIRECTIONS = [[0, 0, 1], [1, 0, 0], [1, 1, 1], [1, -2, 1]]
SCALES = (5.0, 8.5)


def sample_ball(power, seed):
    samples = qmc.Sobol(3, scramble=True, seed=seed).random_base2(power)
    radius = R_MAX * np.cbrt(samples[:, 0])
    elevation = 2 * samples[:, 1] - 1
    azimuth = 2 * np.pi * samples[:, 2]
    flat_radius = radius * np.sqrt(1 - elevation**2)
    return np.column_stack((flat_radius * np.cos(azimuth),
                            flat_radius * np.sin(azimuth), radius * elevation))


def positive_weights(table, points, phase, scale):
    _, shape, _ = sampled_shape(table, points, phase, scale)
    gauss = np.exp(-0.5 * np.einsum("ij,ij->i", points, points))
    weights = gauss[:, None] * shape
    assert np.all(weights >= 0)
    return weights / weights.sum(axis=0)


def moments(points, weights):
    mass = float(weights.sum())
    mean = (points.T @ weights) / mass
    centered = (points - mean) * np.sqrt(weights[:, None] / mass)
    covariance = centered.T @ centered
    assert np.linalg.eigvalsh(covariance)[0] > 0
    return mass, mean, covariance


def candidate_components(points, weights):
    single = moments(points, weights)
    axis = np.linalg.eigh(single[2])[1][:, -1]
    coordinate = points @ axis
    order = np.argsort(coordinate, kind="stable")
    divide = np.searchsorted(np.cumsum(weights[order]), 0.5 * single[0])
    bounds = coordinate[order[divide]]
    lower = coordinate <= bounds
    double = [moments(points[selection], weights[selection]) for selection in (lower, ~lower)]
    mass, mean, covariance = single
    np.testing.assert_allclose(sum(c[0] for c in double), mass, atol=2e-14, rtol=0)
    np.testing.assert_allclose(sum(w*m for w,m,_ in double)/mass, mean, atol=2e-14, rtol=0)
    identity = sum(w*(c+np.outer(m-mean,m-mean)) for w,m,c in double)/mass
    np.testing.assert_allclose(identity, covariance, atol=2e-14, rtol=0)
    return [(1.0, np.zeros(3), np.eye(3))], [single], double


def reference_map(points, weights, basis):
    projected = points @ basis.T
    return np.histogram2d(projected[:, 1], projected[:, 0],
                          bins=[EDGES, EDGES], weights=weights)[0]


def gaussian_map(components, basis, quadrature_order=5):
    nodes, weights = np.polynomial.legendre.leggauss(quadrature_order)
    centers = (EDGES[:-1] + EDGES[1:]) / 2
    samples = centers[:, None] + 0.5 * PIXEL * nodes
    yy, xx = np.meshgrid(samples.ravel(), samples.ravel(), indexing="ij")
    metric = np.stack((xx, yy), axis=-1)
    image = np.zeros((BINS, BINS))
    for mass, mean, covariance in components:
        projected = basis @ covariance @ basis.T
        delta = metric - basis @ mean
        exponent = np.einsum("...i,ij,...j->...", delta, np.linalg.inv(projected), delta)
        density = mass * np.exp(-0.5 * exponent) / (2 * np.pi * np.sqrt(np.linalg.det(projected)))
        subpixels = density.reshape(BINS, quadrature_order, BINS, quadrature_order)
        image += (0.5 * PIXEL)**2 * np.einsum("iajb,a,b->ij", subpixels, weights, weights)
    return image


def compare(candidate, reference):
    discrepancy = candidate - reference
    return {
        "aperture_residual": float(discrepancy.sum()),
        "l1": float(np.abs(discrepancy).sum()),
        "sigma_one_pixel_l1": float(np.abs(gaussian_filter(discrepancy, 1.0, mode="constant")).sum()),
        "outside_reference_support": float(candidate[reference == 0].sum()),
    }


texture = np.load(args.texture)
texture_sha = hashlib.sha256(texture.tobytes()).hexdigest()
assert texture_sha == json.loads((args.reference / "report.json").read_text())["cpu_bake_sha256"]
samples = [sample_ball(args.power, 21031)]
samples += [sample_ball(args.reference_power, seed) for seed in (21032, 21033)]
rows = []
plots = {}
for root in source_witnesses():
    for scale in SCALES:
        weights = [positive_weights(texture, pts, root["phase_xyz"], scale) for pts in samples]
        for band in range(2):
            alternatives = candidate_components(samples[0], weights[0][:, band])
            for vi, direction in enumerate(DIRECTIONS):
                basis = np.stack(orbit_axes(direction)[:2])
                a = reference_map(samples[1], weights[1][:, band], basis)
                b = reference_map(samples[2], weights[2][:, band], basis)
                average = (a + b) * 0.5
                maps = [gaussian_map(group, basis) for group in alternatives]
                np.testing.assert_allclose(maps[2], gaussian_map(alternatives[2], basis, 8), rtol=0, atol=1e-10)
                row = {"seed": root["galaxy_seed"], "slot": root["slot"], "scale": scale,
                       "band": ["F657N", "F814W"][band], "direction": direction,
                       "ref_split": compare(a, b),
                       **{name: compare(image, average) for name,image in zip(("flat", "single", "split"), maps)}}
                rows.append(row)
                if root["galaxy_seed"] == 628 and scale == 8.5 and band == 0:
                    plots[str(vi)] = np.stack((average, *maps))
if args.images is not None:
    np.savez_compressed(args.images, **plots)
print(json.dumps({"fit_reference_seeds": [21031,21032,21033], "fit_power": args.power, "reference_power_per_scramble": args.reference_power,
                  "pixel_local_units": PIXEL, "aperture_half_width": HALF_WIDTH,
                  "texture_raw_sha256": texture_sha,
                  "reference_profile": "EXP-0125 nonnegative F657N/F814W, no absorption",
                  "reference_split_raw_gate": 0.05, "surrogate_raw_l1_screen": 0.10,
                  "cases": rows}, indent=2))
