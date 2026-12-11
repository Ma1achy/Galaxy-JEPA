"""EXP-0271 force-only reciprocal monopole screen."""
import itertools
import json
from collections import defaultdict

import numpy as np

G = 0.0042
EPS2 = 0.025
R_FLAT = 0.85
R_LIMIT = 1.30
CELL = (18 / 28) / 2


def kernel(dx):
    r2 = np.sum(dx * dx, axis=-1)
    u = np.clip((np.sqrt(r2) - R_FLAT) / (R_LIMIT - R_FLAT), 0, 1)
    return G * (1 - u * u * (3 - 2 * u)) / (r2 + EPS2) ** 1.5


def reference(x, m):
    delta = x[None, :, :] - x[:, None, :]
    k = kernel(delta)
    return np.einsum("ij,ijc,j->ic", k, delta, m)


def force_pair_sum(x, m, ia, ib, acc, same):
    d = x[ib][None, :, :] - x[ia][:, None, :]
    allowed = np.sum(d * d, axis=-1) < R_LIMIT ** 2
    if same:
        allowed &= np.triu(np.ones_like(allowed), k=1)
    a, b = np.nonzero(allowed)
    if not len(a):
        return 0
    dv = d[a, b]
    k = kernel(dv)
    base = k[:, None] * dv
    np.add.at(acc, ia[a], base * m[ib[b], None])
    np.add.at(acc, ib[b], -base * m[ia[a], None])
    return len(a)


def candidate(x, m, offset, theta):
    groups = defaultdict(list)
    for i, loc in enumerate(np.floor((x + offset) / CELL).astype(np.int32)):
        groups[tuple(loc)].append(i)
    cells = []
    for key, idx in sorted(groups.items()):
        ix = np.array(idx)
        mt = np.sum(m[ix])
        centre = m[ix] @ x[ix] / mt
        radius = np.max(np.linalg.norm(x[ix] - centre, axis=1))
        cells.append((key, ix, mt, centre, radius))
    acc = np.zeros_like(x)
    direct = 0
    aggregate = 0
    replaced = 0
    for a, b in itertools.combinations_with_replacement(cells, 2):
        ka, ia, ma, ca, ra = a
        kb, ib, mb, cb, rb = b
        d = cb - ca
        sep = np.linalg.norm(d)
        radius = ra + rb
        if sep - radius >= R_LIMIT:
            continue
        if ka != kb and sep + radius <= R_FLAT and radius <= theta * sep and len(ia) * len(ib) > 1:
            k = G / (sep * sep + EPS2) ** 1.5
            acc[ia] += (k * mb) * d
            acc[ib] -= (k * ma) * d
            aggregate += 1
            replaced += len(ia) * len(ib)
        else:
            direct += force_pair_sum(x, m, ia, ib, acc, ka == kb)
    return acc, direct, aggregate, replaced, len(cells)


def scene(name, seed):
    rng = np.random.default_rng(seed)
    n = 180
    x = rng.normal(size=(n, 3))
    if name == "tight-knots":
        x *= [0.018, 0.015, 0.020]
        x[n // 2:, 0] += 0.56
    if name == "wide-tail":
        x *= [0.75, 0.12, 0.075]
        x[:, 1] += 0.18 * np.sin(2.2 * x[:, 0])
    if name == "tilted-bridge":
        x *= [0.26, 0.064, 0.085]
        x[:, 1] += 0.45 * x[:, 0]
        x[n // 2:] += [0.35, 0.13, 0.14]
    if name == "seam-chain":
        x *= [0.016, 0.030, 0.022]
        x[:, 0] += np.linspace(-0.62, 0.62, n)
    m = np.where(np.arange(n) % 3 == 0, 1.0, 0.21)
    return x, m


def measure(name, seed):
    x, m = scene(name, seed)
    rot = np.array([[0.36, -0.8, 0.48], [0.48, 0.60, 0.64], [-0.80, 0.0, 0.60]])
    assert np.allclose(rot.T @ rot, np.eye(3))
    oracle = reference(x, m)
    outputs = []
    for label, pose, rt in (
        ("base", x, np.eye(3)),
        ("translated", x + [0.181, -0.221, 0.27], np.eye(3)),
        ("rotated", x @ rot, rot),
    ):
        acc_ref = reference(pose, m)
        assert np.max(np.abs(acc_ref - oracle @ rt)) < 1e-13
        rms = np.sqrt(np.mean(np.sum(acc_ref ** 2, axis=1)))
        residual_scale = np.linalg.norm(acc_ref, axis=1).clip(0.1 * rms)
        for origin in ([0., 0., 0.], [0.092, 0.071, 0.105], [-0.114, 0.153, 0.021]):
            exact, direct_count, none, _, _ = candidate(pose, m, origin, 0)
            assert none == 0
            assert np.max(np.abs(exact - acc_ref)) < 1e-13
            for theta in (0.18, 0.30):
                a, direct, agg, replaced, cells = candidate(pose, m, origin, theta)
                diff = a - acc_ref
                f = a * m[:, None]
                centroid = m @ pose / np.sum(m)
                torques = np.cross(pose - centroid, f)
                outputs.append({
                    "pose": label, "grid_origin": origin, "theta": theta,
                    "cells": cells, "force_l2": float(np.linalg.norm(diff * m[:, None]) / np.linalg.norm(acc_ref * m[:, None])),
                    "acceleration_l2": float(np.linalg.norm(diff) / np.linalg.norm(acc_ref)),
                    "particle_p95": float(np.quantile(np.linalg.norm(diff, axis=1) / residual_scale, .95)),
                    "force_residual": float(np.linalg.norm(f.sum(axis=0)) / np.linalg.norm(f, axis=1).sum()),
                    "torque_residual": float(np.linalg.norm(torques.sum(axis=0)) / np.linalg.norm(torques, axis=1).sum()),
                    "direct": direct, "aggregates": agg, "replaced": replaced,
                    "kernel_reduction": float(1 - (direct + agg) / direct_count),
                })
                assert direct + replaced == direct_count
    return {"geometry": name, "seed": seed, "outputs": outputs}


if __name__ == "__main__":
    data = [measure(n, s) for n, s in (
        ("tight-knots", 7289), ("wide-tail", 24239), ("tilted-bridge", 32371), ("seam-chain", 57809))]
    print(json.dumps({"experiment":"EXP-0271","geometries":data}, indent=2))
