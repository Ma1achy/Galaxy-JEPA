"""CPU emulation of the production rgba8unorm turbulence baker and regular H II branch."""
import numpy as np

RESOLUTION = 128


def mix(a, b, w):
    return a * (1.0 - w) + b * w


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def noise(points, period, salt):
    lattice = np.floor(points).astype(np.int32)
    f = points - lattice.astype(np.float32)
    w = f * f * (3.0 - 2.0 * f)

    def hash_corner(dx, dy, dz):
        x = ((lattice[:, 0] + dx) % period).astype(np.uint32)
        y = ((lattice[:, 1] + dy) % period).astype(np.uint32)
        z = ((lattice[:, 2] + dz) % period).astype(np.uint32)
        h = x * 374761393 + y * 668265263 + z * 2246822519 + np.uint32((salt * 3266489917) & 0xffffffff)
        h = (h ^ (h >> 15)) * 2246822519
        h = (h ^ (h >> 13)) * 3266489917
        h ^= h >> 16
        return (h >> 8).astype(np.float32) / 16777216.0

    def slice_xy(z):
        return mix(mix(hash_corner(0, 0, z), hash_corner(1, 0, z), w[:, 0]),
                   mix(hash_corner(0, 1, z), hash_corner(1, 1, z), w[:, 0]), w[:, 1])

    return mix(slice_xy(0), slice_xy(1), w[:, 2])


def curl(uvw, period, base_salt):
    p = uvw * np.float32(period)
    eps = np.eye(3, dtype=np.float32) * 0.20
    sx, sy, sz = (base_salt ^ v for v in (0x9e3779b9, 0x85ebca6b, 0xc2b2ae35))

    def diff(axis, salt):
        return noise(p + eps[axis], period, salt) - noise(p - eps[axis], period, salt)

    return np.stack((diff(1, sz) - diff(2, sy), diff(2, sx) - diff(0, sz),
                     diff(0, sy) - diff(1, sx)), axis=-1) / 0.40


def bake():
    uv = (np.arange(RESOLUTION, dtype=np.float32) + 0.5) / RESOLUTION
    xx, yy = np.meshgrid(uv, uv, indexing="ij")
    table = np.empty((RESOLUTION, RESOLUTION, RESOLUTION, 4), dtype=np.uint8)

    def ridge(n):
        return 1.0 - np.abs(2.0 * n - 1.0)

    def dust(x, c, periods, warp_scales, salts):
        ridges = [(ridge(noise(x * p + c * w, p, h)) - 0.768) * 6.85
                  for p, w, h in zip(periods, warp_scales, salts)]
        return 0.5 + 0.16 * 0.84 * (ridges[0] + 0.56 * ridges[1] + 0.31 * ridges[2])

    for k, z in enumerate(uv):
        x = np.stack((xx, yy, np.full_like(xx, z)), axis=-1).reshape(-1, 3)
        cm, cf = curl(x, 4, 0x13579bdf) * 0.42, curl(x, 8, 0x2468ace0) * 0.34
        r = dust(x, cm, (4, 8, 16), (1.0, 1.75, 2.6), (0x9e3779b9, 0x517cc1b7, 0x27d4eb2d))
        g = dust(x, cf, (8, 16, 32), (1.0, 1.70, 2.4), (0x85ebca6b, 0xc2b2ae35, 0x165667b1))
        billow = (0.54 * ridge(noise(x * 4.0 + cm * 0.65, 4, 0x3c6ef372))
                  + 0.30 * ridge(noise(x * 8.0 + cf * 0.85, 8, 0xa54ff53a))
                  + 0.16 * ridge(noise(x * 16.0 + cf * 1.35, 16, 0x5be0cd19)))
        b = (billow - 0.38) * 1.75
        a = 0.5 + (0.58 * (noise(x * 4.0, 4, 0x6a09e667) - 0.5)
                   + 0.28 * (noise(x * 8.0, 8, 0xbb67ae85) - 0.5)
                   + 0.14 * (noise(x * 16.0, 16, 0x1f83d9ab) - 0.5)) * 1.45
        table[:, :, k] = np.rint(np.clip(np.stack((r, g, b, a), axis=-1), 0.0, 1.0)
                                * 255.0).astype(np.uint8).reshape(RESOLUTION, RESOLUTION, 4)
    return table


def texture_sample(table, u):
    texel = u * RESOLUTION - 0.5
    k = np.floor(texel).astype(np.int64)
    w = (texel - k).astype(np.float32)
    x, y, z = k.T % RESOLUTION
    x1, y1, z1 = (x + 1) % RESOLUTION, (y + 1) % RESOLUTION, (z + 1) % RESOLUTION

    def xy(a):
        return mix(mix(table[x, y, a].astype(np.float32), table[x1, y, a].astype(np.float32), w[:, 0, None]),
                   mix(table[x, y1, a].astype(np.float32), table[x1, y1, a].astype(np.float32), w[:, 0, None]),
                   w[:, 1, None])

    return mix(xy(z), xy(z1), w[:, 2, None]) / 255.0


def phase(seed):
    h = int(seed)
    values = []
    for salt in (0x9e3779b9, 0x85ebca6b, 0xc2b2ae35):
        h = ((h ^ salt) * 1664525 + 1013904223) & 0xffffffff
        h ^= h >> 16
        values.append(h >> 8)
    return np.array(values, dtype=np.float32) * np.float32(6.28318530718 / 16777216) - np.float32(3.14159265)


def shell(table, at, phase_xyz, detail, log2_diameter):
    """Return the signed emission gain, PDR optical-depth factor and spectral zone."""
    p = np.asarray(at, dtype=np.float32)
    a = np.broadcast_to(np.asarray(log2_diameter, dtype=np.float32), p.shape[0])
    if not 1e-4 < detail <= 1.6:
        raise ValueError("Only ordinary textured H II is modeled")
    ph_uv = phase_xyz * 0.318309886
    res = smooth(3.8, 6.0, a)
    tap0 = texture_sample(table, p * 0.44 + ph_uv)
    tap1 = texture_sample(table, p * 1.12 + np.array([0.37, 0.61, 0.19], dtype=np.float32) - ph_uv * 1.71)
    warp = (np.stack((tap0[:, 0], tap0[:, 1], tap1[:, 0]), axis=-1) - 0.5) * 1.45
    warp += (np.stack((tap1[:, 1], tap0[:, 3], tap1[:, 3]), axis=-1) - 0.5) * 0.68
    u = p + warp * (0.44 + 0.38 * res[:, None])
    az, el = phase_xyz[0], phase_xyz[1] * np.float32(0.30)
    n = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], dtype=np.float32)
    n_perp = np.array([-n[1], n[0], 0.14], dtype=np.float32)
    wall = (u * n).sum(axis=-1)
    wall_arc = smooth(-0.20, 0.52, wall + 0.42 * (tap0[:, 3] - 0.5))
    ridge = wall_arc * np.exp(-((wall - 0.50) ** 2) / (2 * 0.21**2))
    core_delta = u - (0.18 * n + np.stack((tap0[:, 3] - 0.5, tap1[:, 3] - 0.5, np.zeros_like(wall)), axis=-1) * 0.30)
    core = np.exp(-(core_delta**2).sum(axis=-1) / 0.21)
    d1 = u + 0.46 * n - n_perp * 0.28 * np.sin(phase_xyz[2])
    d2 = u + 0.15 * n - n_perp * 0.44 * np.cos(phase_xyz[1])
    cav = 0.56 * np.exp(-(d1**2).sum(axis=-1) / 0.24) + 0.44 * np.exp(-(d2**2).sum(axis=-1) / 0.19)
    perp = (u * n_perp).sum(axis=-1)
    mask = wall_arc * smooth(0.56, 0.84, tap1[:, 2]) * np.exp(-perp**2 / 0.18)
    cap = mask * np.exp(-(wall - 0.26)**2 / (2 * 0.12**2)) * res
    trunk = mask * smooth(0.24, 0.62, wall) * res
    fine = smooth(4.0, 6.6, a)
    parsec = smooth(5.4, 8.0, a)
    interior = smooth(6.6, 9.0, a)
    sig = (0.48 + 0.30 * fine) * min(detail, 1.35)
    turbulent = ((tap0[:, 0] - 0.5) * 0.65 + (tap1[:, 1] - 0.5) * 0.76) * 6.25
    wisp = np.clip(np.exp(sig * turbulent - 0.5 * sig**2), 0.14, 3.4)
    glob = np.zeros_like(wisp)
    f = fine > 1e-3
    if np.any(f):
        tap_f = texture_sample(table, u[f] * 0.92 + ph_uv * 2.13)
        ridge_f = 1.0 - np.abs(2.0 * tap_f[:, 2] - 1.0)
        crease_f = np.clip(np.maximum(ridge_f, 0.04)**1.35 * 1.72, 0.22, 2.75)
        wisp[f] *= mix(1.0, crease_f, 0.58 * fine[f])
        m = parsec[f] > 1e-3
        if np.any(m):
            idx = np.where(f)[0][m]
            tap_m = texture_sample(table, u[idx] * 1.85 + ph_uv * 3.41 + tap_f[m, 3, None] * 0.14)
            ridge_m = 1.0 - np.abs(2.0 * tap_m[:, 1] - 1.0)
            crease_m = np.clip(np.maximum(ridge_m, 0.05)**1.45 * 1.82, 0.24, 2.95)
            wisp[idx] *= mix(1.0, crease_m, 0.42 * parsec[idx])
            glob[idx] = smooth(0.56, 0.84, tap_m[:, 0]) * (0.38 + 0.62 * ridge_f[m]) * interior[idx]
    structure = np.maximum(0.80 + 1.02 * ridge + 0.58 * core + 0.85 * cap - 0.58 * cav, 0.12)
    gain = mix(1.0, mix(1.0, structure, res) * (1.0 + 0.22 * glob) * wisp, min(detail, 1.35))
    opacity = (wall_arc * smooth(0.32, 0.95, wall) * 1.05 + 2.25 * trunk + 4.15 * glob) * np.minimum(wisp, 2.2) * 0.72
    zone = np.clip(0.92 * ridge + 0.85 * cap - 0.76 * (core + 0.45 * cav) + 0.38 * wall, -0.92, 0.95) * res
    return gain, opacity, zone
