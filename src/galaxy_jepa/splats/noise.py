"""Float32 ``pcg4d``-backed 2D/3D smoothstep value noise matching TS/WGSL ``noise``."""

from __future__ import annotations

import numpy as np

from galaxy_jepa.splats.structs import STREAM_PHOTO_NOISE

NOISE_SALT_FLOCC: int = 1
NOISE_SALT_PATCHY: int = 2
NOISE_SALT_RING: int = 4
NOISE_SALT_DUST_3D: int = 16


def _corner_2d_vec(ix: np.ndarray, iy: np.ndarray, seed: int, salt: int) -> np.ndarray:
    a = ix.astype(np.uint32)
    b = iy.astype(np.uint32)
    c = np.full_like(a, np.uint32(seed & 0xFFFFFFFF))
    d = np.full_like(a, np.uint32((STREAM_PHOTO_NOISE | ((salt & 0xFF) << 8)) & 0xFFFFFFFF))
    with np.errstate(over="ignore"):
        x = a * np.uint32(1664525) + np.uint32(1013904223)
        y = b * np.uint32(1664525) + np.uint32(1013904223)
        z = c * np.uint32(1664525) + np.uint32(1013904223)
        w = d * np.uint32(1664525) + np.uint32(1013904223)
        x = x + y * w
        y = y + z * x
        z = z + x * y
        w = w + y * z
        x = x ^ (x >> np.uint32(16))
        y = y ^ (y >> np.uint32(16))
        z = z ^ (z >> np.uint32(16))
        w = w ^ (w >> np.uint32(16))
        x = x + y * w
    return (x >> np.uint32(8)).astype(np.float32) * np.float32(1.0 / 16777216.0)


def vnoise2d(x_in: np.ndarray, y_in: np.ndarray, seed: int, salt: int) -> np.ndarray:
    """Vectorised float32 2D smoothstep value noise in ``[0, 1)``."""
    x = np.asarray(x_in, dtype=np.float32)
    y = np.asarray(y_in, dtype=np.float32)
    xi = np.floor(x)
    yi = np.floor(y)
    xf = (x - xi).astype(np.float32)
    yf = (y - yi).astype(np.float32)
    u = (xf * xf * (np.float32(3.0) - np.float32(2.0) * xf)).astype(np.float32)
    v = (yf * yf * (np.float32(3.0) - np.float32(2.0) * yf)).astype(np.float32)

    ix = xi.astype(np.int32)
    iy = yi.astype(np.int32)
    a = _corner_2d_vec(ix, iy, seed, salt)
    b = _corner_2d_vec(ix + 1, iy, seed, salt)
    c = _corner_2d_vec(ix, iy + 1, seed, salt)
    d = _corner_2d_vec(ix + 1, iy + 1, seed, salt)

    ab = a + (b - a) * u
    cd = c + (d - c) * u
    return (ab + (cd - ab) * v).astype(np.float32)


def _corner_3d_vec(
    ix: np.ndarray,
    iy: np.ndarray,
    iz: np.ndarray,
    seed: int,
    salt: int,
) -> np.ndarray:
    a = ix.astype(np.uint32)
    b = iy.astype(np.uint32)
    c = iz.astype(np.uint32)
    d = np.full_like(
        a,
        np.uint32(((seed & 0xFFFF) << 16) | ((salt & 0xFF) << 8) | STREAM_PHOTO_NOISE),
    )
    with np.errstate(over="ignore"):
        x = a * np.uint32(1664525) + np.uint32(1013904223)
        y = b * np.uint32(1664525) + np.uint32(1013904223)
        z = c * np.uint32(1664525) + np.uint32(1013904223)
        w = d * np.uint32(1664525) + np.uint32(1013904223)
        x = x + y * w
        y = y + z * x
        z = z + x * y
        w = w + y * z
        x = x ^ (x >> np.uint32(16))
        y = y ^ (y >> np.uint32(16))
        z = z ^ (z >> np.uint32(16))
        w = w ^ (w >> np.uint32(16))
        x = x + y * w
    return (x >> np.uint32(8)).astype(np.float32) * np.float32(1.0 / 16777216.0)


def vnoise3d(
    x_in: np.ndarray,
    y_in: np.ndarray,
    z_in: np.ndarray,
    seed: int,
    salt: int,
) -> np.ndarray:
    """Vectorised float32 3D smoothstep value noise in ``[0, 1)``."""
    x = np.asarray(x_in, dtype=np.float32)
    y = np.asarray(y_in, dtype=np.float32)
    z = np.asarray(z_in, dtype=np.float32)
    xi = np.floor(x)
    yi = np.floor(y)
    zi = np.floor(z)
    xf = (x - xi).astype(np.float32)
    yf = (y - yi).astype(np.float32)
    zf = (z - zi).astype(np.float32)
    u = (xf * xf * (np.float32(3.0) - np.float32(2.0) * xf)).astype(np.float32)
    v = (yf * yf * (np.float32(3.0) - np.float32(2.0) * yf)).astype(np.float32)
    w = (zf * zf * (np.float32(3.0) - np.float32(2.0) * zf)).astype(np.float32)

    ix = xi.astype(np.int32)
    iy = yi.astype(np.int32)
    iz = zi.astype(np.int32)

    c000 = _corner_3d_vec(ix, iy, iz, seed, salt)
    c100 = _corner_3d_vec(ix + 1, iy, iz, seed, salt)
    c010 = _corner_3d_vec(ix, iy + 1, iz, seed, salt)
    c110 = _corner_3d_vec(ix + 1, iy + 1, iz, seed, salt)
    c001 = _corner_3d_vec(ix, iy, iz + 1, seed, salt)
    c101 = _corner_3d_vec(ix + 1, iy, iz + 1, seed, salt)
    c011 = _corner_3d_vec(ix, iy + 1, iz + 1, seed, salt)
    c111 = _corner_3d_vec(ix + 1, iy + 1, iz + 1, seed, salt)

    x00 = c000 + (c100 - c000) * u
    x10 = c010 + (c110 - c010) * u
    x01 = c001 + (c101 - c001) * u
    x11 = c011 + (c111 - c011) * u

    y0 = x00 + (x10 - x00) * v
    y1 = x01 + (x11 - x01) * v
    return (y0 + (y1 - y0) * w).astype(np.float32)


def fbm3d(
    x_in: np.ndarray,
    y_in: np.ndarray,
    z_in: np.ndarray,
    seed: int,
    salt: int = NOISE_SALT_DUST_3D,
    octaves: int = 3,
) -> np.ndarray:
    """3-octave float32 3D FBM returning values centred around ~0.5 in ``[0, 1]``."""
    x = np.asarray(x_in, dtype=np.float32)
    y = np.asarray(y_in, dtype=np.float32)
    z = np.asarray(z_in, dtype=np.float32)
    acc = np.zeros_like(x, dtype=np.float32)
    amp = np.float32(0.5714286)  # 4/7 so 4/7 + 2/7 + 1/7 = 1.0 for 3 octaves
    freq = np.float32(1.0)
    norm = np.float32(0.0)
    for o in range(octaves):
        acc = (acc + amp * vnoise3d(x * freq, y * freq, z * freq, seed, salt + o)).astype(
            np.float32
        )
        norm = np.float32(norm + amp)
        amp = np.float32(amp * np.float32(0.5))
        freq = np.float32(freq * np.float32(2.03))
    return (acc / np.maximum(norm, np.float32(1e-6))).astype(np.float32)
