"""Size and evaluate conservative per-voxel masks for isolated stellar shells."""
import hashlib
import json
import math
from pathlib import Path
import re
import sys

import numpy as np

shader = Path(sys.argv[1])
config = Path(sys.argv[2])
text = shader.read_text()
seed_list = tuple(dict.fromkeys((json.loads(config.read_text())['runs'][0]['pinned']['params']['seed'], 7, 941)))
call = re.compile(r'eval_stellar_shell_3d\(\s*(eye_3d|eye_mw_fg), dir_unlens, ([0-9.]+), (?:true|false), (?:true|false), [0-9.]+, p_px, px_per_rad, ([0-9.]+), ([0-9.]+), [^\n]+, seed \^ (0x[0-9a-f]+)u')
sites = call.findall(text)
assert len(sites) == 7
assert text.count('let spawn_upper = spawn_prob * 1.000001;') == 1


def pcg3d(a, b, c):
    # The pinned language arithmetic wraps after each unsigned 32-bit operation.
    k, b0 = np.uint32(1664525), np.uint32(1013904223)
    x, y, z = a * k + b0, b * k + b0, c * k + b0
    x = x + y * z
    y = y + z * x
    z = z + x * y
    x ^= x >> np.uint32(16)
    y ^= y >> np.uint32(16)
    z ^= z >> np.uint32(16)
    x = x + y * z
    y = y + z * x
    z = z + x * y
    return x, y, z


def unit(word):
    return (word >> np.uint32(8)).astype(np.float32) * np.float32(2**-24)


def mask_for_site(grid, spawn, salt):
    bound = math.ceil(grid) + 2
    side = 2 * bound + 1
    coord = np.arange(-bound, bound + 1, dtype=np.int32)
    x, y = np.meshgrid(coord, coord, indexing='ij')
    xmix, ymix, zmix = (np.uint32(salt), np.uint32(salt * 0x9e3779b9 & 0xffffffff), np.uint32(salt * 0x85ebca6b & 0xffffffff))
    upper = np.nextafter(np.float32(spawn) * np.float32(1.000001), np.float32(np.inf))
    seeded = np.zeros((side, side, side), dtype=np.bool_)
    narrower = np.zeros_like(seeded)
    wide = .002
    # The diagnostic expansion is 0.002 grid units. Runtime retention would
    # require a separately justified WGSL error bound or a GPU-generated mask.
    for i, zi in enumerate(coord):
        z = np.full_like(x, zi)
        hx, hy, hz = pcg3d(x.view(np.uint32) ^ xmix, y.view(np.uint32) ^ ymix, z.view(np.uint32) ^ zmix)
        seeded[:, :, i] = unit(hx) <= upper
        qx = x.astype(np.float32) + unit(hy)
        qy = y.astype(np.float32) + unit(hz)
        qz = z.astype(np.float32) + unit(hx ^ (hy >> np.uint32(3)))
        qnorm = np.sqrt(qx*qx + qy*qy + qz*qz, dtype=np.float32)
        candidate = (qnorm >= grid-.5) & (qnorm < grid+.5) & (unit(hx) <= upper)
        mask = (qnorm >= grid-.5-wide) & (qnorm <= grid+.5+wide) & seeded[:, :, i]
        assert np.all(~candidate | mask)
        narrower[:, :, i] = mask
    return bound, seeded, narrower


def neighbourhood(grid, bound):
    # Sample shell directions, before camera and depth effects, and keep the
    # maximum 3^3 neighbourhood as a separate occupancy exposure proxy.
    n = 20_000
    z = 1 - 2*(np.arange(n)+0.5)/n
    theta = math.pi * (3 - math.sqrt(5)) * np.arange(n)
    az = np.sqrt(1-z*z)
    dirs = np.column_stack((az*np.cos(theta), az*np.sin(theta), z))
    centre = np.floor(grid * dirs).astype(np.int32) + bound
    offsets = np.array(list(np.ndindex(3,3,3))) - 1
    coords = centre[:, None, :] + offsets[None, :, :]
    return coords.transpose(2, 0, 1)


def pinned_spawn_masks(seed):
    """Keep every possible GPU spawn using an outward-rounded f32 bound."""
    start_word = 0
    for _, _, grid, spawn, modifier in sites:
        salt = seed ^ int(modifier, 16)
        bound, mask, _ = mask_for_site(float(grid), float(spawn), salt)
        side = mask.shape[0]
        packed = np.packbits(mask.reshape(-1), bitorder='little')
        packed = np.pad(packed, (0, (-len(packed)) % 4))
        yield salt, bound, side, start_word, packed.tobytes()
        start_word += len(packed)//4


if __name__ == "__main__":
    rows = []
    for eye, distance, grid, spawn, modifier in sites:
        grid, spawn, modifier = float(grid), float(spawn), int(modifier, 16)
        for seed in seed_list:
            bound, seeded, narrowed = mask_for_site(grid, spawn, seed ^ modifier)
            indexes = tuple(neighbourhood(grid, bound))
            a, b = seeded[indexes], narrowed[indexes]
            rows.append({
                'eye':eye, 'radius':float(distance), 'grid':grid, 'spawn_probability':spawn,
                'seed':seed, 'salt':hex(seed ^ modifier),
                'dense_words': (seeded.size+31)//32,
                'spawn_true_cells':int(seeded.sum()),
                'radial_and_spawn_true_cells':int(narrowed.sum()),
                'mean_spawn_hits_in_27_cells':float(a.sum(axis=1).mean()),
                'mean_radial_and_spawn_hits_in_27_cells':float(b.sum(axis=1).mean()),
                'all_27_rejected_fraction':float(np.mean(~b.any(axis=1))),
            })
    print(json.dumps({'shader_sha256':hashlib.sha256(shader.read_bytes()).hexdigest(),
                      'reference_sha256':hashlib.sha256(config.read_bytes()).hexdigest(),
                      'sampled_sphere_orientations':20000, 'rows':rows},indent=2))
