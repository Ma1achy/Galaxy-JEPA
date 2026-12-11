"""Distributional CPU replay of the pinned periodic RGBA8 turbulence bake."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

RESOLUTION = 128
MASK = (1 << 32) - 1


def periodic_hash(coordinates, period, salt):
    x, y, z = np.remainder(coordinates, period).astype(np.uint32).T
    h = x * np.uint32(374761393) + y * np.uint32(668265263) + z * np.uint32(2246822519)
    h += np.uint32((int(salt) * 3266489917) & MASK)
    h = (h ^ (h >> 15)) * np.uint32(2246822519)
    h = (h ^ (h >> 13)) * np.uint32(3266489917)
    return ((h ^ (h >> 16)) >> 8) / 16777216


def scalar_hash(coordinates, period, salt):
    x, y, z = (int(value) % int(period) for value in coordinates)
    h = (x * 374761393 + y * 668265263 + z * 2246822519 + int(salt) * 3266489917) & MASK
    h = ((h ^ (h >> 15)) * 2246822519) & MASK
    h = ((h ^ (h >> 13)) * 3266489917) & MASK
    return ((h ^ (h >> 16)) >> 8) / 16777216


def interpolate(points, lookup, smooth=False):
    origin = np.floor(points).astype(int)
    fraction = points - origin
    if smooth:
        fraction = fraction * fraction * (3 - 2 * fraction)
    values = []
    for k in range(2):
        for j in range(2):
            for i in range(2):
                values.append(lookup(origin + [i, j, k]))
    weighted = fraction.T
    if values[0].ndim > 1:
        weighted = weighted[..., None]
    x, y, z = weighted
    def mix(a, b, w):
        return a + (b-a)*w
    return mix(mix(mix(*values[:2], x), mix(*values[2:4], x), y),
               mix(mix(*values[4:6], x), mix(*values[6:8], x), y), z)


def noise(points, period, salt, hash_fn=periodic_hash):
    return interpolate(points, lambda cells: hash_fn(cells, period, salt), smooth=True)


def curl(uvw, period, base_salt, hash_fn):
    p = uvw * period
    epsilon = 0.20
    sx, sy, sz = (base_salt ^ key for key in (0x9e3779b9, 0x85ebca6b, 0xc2b2ae35))
    dx, dy, dz = np.eye(3) * epsilon

    def derivative(direction, salt):
        return (noise(p + direction, period, salt, hash_fn)
                - noise(p - direction, period, salt, hash_fn)) / (2 * epsilon)

    return np.stack((derivative(dy, sz)-derivative(dz, sy),
                     derivative(dz, sx)-derivative(dx, sz),
                     derivative(dx, sy)-derivative(dy, sx)), axis=1)


def ridge(v):
    return 1 - np.abs(2*v - 1)


def bake(uvw, hash_fn=periodic_hash):
    macro = curl(uvw, 4, 0x13579bdf, hash_fn) * 0.42
    micro = curl(uvw, 8, 0x2468ace0, hash_fn) * 0.34

    def draw(period, salt, offset=0):
        return noise(uvw * period + offset, period, salt, hash_fn)

    def dust(period, warp, offsets, salts):
        n = [ridge(draw(period * 2**i, salt, warp * strength))
             for i, (salt, strength) in enumerate(zip(salts, offsets, strict=True))]
        return 0.5 + 0.16 * 0.84 * 6.85 * sum(
            a * (v - 0.768) for a, v in zip((1, .56, .31), n, strict=True))
    r = dust(4, macro, (1, 1.75, 2.6), (0x9e3779b9, 0x517cc1b7, 0x27d4eb2d))
    g = dust(8, micro, (1, 1.7, 2.4), (0x85ebca6b, 0xc2b2ae35, 0x165667b1))
    b = (0.54 * ridge(draw(4, 0x3c6ef372, macro*.65))
         + 0.30 * ridge(draw(8, 0xa54ff53a, micro*.85))
         + 0.16 * ridge(draw(16, 0x5be0cd19, micro*1.35)) - 0.38) * 1.75
    a = 0.5 + 1.45 * (0.58*(draw(4, 0x6a09e667)-0.5)
                      + 0.28*(draw(8, 0xbb67ae85)-0.5)
                      + 0.14*(draw(16, 0x1f83d9ab)-0.5))
    channels = np.stack((r,g,b,a), axis=1)
    return np.rint(255*np.clip(channels,0,1)).astype(np.uint8)


def texture():
    field = np.empty((RESOLUTION,)*3+(4,), dtype=np.uint8)
    plane = np.indices((RESOLUTION,)*2).reshape(2,-1).T
    for x in range(RESOLUTION):
        voxels = np.column_stack((np.full(len(plane), x), plane))
        field[x] = bake((voxels + 0.5)/RESOLUTION).reshape(RESOLUTION, RESOLUTION, 4)
    points = np.array([[0,0,0], [127,127,127], [7,27,33], [26,106,57], [16,0,123]])
    scalar = np.vectorize(lambda i,j,k,p,s: scalar_hash((i,j,k),p,s))
    def scalar_lookup(c,p,s):
        return scalar(*c.T, p, s)
    np.testing.assert_array_equal(bake((points+0.5)/RESOLUTION, scalar_lookup), field[tuple(points.T)])
    return field


def sample(field, positions):
    def lookup(cells):
        return field[tuple((cells % RESOLUTION).T)] / 255
    return interpolate(positions * RESOLUTION - 0.5, lookup)


def smoothstep(a, b, x):
    t = np.clip((x-a)/(b-a), 0, 1)
    return t*t*(3-2*t)


def multiplier(field, uvw, detail, size):
    if detail <= 1e-4:
        return np.ones(len(uvw)), np.ones(len(uvw)), np.zeros(len(uvw))
    tex = sample(field, uvw)
    mid = smoothstep(2.4,5.,size)
    high = smoothstep(4.2,6.8,size)
    ultra = smoothstep(5.,7.4,size)
    z = (tex[:,0]-0.5)*6.25
    variance = 1.
    detail_cap = min(detail,1.35)
    ridge_multiplier = 1.
    if mid > 1e-3:
        z += 0.62 * mid * (tex[:,1]-0.5)*6.25
        variance += (0.62*mid)**2
        cell = np.clip(0.24 + 1.52*smoothstep(.18,.82,tex[:,2]),.14,1.86)
        ridge_multiplier = 1 + (cell-1)*0.52*mid*detail_cap
    if high > 1e-3:
        u,v,w = uvw.T
        uvw1 = np.stack((2.63*v-.87*w,2.57*w+.91*u,2.71*u-.83*v),axis=1)
        uvw1 += np.array([.37,.61,.19]) + tex[:,3,None]*.14
        tex1 = sample(field, uvw1)
        z += .46*high*((tex1[:,0]-.5)*.58 + (tex1[:,1]-.5)*.42)*6.25
        variance += (.46*high)**2
        if ultra > 1e-3:
            u,v,w = uvw1.T
            uvw2 = np.stack((2.51*w+.79*u,2.47*u-.81*v,2.59*v+.77*w),axis=1)
            uvw2 += np.array([.71,.23,.53]) + tex1[:,3,None]*.12
            tex2 = sample(field, uvw2)
            z += .38*ultra*((tex2[:,2]-.5)*.64+(tex2[:,0]-.5)*.36)*6.25
            variance += (.38*ultra)**2
            crease = np.clip(np.maximum(ridge(tex2[:,1]),.02)**1.65*1.96,.08,3.10)
            ridge_multiplier = 1 + (crease-1)*.66*ultra*detail_cap
            parsec = smoothstep(5.8,8.2,size)
            if parsec > 1e-3:
                u,v,w = uvw2.T
                uvw3 = np.stack((3.13*v-1.07*u,3.07*w+1.11*v,3.19*u-1.03*w),axis=1)
                uvw3 += np.array([.29,.83,.41]) + tex2[:,3,None]*.16
                tex3 = sample(field,uvw3)
                fold = .62*ridge(tex3[:,0]) + .38*ridge(tex3[:,2])
                crease2 = np.clip(np.maximum(fold,.02)**1.80*2.04,.08,3.35)
                ridge_multiplier *= 1 + (crease2-1)*.82*parsec*detail_cap
    z /= np.sqrt(variance)
    sigma = .82*(1+.58*smoothstep(5.3,7.6,size))*min(detail,1.38)
    lognormal = np.exp(sigma*z-.5*sigma*sigma)
    raw = lognormal*ridge_multiplier
    return np.clip(raw,.02,6), raw, z


def main():
    field = texture()
    p = np.array([[.31,.35,.41],[.0125,.45,.99],[0,.99,.33]])
    np.testing.assert_allclose(sample(field,p),sample(field,p+[2,-1,3]),atol=2e-13,rtol=0)
    prior = Path(sys.argv[1])
    report = json.loads((prior/'analysis.json').read_text())
    packed_bytes = (prior/'splats-1.bin').read_bytes()
    assert sha256(packed_bytes).hexdigest() == report['witnesses']['parts']['splats']['sha']
    packed = np.frombuffer(packed_bytes,dtype='<u4').reshape(-1,16)
    owners = [x['slot'] for x in report['owners'] if x['archetype']==1]
    details = (packed[owners,14]>>16).astype('<u2').view('<f2').astype(float)
    assert len(details)==17 and np.min(details)>1.3 and np.max(details)<=1.5
    rows = []
    offsets = ([.5,.5,.5],[.31,.72,.59],[.83,.24,.41])
    grids = [(n, offset, [0,0,0]) for n in (24,48) for offset in offsets]
    grids.extend((48, offsets[0], shift) for shift in ([1,0,0],[-1,2,1]))
    for n, offset, shift in grids:
        base = np.indices((n,)*3).reshape(3,-1).T
        uvw = (base+offset)/n + shift
        for size in (2,3.8125,4.8,6.1875,6.5,8.2):
            for detail in (0.,np.min(details),np.max(details)):
                v,raw,z = multiplier(field,uvw,detail,size)
                if detail==0:
                    assert np.all(v==1) and np.all(raw==1)
                rows.append(dict(grid=n, offset=offset, shift=shift, log2_diameter=size, detail=detail,
                                 mean=float(v.mean()), std=float(v.std()), raw_mean=float(raw.mean()),
                                 low_clipped=float(np.mean(raw<.02)),high_clipped=float(np.mean(raw>6)),
                                 driver_mean=float(z.mean()),driver_std=float(z.std())))
    print(json.dumps(dict(field_sha256=sha256(field.tobytes()).hexdigest(),
                          channels_mean=(field.mean(axis=(0,1,2))/255).tolist(),
                          details=details.tolist(), results=rows),indent=2))


if __name__ == '__main__':
    main()
