"""Allocate an explicit off-cloud ionizing budget to manufactured 3D receivers."""
import json
import math

import numpy as np
from scipy.special import erf

from tools.realism_loop.gaussian_transport_reference import gaussian_ray_optical_depth
from tools.realism_loop.ionizing_photon_reference import trace_ionizing_photons


def directions(count):
    idx = np.arange(count, dtype=np.float64) + .5
    z = 1 - 2 * idx / count
    phase = idx * (math.pi * (3 - math.sqrt(5)))
    radius = np.sqrt(1 - z*z)
    return np.column_stack((radius*np.cos(phase), radius*np.sin(phase), z))


def column(rays, bounds, centre, scales, peak):
    return np.column_stack([
        gaussian_ray_optical_depth(
            np.zeros(3), rays, np.array(centre), np.array(scales), np.eye(3), peak,
            start=start, stop=stop,
        )
        for start,stop in zip(bounds[:-1],bounds[1:])
    ])


def ledger(gas, dust):
    nr = gas.shape[0]
    result = trace_ionizing_photons(
        1.0, np.full(nr,1/nr), gas, dust, birth_gas_fraction=.58, birth_dust_fraction=.12,
    )
    return result


def spherical():
    # Independent radial integral of a centred common Gaussian profile.
    rays = directions(128)
    outer = 3.0
    scale = .55
    edges=np.linspace(0,outer,49)
    geom = column(rays,edges,[0,0,0],[scale]*3,1.)
    measured=ledger(.9*geom,.3*geom)
    total_tau=1.2*scale*math.sqrt(math.pi/2)*erf(outer/(math.sqrt(2)*scale))
    leak=.30
    expected=np.array([.75*leak*-math.expm1(-total_tau), .25*leak*-math.expm1(-total_tau), leak*math.exp(-total_tau)])
    actual=np.array([measured.diffuse_gas.sum(),measured.diffuse_dust.sum(),measured.escaped.sum()])
    np.testing.assert_allclose(actual,expected,atol=5e-15,rtol=0)
    return dict(expected=expected.tolist(),actual=actual.tolist(),absolute_error_max=float(max(abs(actual-expected))))


def offset_clouds(count, n):
    rays=directions(count)
    edges=np.linspace(0,3.2,n+1)
    a=column(rays,edges,[.36,.12,0],[.20,.105,.065],3.1)
    b=column(rays,edges,[-.7,.3,.14],[.18,.24,.13],2.6)
    dust=column(rays,edges,[.07,0,0],[.55,.38,.043],2.9)
    got=ledger(a+b,dust)
    # When the segment ratio is constant, partition the gas share by the
    # individual receiver depths in that same segment.
    a_rate=got.diffuse_gas*np.divide(a,a+b,out=np.zeros_like(a),where=(a+b)>0)
    b_rate=got.diffuse_gas-a_rate
    assert np.min(b_rate) >= -1e-15
    values=[a_rate.sum(),b_rate.sum(),got.diffuse_dust.sum(),got.escaped.sum()]
    closure=abs(got.birth_gas+got.birth_dust+sum(values)-1)
    assert closure<5e-15
    return dict(ray_count=count,radial_segments=n,
                diffuse_gas_a=values[0],diffuse_gas_b=values[1],
                diffuse_dust=values[2],escaped=values[3],closure=closure)


def main():
    rows=[offset_clouds(r,n) for r,n in [(256,48),(1024,48),(4096,48),(4096,96),(4096,192)]]
    reference=rows[-1]
    for row in rows[:-1]:
        row['max_absolute_error_vs_finest']=max(abs(row[k]-reference[k]) for k in ('diffuse_gas_a','diffuse_gas_b','diffuse_dust','escaped'))
    print(json.dumps(dict(geometry_units='kpc',source_rate_per_second=1.,birth_gas_fraction=.58,birth_dust_fraction=.12,
                          centred_sphere=spherical(),offset_clouds=rows),indent=2))


if __name__=='__main__':
    main()
