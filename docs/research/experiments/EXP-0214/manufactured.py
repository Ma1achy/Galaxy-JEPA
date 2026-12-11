"""2D WCS/PSF/coverage tests on generated arrays only."""
from itertools import product
import json

from astropy import units as u
import numpy as np
from scipy.ndimage import convolve, map_coordinates

from support import (complete_support, centres, design, Native, p0205, sample_shape,
                     shifts, targets, xrel, yrel, ycol, sky)
from profiles import profile_cut, offset

region = json.loads((p0205/"plan.json").read_text())["region"]
angle = np.deg2rad(region["long_axis_pa_deg"])
origin = sky(0.,0.)

def tangents(world):
    east,north = origin.spherical_offsets_to(world)
    e,n = east.arcsec,north.arcsec
    return e*np.cos(angle)-n*np.sin(angle),e*np.sin(angle)+n*np.cos(angle)

def synthetic_native(band,px,py):
    x,y = tangents(band.wcs.pixel_to_world(px,py))
    wide = np.hypot(3.,band.nominal_beam)/2.354820045
    emission = np.zeros_like(x)
    for xc,yc in centres:
        fwhm,displacement = (.65,.21) if band.band == "F770W" else (.46,-.18)
        thin = np.hypot(fwhm,band.nominal_beam)/2.354820045
        emission += np.exp(-.5*((x-xc)**2/wide**2 +(y-yc-displacement)**2/thin**2))
    # A brightness gradient and negative signed offset test distinct operations.
    # The medium filter leaks 0.10 of the same manufactured H2 component.
    if band.band == "F770W":
        return emission + 1.6 + .06*x - .016*y
    continuum_scale = 1. if band.band == "F212N" else 1.08
    response = 1. if band.band == "F212N" else .10
    return response*emission + continuum_scale*(2.0 + .06*x + .015*y)

def flux_witness(data,target):
    """On 4″ boxes, compare native flux and integral on a distinct sky grid."""
    xc,yc = centres[1]
    x0,y0 = data.wcs.world_to_pixel(sky(xc,yc))
    radius = int(np.ceil(3.5 / data.native_sampling))
    native_x = np.arange(int(x0)-radius,int(x0)+radius+1)
    native_y = np.arange(int(y0)-radius,int(y0)+radius+1)
    nx,ny = np.meshgrid(native_x,native_y)
    x,y = tangents(data.wcs.pixel_to_world(nx,ny))
    # Normalized, compact object at centre; retains its whole support.
    sigma = np.hypot(.44,data.nominal_beam)/2.354820045
    source = np.exp(-.5*((x-xc)**2+(y-yc)**2)/sigma**2)
    native = source.sum()*data.native_sampling**2
    matched = convolve(source,data.kernel(target),mode="constant")
    smoothing = matched.sum()*data.native_sampling**2
    g = np.linspace(-1.975,1.975,80)
    xx,yy = np.meshgrid(xc+g,yc+g)
    qx,qy = data.wcs.world_to_pixel(sky(xx,yy))
    projected = map_coordinates(matched,[qy-native_y[0],qx-native_x[0]],order=1,mode="constant")
    regridded = projected.sum()*(g[1]-g[0])**2
    assert abs(smoothing/native-1) < 1e-10
    assert abs(regridded/native-1) < .004
    return {"native_brightness_integral_times_pixel_area":float(native),
            "reprojected_brightness_integral_times_pixel_area":float(regridded),
            "relative_flux_error":float(regridded/native-1)}

def occupied_rows(csr,column):
    return csr[:,column].nonzero()[0]

def direct_grid(data,pixels,vals,target,dx,dy):
    px,py = pixels%data.nx,pixels//data.nx
    a,b = int(px.min()),int(py.min())
    grid = np.zeros((int(py.max())-b+1,int(px.max())-a+1))
    grid[py-b,px-a] = vals
    xi,yi,dxp,dyp = data.positions(dx,dy)
    blurred = convolve(grid,data.kernel(target),mode="constant")
    return map_coordinates(blurred,[yi+dyp-b,xi+dxp-a],order=1,mode="constant")

results, scans, radiometry = {},{},{}
core_mask = np.ones(np.prod(sample_shape),dtype=bool)
loss = np.ones_like(core_mask)
stress_images = {}
for band,sims in shifts.items():
    model = Native.from_headers(band)
    results[band] = {}
    radiometry[band] = {}
    for target in targets:
        radiometry[band][str(target)] = flux_witness(model,target)
        for dx,dy in sims:
            key = (band,target,dx,dy)
            needed, csr = model.prepare(target,dx,dy)
            vals = synthetic_native(model,needed%model.nx,needed//model.nx)
            assert np.max(np.abs(csr @ np.ones_like(vals)-1)) < 1e-12
            pred = csr @ vals
            raw = direct_grid(model,needed,vals,target,dx,dy)
            agreement = float(np.max(np.abs(raw-pred)))
            assert agreement < 1e-11
            # Wrapped signed FITS 0x80000000 retains the exposed high bit.
            flag = np.full(len(needed),np.int32(-2147483648),dtype=np.int32)
            weight = np.ones(len(needed))
            good = complete_support(csr,weight,flag)
            core_mask &= good
            assert good.all()
            erroneous = len(needed)//2
            indices = occupied_rows(csr,erroneous)
            assert indices.size
            checks = {}
            for label,value in (("nan_wht",np.nan),("zero_wht",0.),("negative_wht",-1.),("zero_con",0)):
                if label == "zero_con":
                    flag[erroneous] = value
                else:
                    weight[erroneous] = value
                supported = complete_support(csr,weight,flag)
                assert np.array_equal(np.flatnonzero(~supported),indices)
                checks[label] = len(indices)
                weight[erroneous] = 1.
                flag[erroneous] = np.int32(-2147483648)
            loss[indices] = False
            stress_images[key] = pred.reshape(sample_shape).mean(axis=-1)
            results[band][str((target,dx,dy))] = {"bad_pixel_output_samples":checks,
                                                 "direct_2d_convolution_max_difference":agreement}
assert core_mask.all()
narrow_nominal = stress_images["F212N",.30,0.,0.]
med_nominal = stress_images["F210M",.30,0.,0.]
mir_nominal = stress_images["F770W",.30,0.,0.]
signed = narrow_nominal-med_nominal
assert signed.min()<0 and signed.max()>0
observed = {}
for t,target in enumerate(targets):
    narrow = stress_images["F212N",target,0.,0.]
    medium = stress_images["F210M",target,0.,0.]
    infrared = stress_images["F770W",target,0.,0.]
    plus_y = stress_images["F770W",target,0.,.1]
    for j, (line, mir, mir_shift) in enumerate(zip((narrow-medium).reshape(-1,len(ycol)),
                                                   infrared.reshape(-1,len(ycol)),plus_y.reshape(-1,len(ycol)))):
        good = np.ones(len(ycol),dtype=bool)
        n,m,p = [profile_cut(ycol,data,good,design) for data in (line,mir,mir_shift)]
        assert n["status"]==m["status"]==p["status"]=="ok"
        off = offset(n,m)
        shift = offset(m,p)
        assert abs(off-.39)<.03
        assert abs(shift-.10)<.025
        observed[f"{target}/{j}"] = {"nominal_signed_map_width":n["observed_fwhm_arcsec"],
                                    "nominal_f770w_width":m["observed_fwhm_arcsec"],
                                    "f770w_minus_contrast_offset":off,"recovered_plus_point_one_shift":shift}
masked_cuts = loss.reshape(sample_shape).all(axis=(-2,-1))
failed_cuts = int(masked_cuts.size-np.count_nonzero(masked_cuts))
assert failed_cuts > 0
print(json.dumps({"state":"manufactured 2D WCS-space arrays only, no observations",
                  "wht_con_variant_checks":results,"all_good_complete_cuts":int(np.prod(sample_shape[:2])),
                  "number_of_cuts_failed_when_combining_injected_holes":failed_cuts,
                  "negative_contrast_samples_at_nominal_psf":int(np.sum(signed<0)),
                  "background_subtraction_retains_signed_input_before_fit":True,
                  "matched_flux_validation":radiometry,"registered_manufactured_profiles":observed},indent=2))
