"""Phase-locked CPU scale controls for inherited Mode 2 raster formulas."""
from __future__ import annotations

import argparse
import json
from math import ceil, pi
from pathlib import Path

import numpy as np
from scipy.special import ndtr

from native import blocks, verify_native

SCALE = 36*448*.88/256
FLOOR = .008*SCALE
K_EXT = np.array([.6201599836349487, .8009600043296814, 1.0455199480056763])
PHASES = np.indices((32,32)).reshape(2,-1).T/32


def stats(x):
    return {"mean":float(np.mean(x)), "min":float(np.min(x)), "max":float(np.max(x)),
            "p05":float(np.quantile(x, .05)), "p95":float(np.quantile(x, .95))}


def pair(low, high):
    return {"low_mean":float(low.mean()), "high_mean":float(high.mean()),
            "gain_vs_intrinsic":stats(high-low),
            "aggregate_fine_over_low_minus_one":float(high.mean()/low.mean()-1) if low.mean()>0 else None}


def quadratic_offsets(resolution, half, phases=PHASES):
    frac = (resolution*phases) % 1
    p = np.arange(-half,half+1, dtype=np.float64)+.5
    x = (p[None,None,:]-frac[:,0,None,None])/resolution
    y = (p[None,:,None]-frac[:,1,None,None])/resolution
    return x, y


def point_samples(resolution, phases=PHASES):
    dx, dy = quadratic_offsets(resolution,4,phases)
    dx *= resolution
    dy *= resolution
    sigma = np.sqrt(.13)
    xfrac = ndtr((dx+.5)/sigma)-ndtr((dx-.5)/sigma)
    yfrac = ndtr((dy+.5)/sigma)-ndtr((dy-.5)/sigma)
    integrated = xfrac*yfrac
    support = dx*dx+dy*dy <= 1.85**2
    return integrated, integrated*support, dx/resolution, dy/resolution


def point_controls():
    p0, a0, *_ = point_samples(1)
    p1, a1, *_ = point_samples(3)
    point_closure = max(np.abs(p0.sum(axis=(1,2))-1).max(),np.abs(p1.sum(axis=(1,2))-1).max())
    assert point_closure<=1e-12
    low, high = a0.sum(axis=(1,2)), a1.sum(axis=(1,2))
    brightness = {}
    for amount in (.05,.10,.15,.3,.99,1.01,2,8,20):
        brightness[str(amount)] = pair(low*(amount>=1),high*(9*amount>=1))
    return {"box_lattice_abs_max_closure":float(point_closure),
            "finite_radial_support":pair(low,high),"coarse_gate_peak_ratio":brightness,
            "fine_peak_multiplier":9.0}


def smooth_q(q, qmax, inner=.72):
    u = np.clip((qmax-q)/(qmax*(1-inner)),0.,1.)
    return u*u*(3-2*u)


def gaussian_xy(resolution, widths, angle, radius):
    intrinsic = np.maximum(widths,FLOOR)
    expanded = np.hypot(intrinsic,.3/resolution)
    x,y = quadratic_offsets(resolution,ceil(radius*resolution))
    a = np.deg2rad(angle)
    q = ((x*np.cos(a)+y*np.sin(a))/expanded[0])**2 + ((-x*np.sin(a)+y*np.cos(a))/expanded[1])**2
    samples = np.exp(-q/2)/(2*pi*np.prod(expanded)*resolution**2)
    return q, samples, expanded


def diffuse_controls():
    report = []
    for widths in ([FLOOR,FLOOR],[FLOOR,1.25],[.8,.8],[1.5,1.5],[.55,3.]):
        for angle in (0,37):
            baseline,tables = [],[]
            for scale in (1,3):
                q,weight,expanded = gaussian_xy(scale,widths,angle,
                                                 np.hypot(max(widths),.3)*np.sqrt(6.8)+2)
                tables.append((q,weight,expanded))
                # At this finite broad window, all omitted tails are <1e-12.
                q,weight,_ = gaussian_xy(scale,widths,angle,8*np.hypot(max(widths),.3)+1)
                baseline.append(weight.sum(axis=(1,2)))
                del q,weight
            mean_closure = max(abs(x.mean()-1.) for x in baseline)
            assert mean_closure<1e-7
            ratio = np.prod(tables[0][2])/np.prod(tables[1][2])
            fixed = pair(*(np.sum(w*smooth_q(q,6.8)*1.042,axis=(1,2)) for q,w,_ in tables))
            case = {"intrinsic_width_coarse_px":list(widths), "angle_deg":angle,
                    "untapered":pair(*baseline), "untapered_phase_mean_closure":float(mean_closure),
                    "native_fixed_qmax_6_8":fixed,"fine_over_low_preflight_peak":float(ratio),"arms":{}}
            for amount in (.10,.14,.16,.25,1,4,16):
                peaks = [amount,amount*ratio]
                qmax = [float(np.clip(2*np.log(p),4.5,6.8)) for p in peaks]
                fixed_brightness = [np.sum(w*smooth_q(q,stop)*1.042,axis=(1,2))
                                    for (q,w,_),stop in zip(tables,qmax)]
                case["arms"][str(amount)] = {"qmax":qmax,"without_brightness_rejection":pair(*fixed_brightness),
                    "with_native_peak_rejection":pair(*(v*(peak>=.15) for v,peak in zip(fixed_brightness,peaks)))}
            report.append(case)
    return report


def point_screen(res):
    _,integrated,dx,dy = point_samples(res)
    return integrated,dx,dy


def diffuse_screen(res, phases):
    dx,dy = quadratic_offsets(res,8*res,phases)
    weight = np.exp(-(dx*dx+dy*dy)/8.)/(8*pi*res**2)
    return weight,dx,dy


def screen_absorption():
    point = {r:point_screen(r) for r in (1,3)}
    # Preset sparse phase set for the broader analytic ray screen, nested in the 32×32 phase grid.
    selected = np.all((PHASES*np.float64(32))%8==0,axis=1)
    phases = PHASES[selected]
    diffuse = {r:diffuse_screen(r,phases) for r in (1,3)}
    report=[]
    for sigma in (FLOOR,.8,1.5):
        for offset in (0.,.5,1.,2.):
            for tau in (.1,1.,3.):
                case={"intrinsic_dust_width_coarse_px":sigma,"offset_dust_sigma":offset,
                      "centred_intrinsic_tau_v":tau}
                for name, tables in (("point_local_column",point),("diffuse_background",diffuse)):
                    aa, no_aa = [],[]
                    for res in (1,3):
                        w,x,y=tables[res]
                        box_sigma = np.hypot(sigma,.3/res)
                        rr=(x-offset*sigma)**2+y*y
                        column=tau*(sigma/box_sigma)**2*np.exp(-rr/(2*box_sigma**2))
                        fixed_column=tau*np.exp(-rr/(2*sigma**2))
                        aa.append(np.array([np.sum(w*np.exp(-k*column),axis=(1,2)) for k in K_EXT]))
                        no_aa.append(np.array([np.sum(w*np.exp(-k*fixed_column),axis=(1,2)) for k in K_EXT]))
                    case[name]={"aa_projection":[pair(x,y) for x,y in zip(*aa)],
                                "fixed_angular_opacity":[pair(x,y) for x,y in zip(*no_aa)]}
                point_physical= tau*np.exp(-offset**2/2)
                case["point_attenuate_then_detector_expected"] = np.exp(-K_EXT*point_physical).tolist()
                case["point_attenuate_then_detector"] = [
                    pair(point[1][0].sum(axis=(1,2))*t,point[3][0].sum(axis=(1,2))*t)
                    for t in np.exp(-K_EXT*point_physical)
                ]
                report.append(case)
    return {"models":report,"broad_diffuse_phase_pairs":len(phases),"point_phase_pairs":len(PHASES)}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("low",type=Path)
    ap.add_argument("fine",type=Path)
    ap.add_argument("exp0303",type=Path)
    args=ap.parse_args()
    uniform=np.full((18,18),1/9)
    np.testing.assert_allclose(blocks(uniform,np.sum),np.ones((6,6)),rtol=0,atol=1e-15)
    payload={"bands":["F814W","F657N","F555W"],"native":verify_native(args.low,args.fine,args.exp0303),
             "low_scale_px_per_world":SCALE,"scale_floor_intrinsic_coarse_px":FLOOR,
             "phases":len(PHASES),"point":point_controls(),"extended":diffuse_controls(),
             "pure_screen_assay":screen_absorption()}
    print(json.dumps(payload,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
