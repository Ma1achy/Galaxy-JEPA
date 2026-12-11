"""Bake and exactly project local piecewise-constant positive H II fields."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from math import pi

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.stats import qmc

from quadrature import band_tints, DETAIL, orbit_axes, R_MAX, source_witnesses
from ray_reference import evaluate_gl, gauss_setup, ray_origins
from textured_cpu import bake, shell

ROOT = Path(__file__).resolve().parent
# Fixed configurations chosen before capturing any new projection.
SCENES = ((628, 9.25), (941, 7.0))
DIRECTIONS = ((2.0, -3.0, 5.0), (-4.0, 1.0, 2.0), (3.0, 4.0, -2.0), (1.0, -4.0, -3.0))
CANDIDATES = ((32, 1), (32, 2), (64, 1), (64, 2), (96, 1), (96, 2), (128, 1))
RAD = R_MAX
BALL_VOLUME = (4/3)*pi*RAD**3


def density(table, points, phase, scale):
    q = np.einsum("ni,ni->n", points, points)
    output = np.zeros((len(points), 2), dtype=np.float64)
    active = q <= RAD**2
    if np.any(active):
        raw, _, zone = shell(table, points[active], phase, DETAIL, scale)
        output[active] = np.exp(-0.5*q[active,None])*np.maximum(raw[:,None],0.0)*band_tints(zone)
    return output


def sobol_ball(power, seed):
    x = qmc.Sobol(3, scramble=True, seed=seed).random_base2(power)
    r = RAD*np.cbrt(x[:,0])
    mu = 1-2*x[:,1]
    az = 2*pi*x[:,2]
    projection = r*np.sqrt(1-mu**2)
    return np.stack((projection*np.cos(az), projection*np.sin(az), r*mu), axis=-1)


def map_from_samples(points, luminosity, direction, bins):
    eu, ev, _ = orbit_axes(direction)
    x, y = points @ eu, points @ ev
    positions = np.rint(((np.column_stack((x,y)) + RAD) * (bins/(2*RAD))) - 0.5).astype(int)
    positions = np.clip(positions, 0, bins-1)
    index = positions[:,0]*bins + positions[:,1]
    return np.stack([np.bincount(index, weights=luminosity[:,i], minlength=bins*bins).reshape(bins,bins)
                     for i in range(luminosity.shape[1])],axis=-1)


def volume_reference(table, phase, scale, power, bins):
    sources = []
    for seed in (205890, 205891):
        points = sobol_ball(power, seed)
        field = np.concatenate([density(table,points[i:i+65536],phase,scale) for i in range(0,len(points),65536)])
        voxel_equivalent = BALL_VOLUME/len(points)
        w = field*voxel_equivalent
        sums = w.sum(axis=0)
        frames = [map_from_samples(points,w,direction,bins) for direction in DIRECTIONS]
        sources.append((sums,frames))
    average = 0.5*(sources[0][0]+sources[1][0])
    maps = [(a+b)/(2*average) for a,b in zip(sources[0][1],sources[1][1])]
    convergence = [map_metrics(a/average,b/average) for a,b in zip(sources[0][1],sources[1][1])]
    return average, maps, convergence


def bake_brick(table, phase, scale, resolution, sample_axis):
    units = 2*RAD/resolution
    centers = -RAD+(np.arange(resolution)+0.5)*units
    xy = np.stack(np.meshgrid(centers,centers,indexing='ij'),axis=-1).reshape(-1,2)
    grid = np.empty((resolution,resolution,resolution,2),dtype=np.float32)
    one = ((np.arange(sample_axis)+0.5)/sample_axis - 0.5)*units
    offsets = np.stack(np.meshgrid(one,one,one,indexing='ij'),axis=-1).reshape(-1,3)
    for i,z in enumerate(centers):
        xyz = np.column_stack((xy,np.full(len(xy),z)))
        pts = xyz[:,None,:]+offsets[None]
        samples = density(table, pts.reshape(-1,3), phase, scale).reshape(len(xy),len(offsets),2)
        grid[:,:,i,:] = samples.mean(axis=1).reshape(resolution,resolution,2)
    mass = grid.sum(axis=(0,1,2),dtype=np.float64)*units**3
    grid16 = (grid/mass).astype(np.float16)
    quantized_mass = grid16.sum(axis=(0,1,2),dtype=np.float64)*units**3
    gain = 1/quantized_mass
    reweighted = grid16.sum(axis=(0,1,2),dtype=np.float64)*units**3*gain
    np.testing.assert_allclose(reweighted, 1, atol=3e-16,rtol=0)
    assert resolution%8==0
    occupied = np.any(grid16.reshape(resolution//8,8,resolution//8,8,resolution//8,8,2)>0,axis=(1,3,5,6))
    bytes_active = int(occupied.sum())*8**3*4
    page_table = occupied.size*4
    return grid16, gain, {"cell_width":units, "volume_samples_per_cell":sample_axis**3,
                           "volume_mass_before_normalization":mass.tolist(),
                           "mass_after_quantization_before_residual_gain":quantized_mass.tolist(),
                           "residual_gain":gain.tolist(),
                           "dense_rg16_bytes":grid16.nbytes,"present_8_cube_bricks":int(occupied.sum()),
                           "sparse_8_cube_bytes_including_32bit_index":bytes_active+page_table}


def trace(brick, gain, origins, direction, batch=1024):
    """Exact ordered knot intersection for piecewise-constant, emittance-only cells."""
    d = np.array(direction)
    resolution = brick.shape[0]
    planes = np.linspace(-RAD,RAD,resolution+1)
    steps = (2*RAD)/resolution
    active = np.abs(d)>1e-14
    counts=[]
    nonempty=[]
    outputs=[]
    for at in range(0,len(origins),batch):
        o=origins[at:at+batch]
        valid = (np.abs(o[:,~active])<=RAD).all(axis=1)
        p = o[:,active]
        t = (planes[None,None,:]-p[:,:,None])/d[None,active,None]
        t_min = t.min(axis=-1).max(axis=-1)
        t_max = t.max(axis=-1).min(axis=-1)
        valid &= t_max>t_min
        t_max = np.maximum(t_max,t_min)
        cuts = np.sort(np.clip(t.reshape(len(o),-1),t_min[:,None],t_max[:,None]),axis=-1)
        lengths=np.diff(cuts,axis=1)*valid[:,None]
        midpoint=0.5*(cuts[:,:-1]+cuts[:,1:])
        xyz = o[:,None,:]+midpoint[...,None]*d[None,None,:]
        ix = np.clip(np.floor((xyz+RAD)/steps).astype(np.int32),0,resolution-1)
        cell=brick[ix[:,:,0],ix[:,:,1],ix[:,:,2]].astype(np.float32)
        out=np.einsum('ni,nib->nb',lengths,cell)*gain
        outputs.append(out)
        counts.append(np.count_nonzero(lengths,axis=1))
        nonempty.append(np.count_nonzero((lengths>0)&(cell>0).any(axis=-1),axis=1))
    return np.concatenate(outputs),np.concatenate(counts),np.concatenate(nonempty)


def verify_trace():
    flag=np.ones((32,32,32,2),dtype=np.float16)
    two=np.ones(2)
    direction=np.array([1.0,0.0,0.0])
    out,n,m = trace(flag,two,np.array([[0,0,0],[0,0,1],[0,0,2*RAD]]),direction)
    np.testing.assert_allclose(out, np.repeat([[2*RAD],[2*RAD],[0]],2,axis=1),atol=1e-13,rtol=0)
    assert np.array_equal(n,[32,32,0]) and np.array_equal(n,m)
    out,*_ = trace(flag,two,np.zeros((1,3)),np.ones(3)/np.sqrt(3))
    np.testing.assert_allclose(out,2*RAD*np.sqrt(3),atol=1e-13,rtol=0)


def map_project(brick,gain,direction,bins,sub):
    eu,ev,d=orbit_axes(direction)
    pixel=2*RAD/bins
    xy=-RAD+(np.arange(bins*sub)+0.5)*(pixel/sub)
    a,b=np.meshgrid(xy,xy,indexing='ij')
    origins=a.ravel()[:,None]*eu+b.ravel()[:,None]*ev
    y,_,_=trace(brick,gain,origins,d)
    return y.reshape(bins,sub,bins,sub,2).mean(axis=(1,3))*pixel**2


def map_metrics(test,ref):
    difference=test-ref
    a0 = np.sum(ref,axis=(0,1))
    dot = np.sum(np.abs(difference),axis=(0,1))/a0
    pix_diff = np.abs(gaussian_filter(difference,(1.0,1.0,0),mode='constant')).sum(axis=(0,1))/a0
    graderr = sum(np.abs(np.diff(difference,axis=i)).sum(axis=(0,1)) for i in (0,1))
    gradnorm = sum(np.abs(np.diff(ref,axis=i)).sum(axis=(0,1)) for i in (0,1))
    return {"band_flux_bias":(difference.sum(axis=(0,1))/a0).tolist(),"map_l1":dot.tolist(),
            "map_1_pixel_smoothed_l1":pix_diff.tolist(),"map_gradient_l1":(graderr/gradnorm).tolist()}


def line_metrics(test,ref):
    difference=test-ref
    w = ref.sum(axis=0)
    return {"band_flux_bias":(difference.sum(axis=0)/w).tolist(),
            "ray_l1":(np.abs(difference).sum(axis=0)/w).tolist()}


def report_extrema(cases):
    out={}
    for key in cases[0]["formats"]:
        every=[entry for row in cases for entry in row["formats"][key]["views"]]
        storage=cases[0]["formats"][key]["volume"]
        error = {f"max_abs_{group}_{metric}":max(abs(x) for row in every for x in row[group][metric])
                 for group,metrics in (("map",("map_l1","map_gradient_l1","band_flux_bias","map_1_pixel_smoothed_l1")),
                                        ("ray",("ray_l1","band_flux_bias"))) for metric in metrics}
        error["worst_map_l1_both_bands_all_cases_lt_10pct"]=bool(error["max_abs_map_map_l1"]<0.10)
        mean = [entry["tile_cost"]["mean_crossed_cells"] for entry in every]
        worst = [entry["tile_cost"]["p95_crossed_cells"] for entry in every]
        out[key]={**error,"dense_rg16_bytes":storage["dense_rg16_bytes"],
                  "worst_sparse_8_cube_bytes_including_32bit_index":max(row["formats"][key]["volume"]["sparse_8_cube_bytes_including_32bit_index"] for row in cases),
                  "mean_crossed_cells_range":[min(mean),max(mean)],
                  "p95_crossed_cells_worst":max(worst)}
    return out


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick",action="store_true")
    parser.add_argument("--texel-cache",type=Path,default=ROOT/"turbulence.npy")
    args=parser.parse_args()
    if not args.texel_cache.exists():
        np.save(args.texel_cache,bake())
    table=np.load(args.texel_cache,mmap_mode='r')
    verify_trace()
    power,bins,sub=(16,20,2) if args.quick else (20,32,4)
    point_ray_power=5 if args.quick else 6
    lo,hi=(256,512) if args.quick else (4096,8192)
    coarse,ref_setup=gauss_setup(lo,True),gauss_setup(hi,True)
    cases=[]
    saved={}
    for seed,scale in SCENES:
        base=next(x for x in source_witnesses() if x["galaxy_seed"]==seed)
        phase=base["phase_xyz"]
        mass, maps, qmc_maps=volume_reference(table,phase,scale,power,bins)
        references=[]
        for direction in DIRECTIONS:
            origins,zmax,d=ray_origins(point_ray_power,direction)
            r_ref,*_=evaluate_gl(table,phase,scale,origins,d,zmax,hi,prepared=ref_setup)
            r_coarse,*_=evaluate_gl(table,phase,scale,origins,d,zmax,lo,prepared=coarse)
            references.append((origins,d,r_ref/mass,line_metrics(r_coarse,r_ref)))
        formats={}
        for n,s in CANDIDATES[:3] if args.quick else CANDIDATES:
            brick,gain,meta=bake_brick(table,phase,scale,n,s)
            meta["raw_intrinsic_flux_error_vs_volume_qmc"]=(np.array(meta["volume_mass_before_normalization"])/mass-1).tolist()
            key=f"{n}_s{s**3}"
            out=[]
            for j,direction in enumerate(DIRECTIONS):
                origins,d,r_ref,_=references[j]
                r_test,counts,nonempty=trace(brick,gain,origins,d)
                tested=map_project(brick,gain,direction,bins,sub)
                contraction=map_project(brick,gain,direction,bins,sub//2) if n==128 else None
                out.append({"direction":direction, "map":map_metrics(tested,maps[j]),
                            **({"subpixel_convergence":map_metrics(contraction,tested)} if contraction is not None else {}),
                            "ray":line_metrics(r_test,r_ref),
                            "tile_cost":{"mean_crossed_cells":float(counts.mean()),"p95_crossed_cells":float(np.percentile(counts,95)),
                                         "mean_nonempty_cells":float(nonempty.mean())}})
                if seed==628 and j==0:
                    saved["reference"]=maps[j]
                    saved[key]=tested
            formats[key]={"volume":meta,"views":out}
        cases.append({"source_seed":seed,"slot":base["slot"],"dimensionless_scale":scale,"reference_volume_mass":mass.tolist(),
                      "reference_map_scramble_comparison":qmc_maps,"reference_ray_convergence":[r[3] for r in references],
                      "formats":formats})
    np.savez_compressed(ROOT/("quick-maps.npz" if args.quick else "maps.npz"),**saved)
    print(json.dumps({"source_head":(ROOT/"source-head.txt").read_text().strip(),
                      "texels_raw_sha256":sha256(table.tobytes()).hexdigest(),
                      "map_sobol_volume_sample_power_per_scramble":power,
                      "map_size":bins,"subpixels_per_side":sub,
                      "point_ray_power":point_ray_power,"point_ray_reference_gl_nodes":[lo,hi],
                      "cases":cases,"format_summary":report_extrema(cases)}, indent=2,allow_nan=False))


if __name__=="__main__":
    main()
