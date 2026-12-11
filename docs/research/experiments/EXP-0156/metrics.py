"""Audit the EXP-0156 fixed-clock-histogram rank intervention in fixed CPU cohorts."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("--packed",type=Path,default=Path("/tmp/rosse-exp0094"))
parser.add_argument("--tracks",type=Path,default=Path("/tmp/rosse-exp0067"))
args=parser.parse_args()
root=Path(__file__).resolve().parent
sys.path.insert(0,str(args.packed))
from attribute import band,checked_buffer,label
from compact import exact_distances

def write_summary(a):return np.quantile(a,[.1,.5,.9]).tolist()
def xyz_to_sky(x):return x @ P.T * unit
def xyz_to_flat(x):return xyz_to_sky(x)*[1,sec]
def rotate(xy,theta):
    x,y=xy.T
    c,s=np.cos(theta),np.sin(theta)
    return np.stack((x*c-y*s,x*s+y*c),axis=1)
def group_indices(*cols):
    _,indices=np.unique(np.stack(cols,axis=1),axis=0,return_inverse=True)
    return [np.flatnonzero(indices==k) for k in range(indices.max()+1)]
def arm_measure(points,xy_lines,amps):
    d,_=zip(*(exact_distances(points,line) for line in xy_lines))
    nearest=np.argmin(d,axis=0)
    distances=np.choose(nearest,d)
    den=amps.sum()
    return np.array([float((distances<=2.).mean()),float((distances<=6.).mean()),
                     float(amps[distances<=2.].sum()/den),float(amps[distances<=6.].sum()/den),
                     float(np.median(distances))])
def summarize_case(xyz,xy_lines,amps,cluster):
    sky=xyz_to_sky(xyz)
    d,_=cluster.query(sky)
    target=d<=2.5
    edges=cKDTree(sky).query_pairs(2.5,output_type="ndarray")
    return np.r_[arm_measure(xyz_to_flat(xyz),xy_lines,amps),
                 target.mean(),amps[target].sum()/amps.sum(),
                 len(edges)/(len(amps)*(len(amps)-1)/2)]

meta=json.loads((root/"exp0094-inputs.json").read_text())
man=json.loads((root/"intervention.json").read_text())
P=np.array(meta["cameraMatrix"]).reshape(3,3)[:2]
unit=meta["cameraScalePx"]*meta["scenePixelArcsec"]
sec=1/np.cos(np.deg2rad(meta["camera"]["inclDeg"]))
lut=checked_buffer(args.packed,meta["compiledLut"])
results={}
for seed,record in man["results"].items():
    inp=meta["seeds"][seed]["paths"]
    stock=checked_buffer(args.packed,inp["base"]).reshape(-1,16)
    roots=checked_buffer(args.packed,inp["roots"]).reshape(-1,16)
    buf=(root/record["candidateFile"]).read_bytes()
    assert sha256(buf).hexdigest()==record["candidateSha256"]
    candidate=np.frombuffer(buf,"<f4").reshape(-1,16)
    b=(root/record["sidecarFile"]).read_bytes()
    assert sha256(b).hexdigest()==record["sidecarSha256"]
    side=np.frombuffer(b,"<f8").reshape(-1,12)
    ids=side[:,0].astype(int)
    changed = np.where(np.any(stock.view("<u4") != candidate.view("<u4"), axis=1))[0]
    assert len(changed) == record["changed"]
    assert np.isin(changed, ids[side[:, 11] != 0]).all()
    assert np.array_equal(stock[:,2:].view("<u4"),candidate[:,2:].view("<u4"))
    _,flags,_=label(stock,"base",meta)
    fs,ns=band(stock,flags,lut)
    fc,nc=band(candidate,flags,lut)
    np.testing.assert_array_equal(fs,fc)
    np.testing.assert_array_equal(ns,nc)
    assert (ns==0).all()
    root_families,_,_=label(roots,"roots",meta)
    cluster=cKDTree(xyz_to_sky(roots[root_families=="macroYoungCluster",:3]))
    p=args.tracks/f"analysis-{seed}"/"continuum_tracks.npz"
    with np.load(p) as t:
        radius=t["radius_arcsec"]
        xy_lines=np.stack((radius*np.cos(t["arm_angle_rad"]),radius*np.sin(t["arm_angle_rad"])),axis=-1)
    all_stock=stock[ids,:3].astype(float)
    all_candidate=candidate[ids,:3].astype(float)
    all_displacement=np.linalg.norm(xyz_to_sky(all_candidate-all_stock),axis=1)
    all_radial_disp=np.linalg.norm(xyz_to_flat(all_candidate),axis=1)-np.linalg.norm(xyz_to_flat(all_stock),axis=1)
    all_r=side[:,2]*unit
    q={}
    for a,b in [(65.,95.),(95.,125.),(65.,125.)]:
        keep=(all_r>=a)&(all_r<b)&(fs[ids]>0)
        sx=all_stock[keep]
        cx=all_candidate[keep]
        w=fs[ids][keep]
        t=side[keep,:]
        bins=group_indices(t[:,1].astype(int),np.floor((all_r[keep]-a)/5).astype(int))
        for group in bins:
            assert np.array_equal(np.sort(t[group, 3]), np.sort(t[group, 10]))
        m0=summarize_case(sx,xy_lines,w,cluster)
        m1=summarize_case(cx,xy_lines,w,cluster)
        rnd=np.random.default_rng(156000+int(seed)+int(a)*1000+int(b))
        control=[]
        for _ in range(64):
            perm=t[:,3].copy()
            for group in bins:
                perm[group]=rnd.permutation(perm[group])
                assert np.array_equal(np.sort(perm[group]),np.sort(t[group,3]))
            dy=t[:,5]*.03*(perm-t[:,3])
            sw=sx.copy()
            sw[:,:2]=rotate(t[:,6:8],dy)
            sw=sw.astype(np.float32).astype(float)
            control.append(summarize_case(sw,xy_lines,w,cluster))
        q[f"{a:g}-{b:g}"]={
            "count":int(keep.sum()),"F814W_intrinsic_flux_identical":float(w.sum()),
            "conditioned_arm_radius5_groups":len(bins),
            "sky_shift_arcsec_p10_p50_p90":write_summary(all_displacement[keep]),
            "projected_radial_shift_arcsec_p10_p50_p90":write_summary(all_radial_disp[keep]),
            "stock":m0.tolist(),"rank_coupled":m1.tolist(),
            "clock_histogram_matched_phase_shuffle_draws":np.asarray(control).tolist(),
            "clock_histogram_matched_phase_shuffle_p10p50p90":np.quantile(control,[.1,.5,.9],axis=0).T.tolist(),
        }
    results[seed]={"track_sha256":sha256(p.read_bytes()).hexdigest(),
        "all_target_F814W_flux_sum":float(fs[ids].sum()),
        "all_target_sky_shift_arcsec_p10_p50_p90":write_summary(all_displacement),
        "all_target_signed_projected_radial_shift_arcsec_p10_p50_p90":write_summary(all_radial_disp),
        "held_intrinsic_radial_cohorts":q}
print(json.dumps({
    "intervention_sha256":sha256((root/"intervention.json").read_bytes()).hexdigest(),
    "metric_order":["core_count_fraction","arm_count_fraction","core_F814W_flux_fraction","arm_F814W_flux_fraction",
                    "median_abs_track_distance_arcsec","cluster_nearest_2_5arcsec_count_fraction",
                    "cluster_nearest_2_5arcsec_F814W_flux_fraction","fraction_of_count_pairs_within_2_5arcsec"],
    "results":results,
},indent=2,allow_nan=False))
