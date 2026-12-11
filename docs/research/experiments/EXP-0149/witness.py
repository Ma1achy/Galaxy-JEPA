"""Compare exact packed-point placement, weight, and small-scale phase within held strata."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--packed", type=Path, default=Path("/tmp/rosse-exp0094"))
parser.add_argument("--tracks", type=Path, default=Path("/tmp/rosse-exp0067"))
args = parser.parse_args()
sys.path.insert(0, str(args.packed))
from attribute import band, checked_buffer, label
from compact import exact_distances

here = Path(__file__).resolve().parent
load = lambda name: json.loads((here/f"{name}.json").read_text())
meta = load("exp0094-inputs")
trace_reference = load("cpu-replay")
signed = load("exp0147-reference")
dev = load("exp0090-dev-report")
names = ["other", "mixed-disc", "shared-hub", "analytic-arm", "bar"]
reference = trace_reference["seeds"]
lut = checked_buffer(args.packed, meta["compiledLut"])
projection = np.array(meta["cameraMatrix"]).reshape(3, 3)[:2]
cos_incl = np.cos(np.deg2rad(meta["camera"]["inclDeg"]))
flat_projection = projection.copy()
flat_projection[1] /= cos_incl
angular_size = meta["cameraScalePx"] * meta["scenePixelArcsec"]
def pct(values):
    return np.quantile(values, [.10, .50, .90]).tolist()

def weighted_q(values, weights):
    order = np.argsort(values)
    inv = np.cumsum(weights[order])
    return np.interp([.5*inv[-1],.9*inv[-1]],inv,values[order]).tolist()

def groups(columns):
    _,inv=np.unique(np.array(columns).T,axis=0,return_inverse=True)
    return [np.flatnonzero(inv==i) for i in range(inv.max()+1)]

def correlate(a,b):
    if len(a)<3 or np.std(a)<=1e-10 or np.std(b)<=1e-10:return None
    return float(np.corrcoef(a,b)[0,1])

def cross_moment(x, y, w):
    denom = (w.sum()**2 - np.square(w).sum())/2
    return float(np.sum(w[x]*w[y])/denom)

def pair_index(xy):
    return cKDTree(xy).query_pairs(2.5,output_type="ndarray").T

def cluster_match(sky, amps, tree):
    d,_ = tree.query(sky)
    keep = d<=2.5
    return [float(np.mean(keep)),float(amps[keep].sum()/amps.sum())]

def polar_track(r, track_r, track_theta, arm):
    return np.choose(arm, [np.interp(r, track_r, np.unwrap(angle)) for angle in track_theta])

results={}
for seed, rec in reference.items():
    roots=checked_buffer(args.packed,rec["roots"]).reshape(-1,16)
    packed=checked_buffer(args.packed,rec["base"]).reshape(-1,16)
    assert len(packed)==26000 and rec["dynamicCount"]==0
    bytes_trace=(here/rec["traceFile"]).read_bytes()
    assert sha256(bytes_trace).hexdigest()==rec["traceSha256"]
    trace=np.frombuffer(bytes_trace,"<f8").reshape(len(packed),len(trace_reference["traceColumns"]))
    assert np.array_equal(trace[:,10:12].astype(np.float32),packed[:,:2])
    assert np.array_equal(trace[:,12].astype(np.float32).astype(np.float16),packed.view("<u4")[:,13].copy().view("<f2").reshape(-1,2)[:,0])
    assert np.array_equal(trace[:,0],packed.view("<u4")[:,15].astype(int)-200000)
    assert (trace[trace[:,1]==2,2]>=0).all()
    fam, flags, _=label(packed,"base",meta)
    amp, neb=band(packed,flags,lut)
    assert (neb==0).all()
    root_families,_,_=label(roots,"roots",meta)
    clusters=roots[root_families=="macroYoungCluster",:3].astype(float)@projection.T*angular_size
    cluster_tree=cKDTree(clusters)
    p=args.tracks/f"analysis-{seed}"/"continuum_tracks.npz"
    with np.load(p) as t:
        radii=t["radius_arcsec"]
        phase=t["arm_angle_rad"]
        lines=np.stack((radii*np.cos(phase),radii*np.sin(phase)),axis=-1)
    loc=packed[:,:3].astype(float)@flat_projection.T*angular_size
    distance,index=zip(*(exact_distances(loc,line) for line in lines))
    arm=np.argmin(distance,axis=0)
    row=np.rint(np.choose(arm,index)).astype(int)
    d=np.choose(arm,distance)
    rad=np.linalg.norm(loc,axis=1)
    radial=(rad>=65)&(rad<125)&(radii[row]>=65)&(radii[row]<125)
    packed_age=packed.view("<u4")[:,13].copy().view("<f2").reshape(-1,2)[:,0].astype(float)
    branch=trace[:,1].astype(int)
    poss=amp>0
    corridors={}
    for reg, keep in [("core_2arcsec",d<=2.),("arm_6arcsec",d<=6.),("two_sides_12_to20arcsec",(d>=12.)&(d<20.))]:
        rows=radial&poss&keep
        campaigns={}
        for population,plow,phigh in [("under10Myr",0,7),("10to31Myr",7,7.5),("31to251Myr",7.5,8.4),("older",8.4,15)]:
            kk=rows&(packed_age>=plow)&(packed_age<phigh)
            cnt=int(kk.sum())
            campaigns[population]={
                "count":cnt,"flux":float(amp[kk].sum()),
                "count_abs_track_distance_p10_p50_p90":pct(d[kk]) if cnt else None,
                "flux_abs_track_distance_p50_p90":weighted_q(d[kk],amp[kk]) if cnt else None,
                "branch_counts":{x:int((kk&(branch==i)).sum()) for i,x in enumerate(names)},
                "branch_flux":{x:float(amp[kk&(branch==i)].sum()) for i,x in enumerate(names)},
            }
        corridors[reg]=campaigns

    analysis={}
    rng=np.random.default_rng(149000+int(seed))
    for pop,kind in [("under10Myr",packed_age<7.),("older_or_equal10Myr",packed_age>=7.)]:
        keep=radial&poss&kind&(d<=20.)
        rr=rad[keep]; theta=np.arctan2(loc[keep,1],loc[keep,0]); aa=arm[keep]
        offsets=(theta-polar_track(rr,radii,phase,aa)+np.pi)%(2*np.pi)-np.pi
        p_sky=loc[keep]*[1,cos_incl]
        w=amp[keep]
        core=d[keep]<=2.
        s1=np.floor(packed_age[keep]*4)
        s2=np.floor((rr-65)/5)
        blocks=groups((s1,s2,aa,branch[keep]))
        original_sum=w.sum()
        orig_edge=pair_index(p_sky)
        equal=w.copy()
        for g in blocks: equal[g]=w[g].mean()
        assert np.isclose(equal.sum(),original_sum,rtol=1e-14)
        flux_null=[]; placement_null=[]
        for _ in range(32):
            hold=w.copy(); r_null=rr.copy()
            for g in blocks:
                if len(g)>1:
                    hold[g]=rng.permutation(w[g])
                    r_null[g]=rng.permutation(rr[g])
            assert np.isclose(hold.sum(),original_sum,rtol=1e-14)
            flux_null.append([float(hold[core].sum()/original_sum),cross_moment(*orig_edge,hold)])
            null_theta=polar_track(r_null,radii,phase,aa)+offsets
            sxy=np.stack((r_null*np.cos(null_theta),r_null*np.sin(null_theta)*cos_incl),axis=1)
            assert np.allclose(np.sort(r_null),np.sort(rr),atol=0.,rtol=0.)
            p_edge=pair_index(sxy)
            placement_null.append([float(p_edge.shape[1]/(len(rr)*(len(rr)-1)/2)),
                                   cross_moment(*p_edge,w),*cluster_match(sxy,w,cluster_tree)])
        analysis[pop] = {
            "point_count":int(keep.sum()),
            "number_of_cells_age025_rad5_arm_branch":len(blocks),
            "count_in_cells_with_2_or_more_points":sum(len(g) for g in blocks if len(g)>1),
            "baseline_core_count_and_flux_fraction":[float(core.mean()),float(w[core].sum()/original_sum)],
            "equalized_cell_weights_core_flux_fraction":float(equal[core].sum()/original_sum),
            "baseline_count_and_flux_pair_fraction_at_2_5arcsec":[float(orig_edge.shape[1]/(len(rr)*(len(rr)-1)/2)),cross_moment(*orig_edge,w)],
            "equalized_cell_weights_flux_pair_fraction":cross_moment(*orig_edge,equal),
            "within_stratum_luminosity_permutation_core_flux_and_pair_percentiles":np.quantile(flux_null,[.10,.50,.90],axis=0).T.tolist(),
            "within_stratum_radial_permutation_count_and_flux_pairs_then_cluster_count_and_flux_percentiles":
                np.quantile(placement_null,[.10,.50,.90],axis=0).T.tolist(),
            "baseline_near_macro_young_cluster_count_and_flux_fraction_at_2_5arcsec":cluster_match(p_sky,w,cluster_tree),
        }

    conditioned_rows=[]
    for l,h in [(65,95),(95,125)]:
        for arm_id in sorted(set(arm)):
            for branch_name,branch_id in [("shared-hub",2),("analytic-arm",3)]:
                selected=radial&poss&(d<=20)&(rad>=l)&(rad<h)&(arm==arm_id)&(branch==branch_id)&(packed_age<7)
                n=int(selected.sum())
                in_core=selected&(d<=2)
                conditioned_rows.append({"radial_arcsec":[l,h],"arm":int(arm_id),"branch":branch_name,"count":n,
                    "core_count_fraction":float(in_core.sum()/n) if n else None,
                    "core_flux_fraction":float(amp[in_core].sum()/amp[selected].sum()) if n else None})
    genealogy={}
    for key,index in [("shared-hub",2),("analytic-arm",3)]:
        k=radial&(d<=20)&(branch==index)
        k_y=k&(packed_age<7.)
        t_clock=trace[k,4]; t_age=trace[k,12]
        used=np.unique(trace[k_y,2]) if index==2 else []
        h_count=(np.unique(trace[k_y,2],return_counts=True)[1] if index==2 else [])
        genealogy[key]={
            "count":int(k.sum()),"young_count":int(k_y.sum()),
            "placement_clock_myr_q10_q50_q90":pct(t_clock),
            "packet_age_log10_yr_q10_q50_q90":pct(t_age),
            "corr_placement_clock_vs_packed_log_age":correlate(t_clock,packed_age[k]),
            "corr_lf_draw_vs_placement_clock":correlate(trace[k,8],t_clock),
            "abs_angle_jitter_radians_q10_q50_q90":pct(np.abs((trace[k,6]-trace[k,5]+np.pi)%(2*np.pi)-np.pi)),
            "young_hubs_used":len(used),
            "young_hub_max_source_count":int(max(h_count, default=0)),
        }
    results[seed]={
        "track_sha256":sha256(p.read_bytes()).hexdigest(),
        "native_signed_exp0147_fraction":signed["results"][seed]["arms"]["point"]["raw_signed_fraction"],
        "signed_0147_selector":"POINT_STAR archetype; same fixed campaign native point Y matches EXP-0098 camera-base-only for all three seeds",
        "corridors":corridors,"controlled":analysis,"placement_genealogy":genealogy,
        "held_arm_radius_branch_rows_under10Myr":conditioned_rows,
    }
print(json.dumps({
    "input_sha256":{name:sha256((here/f"{name}.json").read_bytes()).hexdigest()
                    for name in ("cpu-replay","exp0147-reference","exp0094-inputs","exp0090-dev-report")},
    "source_counts_provenance":"exact EXP-0067/0080 camera & packed EXP-0094/0072; all no dynamic sources",
    "dev_anchor":{
        "source":"EXP-0090 preapproved M51 SINGS I/R and matched F814W aggregate only",
        "shared_psf_fwhm_arcsec":dev["common_sky_fwhm_arcsec"],
        "known_input_sha256":{p:v for p,v in dev["input_sha256"].items() if "m51_sings_dev_common" in p or "/m51_arm_profiles/continuum_tracks" in p},
        "peak_densities_score_0_2_at_6arcsec":{
            name:[{"radial_arcsec":row["range_arcsec"],
                   "arm":row["counts"]["6.0"]["0.2"]["arm"]["peaks_per_primary_kpc"],
                   "side":row["counts"]["6.0"]["0.2"]["side"]["peaks_per_primary_kpc"]}
                  for row in item["strata"][:2]] for name,item in dev["maps"].items()
        }
    },
    "repetitions_per_held_control":32,
    "results":results,
},indent=2,allow_nan=False))
