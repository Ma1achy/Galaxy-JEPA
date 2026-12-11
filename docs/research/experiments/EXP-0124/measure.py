"""Summarize deterministic macro H II group occupancy and local offsets."""
import argparse
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree

OUT=Path(__file__).resolve().parent
RANGE_PC=(3800,5000)
SCALE=3700

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def quant(x):
    return np.percentile(x,[16,50,84,90]).tolist() if len(x) else None

def compact_groups(points,r):
    idx=points["parent"]>=0
    groups=Counter(points["parent"][idx])
    if not groups:
        return {}
    n=sum(groups.values())
    p=np.array(list(groups.values()))/n
    detail={}
    for k,value in groups.most_common(5):
        choose=points["parent"]==k
        xy=points["xy"][choose]
        detail[str(k)]={
            "count":value,"radius_pc_16_50_84_90":quant(r[choose]),
            "orientation_degrees_mod360":float(np.rad2deg(np.angle(np.mean(np.exp(1j*np.arctan2(xy[:,1],xy[:,0])))))%360),
        }
    return {"hub_count":n,"gma_count":len(groups),"largest_two_count":sum(v for _,v in groups.most_common(2)),
            "largest_two_fraction_of_hub_draws":float(sum(v for _,v in groups.most_common(2))/n),
            "group_effective_number_inverse_simpson":float(1/np.sum(p*p)),"top_gmas":detail}

def subset(rows, use=None, rr=None):
    xyz=np.array([z["xyz"] for z in rows])*SCALE
    if rr is None:
        rr=np.linalg.norm(xyz[:,:2],axis=1)
    mask=(rr>=RANGE_PC[0])&(rr<RANGE_PC[1])
    if use is not None:
        mask &= use
    idx=np.flatnonzero(mask)
    xyz=xyz[mask]
    r=rr[mask]
    points={"xy":xyz[:,:2],"parent":np.array([rows[i]["parent_gma"] if rows[i]["parent_gma"] is not None else -1 for i in idx])}
    out=compact_groups(points,r)
    counts=Counter((rows[i]["trialRoute"],rows[i]["parent_mode"]) for i in idx)
    cats={k+'_'+('main' if m==0 else 'spur' if m==1 else 'branch' if m==2 else 'flocc' if m==3 else 'none'):v
          for (k,m),v in counts.items()}
    sides=[abs(rows[i]["signed_delta_parent_main"]*r[j]/np.hypot(1.,rows[i]["tangentSlope"]))
           for j,i in enumerate(idx) if rows[i]["signed_delta_parent_main"] is not None]
    wide=[i for i in idx if rows[i]["trialHub"] is not None]
    par=[abs(rows[i]["traced_hub_offsets"]["dPar"])*SCALE for i in wide]
    perp=[abs(rows[i]["traced_hub_offsets"]["dPerp"])*SCALE for i in wide]
    hist=np.histogram(r,bins=np.arange(3800,5000+.001,120))[0]
    out.update({"n":len(idx),"route_and_parent_mode_counts":cats,
                "radial_120_pc_bin_counts":hist.tolist(),
                "maximum_120pc_bin_share":float(hist.max()/len(idx)),
                "absolute_linearized_normal_offset_to_inherited_main_arm_pc_16_50_84_90":quant(sides),
                "abs_tier3_tangent_displacement_pc_16_50_84_90":quant(par),
                "abs_tier3_normal_displacement_pc_16_50_84_90":quant(perp)})
    if len(idx)>1:
        nearest=cKDTree(xyz[:,:2]).query(xyz[:,:2],k=2)[0][:,1]
        out['intrinsic_disk_nearest_neighbour_pc_16_50_84_90']=quant(nearest)
    return out

def load_reference(exp):
    spec=importlib.util.spec_from_file_location('exp0122',exp/'measure.py')
    data=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(data)
    return data

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("worktree",type=Path)
    p.add_argument("exp0122",type=Path)
    p.add_argument("exp0119",type=Path)
    a=p.parse_args()
    ref=load_reference(a.exp0122)
    gate=json.loads((a.exp0119/"gate.json").read_text())
    footprint=ref.Footprint(a.worktree,gate)
    comparison=json.loads((a.exp0122/"report.json").read_text())
    source=json.loads((OUT/"trace.json").read_text())
    packed=json.loads((a.exp0122/"centres.json").read_text())
    modes=('trace','isotropic_offsets','tempered_hub','uniform_hub')
    f,axes=plt.subplots(3,len(modes),figsize=(14,10.5),constrained_layout=True)
    result={}
    for si,(seed,bundle) in enumerate(source["rows"].items()):
        baseline=bundle["trace"]
        assert baseline["all_packed_sha256"]==packed["rows"][seed]["full_packed_sha256"]
        assert baseline["all_packed_sha256"]==comparison["generator"][seed]["full_packed_sha256"]
        result[seed]={}
        for j,mode in enumerate(modes):
            active=bundle[mode]
            rows=active["centres"]
            pre=baseline["centres"]
            assert active["parent_rows"]==baseline["parent_rows"]
            assert all(u["uid"]==v["uid"] and u["trialRoute"]==v["trialRoute"] for u,v in zip(rows,pre,strict=True))
            # The scratch controls never move a non-hub emitter.
            assert all(u["xyz"]==v["xyz"] for u,v in zip(rows,pre) if u["trialRoute"]!="hub")
            if mode=="isotropic_offsets":
                assert all(u["trialHub"]==v["trialHub"] for u,v in zip(rows,pre))
            if mode=="tempered_hub":
                assert all(u["parent_mode"]==v["parent_mode"] and u["parent_arm"]==v["parent_arm"]
                           and int(u["traced_hub_offsets"]["rHub"]/.30)==int(v["traced_hub_offsets"]["rHub"]/.30)
                           for u,v in zip(rows,pre) if u["trialRoute"]=="hub")
            xyz=np.array([r["xyz"] for r in rows])*SCALE
            projected=xyz[:,:2].copy()
            projected[:,1]*=np.cos(ref.M61_INC)
            projected[:,1]-=xyz[:,2]*np.sin(ref.M61_INC)
            ch=footprint.accept(ref.sky_points(projected))
            plane=projected/np.array([1.,np.cos(ref.M61_INC)])
            rr=np.linalg.norm(plane,axis=1)
            count=subset(rows,use=ch,rr=rr)
            radial=(rr>=3800)&(rr<5000)
            labels=np.array([f"GMA {r['parent_gma']}" if r["parent_gma"] is not None else "Direct or spur" for r in rows])
            chart=axes[si,j]
            gmas=sorted({int(r["parent_gma"]) for r in rows if r["parent_gma"] is not None})
            for tag in sorted(set(labels[radial&ch])):
                use=radial&ch&(labels==tag)
                if tag.startswith("GMA "):
                    color=plt.cm.tab20(gmas.index(int(tag.split()[1]))%20)
                else:
                    color="#000000"
                chart.scatter(*(plane[use].T/1000),s=9,c=[color],alpha=.73)
            for lo in [3.8,5.]:
                chart.add_patch(plt.Circle((0,0),lo,fill=False,color="gray",ls=":",linewidth=.7))
            chart.set(xlim=(-5.3,5.3),ylim=(-5.3,5.3),aspect='equal')
            chart.set_title(f"Seed {seed} • {mode.replace('_',' ')} • {count['n']}",fontsize=9)
            result[seed][mode]={"intrinsic_faceon":subset(rows),
                "known_M61_optical_mask_fixed_phase":count,
                "sha256":active["all_packed_sha256"],
                "allgalaxy_n":len(rows),
                "allgalaxy_sampler_modes":dict(Counter(r["trialRoute"] for r in rows)),
                "total_unique_gma_parents":len(active["parent_rows"]),
                "hii_with_different_tier3_hub_from_baseline":sum(u["trialHub"]!=v["trialHub"] for u,v in zip(rows,pre)),
                "hii_with_different_gma_from_baseline":sum(u["parent_gma"]!=v["parent_gma"] for u,v in zip(rows,pre))}
            if mode=='trace':
                old=comparison["windows"]["3.8-5.0"]["synthetic"][seed]["3700.0"]["angular_rotations"]["0.0"]["n"]
                assert count["n"]==old
        plan=baseline["parent_rows"]
        for part in result[seed].values():
            for field in ("intrinsic_faceon","known_M61_optical_mask_fixed_phase"):
                for key,gma in part[field]["top_gmas"].items():
                    row=plan[int(key)]
                    gma.update({"parent_cylindrical_radius_kpc":row["r"]*SCALE/1000,"parent_shock_phase_degrees":float(np.rad2deg(row["phi"])%360),"parent_arm":row["armIdx"],"parent_mode":row["mode"]})
    f.suptitle("Macro H II centres by inherited GMA • 3.8–5.0 kpc • one fixed optical aperture phase")
    f.savefig(OUT/"parent_arcs.png",dpi=130)
    (OUT/"report.json").write_text(json.dumps({
        "archive_hashes":{"EXP-0122 geometry":digest(a.exp0122/"report.json"),"EXP-0122 exact macro centres":digest(a.exp0122/"centres.json"),
                          "EXP-0119 optical gate":digest(a.exp0119/"gate.json"),"raw_synthetic_trace":digest(OUT/"trace.json"),
                          "EXP-0067 control sources":source["source_manifest_sha256"]},
        "intrinsic_arm_normal_method":"First-order r times wrapped phase approximation, de-scaled by sqrt(1+(dphi/dlnr)^2); excludes spur and branch.",
        "physical_window_pc":RANGE_PC,"source_scale_pc":SCALE,"cases":result,
    },indent=2,allow_nan=False)+"\n")

if __name__=="__main__": main()
