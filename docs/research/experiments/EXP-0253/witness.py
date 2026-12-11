"""Fresh tile-local prefix comparison and renderer declared byte-budget audit."""
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
import re
import sys

import numpy as np

root=Path(__file__).resolve().parent
work,p41,p45,p48=map(Path,sys.argv[1:5])
sys.path.insert(0,str(p45))
import stress as optical
from layout import Layout

blob=(root/"design.json").read_bytes()
sha=sha256(blob).hexdigest()
assert sha==(root/"design.sha256").read_text().split()[0]
d=json.loads(blob)
prior=(p48/"summary.json").read_bytes()
prev=sha256(prior).hexdigest()
assert f"{prev}  summary.json" in (p48/"manifest.sha256").read_text().splitlines()
assert json.loads(prior)["prefix"]["0.1"]["within_1pct"]==48

N=optical.n
X,Y=optical.X,optical.Y
night=optical.gh
def scenes(case):
    count=case["count"]
    k=case["kind"]
    r=np.random.default_rng(case["seed"])
    if k=="zero":
        return []
    values=[]
    for j in range(count):
        if k=="needle":
            widths=[1.24,.88,.020]; angles=[.38,.49]; x,y,z=.05,-.02,.075; tau=1.25
        elif k=="projected":
            widths=[.24,.055,.021+j*.008]; angles=[.18*(-1)**j,.58*(-1)**j]; x,y,z=(-1)**j*.26,-.30+j*.6,(-1)**j*.08; tau=.94+j*.47
        elif k=="mixed":
            widths=[float(r.uniform(.62,1.3)),float(r.uniform(.48,1.15)),(.035,.075,.14,.22)[j]]
            angles=[float(r.uniform(-.45,.45)),float(r.uniform(-.48,.49))]
            x,y,z=float(r.uniform(-.36,.35)),float(r.uniform(-.19,.20)),float(r.uniform(-.32,.32))
            tau=float(r.uniform(.60,1.23))
        elif k=="islands":
            widths=[float(r.uniform(.085,.154)),float(r.uniform(.065,.10)),float(r.uniform(.035,.08))]
            angles=[float(r.uniform(-.42,.42)),float(r.uniform(-.58,.58))]
            x,y,z=(-1)**j*float(r.uniform(.71,1.28)),(-1)**(j//2)*float(r.uniform(.20,.39)),float(r.uniform(-.42,.42))
            tau=float(r.uniform(.34,.81))
        else:
            widths=[float(r.uniform(.72,1.39)),float(r.uniform(.45,1.09)),float(r.uniform(.019,.095))]
            angles=[float(r.uniform(-.54,.55)),float(r.uniform(-.64,.65))]
            x,y,z=float(r.uniform(-.30,.30)),float(r.uniform(-.16,.16)),float(r.uniform(-.44,.44))
            tau=float(r.uniform(.43,1.16))
        values.append([x,y,z,*widths,*angles,tau])
    return values

def bounds():
    path=work/"web/src/photometric/renderer.ts"
    s=path.read_text()
    def integer(name):
        return int(re.search(r"const "+name+r" = (\d+);",s)[1])
    dims=[integer("EXT_VOL_N"+axis) for axis in "XYZ"]
    static_texture=math.prod(dims)*8
    atomic=math.prod(dims)*4
    assert "format: 'rgba16float'" in s and "size: EXT_VOL_NX * EXT_VOL_NY * EXT_VOL_NZ * 4" in s
    assert "const TILE_ENTRY_BYTES = Uint32Array.BYTES_PER_ELEMENT" in s
    return {"renderer_code_sha256":sha256(path.read_bytes()).hexdigest(),"atlas_dimensions":dims,
            "rgba16float_nominal_payload_bytes":static_texture,"u32_accumulator_bytes":atomic,
            "both_nominal_payload_bytes":static_texture+atomic,
            "default_u32_tile_list_bytes":4*integer("DEFAULT_MAX_TILE_PAIRS"),
            "target_u32_tile_list_bytes":4*integer("TARGET_MAX_TILE_PAIRS"),
            "runtime_allocation_is_not_measured":True}

def eligible_sources(branch,case):
    return [r for r in optical.sources[branch] if abs(r[0])>=case["x_gap"]-1e-8]

def field(scene,case):
    clouds=optical.veils(scene) if scene else []
    for branch in d["branches"]:
        sources=eligible_sources(branch,case)
        for eye in d["eye_z"]:
            yield branch,eye,sources,clouds

def query(case,branch,eye,rows,clouds,save=False):
    sign=-np.sign(eye)
    active=np.zeros_like(X,dtype=bool)
    for _,_,_,part,f in rows:
        active[part]|=f>0
    layouts={k:Layout(k,d,X,Y,active,clouds,eye,optical.calc_columns) for k in d["formats"]}
    names=("exact","oracle96","exact_five","clear",*layouts)
    outputs={name:np.zeros_like(X) for name in names}
    sigma=case["emitter_sigma"]
    w5=night[5][1]
    queries=0
    for x,y,z,part,f in rows:
        yy,xx=np.nonzero(f>0)
        ys=yy+part[0].start
        xs=xx+part[1].start
        queries+=len(ys)*5
        density=f[yy,xx]
        outputs["clear"][ys,xs]+=density
        if clouds:
            cm,ct,w=optical.calc_columns(clouds,X[ys,xs],Y[ys,xs])
            cmi,cti=cm[:,:,None],ct[:,:,None]
            for key,order in (("exact",160),("oracle96",96),("exact_five",5)):
                nodes,weights=night[order]
                g=optical.finite_values(nodes,z,sigma,sign,eye,cmi,cti,w)
                t=np.sum(np.exp(-np.sum(g,axis=0))*weights[:,None,None],axis=0).ravel()
                outputs[key][ys,xs]+=density*t
        else:
            for key in ("exact","oracle96","exact_five"):
                outputs[key][ys,xs]+=density
        for key,a in layouts.items():
            g=a.evaluate(xs,ys,z+night[5][0]*sigma,X,Y)
            t=np.sum(np.exp(-g.astype(np.float64))*w5[:,None],axis=0)
            t=np.where(np.any(g!=0.,axis=0),t,1.)
            outputs[key][ys,xs]+=density*t
    sim={key:optical.obs_plane(value) for key,value in outputs.items()}
    l1={key:{"to_exact160":optical.l1(sim["exact"],v),"to_exact5":optical.l1(sim["exact_five"],v)}
        for key,v in sim.items() if key not in ("exact","oracle96","clear")}
    drift=optical.l1(sim["exact"],sim["oracle96"])
    interpolation_precision={
        "uniform_half_vs_same_grid_f32_roi_L1":optical.l1(sim["uniform-f32"],sim["uniform-packed-half"]),
        "adaptive_half_vs_same_knots_f32_roi_L1":optical.l1(sim["adaptive-f32"],sim["adaptive-packed-half"])}
    if not clouds:
        assert all(np.array_equal(im,sim["clear"]) for im in sim.values())
    assert all(im.max()<=sim["clear"].max()+1e-11 and im.min()>=-1e-12 for im in sim.values())
    assert drift<1e-5
    out={"case":case["id"],"branch":branch,"observer_z":eye,"unique_attenuating_owners":len(clouds),
         "emitters":len(rows),"illuminated_pixels":int(np.count_nonzero(active)),
         "positive_emitter_pixel_five_node_queries":queries,
         "full_direct_five_owner_evaluations":queries*len(clouds),
         "independent_finite_column_max_abs_error":optical.direct_cloud_crosscheck(clouds) if clouds else 0.,
         "exact96_to_exact160_roi_L1":drift,"positive_flux_hash":sha256(outputs["clear"].astype(">f8").tobytes()).hexdigest(),
         "f32_half_storage_differences":interpolation_precision,
         "quality":l1,"layouts":{k:x.report() for k,x in layouts.items()}}
    return (out,sim,layouts) if save else out

def main():
    rows=[]
    renders={}
    for case in d["owners_and_fresh_cases"]:
        sc=scenes(case)
        for b,e,emit,cloud in field(sc,case):
            keep=case["id"] in ("one_depth_needle","four_oblique_widths","twelve_narrow_overlaps") and b=="fixed_order" and e==-4
            observed=query(case,b,e,emit,cloud,keep)
            if keep:
                q,im,lay=observed
                renders.update({case["id"]+"_"+k:im[k] for k in ("exact","exact_five",*lay)})
                if len(sys.argv)>5 and case["id"]=="four_oblique_widths":
                    x=Path(sys.argv[5]);x.mkdir(exist_ok=True,parents=True)
                    for fmt,v in lay.items():
                        for i,f in enumerate(v.payload):
                            (x/f"{fmt}-{i}.bin").write_bytes(f)
            else:
                q=observed
            q["veil_parameters"]=sc
            rows.append(q)
    for case in d["owners_and_fresh_cases"]:
        for eye in d["eye_z"]:
            pair=[r for r in rows if r["case"]==case["id"] and r["observer_z"]==eye]
            assert len(pair)==2
            for fmt in d["formats"]:
                assert pair[0]["layouts"][fmt]["payload_sha256"]==pair[1]["layouts"][fmt]["payload_sha256"]
        assert len({r["positive_flux_hash"] for r in rows if r["case"]==case["id"]})==1
    print(json.dumps({"state":"preregistered manufactured CPU tile-prefix diagnostic only",
                      "design_sha256":sha,"exp0248_published_summary_sha256":prev,
                      "renderer_declared_budgets":bounds(),"witness_rows":rows,
                      "actual_positive_clear_hash_same_across_branches_signs":True,
                      "prefix_stream_identical_for_same_view_across_depth_only_branches":True,
                      "raw_synthetic_arrays_reported_separately":True},indent=2))
    if len(sys.argv)>5:
        np.savez_compressed(Path(sys.argv[5])/"synthetic-images.npz",**renders)

if __name__=="__main__":
    main()
