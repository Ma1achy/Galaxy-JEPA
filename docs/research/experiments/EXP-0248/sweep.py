"""Fresh manufactured ranking and shared depth-prefix controls; CPU-only."""
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import ndtr

work,p41,p45=map(Path,sys.argv[1:4])
sys.path.insert(0,str(p45))
import stress as optical

here=Path(__file__).resolve().parent
raw=(here/"design.json").read_bytes()
digest=sha256(raw).hexdigest()
assert digest==(here/"design.sha256").read_text().split()[0]
d=json.loads(raw)
prespec=d["scenes"]
score_opts=("footprint","footprint_overlap")
rows_base=optical.sources
ys,xs=optical.Y,optical.X
nd=optical.n
nrows=len(rows_base["crossing"])
assert nrows==142
evalsource=p45/"stress.py"
method_src=evalsource.read_bytes()
method_sha=sha256(method_src).hexdigest()
assert f"{method_sha}  stress.py" in (p45/"manifest.sha256").read_text().splitlines()

def finite_positive_case(offset,index,split):
    rng=np.random.default_rng(np.random.SeedSequence([prespec["generator_seed"],offset,0]))
    bright=np.random.default_rng(np.random.SeedSequence([prespec["generator_seed"],offset,71]))
    owners=prespec["owners_by_offset_mod4"][offset%4]
    regime=prespec["regime_by_sequential_index_mod4"][index%4]
    if regime=="diffuse_low":
        sigma=(.045,.085); widths=(.12,.24); depth_range=.31; angle=.22; tau=(.35,.68)
    elif regime=="compact_thick":
        sigma=(.105,.17); widths=(.065,.115); depth_range=.20; angle=.18; tau=(1.15,1.90)
    elif regime=="mixed_crowding":
        sigma=(.065,.12); widths=(.075,.21); depth_range=.25; angle=.34; tau=(.55,1.30)
    elif regime=="tilted_competing":
        sigma=(.055,.115); widths=(.075,.25); depth_range=.34; angle=.48; tau=(.60,1.26)
    centres=np.linspace(-depth_range,depth_range,owners)+rng.uniform(-.055,.055,owners)
    rng.shuffle(centres)
    cloud_rows=[]
    for index,z in enumerate(centres):
        rot_sign=(+1 if index%2 else -1)
        sx,sy=rng.uniform(1.04,1.55,2)
        ax=rot_sign*rng.uniform(.04,angle)
        ay=-rot_sign*rng.uniform(.07,angle)
        prev=[float(rng.uniform(-.29,.32)),float(rng.uniform(-.19,.19)),float(z),
              float(sx),float(sy),float(rng.uniform(*widths)),float(ax),float(ay),float(rng.uniform(*tau))]
        cloud_rows.append(prev)
    sigma_source=float(rng.uniform(*sigma))
    luminosity=np.clip(np.exp(bright.normal(0.,.42,nrows)),.48,2.0)
    return {"id":f"{split}-{offset}","split":split,"regime":regime,"veils":cloud_rows,
            "emitter_depth_sigma":sigma_source,"brightness_positive_multipliers":luminosity}

def case_rows(case,branch):
    lum=case["brightness_positive_multipliers"]
    return [(x,y,z,region,f*lum[i]) for i,(x,y,z,region,f) in enumerate(rows_base[branch])]

def footprint_score(rows,clouds,sigma,with_overlap):
    sx,sy=optical.sx,optical.sy
    xx=np.array([x for x,_,_,_,_ in rows])[:,None]+np.array([0.,sx,-sx,0.,0.])[None,:]
    yy=np.array([y for _,y,_,_,_ in rows])[:,None]+np.array([0.,0.,0.,sy,-sy])[None,:]
    zz=np.array([z for _,_,z,_,_ in rows])
    keys=np.array([v["centre"][2] for v in clouds])
    emitted=np.array([float(f.sum()) for _,_,_,_,f in rows])
    mode,tau,w=optical.calc_columns(clouds,xx,yy)
    weights=np.array([.4,.15,.15,.15,.15])
    all_scores=[]
    for sign in (-1.,1.):
        depth=sign*(zz[None,:,None]-mode)
        mean=ndtr(depth/np.hypot(w[:,None,None],sigma))
        old=(sign*np.rint((zz[None,:]-keys[:,None])*2000)>=0)[:,:,None]
        within_term_tau=tau*mean
        # Sky estimate of other foreground terms, not the eventual target.
        other=np.sum(within_term_tau,axis=0)[None]-within_term_tau
        overlap=np.exp(-other) if with_overlap else 1.
        impact=np.abs(np.exp(-within_term_tau)-np.exp(-tau*old))*overlap
        all_scores.append(np.sum(impact*weights[None,None,:],axis=2)*emitted[None,:])
    scores=np.maximum(*all_scores)
    order=np.argsort(-scores,axis=0,kind="stable")[:2]
    s=np.take_along_axis(scores,order,axis=0).sum(axis=0)
    ranked=np.argsort(-s,kind="stable")
    def choose(cap):
        keep=ranked[:int(cap*len(rows))]
        return {int(i):tuple(sorted(int(k) for k in order[:,i])) for i in keep}
    return choose

def table_builder(rows,clouds,eye,step):
    lower,upper=d["prefix_methods"]["depth_domain"]
    grid=np.linspace(lower,upper,round((upper-lower)/step)+1)
    mask=np.zeros((nd,nd),dtype=bool)
    for _,_,_,region,f in rows:
        mask[region]|=f>0
    sign=-np.sign(eye)
    m,tau,w=optical.calc_columns(clouds,xs[mask],ys[mask])
    start=ndtr(sign*(eye-m)/w[:,None])
    result=np.zeros((len(grid),nd,nd))
    values=ndtr(sign*(grid[:,None,None]-m[None,:])/w[None,:,None])-start[None,:]
    result[:,mask]=np.sum(tau[None,:]*np.maximum(0.,values),axis=1)
    return result,int(mask.sum()*len(grid)*len(clouds)),len(grid)

def eval_table(table,step,z,part):
    lower,upper=d["prefix_methods"]["depth_domain"]
    f=(z-lower)/step
    j=np.floor(f).astype(int)
    q=f-j
    assert np.all(j>=0) and np.all(j<table.shape[0]-1)
    return table[(j,*part)]*(1-q[:,None,None])+table[(j+1,*part)]*q[:,None,None]

def discrete_scope(case,branch,eye,selections,depth_steps=(),keep=False):
    rows=case_rows(case,branch)
    clouds=optical.veils(case["veils"])
    atten=optical.linear_screen_transmission(clouds,eye)
    s=case["emitter_depth_sigma"]
    keys=np.array([v["centre"][2] for v in clouds])
    sign=-np.sign(eye)
    items={k:table_builder(rows,clouds,eye,k) for k in depth_steps}
    image={k:np.zeros((nd,nd)) for k in ("exact","oracle96","clear","centre","exact_full_five",*selections,
           *(f"prefix{step}" for step in depth_steps))}
    nonzero_footprint_pixels=np.zeros(len(rows),dtype=int)
    total_rays=0
    for i,(x,y,z,part,f) in enumerate(rows):
        nz=int(np.count_nonzero(f))
        nonzero_footprint_pixels[i]=nz
        total_rays+=nz
        cm,ct,w=optical.calc_columns(clouds,xs[part],ys[part])
        near=sign*np.rint((z-keys)*2000)>=0
        zero=ndtr(sign*(eye-cm)/w[:,None,None])
        full=ct*(1.-zero)
        x0=np.exp(-np.sum(full[near],axis=0))
        for label,order in (("exact",160),("oracle96",96),("exact_full_five",5)):
            nodes,weight=optical.gh[order]
            tau=optical.finite_values(nodes,z,s,sign,eye,cm,ct,w)
            trans=np.sum(np.exp(-np.sum(tau,axis=0))*weight[:,None,None],axis=0)
            image[label][part]+=f*trans
        image["clear"][part]+=f
        image["centre"][part]+=f*x0
        memo={():x0}
        for name,ids in selections.items():
            chosen=ids.get(i,())
            if chosen not in memo:
                chosen_mask=np.isin(np.arange(len(clouds)),chosen)
                step=np.sum(full[near&~chosen_mask],axis=0)
                nn,ww=optical.gh[5]
                q=optical.finite_values(nn,z,s,sign,eye,cm[chosen_mask],ct[chosen_mask],w[chosen_mask])
                t=np.sum(np.exp(-(step[None]+np.sum(q,axis=0)))*ww[:,None,None],axis=0)
                assert np.min(t)>0 and np.max(t)<=1+1e-12
                memo[chosen]=t
            image[name][part]+=f*memo[chosen]
        if items:
            nn,ww=optical.gh[5]
            z_nodes=z+nn*s
            for step,(table,_,_) in items.items():
                interpolated=eval_table(table,step,z_nodes,part)
                trans=np.sum(np.exp(-interpolated)*ww[:,None,None],axis=0)
                image[f"prefix{step}"][part]+=f*trans
    obs={k:optical.obs_plane(v) for k,v in image.items()}
    target=obs["exact"]
    converged=optical.l1(target,obs["oracle96"])
    if converged>=1e-6:
        raise ValueError(f"Independent quadrature convergence failed {case['id']} {branch} {eye} {converged}")
    individual={}
    for name,scope in selections.items():
        pairs=sum(map(len,scope.values()))
        rays=sum(int(nonzero_footprint_pixels[r])*len(ids) for r,ids in scope.items())
        footprint_ranking="footprint" in name
        individual[name]={"roi_l1":optical.l1(target,obs[name]),"selected_emitters":len(scope),
                          "corrected_pairs":pairs,"conditional_pair_pixel_nodes":5*rays,
                          "score_cloud_depth_probes_both_signs":len(rows)*len(clouds)*(10 if footprint_ranking else 2)}
    shared={str(step):{"roi_l1":optical.l1(target,obs[f"prefix{step}"]),"depth_planes":count,
                       "atlas_screen_column_evaluations":works,"emitter_pixel_linear_lookups_and_exponentials":5*total_rays}
            for step,(_,works,count) in items.items()}
    cw=obs["clear"]
    assert np.all(cw>=0) and all(np.max(im-cw)<1e-12 for im in obs.values())
    result={"case":case["id"],"regime":case["regime"],"branch":branch,"observer_z":eye,"opacity_owners":len(clouds),
            "finite_column_crosscheck_abs_error":optical.direct_cloud_crosscheck(clouds),
            "oracle_relative_L1_96_to_160":converged,"centre_roi_l1":optical.l1(target,obs["centre"]),
            "direct_full_five_roi_l1":optical.l1(target,obs["exact_full_five"]),
            "direct_full_five_conditional_pair_pixel_nodes":5*total_rays*len(clouds),
            "clear_intrinsic_plane_sha256":sha256(image["clear"].astype(">f8").tobytes()).hexdigest(),
            "independent_emitter_amplitude_sum":float(sum(f.sum() for _,_,_,_,f in rows)),
            "one_once_per_owner_full_transmission_sha256":sha256(atten.astype(">f8").tobytes()).hexdigest(),
            "sparse":individual,"coarse_shared_prefix":shared}
    return (result,obs) if keep else result

def arrange(case,branch,worthy,cap_list):
    rows=case_rows(case,branch)
    clouds=optical.veils(case["veils"])
    routed={}
    old=optical.anchors(rows,clouds,case["emitter_depth_sigma"],[2.])
    routed["prior-0.22"]=old[2.]["selected"]
    for variant in worthy:
        select=footprint_score(rows,clouds,case["emitter_depth_sigma"],variant=="footprint_overlap")
        for cap in cap_list:
            routed[variant+"-"+str(cap)]=select(cap)
    return routed

def main():
    cases={}
    for split in ("calibration","held"):
        cases[split]=[finite_positive_case(offset,i,split)
                      for i,offset in enumerate(prespec[split+"_seed_offsets"])]
    calibration=[]
    for a,b in product(cases["calibration"],rows_base):
        scopes=arrange(a,b,score_opts,[.22])
        for eye in prespec["observer_signs_world_z"]:
            calibration.append(discrete_scope(a,b,eye,scopes))
    scores={opt:max(q["sparse"][opt+"-0.22"]["roi_l1"] for q in calibration) for opt in score_opts}
    chosen=min(scores,key=scores.__getitem__)
    records,images=[],{}
    for a,b in product(cases["held"],rows_base):
        scopes=arrange(a,b,[chosen],d["sparse_methods"]["caps_emitter_fractions"])
        for e in prespec["observer_signs_world_z"]:
            keep=e==-4 and b=="fixed_order" and a["id"] in ("held-233","held-281","held-383","held-487")
            result=discrete_scope(a,b,e,scopes,d["prefix_methods"]["coarse_depth_steps"],keep)
            if keep:
                record,obs=result
                images.update({a["id"]+"_"+k:obs[k] for k in ("exact","centre",chosen+"-0.22","prefix0.2")})
            else:
                record=result
            records.append(record)
    for case in cases["calibration"]+cases["held"]:
        one=[r for r in calibration+records if r["case"]==case["id"]]
        assert len({r["clear_intrinsic_plane_sha256"] for r in one})==1
        assert len({r["independent_emitter_amplitude_sum"] for r in one})==1
        for eye in prespec["observer_signs_world_z"]:
            assert len({r["one_once_per_owner_full_transmission_sha256"] for r in one if r["observer_z"]==eye})==1
    if len(sys.argv)>4:
        np.savez_compressed(sys.argv[4],**images)
    print(json.dumps({"status":"CPU manufactured sweep only","preregistered_design_sha256":digest,
                      "verified_EXP0245_analytic_source_sha256":method_sha,
                      "calibration_worst_score_L1_at_same_cap":scores,"frozen_new_score":chosen,
                      "case_geometry":{k:[{name:(val.tolist() if isinstance(val,np.ndarray) else val)
                                           for name,val in case.items()} for case in v] for k,v in cases.items()},
                      "calibration":calibration,"held":records,"all_methods_keep_same_source_luminosity_and_owners":True},indent=2))

if __name__=="__main__":
    main()
