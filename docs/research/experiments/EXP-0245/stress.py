"""Manufactured multi-owner prefix: capped partial replacement, exact shared-depth oracle."""
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.special import ndtr

here=Path(__file__).resolve().parent
work,p41=map(Path,sys.argv[1:3])
sys.path.insert(0,str(work/"tools/realism_loop"))
from detector_psf_reference import integrate_detector_pixels
from gaussian_transport_reference import gaussian_ray_optical_depth

prior=(p41/"report.json").read_bytes()
prior_sha=sha256(prior).hexdigest()
assert f"{prior_sha}  report.json" in (p41/"manifest.sha256").read_text().splitlines()
assert json.loads(prior)["frozen_selected_multiplier"]==3.
draw=(here/"design.json").read_bytes()
dh=sha256(draw).hexdigest()
assert dh==(here/"design.sha256").read_text().split()[0]
d=json.loads(draw)
g=d["scene_grid"]
c=d["candidate"]
n=g["side"]
fine,pix=g["fine_sample"],g["detector_sample"]
orig=n//2
sky=(np.arange(n)-orig)*fine
det=(np.arange(n)-orig)*pix
X,Y=np.meshgrid(sky,sky)
DX,DY=np.meshgrid(det,det)
lo,hi=d["fixed_detector_roi"]["world_x"]
yl,yh=d["fixed_detector_roi"]["world_y"]
roi=(DX+g["chart_centre_x"]>=lo-1e-9)&(DX+g["chart_centre_x"]<=hi+1e-9)&(DY>=yl-1e-9)&(DY<=yh+1e-9)
sx,sy=g["projected_sigma_x"],g["projected_sigma_y"]
gh={k:(u*np.sqrt(2),w/np.sqrt(np.pi)) for k in (5,96,160) for u,w in [hermgauss(k)]}

def veils(rows):
    out=[]
    for row in rows:
        x,y,z,ax,ay,az,rx,ry,tau=row
        vx=np.array([[1,0,0],[0,np.cos(rx),-np.sin(rx)],[0,np.sin(rx),np.cos(rx)]])
        vy=np.array([[np.cos(ry),0,np.sin(ry)],[0,1,0],[-np.sin(ry),0,np.cos(ry)]])
        r=vy@vx
        precision=r@np.diag(1/np.array([ax,ay,az])**2)@r.T
        projected=precision[:2,:2]-np.outer(precision[:2,2],precision[2,:2])/precision[2,2]
        cond=1/np.sqrt(precision[2,2])
        slope=-precision[2,:2]/precision[2,2]
        out.append({"centre":np.array([x,y,z]),"axes":np.array([ax,ay,az]),"rotation":r,
                    "conditional_sigma":cond,"slope":slope,"projected_precision":projected,
                    "central_tau":tau,"peak_extinction":tau/(np.sqrt(2*np.pi)*cond)})
    return out

def calc_columns(clouds,x,y):
    modes,totals,widths=[],[],[]
    for v in clouds:
        u=x-v["centre"][0]
        w=y-v["centre"][1]
        P=v["projected_precision"]
        tau=v["central_tau"]*np.exp(-.5*(P[0,0]*u*u+2*P[0,1]*u*w+P[1,1]*w*w))
        modes.append(v["centre"][2]+v["slope"][0]*u+v["slope"][1]*w)
        totals.append(tau)
        widths.append(v["conditional_sigma"])
    return np.asarray(modes),np.asarray(totals),np.asarray(widths)

def emitter_rows(branch):
    xmin,xmax,step=[g[k] for k in ("emitter_x_min","emitter_x_max","emitter_x_step")]
    x=np.linspace(xmin,xmax,round((xmax-xmin)/step)+1)
    z=g["ridge_depth_half_range"]*np.tanh(x/g["depth_bend_scale_x"])
    zf=(z,-z) if branch=="crossing" else (-abs(z),abs(z))
    rows=[]
    for index,y in enumerate(g["ridge_y"]):
        for xc,depth in zip(x,zf[index]):
            cols=np.searchsorted(sky,[xc-6*sx,xc+6*sx])
            lines=np.searchsorted(sky,[y-6*sy,y+6*sy])
            sub=(slice(*lines),slice(*cols))
            q=((X[sub]-xc)/sx)**2+((Y[sub]-y)/sy)**2
            amp=step/(np.sqrt(2*np.pi)*sx)*np.exp(-.5*(xc/g["x_envelope_sigma"])**2)
            rows.append((xc,y,depth,sub,np.where(q<=36.,amp*np.exp(-.5*q),0.)))
    return rows

sources={key:emitter_rows(key) for key in ("crossing","fixed_order")}
assert np.array_equal([r[4].sum() for r in sources["crossing"]],[r[4].sum() for r in sources["fixed_order"]])

def anchors(rows,clouds,emitter_sig,multipliers):
    xx=np.array([r[0] for r in rows])
    yy=np.array([r[1] for r in rows])
    zz=np.array([r[2] for r in rows])[None,:]
    cmode,tau,width=calc_columns(clouds,xx,yy)
    dz=zz-cmode
    legacy_z=np.array([r["centre"][2] for r in clouds])[:,None]
    diff_key=np.rint((zz-legacy_z)*2000).astype(int)
    base_score=[]
    for sign in (-1.,1.):
        conditional=ndtr(sign*dz/np.hypot(width[:,None],emitter_sig))
        baseline=(sign*diff_key>=0).astype(float)
        base_score.append(np.abs(conditional-baseline)*tau)
    score=np.maximum(*base_score)
    gain_sigma=np.sqrt(width**2+emitter_sig**2+np.array([(v["slope"][0]*sx)**2+(v["slope"][1]*sy)**2 for v in clouds]))
    ratio=np.abs(dz)/gain_sigma[:,None]
    limit=int(c["maximum_corrected_fraction_of_emitters"]*len(rows))
    assert limit==31
    result={}
    for m in multipliers:
        eligible=(ratio<=m)&(score>=c["minimum_effective_pair_score"])
        totals=eligible.sum(axis=0)
        candidates=[]
        for j in range(len(rows)):
            order=tuple(sorted(np.flatnonzero(eligible[:,j]),key=lambda i:(-score[i,j],i)))
            if order:
                candidates.append((-float(score[order[0],j]),j,order[:c["maximum_corrected_owner_terms_per_emitter"]]))
        ranked=sorted(candidates,key=lambda row:(row[0],row[1]))
        retain={j:tuple(sorted(order)) for _,j,order in ranked[:limit]}
        result[m]={"selected":retain,"uncapped":{j:tuple(np.flatnonzero(eligible[:,j])) for j in range(len(rows))},
                   "untrimmed_eligible_emitters":len(candidates),
                   "untrimmed_eligible_pairs":int(np.sum(eligible)),"emitter_owner_cap":limit,
                   "eligible_emitters_with_more_than_pair_cap":int(np.sum(totals>c["maximum_corrected_owner_terms_per_emitter"]))}
    return result

def finite_values(nodes,emitter_depth,sigma,view_sign,eye,cmodes,ctau,width):
    z=emitter_depth+sigma*nodes
    mu=cmodes[:,None]
    s=width[:,None,None,None]
    end=ndtr((view_sign*(z[None,:,None,None]-mu))/s)
    start=ndtr(view_sign*(eye-cmodes)/width[:,None,None])
    return ctau[:,None]*np.maximum(0.,end-start[:,None])

def linear_screen_transmission(clouds,eye):
    mu,full,width=calc_columns(clouds,X,Y)
    sign=-np.sign(eye)
    front=ndtr(sign*(eye-mu)/width[:,None,None])
    return np.exp(-np.sum(full*(1-front),axis=0))

def direct_cloud_crosscheck(clouds):
    # Exact general Gaussian finite-column implementation from the independent
    # repo oracle used at 8 bounded ray/endpoint probes for each synthetic veil.
    errors=[]
    for v,eye in product(clouds,(-4.,4.)):
        for skyx,skyy,endpt in ((-.35,-.38,-.26),(.10,.0,.17),(.3,.35,.03),(.50,-.2,.65)):
            sign=-np.sign(eye)
            mu,t,s=calc_columns([v],skyx,skyy)
            ours=(t*(ndtr(sign*(endpt-mu)/s)-ndtr(sign*(eye-mu)/s)))[0]
            exact=gaussian_ray_optical_depth(np.array([skyx,skyy,eye]),np.array([0.,0.,sign]),v["centre"],
                                             v["axes"],v["rotation"],v["peak_extinction"],stop=sign*(endpt-eye))
            errors.append(abs(ours-float(exact)))
    assert max(errors)<1e-12
    return max(errors)

def obs_plane(im):
    sigma=np.sqrt((g["nominal_detector_psf_fwhm"]/2.354820045)**2-pix**2/12)
    blurred=gaussian_filter(im,sigma/fine,mode="constant",truncate=5)
    return integrate_detector_pixels(blurred*fine**2,pix/fine)/pix**2

def l1(a,b):
    return float(np.abs(a[roi]-b[roi]).sum()/np.abs(a[roi]).sum())

def ranks(im):
    y=np.linspace(-1.3,1.3,27)
    side=np.abs(y)>=1-1e-8
    windows=[(y>=a-1e-8)&(y<=b+1e-8) for a,b in ((-.5,-.1),(.1,.5))]
    results=[]
    for x in g["fixed_cuts_x"]:
        cx,cy=np.meshgrid(x-g["chart_centre_x"]+np.array([-.1,0.,.1]),y)
        p=map_coordinates(im,[orig+cy/pix,orig+cx/pix],order=1).mean(axis=-1)
        f=p-np.polyval(np.polyfit(y[side],p[side],1),y)
        q=[np.max(f[w]) for w in windows]
        assert min(q)>0
        results.append(float(np.log(q[1]/q[0])))
    return results

def study(case,branch,eye,mults,keep_pixels=False,diagnostic=False):
    clouds=veils(case["veils"])
    rows=sources[branch]
    es=case["emitter_depth_sigma"]
    selected=anchors(rows,clouds,es,mults)
    keys=np.array([v["centre"][2] for v in clouds])
    sign=-np.sign(eye)
    out={label:np.zeros((n,n)) for label in ("exact","oracle96","centre","tie","clear",
         *("one"+str(m) for m in mults),*("five"+str(m) for m in mults))}
    if diagnostic:
        assert len(mults)==1
        out["exact_selected_prefix_diagnostic"]=np.zeros((n,n))
        out["exact_uncapped_trigger_diagnostic"]=np.zeros((n,n))
    for i,(x,y,z,part,f) in enumerate(rows):
        cmodes,ctau,width=calc_columns(clouds,X[part],Y[part])
        diff=sign*np.rint((z-keys)*2000)
        prefix=(diff>=0)
        tied=(diff==0)
        s=width[:,None,None]
        front=ndtr(sign*(eye-cmodes)/s)
        total=ctau*(1.-front)
        pre=np.sum(total[prefix],axis=0)
        base=np.exp(-pre)
        tie_factor=np.exp(-np.sum(total[prefix&~tied],axis=0))*(1.+np.exp(-np.sum(total[tied],axis=0)))*.5
        for label,order in (("exact",160),("oracle96",96)):
            nodes,weights=gh[order]
            finite=finite_values(nodes,z,es,sign,eye,cmodes,ctau,width)
            factor=np.sum(np.exp(-np.sum(finite,axis=0))*weights[:,None,None],axis=0)
            out[label][part]+=f*factor
        out["clear"][part]+=f
        out["centre"][part]+=f*base
        out["tie"][part]+=f*tie_factor
        if diagnostic:
            def exact_with_selected(chosen):
                if not chosen:
                    return base
                keep=np.isin(np.arange(len(clouds)),np.array(chosen))
                held=np.sum(total[prefix&~keep],axis=0)
                # The previous exact loop ends with either quadrature ordering;
                # use a fresh explicit all-owner 160-point cube for this diagnostic.
                nodes,w=gh[160]
                arr=finite_values(nodes,z,es,sign,eye,cmodes[keep],ctau[keep],width[keep])
                return np.sum(np.exp(-held[None]-np.sum(arr,axis=0))*w[:,None,None],axis=0)
            setup=selected[mults[0]]
            a=exact_with_selected(setup["selected"].get(i,()))
            b=exact_with_selected(setup["uncapped"].get(i,()))
            out["exact_selected_prefix_diagnostic"][part]+=f*a
            out["exact_uncapped_trigger_diagnostic"][part]+=f*b
        memo={(): (base,base)}
        for m,selection in selected.items():
            chosen=selection["selected"].get(i,())
            if chosen not in memo:
                j=np.array(chosen)
                correction_mask=np.isin(np.arange(len(clouds)),j)
                held=np.sum(total[prefix&~correction_mask],axis=0)
                one_fraction=ndtr(sign*(z-cmodes[j])/np.hypot(width[j],es)[:,None,None])-front[j]
                # The earliest ray start is very many sigma in this fixture.
                one=np.exp(-held-np.sum(ctau[j]*np.maximum(0.,one_fraction),axis=0))
                nodes,weights=gh[5]
                corrected=finite_values(nodes,z,es,sign,eye,cmodes[j],ctau[j],width[j])
                five=np.sum(np.exp(-held[None]-np.sum(corrected,axis=0))*weights[:,None,None],axis=0)
                assert np.min(one)>0 and np.min(five)>0 and max(one.max(),five.max())<=1+1e-12
                zero5=np.sum(np.exp(-np.zeros_like(weights))*weights)
                assert abs(zero5-1)<1e-15 and np.exp(-0.)==1.
                memo[chosen]=(one,five)
            on,fi=memo[chosen]
            out["one"+str(m)][part]+=f*on
            out["five"+str(m)][part]+=f*fi
    sims={label:obs_plane(image) for label,image in out.items()}
    target=sims["exact"]
    convergence=l1(target,sims["oracle96"])
    assert convergence<1e-6
    truth=ranks(target)
    records={}
    for m,config in selected.items():
        owners=config["selected"]
        terms=sum(map(len,owners.values()))
        assert terms<=2*config["emitter_owner_cap"] and len(owners)<=config["emitter_owner_cap"]
        records[str(m)]={k:v for k,v in config.items() if k not in ("selected","uncapped")}
        records[str(m)].update({"selected_emitters":len(owners),"selected_prefix_terms":terms,
                                "one_cdf_node_budget":terms,"five_cdf_node_budget":5*terms,
                                "one_l1":l1(target,sims["one"+str(m)]),"five_l1":l1(target,sims["five"+str(m)]),
                                "one_log_ratios":ranks(sims["one"+str(m)]),"five_log_ratios":ranks(sims["five"+str(m)])})
    val={"case":case["id"],"observer_z":eye,"branch":branch,"opacity_owners":len(clouds),
         "unchanged_per_case_full_transmission_sha256":sha256(linear_screen_transmission(clouds,eye).astype(">f8").tobytes()).hexdigest(),
         "unattenuated_native_flux":float(out["clear"].sum()),
         "clear_scene_plane_sha256":sha256(out["clear"].astype(">f8").tobytes()).hexdigest(),
         "maximum_covariance_ray_crosscheck":direct_cloud_crosscheck(clouds),
         "oracle_96_to_160_relative_L1":convergence,
         "centre_l1":l1(target,sims["centre"]),"tie_l1":l1(target,sims["tie"]),"oracle_log_ratios":truth,
         "trigger_variants":records}
    if diagnostic:
        val["posthoc_exact_prefix_diagnostics"]={
          "frozen_capped_selection_exact_relative_L1":l1(target,sims["exact_selected_prefix_diagnostic"]),
          "same_trigger_remove_emitter_and_owner_caps_exact_relative_L1":l1(target,sims["exact_uncapped_trigger_diagnostic"])}
    return (val,sims) if keep_pixels else val

def main():
    branches=tuple(sources)
    eyes=tuple(g["observer_world_z"])
    mults=c["owner_trigger_multipliers"]
    cal=[study(a,b,e,mults) for a,b,e in product(d["calibration"],branches,eyes)]
    loss={m:max(r["trigger_variants"][str(m)]["five_l1"] for r in cal) for m in mults}
    locked=min(m for m in mults if loss[m]<=min(loss.values())+.0001)
    held,images=[],{}
    for a,b,e in product(d["held"],branches,eyes):
        keep=e==-4 and b=="fixed_order"
        res=study(a,b,e,[locked],keep,diagnostic=True)
        if keep:
            row,px=res
            images.update({a["id"]+"_"+label:px[label] for label in ("exact","centre","one"+str(locked),"five"+str(locked))})
        else:
            row=res
        held.append(row)
    assert len({r["unattenuated_native_flux"] for r in cal+held})==1
    assert len({r["clear_scene_plane_sha256"] for r in cal+held})==1
    for case,eye in product([a["id"] for a in d["calibration"]+d["held"]],eyes):
        assert len({r["unchanged_per_case_full_transmission_sha256"] for r in cal+held if r["case"]==case and r["observer_z"]==eye})==1
    if len(sys.argv)>3:
        np.savez_compressed(sys.argv[3],**images)
    print(json.dumps({"metadata":"fresh manufactured multi-owner AA/cpu only","prereg_sha256":dh,
                      "exp0241_sha256":prior_sha,"owner_budgets_unchanged":True,
                      "zero_opacity_unit_and_identical_clear_source":True,"calibration_only_worst_five_l1":loss,
                      "locked_trigger_multiplier":locked,"calibration":cal,"held":held},indent=2))

if __name__=="__main__":
    main()
