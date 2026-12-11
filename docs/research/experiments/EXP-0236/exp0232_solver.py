"""Fixed translation/level solver and manufactured control generator. No sky data."""
from pathlib import Path
from hashlib import sha256
import json

import numpy as np
from scipy.ndimage import map_coordinates

OUT=Path(__file__).resolve().parent
EAST=np.round(np.arange(-5.1,5.105,.10),3)
NORTH=np.round(np.arange(-.15,.151,.075),3)
SHIFTS=np.stack(np.meshgrid(EAST,NORTH,indexing="ij"),axis=2).reshape(-1,2)
BASES=np.unique([6.25,8,10,11.5,12.5,13.5,15.625,16,18,20,24,25,
                 *[50/q for q in (3.2,3.2*np.cos(np.deg2rad(22)),4.35,4.35*np.cos(np.deg2rad(22)))]] )
LEVELS=BASES[:,None]*[1.,2.,4.,8.,16.]
PIXEL=.30
NPOINTS=48
PIXEL_BOUNDS=(221,447)
LABELS=("fit","held_east","held_west")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def stats(z):
    z=np.asarray(z)
    return None if not z.size else {"median":float(np.median(z)),"p90":float(np.quantile(z,.9)),
            "minimum":float(np.min(z)),"maximum":float(np.max(z))}


def solve(image,shape_ids,group,coordinate,gradient_pixel=PIXEL):
    ids=np.array(group)
    retain=np.where(ids=="fit")[0]
    gx,gy=np.gradient(image,gradient_pixel,gradient_pixel)
    grad=np.hypot(gx,gy)
    scores=np.full((len(SHIFTS),len(BASES)),np.inf)
    shape_counts=np.zeros((len(SHIFTS),len(BASES)),int)
    levels=np.zeros((len(SHIFTS),len(BASES),len(group)),float)
    records={}
    for i,shift in enumerate(SHIFTS):
        xy=coordinate(shift)
        coords=np.stack((xy[...,1],xy[...,0]))
        val=map_coordinates(image,coords,order=1,mode="constant",cval=np.nan)
        g=map_coordinates(grad,coords,order=1,mode="constant",cval=np.nan)
        valid=np.isfinite(val).all(axis=1)&np.isfinite(g).all(axis=1)
        selected=np.median(val,axis=1)
        which=np.argmin(abs(selected[None,:,None]-LEVELS[:,None,:]),axis=2)
        assigned=np.take_along_axis(LEVELS[:,None,:],which[...,None],axis=2)[...,0]
        delta=val[None,:,:]-assigned[:,:,None]
        errors=np.median(np.minimum(abs(delta)/np.maximum(g[None,:,:],1.5),1.2),axis=2)
        subset=retain[valid[retain]]
        if len(subset)>=5:
            scores[i]=np.median(errors[:,subset],axis=1)
            shape_counts[i]=len(subset)
        levels[i]=assigned
    if not np.isfinite(scores).any():
        return {"status":"insufficient_training_support","shape_counts":{k:int(sum(ids==k)) for k in LABELS}}
    i,j=np.unravel_index(np.argmin(scores),scores.shape)
    winning=levels[i,j]
    fraction=np.mean(abs(levels[i,:,retain].T-winning[retain])>np.maximum(1.,.05*winning[retain]),axis=1)
    remote=np.linalg.norm(SHIFTS-SHIFTS[i],axis=1)>=.45
    alternative=remote[:,None]*np.ones((1,len(BASES)),dtype=bool)
    alternative[i]|=fraction>=.25
    alternatives=np.where(alternative,scores,np.inf)
    z,y=np.unravel_index(np.argmin(alternatives),scores.shape)
    gap=float(alternatives[z,y]-scores[i,j]) if np.isfinite(alternatives[z,y]) else None
    remote_scores=np.where(remote[:,None],scores,np.inf)
    ir,jr=np.unravel_index(np.argmin(remote_scores),scores.shape)
    geo_gap=float(remote_scores[ir,jr]-scores[i,j]) if np.isfinite(remote_scores[ir,jr]) else None
    incompatible=np.flatnonzero(fraction>=.25)
    if len(incompatible):
        rad_j=int(incompatible[np.argmin(scores[i,incompatible])])
        rad_gap=float(scores[i,rad_j]-scores[i,j])
    else:
        rad_j,rad_gap=None,None
    xy=coordinate(SHIFTS[i])
    coords=np.stack((xy[...,1],xy[...,0]))
    val=map_coordinates(image,coords,order=1,mode="constant",cval=np.nan)
    g=map_coordinates(grad,coords,order=1,mode="constant",cval=np.nan)
    valid=np.isfinite(val).all(axis=1)&np.isfinite(g).all(axis=1)
    d=val-winning[:,None]
    raw_error=np.median(abs(d)/np.maximum(g,1.5),axis=1)
    signed=np.median(d,axis=1)
    spread=np.subtract(*np.quantile(val,[.9,.1],axis=1))
    for name in LABELS:
        k=np.flatnonzero(ids==name)
        v=k[valid[k]]
        records[name]={"full_count":len(k),"usable":len(v),
                       "raw_position_error_equiv_arcsec":stats(raw_error[v]),
                       "raw_signed_intensity_residual_K_km_s":stats(signed[v]),
                       "point_intensity_p90_to_p10_K_km_s":stats(spread[v]),
                       "selected_levels_K_km_s":{str(k):int(n) for k,n in zip(*np.unique(winning[v],return_counts=True))}}
    held=[records[k] for k in LABELS if k!="fit"]
    enough=all(k["usable"]>=5 for k in held)
    accurate=enough and all(k["raw_position_error_equiv_arcsec"]["median"]<=.18 and
                            k["raw_position_error_equiv_arcsec"]["p90"]<=.30 for k in held)
    choices=len(set(winning[valid]))
    unique=gap is not None and gap>=.08
    status=("unique_compatible" if enough and accurate and choices>=3 and unique else
            "insufficient_held_shapes" if not enough else
            "held_intensity_failure" if not accurate else
            "level_assignment_degenerate" if choices<3 else "registration_ambiguous")
    summaries=[]
    for l,identity in enumerate(shape_ids):
        summaries.append({"id":identity,"split":group[l],"valid":bool(valid[l]),
                          "level_K_km_s":float(winning[l]),
                          "median_signed_residual_K_km_s":float(signed[l]) if valid[l] else None,
                          "native_unclipped_score_arcsec":float(raw_error[l]) if valid[l] else None,
                          "median_gradient_K_km_s_per_arcsec":float(np.median(g[l])) if valid[l] else None})
    return {"status":status,"winning_east_north_arcsec":SHIFTS[i].tolist(),
            "winning_base_level_K_km_s":float(BASES[j]),"fit_score_arcsec":float(scores[i,j]),
            "best_rival_east_north_arcsec":SHIFTS[z].tolist(),
            "best_rival_base_K_km_s":float(BASES[y]),
            "rival_gap_arcsec":gap,"position_only_rival_gap_arcsec":geo_gap,
            "position_only_rival_east_north_arcsec":SHIFTS[ir].tolist() if geo_gap is not None else None,
            "level_only_rival_gap_arcsec":rad_gap,"level_only_rival_base_K_km_s":float(BASES[rad_j]) if rad_j is not None else None,
            "criteria":{"held_sample_size":enough,"held_accuracy":accurate,
            "distinct_levels":choices,"train_uniqueness_margin":unique},
            "partitions":records,"shapes":summaries,
            "fit_landscape_east_north_base":[[float(x),float(y),float(base),float(scores[m,n]) if np.isfinite(scores[m,n]) else None]
                        for m,(x,y) in enumerate(SHIFTS) for n,base in enumerate(BASES)]}


def synthetic_case(name,actual,noise,seed):
    ys,xs=np.indices(PIXEL_BOUNDS,dtype=float)
    rng=np.random.default_rng(seed)
    p=[]
    labels=[]
    ids=[]
    image=np.zeros(PIXEL_BOUNDS)
    eligible_levels=(12.5,25.,50.,100.)
    angle=np.arange(NPOINTS)*2*np.pi/NPOINTS
    for t,group in enumerate(LABELS):
        for i in range(7):
            k=(i+2*t)%4
            level=eligible_levels[k]
            peak=level*(2.5+.23*((i+t)%4))
            x0=[183.,85.,350.][t]+3.2*np.sin(i*(t+1))
            y0=22.+27.*i
            theta=.25*i-.65
            rotation=np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
            fwhm=1.40+.18*((i+t)%3)
            sigma=fwhm/(2.354820045*PIXEL)
            ratio=.78+.04*((2*i+t)%4)
            u=np.array([1.,ratio])
            for loc in ([[-3.3,0.],[3.3,0.]] if name=="duplicate" else [actual]):
                shifted=np.array([x0,y0])+np.asarray(loc)/PIXEL
                xy=np.stack((xs-shifted[0],ys-shifted[1]),axis=-1)@rotation
                image+=peak*np.exp(-.5*np.square(xy/(sigma*u)).sum(axis=-1))
            radius=sigma*np.sqrt(2*np.log(peak/level))
            geometry=(radius*np.column_stack((np.cos(angle),np.sin(angle)))*u)@rotation.T
            if name=="geometry_null":
                geometry=geometry*np.array([1.45,.62])
            p.append(np.array([x0,y0])+geometry)
            labels.append(group)
            ids.append(f"{group}-{i}")
    if name=="zero_point":
        image+=6.7
    image+=rng.normal(0.,noise,image.shape)
    p=np.array(p)
    return image,ids,labels,lambda s: p+np.asarray(s)/PIXEL


def main():
    cases=[("clean",(1.2,-.075),0.,21),("off_grid",(-.84,.062),0.,22),("boundary",(4.8,.075),0.,23)]
    cases.extend(("moderate_noise",(.8,-.15),.35,s) for s in (60,61,62))
    cases.extend([("duplicate",(0.,0.),0.,63),("zero_point",(1.2,-.075),0.,64),
                  ("geometry_null",(1.2,-.075),0.,65)])
    outputs=[]
    for name,truth,noise,seed in cases:
        im,i,l,p=synthetic_case(name,truth,noise,seed)
        r=solve(im,i,l,p)
        measured=r.get("winning_east_north_arcsec")
        err=float(np.linalg.norm(np.asarray(measured)-truth)) if measured is not None and name!="duplicate" else None
        negative=name in ("duplicate","zero_point","geometry_null")
        outputs.append({"case":name,"seed":seed,"noise_sd_intensity":noise,
                        "truth_east_north_arcsec":truth,"known_positive":not negative,
                        "position_error_arcsec":err,"result":r})
        print(name,measured,err,r["status"],r.get("winning_base_level_K_km_s"),r.get("rival_gap_arcsec"),flush=True)
    successes=sum(row["result"]["status"]=="unique_compatible" and row["position_error_arcsec"]<=.18
                  for row in outputs if row["known_positive"])
    false=sum(row["result"]["status"]=="unique_compatible" for row in outputs if not row["known_positive"])
    combined={"frozen_known_positive_successes":successes,"known_positive_cases":6,
              "false_unique_negatives":false,"known_negative_cases":3,
              "eligible_for_observational_claim":successes==6 and false==0,
              "protocol_hashes":{k:digest(OUT/k) for k in ("protocol.md","synthetic-controls.md","solve.py")},
              "outcomes":outputs}
    (OUT/"synthetic-report.json").write_text(json.dumps(combined,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
