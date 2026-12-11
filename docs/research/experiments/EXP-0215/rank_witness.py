"""Fixed rank-filtration witness on the previously labelled EXP-0189 controls."""
from collections import Counter
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.stats import rankdata

import manufactured_0189 as old

OUT=Path(__file__).resolve().parent
RANK=np.array([0,.50,.55,.60,.65,.70,.75,.80,.85,.90,.925,.95,.975,.99,.995])
DIR=[(dx,dy) for dy in (-1,0,1) for dx in (-1,0,1) if dx or dy]
CASE_CACHE=lru_cache(None)(old.make_case)


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def ranks(data,valid,beam):
    s=4*beam/(2.354820045*old.GRID)
    weights=gaussian_filter(valid.astype(float),s,mode="constant")
    base=gaussian_filter(np.where(valid,data,0.),s,mode="constant")/np.maximum(weights,1e-12)
    supported=valid & (weights>=.6)
    r=np.full(data.shape,-1.)
    v=(data-base)[supported]
    r[supported]=(rankdata(v,method="average")-.5)/len(v)
    return r,supported


def path_for_curve(ranks,valid,beam,end,tangent):
    chord=np.linalg.norm(end[1]-end[0])
    ab=(end[1]-end[0])/chord
    rel=old.TARGETS-end[0]
    s=np.einsum("...j,j->...",rel,ab)
    o=rel-s.clip(0.,chord)[...,None]*ab
    allowed=valid & (np.linalg.norm(o,axis=2)<=2.5*beam)
    positions=old.TARGETS[allowed]
    ij=np.argwhere(allowed)
    count=len(positions)
    start_distance=np.linalg.norm(positions-end[0],axis=1)
    end_distance=np.linalg.norm(positions-end[1],axis=1)
    start=np.flatnonzero(start_distance<=.4*beam)
    finish=np.flatnonzero(end_distance<=.4*beam)
    if not start.size or not finish.size:
        return {"rank":None,"curve":[0]*RANK.size,"reason":"endpoint_unavailable"},None
    point_score=ranks[allowed]
    mapping=np.full(allowed.shape,-1,dtype=int)
    mapping[allowed]=np.arange(count)
    starts,ends,lens,scores=[],[],[],[]
    ny,nx=allowed.shape
    for dx,dy in DIR:
        row,col=ij[:,0]+dy,ij[:,1]+dx
        i=np.flatnonzero((row>=0)&(col>=0)&(row<ny)&(col<nx))
        i=i[allowed[row[i],col[i]]]
        j=mapping[row[i],col[i]]
        direction=old.unit(np.array([dx,dy]))
        legal=np.ones(len(i),dtype=bool)
        if direction@tangent[0]<old.CENTER_REQUIREMENT:
            legal &= start_distance[i]>.65*beam
        if direction@tangent[1]<old.CENTER_REQUIREMENT:
            legal &= end_distance[j]>.65*beam
        i,j=i[legal],j[legal]
        joint=np.minimum(point_score[i],point_score[j])
        if dx and dy:
            s1=ranks[ij[i,0],col[i]]
            s2=ranks[row[i],ij[i,1]]
            q=allowed[ij[i,0],col[i]] & allowed[row[i],ij[i,1]]
            joint=np.where(q,np.minimum(joint,np.minimum(s1,s2)),-1.)
        starts.extend(i)
        ends.extend(j)
        lens.extend(np.full(len(i),np.hypot(dx,dy)*old.GRID))
        scores.extend(joint)
    starts.extend(np.full(start.size,count));ends.extend(start)
    lens.extend(start_distance[start]+1e-4);scores.extend(point_score[start])
    starts.extend(finish);ends.extend(np.full(finish.size,count+1))
    lens.extend(end_distance[finish]+1e-4);scores.extend(point_score[finish])
    ii,jj,ll,rr=map(np.asarray,(starts,ends,lens,scores))
    memo={}
    def solve(which):
        if which not in memo:
            ok=rr>=RANK[which]
            graph=coo_matrix((ll[ok],(ii[ok],jj[ok])),shape=(count+2,count+2)).tocsr()
            dist,prev=dijkstra(graph,indices=count,return_predecessors=True,limit=2.6*chord)
            memo[which]=(float(dist[count+1]),prev)
        return memo[which]
    if not np.isfinite(solve(0)[0]):
        return {"rank":None,"curve":[0]*RANK.size,"reason":"no_admissible_capsule_path"},None
    lo,hi=0,len(RANK)
    while hi-lo>1:
        mid=(hi+lo)//2
        if np.isfinite(solve(mid)[0]):
            lo=mid
        else:
            hi=mid
    dist,prev=solve(lo)
    track=[int(prev[count+1])]
    while prev[track[-1]]!=count:
        track.append(int(prev[track[-1]]))
    return {"rank":float(RANK[lo]),"curve":(np.arange(len(RANK))<=lo).astype(int).tolist(),
            "reason":"rank_curve_observed","length_chord_ratio":dist/chord},positions[track[::-1]]


def unit_frame(case,beam,noise_frac,repeat):
    flux,mask,parent,child=CASE_CACHE(case,beam)
    disk_beam=beam/old.COS_INCLINATION
    rng=np.random.default_rng(np.random.SeedSequence([1850189,old.CASES.index(case),round(noise_frac*1000),repeat]))
    noise=flux[mask].max()*noise_frac
    field=flux+rng.normal(0.,noise,flux.shape)
    score,allowed=ranks(field,mask,disk_beam)
    paths={}
    metrics={}
    for name,spec in (("parent",parent),("child",child)):
        end,tangent,truth=spec
        if truth is None:
            continue
        a,t=old.perturb(end,tangent,disk_beam,rng,noise_frac==0.)
        measured,paths[name]=path_for_curve(score,allowed,disk_beam,a,t)
        measured["truth_distance_p90_fwhm"]=old.score_path(paths[name],truth,disk_beam)
        if case=="child_mask" and name=="child" and paths[name] is not None:
            measured["below_mask_when_crossing"] = bool(np.any((paths[name][:,0]>=1760.) & (paths[name][:,0]<2240.) & (paths[name][:,1]<=300.)))
        metrics[name]=measured
    evidence=old.connected(paths.get("parent"),paths.get("child"),disk_beam,np.zeros(2))
    return {"paths":metrics,"geometry":evidence}


def summarize(results):
    series={}
    paired={}
    for k,ran in results.items():
        beams,case,noise,repeat=k.split("/")
        count=series.setdefault(f"{beams}/{case}",Counter())
        count["runs"]+=1
        for n,p in ran["paths"].items():
            if p["rank"] is not None:
                count[f"{n}_available"]+=1
                if p["rank"]>=.95:
                    count[f"{n}_rank_at_least_.95_descriptive"]+=1
            else:
                count[f"{n}_{p['reason']}"]+=1
        if ran["geometry"]["attached"]:
            count["resolved_separated_routes"]+=1
        if ran["paths"].get("child",{}).get("below_mask_when_crossing"):
            count["child_mask_detours"]+=1
        if ran["paths"].get("child",{}).get("rank") is not None:
            count["child_rank_sum"]+=ran["paths"]["child"]["rank"]
    for beam in (200,220):
        grouped=Counter()
        gaps=[]
        for noise in (0.,.025,.05):
            for repeat in range(1 if noise==0. else old.REPEATS):
                rows={case:results[f"{beam}/{case}/{noise}/{repeat}"] for case in ("left","right","detached","knot_chain")}
                grouped["all_sets"]+=1
                scores={k:r["paths"]["child"]["rank"] for k,r in rows.items()}
                if any(s is None for s in scores.values()):
                    grouped["unavailable_rank_in_set"]+=1
                    continue
                grouped["all_ranked"]+=1
                min_attached=min(scores[k] for k in ("left","right"))
                max_detached=max(scores[k] for k in ("detached","knot_chain"))
                gaps.append(min_attached-max_detached)
                grouped["attached_strictly_above_both"]+=int(min_attached>max_detached)
                if all(r["geometry"]["attached"] for r in rows.values()):
                    grouped["all_resolved_geometries"]+=1
                    grouped["attached_strictly_above_both_when_all_resolved"]+=int(min_attached>max_detached)
        paired[str(beam)]={"counts":dict(grouped),"min_mirror_minus_max_detached_range":[float(min(gaps)),float(max(gaps))] if gaps else None}
    return series,paired


def main():
    rows={}
    for beam in (200,220):
        for case in old.CASES:
            for noise in (0.,.025,.05):
                for j in range(1 if noise==0. else old.REPEATS):
                    rows[f"{beam}/{case}/{noise}/{j}"]=unit_frame(case,beam,noise,j)
            print(beam,case,flush=True)
    summary,pairs=summarize(rows)
    out={"rank_levels":RANK.tolist(),"runs":len(rows),"paired_comparison":pairs,
         "summary":summary,"rows":rows,"dependencies":{n:digest(OUT/n) for n in
         ("rank-protocol.md","manufactured_0189.py","rank_witness.py")}}
    (OUT/"rank-results.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
