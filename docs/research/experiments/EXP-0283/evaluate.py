from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

P=Path('states.json')
MODELS={'short':(.6375,.975),'reference':(.85,1.30),'wide':(1.0625,1.625)}
ROT=np.array([[.36,-.8,.48],[.48,.60,.64],[-.80,0.,.60]])
N=np.linalg.norm
EPS2=.025
G=.0042

def mask_tail(x,hosts,gid,h):
    return N(x-hosts[gid],axis=1)>1.35*h[gid]

def pair_coefficient(r,flat,limit):
    t=np.clip((r-flat)/(limit-flat),0.,1.)
    return G*(1-t*t*(3-2*t))/(r*r+EPS2)**1.5

def dense_forces(x,m,src,law,difference,radii,upper):
    flat,limit=MODELS[law]
    admitted=(radii<limit)&(src[None,:]&src[:,None])
    np.fill_diagonal(admitted,False)
    k=pair_coefficient(radii,flat,limit)*admitted
    a=np.einsum("ij,j,ijk->ik",k,m,difference)
    i,j=upper
    pair_count=int(admitted[i,j].sum())
    return a,pair_count

def exact_antisymmetric(x,m,source,model,upper):
    i,j=upper
    flat,limit=MODELS[model]
    dr=x[j]-x[i]
    r=N(dr,axis=1)
    yes=(r<limit)&source[i]&source[j]
    i=i[yes];j=j[yes]
    f=(pair_coefficient(r[yes],flat,limit)*m[i]*m[j])[:,None]*dr[yes]
    forces=np.zeros_like(x)
    np.add.at(forces,i,f)
    np.add.at(forces,j,-f)
    return forces/m[:,None],len(i)

def proper_stats(x,m,a,src):
    f=m[:,None]*a
    w=m[src].sum()
    cm=np.sum(x[src]*m[src,None],axis=0)/w if w else np.zeros(3)
    t=np.cross(x-cm,f)
    def cancellation(x):
        scale=N(x,axis=1).sum()
        return float(N(np.sum(x,axis=0))/scale) if scale else 0.
    return dict(net_force=cancellation(f),net_torque=cancellation(t),
       com_acceleration=float(N(f.sum(axis=0))/w) if w else 0., summed_force_norm=float(N(f,axis=1).sum()),
       accelerated_particles=int(np.count_nonzero(N(a,axis=1))))

def derivatives(x,a,i,j):
    dx=x[j]-x[i]
    r=N(dx,axis=1)
    u=dx/r[:,None]
    dv=(a[j]-a[i])/r[:,None]
    longitudinal=np.einsum("ij,ij->i",dv,u)
    transverse=N(dv-longitudinal[:,None]*u,axis=1)
    return longitudinal,transverse

def compare(a,b):
    if not len(a):
        return {'pairs':0,'baseline_significant_pairs':0,'baseline_rms':None,
                'signed_quantiles':None,'transverse_reported_separately':True}
    old=float(N(a)/np.sqrt(len(a)))
    new=float(N(b)/np.sqrt(len(b)))
    out=dict(pairs=len(a),baseline_rms=old,arm_rms=new,delta_rms_over_baseline=float(N(a-b)/N(a)) if old else None,
       rms_ratio=new/old if old else None,signed_quantiles=np.quantile(b,[.05,.5,.95]).tolist(),
       fractions_negative_positive_zero=[float((b<0).mean()),float((b>0).mean()),float((b==0).mean())])
    use=(np.abs(a)>=.1*old)&(a!=0)
    out['baseline_significant_pairs']=int(use.sum())
    if use.any():
        magnitude=np.abs(b[use])/np.abs(a[use])
        out.update(sign_flip_fraction=float(((a[use]*b[use])<0).mean()),
                   ratio_quantiles=np.quantile(magnitude,[.05,.50,.95]).tolist(),
                   below_half_fraction=float((magnitude<.5).mean()),
                   above_twice_fraction=float((magnitude>2.).mean()))
    else:
        out.update(sign_flip_fraction=None,ratio_quantiles=None,below_half_fraction=None,above_twice_fraction=None)
    return out

def main():
    data=json.loads(P.read_text())
    baseline={}
    rows=[]
    for s in data:
        sid=s['seed']
        x=np.asarray(s['positions'],dtype=float).reshape(-1,3)
        gx=np.asarray(s['ids'],dtype=int)
        hosts=np.asarray(s['cores']).reshape(2,3)
        rds=np.asarray(s['rds'])
        m=np.asarray(s['masses'])[gx]
        all_gas=np.ones(len(m),dtype=bool)
        current=mask_tail(x,hosts,gx,rds)
        if sid not in baseline:
            assert s['phase']=='first'
            baseline[sid]=(np.asarray(s['gasIDs']),current.copy())
        gas_ids, fixed=baseline[sid]
        assert np.array_equal(gas_ids,s['gasIDs'])
        sources={'all':all_gas,'fixed_initial_outer':fixed,'present_host_outer':current}
        intersection=fixed&current
        evaluations={'both_tail':intersection,'fixed_only':fixed&~current,'present_only':current&~fixed}
        row={k:s[k] for k in ('name','presetSeed','seed','phase','snap','step','progenitorCounts')}
        row.update(particles=len(m),material_counts={k:int(v.sum()) for k,v in sources.items()},
           retained_outer=int(intersection.sum()),outer_union=int((fixed|current).sum()),
           fixed_to_current_jaccard=float(intersection.sum()/(fixed|current).sum()) if (fixed|current).any() else None,
           site_pairs={},forces={},gradient={})
        u=np.triu_indices(len(m),1)
        i,j=u
        dx=x[None,:,:]-x[:,None,:]
        r=N(dx,axis=-1)
        xx=x@ROT
        dxx=xx[None,:,:]-xx[:,None,:]
        rr=N(dxx,axis=-1)
        assert np.array_equal(current,mask_tail(xx,hosts@ROT,gx,rds))
        pair_lists={}
        for k,v in evaluations.items():
            ok=v[i]&v[j]&(r[i,j]>=.02)&(r[i,j]<=.18)
            assert np.array_equal(ok,v[i]&v[j]&(rr[i,j]>=.02)&(rr[i,j]<=.18))
            pair_lists[k]=(i[ok],j[ok])
            row['site_pairs'][k]=int(ok.sum())
        for tag, mask in sources.items():
            row['forces'][tag]={}
            row['gradient'][tag]={}
            work={}
            for law in MODELS:
                a,n=dense_forces(x,m,mask,law,dx,r,u)
                b,nr=dense_forces(xx,m,mask,law,dxx,rr,u)
                witness,nv=exact_antisymmetric(x,m,mask,law,u)
                assert n==nr==nv and np.count_nonzero(a[~mask])==0
                rotation=float(np.max(np.abs(b-a@ROT),initial=0))
                antis=float(np.max(np.abs(witness-a),initial=0))
                assert rotation<1e-12 and antis<1e-12
                mm=proper_stats(x,m,a,mask)
                mr=proper_stats(xx,m,b,mask)
                assert all(t<1e-12 for dd in (mm,mr) for t in (dd['net_force'],dd['net_torque']))
                row['forces'][tag][law]=dict(mm, pair_count=n,rotation_max_abs=rotation,
                     rotated_force=mr['net_force'],rotated_torque=mr['net_torque'],antisymmetric_max_abs=antis)
                work[law]=a
            for site,(i1,j1) in pair_lists.items():
                p0,t0=derivatives(x,work['reference'],i1,j1)
                row['gradient'][tag][site]={'sites':int(i1.size),'pairs_both_endpoints_selected':int((mask[i1]&mask[j1]).sum()),
                    'pairs_one_endpoint_selected':int((mask[i1]^mask[j1]).sum()),'laws':{}}
                for law,a in work.items():
                    zz,tt=derivatives(x,a,i1,j1)
                    ff=compare(p0,zz)
                    ff['transverse']=compare(t0,tt)
                    row['gradient'][tag][site]['laws'][law]=ff
        rows.append(row)
        print(sid,s['phase'],len(m),row['site_pairs'],flush=True)
    Path('report.json').write_text(json.dumps(dict(state_sha256=sha256(P.read_bytes()).hexdigest(),
       models={k:list(v) for k,v in MODELS.items()},rows=rows),indent=2)+'\n')

if __name__=='__main__':main()
