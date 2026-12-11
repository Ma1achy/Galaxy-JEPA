from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import quadratic as q

ROT=np.array([[.36,-.8,.48],[.48,.60,.64],[-.80,0.,.60]])
ORIGINS=[(0.,0.,0.),(.092,.071,.105)]
THETAS=[.18,.30]
SOURCE=Path('states.json')
ns=np.linalg.norm

def audit_geometry(x,m,support,origin,theta):
    # Different cell collection from the measured solver. Enumerate unordered
    # occupied cell pairs together, then directly check every grouped pair.
    cells=np.floor((x+origin)/q.CELL).astype(np.int64)
    _,lab=np.unique(cells,axis=0,return_inverse=True)
    idx=[np.flatnonzero(lab==i) for i in range(lab.max()+1)]
    totals=np.array([m[a].sum() for a in idx])
    centres=np.array([np.sum(x[a]*m[a,None],axis=0)/z for a,z in zip(idx,totals)])
    radii=np.array([ns(x[a]-c,axis=1).max() for a,c in zip(idx,centres)])
    a,b=np.triu_indices(len(idx),1)
    dist=ns(centres[a]-centres[b],axis=1)
    radii_sum=radii[a]+radii[b]
    card=np.array([len(i) for i in idx])
    use=(dist+radii_sum<=q.R_FLAT)&(radii_sum<=theta*dist)&(card[a]*card[b]>1)
    endpoint_members=np.zeros(len(x),dtype=np.int32)
    touched=np.zeros(len(x),dtype=np.int32)
    grouped=replaced=0
    for i,j in zip(a[use],b[use]):
        lhs,rhs=idx[i],idx[j]
        actual=ns(x[lhs,None,:]-x[rhs][None,:,:],axis=-1)
        assert np.all(actual<=q.R_FLAT+1e-14) and np.all(support[np.ix_(lhs,rhs)])
        grouped+=1
        replaced+=len(lhs)*len(rhs)
        endpoint_members[lhs]+=len(rhs);endpoint_members[rhs]+=len(lhs)
        touched[lhs]+=1;touched[rhs]+=1
    assert endpoint_members.sum()==2*replaced
    return {'grouped':grouped,'replaced':replaced,'endpoint_members':endpoint_members,'touched':touched,'occupied_cells':len(idx)}

def force_metrics(a,ref,m,x):
    f=a*m[:,None]
    g=(a-ref)*m[:,None]
    cm=m@x/m.sum()
    tor=np.cross(x-cm,f)
    def ratio(f):
        d=ns(f,axis=1).sum()
        return float(ns(f.sum(axis=0))/d) if d else 0.
    return dict(force_l2=float(ns(g)/ns(ref*m[:,None])), p95=float(np.quantile(ns(a-ref,axis=1)/np.maximum(ns(ref,axis=1),
          .1*ns(ref)/np.sqrt(len(m))),.95)),force_fraction=ratio(f),torque_fraction=ratio(tor))

def regimes(x,cores,ids,rd):
    far=ns(x-cores[ids],axis=1)>1.35*rd[ids]
    near_pairs=ns(x[None]-x[:,None],axis=-1)<=.18
    np.fill_diagonal(near_pairs,False)
    compact=far & (near_pairs[:,far].sum(axis=1)>=4)
    return {'near':~far,'far_diffuse':far&~compact,'far_compact':compact}

def regime_metrics(a,ref,m,site,exact_ends,audit,quad):
    qv=ns(ref[site]*m[site,None])
    return dict(particles=int(site.sum()),
      force_l2=float(ns((a-ref)[site]*m[site,None])/qv) if qv else None,
      point_p95=float(np.quantile((ns(a-ref,axis=1)/np.maximum(ns(ref,axis=1),
            .1*ns(ref)/np.sqrt(len(m))))[site],.95)) if site.any() else None,
      exact_pair_endpoints=int(exact_ends[site].sum()),
      represented_pair_endpoints=int(audit['endpoint_members'][site].sum()),
      touched_particles=int(np.count_nonzero(audit['touched'][site])),
      group_particle_updates=int(audit['touched'][site].sum()),
      force_hessian_matvec_count=int(audit['touched'][site].sum()) if quad else 0)

def run():
    rows=[]
    reference_rows=[]
    source=json.loads(SOURCE.read_text())
    for s in source:
        x0=np.asarray(s['positions']).reshape(-1,3);cores0=np.asarray(s['cores']).reshape(2,3)
        ids=np.asarray(s['ids']);rd=np.asarray(s['rd'])
        m=np.asarray(s['masses'])[ids]
        meta={k:s[k] for k in ('name','seed','phase','snap','step')}
        core_regimes=regimes(x0,cores0,ids,rd)
        b=q.reference(x0,m)
        start=perf_counter()
        base,count,ng,nrep,touches=q.approximate(x0,m,ORIGINS[0],0.,True)
        if (ng,nrep,touches)!=(0,0,0):raise AssertionError('Theta zero unexpectedly grouped')
        exact_diff=float(np.max(np.abs(b-base)))
        assert exact_diff<1e-12
        reference_rows.append(dict(meta,exact_compact_baseline=force_metrics(base,b,m,x0),
           direct_reciprocal_dense_max_abs=exact_diff,nonzero_direct_accelerations=int(np.count_nonzero(ns(b,axis=1))),
           unique_active_pairs=count,regime_counts={k:int(v.sum()) for k,v in core_regimes.items()}))
        for pose,x,cores in [('stored',x0,cores0),('rotated',x0@ROT,cores0@ROT)]:
            ref=q.reference(x,m)
            assert np.max(np.abs(ref-(b if pose=='stored' else b@ROT)))<1e-12
            sites=regimes(x,cores,ids,rd)
            assert all(np.array_equal(v,core_regimes[k]) for k,v in sites.items())
            rsq=np.sum((x[:,None]-x[None])**2,axis=-1)
            support=rsq<q.R_LIMIT**2
            np.fill_diagonal(support,False)
            exact_ends=support.sum(axis=1)
            assert int(exact_ends.sum())==2*count
            for origin in ORIGINS:
                for theta in THETAS:
                    item=audit_geometry(x,m,support,origin,theta)
                    for kind,quad in [('monopole',False),('quadratic',True)]:
                        aa,d,g,r,up=q.approximate(x,m,origin,theta,quad)
                        assert (g,r,up)==(item['grouped'],item['replaced'],item['touched'].sum())
                        assert d+r==count
                        kernels=1-(d+g)/count
                        metrics=force_metrics(aa,ref,m,x)
                        sites_k={tag:regime_metrics(aa,ref,m,site,exact_ends,item,quad) for tag,site in sites.items()}
                        joint=metrics['force_l2']<=.02 and metrics['p95']<=.06 and metrics['force_fraction']<1e-12 and metrics['torque_fraction']<1e-12 and kernels>=.20
                        rows.append(dict(meta,pose=pose,origin=origin,theta=theta,variant=kind,statistics=metrics,
                          direct=d,grouped=g,replaced=r,occupied_cells=item['occupied_cells'],
                          per_particle_hessian_matvecs=up if quad else 0,group_particle_updates=up,
                          force_kernel_reduction=kernels,joint=joint,sites=sites_k))
        print(s['seed'],s['phase'],count,round(perf_counter()-start,3),flush=True)
    output=dict(states_sha256=sha256(SOURCE.read_bytes()).hexdigest(),reference=reference_rows,rows=rows)
    Path('report.json').write_text(json.dumps(output, indent=2)+'\n')

if __name__=='__main__':
    sys.exit(run())
