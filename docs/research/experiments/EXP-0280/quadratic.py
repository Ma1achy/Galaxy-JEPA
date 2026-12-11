"""Force errors for fixed mutually grouped softened Gaussian-free masses."""
import itertools
import json
from collections import defaultdict

import numpy as np

from compact_reference import G, EPS2, R_FLAT, R_LIMIT, CELL, reference, force_pair_sum


def statistics(x,m):
    total=m.sum()
    centre=m@x/total
    dx=x-centre
    return total,centre,dx,(dx.T*m)@dx/total,np.max(np.linalg.norm(dx,axis=1))


def quadratic_parts(ca,cb,v):
    d=cb-ca
    s=d@d+EPS2
    inv=1/np.sqrt(s)
    dd=d@v@d
    tr=np.trace(v)
    hess=3*np.outer(d,d)*inv**5-np.eye(3)*inv**3
    value=inv+0.5*(3*dd*inv**5-tr*inv**3)
    gradient=-d*inv**3+0.5*(6*(v@d)*inv**5-15*dd*d*inv**7+3*tr*d*inv**5)
    return value,gradient,hess


def grouped_force(a, b, use_quadratic):
    ma,ca,da,va,_=a
    mb,cb,db,vb,_=b
    if use_quadratic:
        _,grad,hess=quadratic_parts(ca,cb,va+vb)
        return G*mb*(-grad+da@hess),G*ma*(grad+db@hess)
    d=cb-ca
    grad=d/(d@d+EPS2)**1.5
    return np.broadcast_to(G*mb*grad,da.shape),np.broadcast_to(-G*ma*grad,db.shape)


def approximate(x,m,origin,theta,mode):
    bins=defaultdict(list)
    for i,key in enumerate(np.floor((x+origin)/CELL).astype(int)):
        bins[tuple(key)].append(i)
    cells=[(np.asarray(slot),statistics(x[slot],m[slot])) for _,slot in sorted(bins.items())]
    acc=np.zeros_like(x)
    direct=grouped=replaced=updates=0
    for (ia,a),(ib,b) in itertools.combinations_with_replacement(cells,2):
        sep=np.linalg.norm(a[1]-b[1])
        span=a[-1]+b[-1]
        if sep-span>=R_LIMIT:
            continue
        if ia is not ib and sep+span<=R_FLAT and span<=theta*sep and len(ia)*len(ib)>1:
            aa,bb=grouped_force(a,b,mode)
            acc[ia]+=aa
            acc[ib]+=bb
            grouped+=1
            replaced+=len(ia)*len(ib)
            updates+=len(ia)+len(ib)
        else:
            direct+=force_pair_sum(x,m,ia,ib,acc,ia is ib)
    return acc,direct,grouped,replaced,updates


def make_scene(name, seed):
    rng=np.random.default_rng(seed)
    n=180
    x=rng.normal(size=(n,3))
    if name=='unequal knots':
        x*=([.020,.024,.039])
        x[65:]*=.65
        x[65:,0]+=.61
    if name=='compact and diffuse':
        x*=([.028,.028,.022])
        x[79:]*=3.0
        x[79:]+=[.51,.16,.012]
    if name=='curved spine':
        x*=([.030,.022,.028])
        x[:,0]+=np.linspace(-.52,.67,n)
        x[:,1]+=.16*np.sin(5*x[:,0])
    if name=='inclined bridge':
        x*=([.26,.10,.072])
        x[:,1]+=.43*x[:,0]
        x[:,2]-=.30*x[:,0]
        x[80:,0]+=.33
    m=rng.choice([0.18,0.56,1],n)
    return x,m


def audit_small_fixture():
    x=np.array([[-.034,-.036,0],[.036,.034,0],[.53,0,0],[.59,.008,.005]],float)
    m=np.array([.26,1,.70,.31])
    samples=[]
    maxe=[0,0,0]
    def potential(y):
        a,b=statistics(y[:2],m[:2]),statistics(y[2:],m[2:])
        v,_,_=quadratic_parts(a[1],b[1],a[3]+b[3])
        return -G*a[0]*b[0]*v
    for step in (1e-4,1e-5,1e-6):
        finite=[]
        for i in range(x.size):
            y=np.zeros(x.shape)
            y.flat[i]=step
            finite.append(-(potential(x+y)-potential(x-y))/(2*step))
        a,b=statistics(x[:2],m[:2]),statistics(x[2:],m[2:])
        quad=np.concatenate(grouped_force(a,b,True))
        err=float(np.max(np.abs(np.array(finite).reshape(x.shape)-m[:,None]*quad)))
        assert err <4e-9
        samples.append({"step":step,"max_abs_force_gradient_error":err})
    mono=np.concatenate(grouped_force(a,b,False))
    exact_a=reference(x,m)[:2]-reference(x[:2],m[:2])
    torque=lambda a: float(np.cross(x[:2]-statistics(x[:2],m[:2])[1],a[:2]*m[:2,None]).sum(axis=0)[2])
    return {"potential_gradient":samples,"external_internal_z_torque":{"exact":torque(exact_a),"uniform":torque(mono),"quadratic":torque(quad)}}


def run():
    rot=np.array([[.36,-.8,.48],[.48,.60,.64],[-.8,0,.6]])
    data=[]
    for name,seed in [('unequal knots',720813),('compact and diffuse',720827),('curved spine',720853),('inclined bridge',720869)]:
        xx,m=make_scene(name,seed)
        for pose,x in [('fixed',xx),('rotated',xx@rot)]:
            ref=reference(x,m)
            scale=np.linalg.norm(ref,axis=1).clip(.1*np.sqrt(np.mean(np.sum(ref**2,axis=1))))
            for origin in ([0,0,0],[.092,.071,.105],[-.114,.153,.021]):
                for theta in [.18,.30]:
                    for label,mode in [('monopole',False),('quadratic',True)]:
                        a,d,g,r,updates=approximate(x,m,origin,theta,mode)
                        f=m[:,None]*a
                        torques=np.cross(x-m@x/m.sum(),f)
                        error=np.linalg.norm((a-ref)*m[:,None])/np.linalg.norm(ref*m[:,None])
                        p95=np.quantile(np.linalg.norm(a-ref,axis=1)/scale,.95)
                        net=np.linalg.norm(f.sum(axis=0))/np.linalg.norm(f,axis=1).sum()
                        tor=np.linalg.norm(torques.sum(axis=0))/np.linalg.norm(torques,axis=1).sum()
                        reduction=1-(d+g)/(d+r)
                        data.append(dict(geometry=name,seed=seed,pose=pose,origin=origin,theta=theta,variant=label,
                            force_l2=float(error),particle_p95=float(p95),net=float(net),torque=float(tor),
                            force_kernel_reduction=float(reduction),additional_particle_updates=updates,
                            joint_pass=bool(error<=.02 and p95<=.06 and net<1e-12 and tor<1e-12 and reduction>=.20)))
    return {"experiment":"EXP-0277","analytic_check":audit_small_fixture(),"rows":data}


if __name__=='__main__':
    print(json.dumps(run(),indent=2))
