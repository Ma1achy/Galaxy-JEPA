"""Restrictive 16×16 diffuse predicate in the actual WGSL arithmetic order."""
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

root = Path(__file__).parent
sub = importlib.util.spec_from_file_location('subtile',root/'subtile.py')
m = importlib.util.module_from_spec(sub)
sub.loader.exec_module(m)


def production_reject(o,d0,dx,dy,q,reverse=False):
    # All operations intentionally follow float32 WGSL source. The guard
    # fails open for broad/ill-conditioned direction envelopes or large values.
    o,d0,dx,dy,q = [np.asarray(v,dtype=np.float32) for v in (o,d0,dx,dy,q)]
    peak_o=np.max(abs(o),axis=-1)
    peak_d=np.maximum(np.max(abs(d0),axis=-1),np.maximum(np.max(abs(dx),axis=-1),np.max(abs(dy),axis=-1)))
    domain=(peak_o<=2**20)&(peak_d<=2**20)&(q>=0)&(q<=64)
    s=abs(d0)+15*(abs(dx)+abs(dy))
    d=d0+np.float32(7.5)*(dx+dy)
    radius=np.float32(7.5)*(abs(dx)+abs(dy))+np.float32(8e-6)*(1+s)
    dmax=abs(d)+radius
    dmin=np.maximum(abs(d)-radius,0.)
    upper=m.dot3(dmax,dmax,reverse)
    lower=m.dot3(dmin,dmin,reverse)
    condition=(lower>=np.float32(2e-12))&(upper<=np.float32(3.)*lower)
    c=np.cross(o,d)
    c_rad=np.float32(7.5)*(abs(np.cross(o,dx))+abs(np.cross(o,dy)))
    c_pad=np.float32(1e-4)*(1+peak_o*np.max(s,axis=-1))
    c_lower=np.maximum(abs(c)-c_rad-c_pad[...,None],0.)
    qradius=np.sqrt(q)+np.float32(2.5e-5)*(1+np.sqrt(m.dot3(o,o,reverse)))
    separation=np.float32(1.00001)*qradius*qradius*upper
    return domain&condition&(m.dot3(c_lower,c_lower,reverse)>separation)


def diffuse_proxy(words,camera,fraction,n):
    arrays=m.macro_projection(words,camera,fraction)
    a,mu,qq,arch,cx,cy,ex,ey,rho,conic=arrays
    ii,tx,ty,pairs=m.sample_tiles(arrays,camera,n,2383+round(fraction*20))
    a,mu,qq,arch,cx,cy,ex,ey,conic=[v[ii] for v in (a,mu,qq,arch,cx,cy,ex,ey,conic)]
    n=len(ii)
    width,height,focal=camera['width'],camera['height'],camera['focal']
    step=np.float32(1/focal)
    dview=np.column_stack([(tx*16+.5-width/2)*step,(ty*16+.5-height/2)*step,np.full(n,-1)]).astype(np.float32)
    a,mu=a.astype(np.float32),mu.astype(np.float32)
    o=m.dot3(a,-mu[:,None,:]).astype(np.float64)
    d0=m.dot3(a,dview[:,None,:]).astype(np.float64)
    dx=(a[:,:,0]*step).astype(np.float64)
    dy=(a[:,:,1]*step).astype(np.float64)
    y,x=np.indices((16,16))
    xf,yf=x.ravel(),y.ravel()
    tot=np.zeros(7,dtype=np.int64)
    for j in range(0,n,512):
        k=slice(j,min(n,j+512))
        px,py=tx[k,None]*16+xf,ty[k,None]*16+yf
        inside=(px < width)&(py < height)
        aabb=inside&(px>=np.floor(cx-ex)[k,None])&(px<=np.ceil(cx+ex)[k,None])&(
            py//4>=np.floor(np.maximum(cy-ey,0)*.25)[k,None])&(
            py//4<=np.ceil(np.maximum(cy+ey,0)*.25)[k,None])
        old=m.whole_stock_helper(o[k],d0[k],dx[k],dy[k],qq[k])&np.isin(arch[k],m.VOL)
        aabb &= ~old[:,None]
        truth=m.stock_q(o[k],d0[k],dx[k],dy[k],xf,yf,0)
        possible=np.minimum(truth,m.stock_q(o[k],d0[k],dx[k],dy[k],xf,yf,1))
        np.minimum(possible,m.stock_q(o[k],d0[k],dx[k],dy[k],xf,yf,2),out=possible)
        diffuse=arch[k]==0
        a=production_reject(o[k],d0[k],dx[k],dy[k],qq[k])
        b=production_reject(o[k],d0[k],dx[k],dy[k],qq[k],True)
        assert np.count_nonzero((a|b)[:,None]&diffuse[:,None]&(possible<=qq[k,None]))==0
        reject=diffuse&a
        precise=diffuse&(m.float_safe_lower(o[k],d0[k],dx[k],dy[k],(0,15,0,15))>qq[k])
        tot+=np.array([aabb.sum(),(aabb&(truth>qq[k,None])).sum(),
                       np.count_nonzero(diffuse),np.count_nonzero(reject),(aabb&reject[:,None]).sum(),
                       (aabb&precise[:,None]).sum(),np.count_nonzero(a!=b)])
    keys=['potential_q_tests_all','q_misses_all','diffuse_tested','diffuse_rejected','additional_q_tests_elided','general_bound_elided_in_diffuse','predicate_association_differences']
    return dict(zip(keys,map(int,tot)))


def adversarial():
    n=24000
    r=np.random.default_rng(99422)
    d0=r.normal(size=(n,3))*np.exp2(r.uniform(-50,40,size=(n,1)))
    o=r.normal(size=(n,3))*np.exp2(r.uniform(-50,40,size=(n,1)))
    # Include both physically small Jacobians and wildly moving corners.
    dx=r.normal(size=(n,3))*np.exp2(r.uniform(-55,38,size=(n,1)))
    dy=r.normal(size=(n,3))*np.exp2(r.uniform(-55,38,size=(n,1)))
    dx[n//2:]=d0[n//2:]*r.normal(scale=.002,size=(n//2,3))
    dy[n//2:]=d0[n//2:]*r.normal(scale=.002,size=(n//2,3))
    d0[:500]=-7*dx[:500]-8*dy[:500]
    d0[500:700]=0.
    dx[500:700]=0.
    dy[500:700]=0.
    o[700:900]=np.float32(2**-140)
    o[900:1200]=d0[900:1200]*np.exp2(r.uniform(-5,25,size=(300,1)))
    # Additional scale-normalized, near-boundary cases: stock q min is
    # approximately 5 across the dense camera-like test subset.
    y,x=np.indices((16,16)); xf,yf=x.ravel(),y.ravel()
    with np.errstate(over='ignore',invalid='ignore'):
        initial=m.stock_q(o[1200:5000],d0[1200:5000],dx[1200:5000],dy[1200:5000],xf,yf,0)
        initial_min=np.min(initial,axis=1)
        scale=np.where(np.isfinite(initial_min)&(initial_min>1e-28),np.sqrt(5/np.maximum(initial_min,1e-28)),1.)
    o[1200:5000]*=scale[:,None]
    o,d0,dx,dy=(w.astype(np.float32) for w in (o,d0,dx,dy))
    violations=0
    tested=0
    candidates_rejected=0
    boundary_tests=0
    bound_order_disagreement=0
    with np.errstate(over='ignore',invalid='ignore',divide='ignore'):
        for j in range(0,n,256):
            k=slice(j,min(j+256,n))
            vals=np.stack([m.stock_q(o[k],d0[k],dx[k],dy[k],xf,yf,z) for z in range(3)])
            finite=np.isfinite(vals).all(axis=(0,2))
            qmin=np.min(vals,axis=(0,2))
            use=finite&(qmin>=0)&(qmin<=64)
            for q in [qmin,np.nextafter(qmin,np.float32(np.inf)),
                      np.nextafter(qmin,np.float32(-np.inf)),np.full_like(qmin,5.6)]:
                a=production_reject(o[k],d0[k],dx[k],dy[k],q)
                b=production_reject(o[k],d0[k],dx[k],dy[k],q,True)
                violations+=int(np.count_nonzero((a|b)&finite&(qmin<=q)))
                candidates_rejected+=int(np.count_nonzero((a|b)&finite))
                tested+=int(np.count_nonzero(finite))
                bound_order_disagreement+=int(np.count_nonzero((a!=b)&finite))
            boundary_tests+=int(np.count_nonzero(use))*3
    assert violations==0
    return {'seed':99422,'finite_threshold_rectangles':tested,'boundary_q_le_64_cases':boundary_tests,
            'candidate_rejected_cases':candidates_rejected,'false_rejections':violations,
            'dot_order_disagreements':bound_order_disagreement}


pooled=json.loads((root/'macro-meta.json').read_text())
packed=(root/'macros.bin').read_bytes()
assert m.hashlib.sha256(packed).hexdigest()==pooled['sha256']
words=np.frombuffer(packed,dtype='<f4').reshape(-1,pooled['stride'])
report={'adversarial':adversarial(),'views':[]}
for view in pooled['views']:
    q=[dict(q_fraction=frac,**diffuse_proxy(words,view,frac,18_000)) for frac in (0.,.5,1.)]
    report['views'].append({'id':view['id'],'q_brackets':q})
print(json.dumps(report,indent=2))
