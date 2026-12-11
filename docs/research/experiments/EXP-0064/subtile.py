"""CPU support-mask feasibility on production seed macros and frozen pinhole cameras."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

U = 2.0**-23
ETA = 2.0**-126
PARTITIONS = [(16,16),(8,16),(16,8),(8,8),(16,4),(4,8),(8,4),(4,4)]
VOL = [1,2,5]


def abs_lower(lo,hi):
    return np.maximum(np.maximum(lo,-hi),0.0)


def norm(v):
    return np.sqrt(np.sum(v*v,axis=-1))


def float_safe_lower(o,d0,dx,dy,rect):
    """Conservative lower bound for stock q over a closed range of lane centres.

    Work arrays are f64 here. This is the proof/feasibility version. A WGSL
    translation must keep the bound evaluation outward too.
    """
    xl,xh,yl,yh=rect
    xh_abs=max(abs(xl),abs(xh))
    yh_abs=max(abs(yl),abs(yh))
    scale=np.abs(d0)+xh_abs*np.abs(dx)+yh_abs*np.abs(dy)
    # More than the 4 operations in the affine ray, including either FMA
    # contraction/reassociation and flush-to-zero worst cases.
    direction_round=8*U*scale+16*ETA
    xc,yc=(xl+xh)/2,(yl+yh)/2
    hx,hy=(xh-xl)/2,(yh-yl)/2
    dc=d0+xc*dx+yc*dy
    radius=hx*np.abs(dx)+hy*np.abs(dy)+direction_round
    dlo,dhi=dc-radius,dc+radius
    dl,du=abs_lower(dlo,dhi),np.maximum(abs(dlo),abs(dhi))
    upper_d2=np.sum(du*du,axis=-1)
    lower_d2=np.sum(dl*dl,axis=-1)
    # dot product error includes 3 multiplies, 2 adds, association and FTZ.
    denom_min=np.maximum((1-8*U)*lower_d2-16*ETA,np.float32(1e-12))
    denom_max=np.maximum((1+8*U)*upper_d2+16*ETA,np.float32(1e-12))
    num_upper=(1+8*U)*np.sum(np.abs(o)*du,axis=-1)+16*ETA
    # WGSL f32 division error is 2.5 ULP in this denominator domain.
    t_upper=(1+8*U)*num_upper/denom_min+4*ETA
    term_scale=norm(o)+t_upper*norm(du)
    # Binet-Cauchy: min_t ||o+t*d|| >= ||o x d|| / ||d|| for any
    # finite t used by stock, including rounded and norm-floor t.
    cross_c=np.cross(o,dc)
    abs_o=np.abs(o)
    radius_cross=hx*np.abs(np.cross(o,dx))+hy*np.abs(np.cross(o,dy))
    radius_cross+=abs_o[..., [1,2,0]]*direction_round[..., [2,0,1]]
    radius_cross+=abs_o[..., [2,0,1]]*direction_round[..., [1,2,0]]
    # Padding for the evaluation of the enclosing bound in binary64.
    e64=np.finfo(np.float64).eps
    radius_cross+=64*e64*(np.abs(cross_c)+radius_cross+norm(o)[...,None]*norm(du)[...,None])+16*ETA
    cross_lower=norm(np.maximum(np.abs(cross_c)-radius_cross,0))
    perpendicular_real=cross_lower/np.maximum(norm(du),ETA)
    error_u=8*U*term_scale+16*ETA
    u_lower=np.maximum(perpendicular_real-error_u,0)
    q_lower=np.maximum((1-8*U)*u_lower*u_lower-16*ETA,0)
    domain=(denom_max<2.0**126)&(np.abs(o).max(axis=-1)<2.0**60)&(term_scale<2.0**60)
    return np.where(domain & np.isfinite(q_lower),q_lower,0.)


def dot3(a,b,reverse=False):
    p=np.multiply(a,b,dtype=np.float32)
    return p[...,0]+(p[...,1]+p[...,2]) if reverse else (p[...,0]+p[...,1])+p[...,2]


def fma(a,b,c):
    return (a.astype(np.float64)*b.astype(np.float64)+c.astype(np.float64)).astype(np.float32)


def stock_q(o,d0,dx,dy,x,y,variant):
    o,d0,dx,dy=np.asarray([o,d0,dx,dy],dtype=np.float32)[:,:,None,:]
    xx=x.astype(np.float32)[None,:,None]
    yy=y.astype(np.float32)[None,:,None]
    if variant==0:
        d=d0+xx*dx+yy*dy
    elif variant==1:
        d=fma(yy,dy,fma(xx,dx,d0))
    else:
        d=d0+(xx*dx+yy*dy)
    dt=-dot3(o,d,variant==2)/np.maximum(dot3(d,d,variant==2),np.float32(1e-12))
    u=o+dt[...,None]*d if variant==0 else fma(dt[...,None],d,o)
    return dot3(u,u,variant==2)


def whole_stock_helper(o,d0,dx,dy,qq):
    center=d0+7.5*(dx+dy)
    cross=np.cross(o,center)
    lower=np.maximum(abs(cross)-7.5*(abs(np.cross(o,dx))+abs(np.cross(o,dy))),0)
    upper=abs(center)+7.5*(abs(dx)+abs(dy))
    rad=np.sqrt(np.maximum(qq,0))+.0001*(1+norm(o))
    return np.sum(lower*lower,axis=-1) > rad*rad*np.sum(upper*upper,axis=-1)


def macro_projection(words,camera,q_fraction):
    # Seed-macro proxy. Geometry mirrors the source formulas, but this is not
    # a capture of GPU cull/LOD/sorted entries or exact flux-adapted qMax.
    w,h=camera['width'],camera['height']
    focal=camera['focal']
    r=np.asarray(camera['rotation']).reshape(3,3)
    near=camera['near']
    arch=(words.view('<u4')[:,3]>>20)&7
    valid=(arch!=4)
    source=words[valid]
    arch=arch[valid]
    mu=(source[:,:3]-camera['origin'])@r.T
    quat=source[:,8:12].astype(np.float64)
    quat[np.linalg.norm(quat,axis=1)==0,3]=1
    qv=r[None,:,:]@Rotation.from_quat(quat).as_matrix()
    scales=np.maximum(source[:,4:7].astype(np.float64),.008)
    camera_depth=-mu[:,2]
    safe_depth=np.maximum(camera_depth,np.maximum(near,.42*scales.max(axis=1)))
    seff=focal/safe_depth
    s=np.sqrt(scales**2+(camera['psf']**2+.09)/seff[:,None]**2)
    m=qv*s[:,None,:]
    a=qv.transpose(0,2,1)/s[:,:,None]
    vol=np.isin(arch,VOL)
    qlo=np.where(vol,5.,4.5)
    qhi=np.where(arch==0,5.6,np.where(vol,7.2,6.2))
    qq=(qlo+q_fraction*(qhi-qlo)).astype(np.float32)
    radius=1.04*np.sqrt(qq[:,None]*(m*m).sum(axis=2))
    valid=(camera_depth+3.6*scales.max(axis=1)>near)&(camera_depth+radius[:,2]>near)

    p0=np.einsum('nij,nj->ni',a,mu)
    k=np.sum(p0*p0,axis=1)-qq
    col=np.cross(p0[:,None,:],a.transpose(0,2,1))
    def conic(i,j):
        return np.sum(col[:,i]*col[:,j],axis=1)-qq*np.sum(a[:,:,i]*a[:,:,j],axis=1)
    xx,yy,xy=conic(0,0),conic(1,1),conic(0,1)
    bx,by=conic(0,2),conic(1,2)
    det=xx*yy-xy*xy
    use=(k>.15)&(det>1e-6)&(xx>1e-6)&(yy>1e-6)
    inv=1/np.where(use,det,1.0)
    cx=w/2+focal*(yy*bx-xy*by)*inv
    cy=h/2+focal*(xx*by-xy*bx)*inv
    cscale=focal*(k/np.maximum(s.prod(axis=1),1e-9))*inv*np.sqrt(qq)
    ex=np.maximum(cscale*np.sqrt(np.maximum(yy,0))*1.05+1.5,1.5)
    ey=np.maximum(cscale*np.sqrt(np.maximum(xx,0))*1.05+1.5,1.5)
    rho=np.rint(np.clip(-xy/np.maximum(np.sqrt(np.maximum(xx*yy,0)),1e-7),-.992,.992)*2048)/2048

    # Near-plane fallback models its conservative projected ellipsoid slab
    # bounds only. Production further intersects with a clipped OBB.
    dlo=np.maximum(camera_depth-radius[:,2],near)
    dhi=np.maximum(camera_depth+radius[:,2],near)
    pxlo=mu[:,:2]-radius[:,:2]
    pxhi=mu[:,:2]+radius[:,:2]
    pxlo=focal*pxlo/np.where(pxlo<0,dlo[:,None],dhi[:,None]) + [w/2,h/2]
    pxhi=focal*pxhi/np.where(pxhi<0,dhi[:,None],dlo[:,None]) + [w/2,h/2]
    pxlo=np.clip(pxlo,-64,[w+64,h+64])
    pxhi=np.clip(pxhi,-64,[w+64,h+64])
    fc=(pxlo+pxhi)*.5
    fe=np.maximum((pxhi-pxlo)*.5+2,1.5)
    cx,cy=np.where(use,cx,fc[:,0]),np.where(use,cy,fc[:,1])
    ex,ey=np.where(use,ex,fe[:,0]),np.where(use,ey,fe[:,1])
    chosen=valid&(cx+ex>=0)&(cx-ex<w)&(cy+ey>=0)&(cy-ey<h)

    def take(x):
        return x[chosen]
    return tuple(take(x) for x in (a,mu,qq,arch,cx,cy,ex,ey,rho,use))


def sample_tiles(projection,camera,count,seed):
    a,mu,qq,arch,cx,cy,ex,ey,rho,conic=projection
    w,h=camera['width'],camera['height']
    txmax,tymax=(w+15)//16,(h+15)//16
    x0=np.floor((cx-ex)/16).clip(-16384,16383).astype(np.int64)
    x1=np.floor((cx+ex)/16).clip(-16384,16383).astype(np.int64)
    y0=np.floor((cy-ey)/16).clip(-16384,16383).astype(np.int64)
    y1=np.floor((cy+ey)/16).clip(-16384,16383).astype(np.int64)
    yidx=np.arange(tymax)[None,:]
    use=conic&((y1-y0)>=4)&((x1-x0)>=4)
    rho=rho[:,None]
    cy_t=.5*(y0+y1+1)[:,None]
    ey_t=np.maximum(.5*(y1-y0+1),.5)[:,None]
    cx_t=.5*(x0+x1+1)[:,None]
    ex_t=np.maximum(.5*(x1-x0+1),.5)[:,None]
    yh0=np.clip((yidx-.42-cy_t)/ey_t,-1,1)
    yh1=np.clip((yidx+1+.42-cy_t)/ey_t,-1,1)
    a0=np.clip(-rho,yh0,yh1)
    a1=np.clip(rho,yh0,yh1)
    r0=rho*a0-np.sqrt(np.maximum((1-rho*rho)*(1-a0*a0),0))
    r1=rho*a1+np.sqrt(np.maximum((1-rho*rho)*(1-a1*a1),0))
    left=np.maximum(np.where(use[:,None],np.floor(cx_t+r0*ex_t-.85),x0[:,None]).astype(np.int64),np.maximum(x0[:,None],0))
    right=np.minimum(np.where(use[:,None],np.floor(cx_t+r1*ex_t+.85),x1[:,None]).astype(np.int64),np.minimum(x1[:,None],txmax-1))
    spans=np.where((y0[:,None]<=yidx)&(yidx<=y1[:,None]),np.maximum(right-left+1,0),0)
    cdf=np.cumsum(spans.reshape(-1))
    picks=np.random.default_rng(seed).choice(cdf[-1],size=min(count,cdf[-1]),replace=False)
    packed=np.searchsorted(cdf,picks,side='right')
    pi,ty=np.divmod(packed,tymax)
    tx=picks-np.where(packed>0,cdf[np.maximum(packed-1,0)],0)+left[pi,ty]
    return pi,tx,ty,int(cdf[-1])


def tile_work(projection,camera,pi,tx,ty,block=512):
    a,mu,qq,arch,cx,cy,ex,ey,rho,conic=projection
    a,mu,qq,arch,cx,cy,ex,ey,conic=[z[pi] for z in (a,mu,qq,arch,cx,cy,ex,ey,conic)]
    n=len(pi)
    w,h,focal=camera['width'],camera['height'],camera['focal']
    step=np.float32(1/focal)
    ray_corner=np.column_stack([((tx*16+.5-w/2)*step),((ty*16+.5-h/2)*step),np.full(n,-1)]).astype(np.float32)
    a32,mu32=a.astype(np.float32),mu.astype(np.float32)
    o=dot3(a32,-mu32[:,None,:]).astype(np.float64)
    d0=dot3(a32,ray_corner[:,None,:]).astype(np.float64)
    dx=(a32[:,:,0]*step).astype(np.float64)
    dy=(a32[:,:,1]*step).astype(np.float64)
    y,x=np.indices((16,16))
    xf,yf=x.ravel(),y.ravel()
    vals=np.empty((n,4),dtype=np.int64)
    data={f'{sx}x{sy}':dict(new_q_tests_elided=0,subtiles_tested=0,certified_subtiles=0,
                            misclassified_hits=0,ideal_q_tests_elided=0,
                            overdraw_elided_by_material={str(k):0 for k in range(8)})
           for sx,sy in PARTITIONS}

    old_bad=0
    for j in range(0,n,block):
        k=slice(j,min(j+block,n))
        bx,by=tx[k,None]*16+xf,ty[k,None]*16+yf
        aabb=(bx>=np.floor(cx-ex)[k,None])&(bx<=np.ceil(cx+ex)[k,None]) & (
              by//4>=np.floor(np.maximum(cy-ey,0)*.25)[k,None])&(
              by//4<=np.ceil(np.maximum(cy+ey,0)*.25)[k,None])
        aabb &= (bx<w)&(by<h)
        q0=stock_q(o[k],d0[k],dx[k],dy[k],xf,yf,0)
        q_all=np.minimum(q0,stock_q(o[k],d0[k],dx[k],dy[k],xf,yf,1))
        np.minimum(q_all,stock_q(o[k],d0[k],dx[k],dy[k],xf,yf,2),out=q_all)
        old=whole_stock_helper(o[k],d0[k],dx[k],dy[k],qq[k])&np.isin(arch[k],VOL)
        old_bad+=int(np.count_nonzero(aabb&(q_all<=qq[k,None])&old[:,None]))
        aabb &= ~old[:,None]
        miss=aabb&(q0>qq[k,None])
        good=aabb&(q_all<=qq[k,None])
        vals[k,0]=aabb.sum(axis=1)
        vals[k,1]=miss.sum(axis=1)
        vals[k,2]=good.sum(axis=1)
        vals[k,3]=conic[k]
        for sx,sy in PARTITIONS:
            row=data[f'{sx}x{sy}']
            for xmin in range(0,16,sx):
                for ymin in range(0,16,sy):
                    xmax,ymax=xmin+sx-1,ymin+sy-1
                    keep=(xf>=xmin)&(xf<=xmax)&(yf>=ymin)&(yf<=ymax)
                    any_pre=np.any(aabb[:,keep],axis=1)
                    row['subtiles_tested']+=int(np.count_nonzero(any_pre))
                    lower=float_safe_lower(o[k],d0[k],dx[k],dy[k],(xmin,xmax,ymin,ymax))
                    reject=(lower>qq[k])&any_pre
                    eligible_count=aabb[:,keep].sum(axis=1)
                    row['certified_subtiles']+=int(np.count_nonzero(reject))
                    row['new_q_tests_elided']+=int(eligible_count[reject].sum())
                    row['misclassified_hits']+=int(np.count_nonzero(good[:,keep]&reject[:,None]))
                    row['ideal_q_tests_elided']+=int(eligible_count[~np.any(good[:,keep],axis=1)].sum())
                    for karch in np.unique(arch[k]):
                        row['overdraw_elided_by_material'][str(karch)]+=int(eligible_count[reject&(arch[k]==karch)].sum())
    for row in data.values():
        row['percent_eligible_q_tests_elided']=100*row['new_q_tests_elided']/vals[:,0].sum()
        row['percent_q_miss_tests_elided']=100*row['new_q_tests_elided']/vals[:,1].sum()
        row['mean_q_tests_elided_per_evaluated_bound']=row['new_q_tests_elided']/row['subtiles_tested']
    return {'tiles':n,'aabb_pass_after_old_whole_tile':int(vals[:,0].sum()),
            'stock_q_miss_candidates':int(vals[:,1].sum()),'baseline_possible_hits':int(vals[:,2].sum()),
            'sample_conic_tile_fraction':float(vals[:,3].mean()),
            'old_helper_possible_hit_exclusions_in_proxy':old_bad,'subtile':data}


def adversaries(seed=26967):
    rng=np.random.default_rng(seed)
    n=4000
    d0=rng.normal(size=(n,3))*np.exp2(rng.uniform(-54,42,size=(n,1)))
    dx=rng.normal(size=(n,3))*np.exp2(rng.uniform(-50,40,size=(n,1)))
    dy=rng.normal(size=(n,3))*np.exp2(rng.uniform(-50,40,size=(n,1)))
    o=rng.normal(size=(n,3))*np.exp2(rng.uniform(-44,42,size=(n,1)))
    # Force severe cancellation, finite zero, nearly parallel rays and f32
    # input subnormal values. Some coordinates make the denominator floor
    # active. Finite guards retain any out-of-domain case.
    d0[:500] = -7*dx[:500]-8*dy[:500]
    d0[500:700]=0.
    dx[500:700]=0.
    dy[500:700]=0.
    dx[700:850]=np.float32(2**-145)
    dy[700:850]=0.
    o[850:1050]=d0[850:1050]*np.exp2(rng.uniform(-5,25,size=(200,1)))
    o,d0,dx,dy=(z.astype(np.float32).astype(np.float64) for z in (o,d0,dx,dy))
    tested=0
    misses=0
    violations=0
    for sx,sy in PARTITIONS:
        for xmin in range(0,16,sx):
            for ymin in range(0,16,sy):
                xmax,ymax=xmin+sx-1,ymin+sy-1
                y,x=np.mgrid[ymin:ymax+1,xmin:xmax+1]
                with np.errstate(over='ignore',invalid='ignore'):
                    truth=np.stack([stock_q(o,d0,dx,dy,x.ravel(),y.ravel(),mode) for mode in range(3)])
                finite=np.isfinite(truth).all(axis=(0,2))
                observed=np.min(truth,axis=(0,2))
                lower=float_safe_lower(o,d0,dx,dy,(xmin,xmax,ymin,ymax))
                violations+=int(np.count_nonzero(finite&(lower>observed)))
                # Probe thresholds at a representable boundary and below it.
                with np.errstate(over='ignore',invalid='ignore'):
                    below=np.nextafter(observed,np.float32(-np.inf))
                misses+=int(np.count_nonzero(finite&(lower>below)))
                tested+=int(np.count_nonzero(finite))
    assert violations==0
    return {'seed':seed,'explicit_points_bypassed':True,'tested_finite_cell_rectangles':tested,
            'stock_q_rounded_boundary_misses_below_one_ulp':misses,'bound_violations':violations,
            'rounding_variants':3}


def main(root,count):
    pooled=json.loads((root/'macro-meta.json').read_text())
    packed=(root/'macros.bin').read_bytes()
    assert hashlib.sha256(packed).hexdigest()==pooled['sha256']
    words=np.frombuffer(packed,dtype='<f4').reshape(-1,pooled['stride'])
    result={'adversarial':adversaries(),'macros_sha256':pooled['sha256'],'generated_base_macros':pooled['total'],'views':[]}
    for camera in pooled['views']:
        scenarios=[]
        for q_idx,q in enumerate([0.0,.5,1.0]):
            project=macro_projection(words,camera,q)
            ii,x,y,npairs=sample_tiles(project,camera,count,83971+q_idx)
            row=tile_work(project,camera,ii,x,y)
            row.update({'q_range_fraction':q,'proxy_pair_population':npairs})
            assert all(stats['misclassified_hits']==0 for stats in row['subtile'].values())
            scenarios.append(row)
        result['views'].append({'id':camera['id'],'q_brackets':scenarios})
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('directory',type=Path)
    p.add_argument('--count',type=int,default=18_000)
    args=p.parse_args()
    main(args.directory,args.count)
