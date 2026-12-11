"""Optically thin analytic projection of exact EXP-0067 source buffers."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'rosse-exp0090'))
from compact import (CUTS, KPC_PER_ARCSEC, MATCH, PIX, PSF, SMOOTHS, STRATA,
                     Frame, block_draws, load, model_sigma)

FOCUS=('basePoint','macroHii','macroYoungCluster','macroDiffuseDisc')


def bracket(values, grid):
    x=np.clip(values,grid[0],grid[-1])
    left=np.clip(np.searchsorted(grid,x,side='right')-1,0,len(grid)-2)
    return left,(x-grid[left])/(grid[left+1]-grid[left])


def band(ph, flags, lut):
    """Port of EXP-0072 stellar LUT witness with explicit float32 arithmetic."""
    words=ph.view('<u4')
    packed=words[:,13].copy().view('<f2').reshape(-1,2).astype(np.float32)
    a, fa=bracket(packed[:,0],lut[5:27])
    z, fz=bracket(packed[:,1],lut[:5])
    w=np.stack(((1-fz)*(1-fa),(1-fz)*fa,fz*(1-fa),fz*fa),axis=1)
    cells=np.stack((z*22+a,z*22+a+1,(z+1)*22+a,(z+1)*22+a+1),axis=1)
    cont=lut[4*(11+cells)+2]*w
    neb=lut[4*(121+cells)+2]*w
    spectrum=[]
    for terms in (cont,neb):
        spectrum.append(((terms[:,0]+terms[:,1])+terms[:,2])+terms[:,3])
    logamp=ph[:,12]
    er=np.exp(np.minimum(logamp,20))
    amp=np.where(logamp<-16,0,np.where(logamp>20,logamp,np.where(logamp<-8,
                 er*(1+er*(-.5+er/3)),np.log(1+er))))
    fneb=np.clip(ph[:,7],0,1)
    cont=amp*spectrum[0]
    neb=amp*(fneb*spectrum[1])
    cont[(flags&1)!=0]=0
    neb[(flags&1)!=0]=0
    return cont.astype(float),neb.astype(float)


def label(ph, pool, metadata):
    pop=ph.view('<u4')[:,3]
    flags=pop>>14
    arch=(flags>>6)&7
    components=metadata['components']
    archetypes=metadata['archetypes']
    c=(pop>>8)&15
    flag_point=(arch==archetypes['POINT_STAR']) | ((flags&2)!=0)
    output=np.full(len(ph),'unknown',dtype='<U24')
    if pool=='base':
        assert flag_point.all()
        output[:]='basePoint'
    elif pool=='dynamic':
        output[:]='dynamicOther'
        output[flag_point]='dynamicPoint'
        output[arch==archetypes['HII_NEBULA']]='dynamicHii'
    else:
        output[arch==archetypes['HII_NEBULA']]='macroHii'
        output[arch==archetypes['STAR_CLUSTER']]='macroOldCluster'
        output[(arch==archetypes['STAR_CLUSTER'])&(c==components['CLUMP'])]='macroYoungCluster'
        output[arch==archetypes['DIFFUSE_STELLAR']]='macroOtherDiffuse'
        output[(arch==archetypes['DIFFUSE_STELLAR'])&(c==components['DISC'])]='macroDiffuseDisc'
        output[flag_point|(arch==archetypes['AGN_OUTFLOW'])]='macroAgn'
        output[(flags&2)!=0]='macroForeground'
    output[(flags&1)!=0]=pool+'Dust' if pool!='roots' else 'macroDust'
    dust_ext=(flags&4)!=0
    # Extinction-only records carry no direct optical source flux per the LUT.
    output[dust_ext & ((flags&1)==0) & (output=='unknown')]='extinctionOnly'
    assert not np.any(output=='unknown')
    return output,flags,flag_point


def checked_buffer(base, item):
    path=base/item['file']
    data=path.read_bytes()
    assert sha256(data).hexdigest()==item['sha256']
    return np.frombuffer(data,dtype='<f4')


def source_maps(seed, metadata, audit, input_base):
    row=metadata['seeds'][seed]
    assert row['paths']['roots']['sha256']==audit['macro']['sha256']
    assert row['paths']['base']['sha256']==audit['base']['sha256']
    assert row['stats']['dynamicPrimCount']==0
    files=row['paths']
    scale=metadata['cameraScalePx']
    P=np.array(metadata['cameraMatrix']).reshape(3,3)[:2]
    side=metadata['camera']['width']
    assert side==metadata['camera']['height']
    lut=checked_buffer(input_base,metadata['compiledLut'])
    assert (lut[4*231+2::4]==0).all()
    tables={}
    images={}
    error=0.
    for kind,published in [('roots','macro'),('base','base')]:
        ph=checked_buffer(input_base,files[kind]).reshape(-1,metadata['stride'])
        categories,flags,point=label(ph,kind,metadata)
        continuum,nebula=band(ph,flags,lut)
        f=continuum+nebula
        centre=ph[:,:3].astype(float)@P.T*scale+(side-1)/2
        for family in np.unique(categories):
            mask=categories==family
            assert family in audit[published]['groups']
            standard=audit[published]['groups'][family]
            total=[continuum[mask].sum(),nebula[mask].sum()]
            comparator=[standard[k] for k in ('continuumF814W','nebularF814W')]
            np.testing.assert_allclose(total,comparator,rtol=2e-6,atol=1e-12)
            for current,ref in zip(total,comparator):
                if ref>0:
                    error=max(error,abs(current-ref)/ref)
            active=np.flatnonzero(mask & (f>0))
            if not len(active):
                continue
            geometric=np.maximum(ph[active,4:7].astype(float),.008)*scale
            q=Rotation.from_quat(ph[active,8:12]).as_matrix()
            q2=P@q
            c=(q2*geometric[:,None,:]**2)@np.swapaxes(q2,1,2)
            c[point[active]]=0
            native_var=np.where(point[active],.13,.09)
            c+=(native_var+model_sigma(PSF)**2)[:,None,None]*np.eye(2)
            weight=f[active]
            image=project(centre[active],c,weight,side)
            eqwidth=(np.linalg.det(c)**.25)*PIX*np.sqrt(8*np.log(2))
            ideal_peak=weight/(2*np.pi*np.sqrt(np.linalg.det(c)))
            tables[family]={'n_records':int(mask.sum()),'n_positive':len(active),
                'input_continuum':total[0],'input_nebular':total[1],
                'image_sum_pre_crop_factor':float(image.sum()),
                'fraction_flux_in_frame':float(image.sum()/sum(total)),
                'effective_width_sky_arcsec_q10_50_90':np.percentile(eqwidth,[10,50,90]).tolist(),
                'single_isolated_packet_F814W_peak_proxy_q50_90_99':np.percentile(ideal_peak,[50,90,99]).tolist()}
            images[family]=image
    return tables,images,error


def project(centres,covs,weights,side):
    img=np.zeros((side,side),dtype=float)
    precision=np.linalg.inv(covs)
    norm=weights/(2*np.pi*np.sqrt(np.linalg.det(covs)))
    lower=np.maximum(np.floor(centres-5*np.sqrt(np.diagonal(covs,axis1=1,axis2=2))).astype(int),0)
    upper=np.minimum(np.ceil(centres+5*np.sqrt(np.diagonal(covs,axis1=1,axis2=2))).astype(int)+1,side)
    for (x,y),Q,w,(x0,y0),(x1,y1) in zip(centres,precision,norm,lower,upper,strict=True):
        if x0>=x1 or y0>=y1:
            continue
        dx=np.arange(x0,x1)-x
        dy=np.arange(y0,y1)-y
        exponent=Q[0,0]*dx[None,:]**2+2*Q[0,1]*dx[None,:]*dy[:,None]+Q[1,1]*dy[:,None]**2
        img[y0:y1,x0:x1]+=w*np.where(exponent<=25,np.exp(-.5*exponent),0.)
    return img


def peaks(frame,mask,lo,hi,cut):
    z=frame.bands[6.]
    a,j=z['arm'],z['row']
    pick=mask[a,j] & (frame.rad[j]>=lo) & (frame.rad[j]<hi) & (z['distance']<=6.)
    pick &= z['field'][z['yy'],z['xx']]>=cut
    return np.column_stack((z['xx'][pick],z['yy'][pick]))


def match_stats(reference, candidate):
    if not len(reference):
        return {'raw_candidates':len(candidate),'reference':0,'recall_count':0}
    actual,other=cKDTree(candidate).query(reference)
    seen=actual<=MATCH
    return {'raw_candidates':len(candidate),'reference':len(reference),
            'recall_count':int(seen.sum()),'distinct_matches':len(np.unique(other[seen]))}


def comparison(common, ref, image, track):
    frame=Frame('proxy',image,np.ones_like(image,bool),PSF,
                ((image.shape[0]-1)/2,)*2,track,False)
    frame.extract(6.)
    output=[]
    for lo,hi in STRATA:
        n,blocks,select=block_draws(ref.rad,common,lo,hi)
        if select is None:
            continue
        used=np.zeros_like(common)
        for a,j in blocks:
            used[a,j]=True
        densities={}
        for cut in CUTS:
            stat=frame.peak_density(used,blocks,select,6.,cut,'arm')
            stat.update(match_stats(peaks(ref,used,lo,hi,cut),peaks(frame,used,lo,hi,cut)))
            densities[str(cut)]=stat
        output.append({'range_arcsec':[lo,hi],'n_blocks':n,'densities':densities})
    return output


def point_addition(image):
    """Low-pass replacement used for attribution, with exact finite-frame flux."""
    spread=gaussian_filter(image,model_sigma(6.),mode='reflect')
    np.testing.assert_allclose(spread.sum(),image.sum(),rtol=1e-13)
    return spread


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('worktree',type=Path)
    parser.add_argument('input',type=Path)
    arg=parser.parse_args()
    exp72=arg.worktree/'docs/research/experiments/EXP-0072/results.json'
    source=arg.input.read_bytes()
    checked=json.loads(source)
    audit=json.loads(exp72.read_bytes())
    core=checked_buffer(arg.input.parent,checked['compiledLut'])
    assert sha256(core.tobytes()).hexdigest()==audit['lutSha256']
    frames,data,_=load(arg.worktree)
    for frame in frames.values():
        for smooth in SMOOTHS:
            frame.extract(smooth)
    common=np.logical_and.reduce([frame.density_support() for frame in frames.values()])
    del frame
    track_dir=arg.worktree/'datasets/splat_realism_bench/iteration16_takeover/synthetic_m51_profiles'
    settings={}
    flux_check={}
    for case in audit['cases']:
        if case['variant']!='baseline':
            continue
        seed=str(case['seed'])
        print('projecting '+seed,file=sys.stderr,flush=True)
        ref=frames['synthetic_'+seed]
        track=track_dir/f'analysis-{seed}/continuum_tracks.npz'
        budgets,images,err=source_maps(seed,checked,case,arg.input.parent)
        flux_check[seed]=err
        total=sum(images.values())
        variants={'all_sources':total}
        for family in FOCUS:
            variants['blurred_'+family]=total-images[family]+point_addition(images[family])
        compact=images['macroHii']+images['macroYoungCluster']
        variants['blurred_Hii_and_young_cluster']=total-compact+point_addition(compact)
        np.testing.assert_allclose([v.sum() for v in variants.values()],total.sum(),rtol=1e-13)
        settings[seed]={'budget':budgets,'variants':{k:comparison(common,ref,image,track)
                         for k,image in variants.items()}}
    print(json.dumps({'scope':'CPU projected source proxy without hierarchy/culling/attenuation',
        'input_sha256':sha256(source).hexdigest(),'source_budget_audit_sha256':sha256(exp72.read_bytes()).hexdigest(),
        'spectral_integral_max_abs_relative_error':flux_check,'observational_inputs':data,'maps':settings},indent=2))


if __name__=='__main__':
    main()
