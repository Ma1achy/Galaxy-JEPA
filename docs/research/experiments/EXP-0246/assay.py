"""Preregistered CPU manufactured experiment. No observational inputs."""
from hashlib import sha256
from pathlib import Path
import json

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.special import ndtr

OUT = Path(__file__).resolve().parent
PROTOCOL = '702df5d0a17d211dcab5bca953c224aacf783903c6d57f0f8b37a222153151f5'
PIX = 12.69
FINE = 52 / np.sqrt(8 * np.log(2))
COARSE = FINE * 2
GRID = (np.arange(81) - 40) * PIX
Y, X = np.meshgrid(GRID, GRID, indexing='ij')
POINTS = np.stack((X, Y), axis=-1)
QUAD = (np.arange(5) + .5) / 5 * PIX - PIX / 2
SUBPOINTS = POINTS[..., None, :] + np.stack(np.meshgrid(QUAD, QUAD), axis=-1).reshape(25, 2)
CASE_NAMES = ('single', 'smooth_diffuse', 'association', 'same_covariance_diffuse', 'blend', 'point_leakage', 'same_photons_owned', 'blank')
LABELS = ('single point', 'diffuse', 'association', 'blend', 'compact/diffuse mixture')
CLASS = (0,1,2,1,3,4,4,-1)
FLUXES = (160., 1600.)
SCALES = (('aperture', (0,1)), ('multibeam joint', (0,1,2,3,4)), ('with pair marks', tuple(range(11))))
FEATURES = ('log aperture flux fine', 'peak to aperture fine', 'growth difference coarse minus fine',
            '52 pc second-moment excess / beam variance', '104 pc second-moment excess / beam variance',
            '52–104 pc normalized fine residual rms', 'pair fraction 104–208 pc', 'pair fraction 208–416 pc',
            'pair count radial-null ratio 104–208 pc', 'pair count radial-null ratio 208–416 pc',
            'marked excess over shuffle 104–208 pc')
SCALES = (SCALES[0], ('multibeam joint', (0,1,2,3,4,5)), SCALES[2])


def gaussian(center, covariance):
    if covariance[0,1] == 0:
        sigma = np.sqrt(np.diag(covariance))
        steps = GRID[:,None] - np.asarray(center)
        ap = ndtr((steps + PIX/2) / sigma) - ndtr((steps - PIX/2) / sigma)
        return np.outer(ap[:,1], ap[:,0])
    residual = SUBPOINTS - center
    reverse = np.linalg.inv(covariance)
    q = ((residual @ reverse) * residual).sum(axis=-1)
    return np.exp(-q/2).mean(axis=-1) * (PIX**2 / (2*np.pi*np.sqrt(np.linalg.det(covariance))))


def center_sources(xy, weights):
    return xy - np.average(xy,axis=0,weights=weights)


def stamp(rng, case, flux, crowded):
    phase = rng.uniform(-PIX/2,PIX/2,2)
    angle = rng.uniform(0,2*np.pi)
    rotation = np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    offsets = rng.normal(0,8,(6,2)) + np.array([[-36,-12],[-36,-12],[24,-15],[24,-15],[7,33],[7,33]])
    offsets *= rng.uniform(.88,1.75)
    weights = rng.dirichlet(np.full(6,2.5))
    offsets = center_sources(offsets,weights) @ rotation
    match = (offsets * weights[:,None]).T @ offsets
    sigma = rng.uniform(37,68)
    shape = rotation.T @ np.diag([sigma**2,(sigma*rng.uniform(.68,.96))**2]) @ rotation
    separation = rng.uniform(22,115)
    mix = rng.uniform(.32,.68)
    blend_xy = np.array([[0.,0.],[separation,0.]]) @ rotation
    blend_flux = np.array([mix,1-mix])
    field_cov = FINE**2 * np.eye(2)
    if case == 'blank':
        xy, weights, covariance = np.zeros((0,2)),np.zeros(0),[]
    elif case == 'single':
        xy,weights,covariance=np.zeros((1,2)),np.array([1.]),[field_cov]
    elif case in ('smooth_diffuse','same_covariance_diffuse'):
        xy,weights,covariance=np.zeros((1,2)),np.array([1.]),[field_cov + (shape if case=='smooth_diffuse' else match)]
    elif case == 'association':
        xy,covariance=offsets,[field_cov]*len(weights)
    elif case == 'blend':
        xy,weights,covariance=center_sources(blend_xy,blend_flux),blend_flux,[field_cov]*2
    else:
        xy,weights,covariance=np.zeros((2,2)),np.array([mix,1-mix]),[field_cov,field_cov+shape]
    if case != 'blank':
        assert abs(np.sum(weights) - 1) < 2e-14 and np.linalg.norm(np.sum(xy*weights[:,None],axis=0)) < 2e-12
    truth_cov = np.zeros((2,2))
    signal=np.zeros_like(X)
    for coord, weight, cov in zip(xy,weights,covariance,strict=True):
        signal += flux * weight * gaussian(phase+coord,cov)
        truth_cov += weight * (cov + np.outer(coord,coord))
    counts = np.sum(signal)
    raw_signal = signal.copy()
    distractors = np.zeros_like(signal)
    if crowded:
        for neighbour in range(3):
            direction = rng.uniform(0,np.pi*2)
            distance = rng.uniform(60,180)
            noise_position = phase + distance * np.array([np.cos(direction),np.sin(direction)])
            distractor_flux = rng.uniform(40,240)
            distractors += distractor_flux * gaussian(noise_position,field_cov)
    sky = rng.uniform(4.6,5.4) + (rng.uniform(-.001,.001,2) * POINTS).sum(axis=-1)
    image = rng.poisson(np.maximum(signal+distractors+sky,0)).astype(float)+rng.normal(0,1,X.shape)
    coarse = to_coarse(image)
    snr_copy = to_coarse(raw_signal)
    centroid = np.sum(raw_signal[...,None] * POINTS,axis=(0,1)) / counts if counts else phase
    observed_cov = np.einsum('yx,yxi,yxj->ij',raw_signal,POINTS-centroid,POINTS-centroid) / counts if counts else truth_cov
    unit = gaussian(phase,field_cov)
    return image,coarse,unit,{
        'native_fraction_error': abs(counts/flux-1) if case!='blank' else abs(counts),
        'coarse_fraction_error': abs(snr_copy.sum()/flux-1) if case!='blank' else abs(snr_copy.sum()),
        'centroid_error_pc': np.linalg.norm(centroid-phase),
        'analytic_convolved_covariance_pc2': truth_cov.tolist(),
        'sampled_covariance_pc2': observed_cov.tolist(),
        'ground_pairs': np.histogram(pair_dist(xy),bins=[52,104,208,416])[0].tolist(),
    },phase


def to_coarse(im):
    return gaussian_filter(im,np.sqrt(COARSE**2-FINE**2)/PIX,mode='constant',truncate=5.)


def pair_dist(xy):
    return np.linalg.norm((xy[:,None,:]-xy[None,:,:])[np.triu_indices(len(xy),1)],axis=1)


def sky_subtract(im,phase):
    rel=POINTS-phase
    r=np.linalg.norm(rel,axis=-1)
    ring=(r>=190)&(r<=230)
    background=np.median(im[ring])
    gradient=np.linalg.lstsq(rel[ring],im[ring]-background,rcond=None)[0]
    sky=background+(rel*gradient).sum(axis=-1)
    sigma=1.4826*np.median(abs(im[ring]-sky[ring]))
    return im-sky,sigma


def pair_fields(image, coarse, phase, sigma, rng):
    r=np.linalg.norm(POINTS-phase,axis=-1)
    candidates=np.column_stack(np.where((image==maximum_filter(image,size=3))&(r<=180)&(image-coarse>2*sigma)&(image>0)))
    marks=[]
    locations=[]
    ranked=sorted(candidates,key=lambda index:-image[tuple(index)])
    for yx in ranked:
        xy=POINTS[tuple(yx)]-phase
        if not locations or min(np.linalg.norm(np.array(locations)-xy,axis=1))>=52:
            locations.append(xy)
            marks.append(image[tuple(yx)])
    if len(marks)<2:
        return [np.nan]*5,len(marks)
    locations=np.array(locations)
    marks=np.array(marks)
    pairs=np.triu_indices(len(marks),1)
    weights=marks[pairs[0]]*marks[pairs[1]]
    d=pair_dist(locations)
    bins=[104,208,416]
    observed=np.histogram(d,bins=bins)[0]
    f=np.histogram(d,bins=bins,weights=weights)[0]/weights.sum()
    radii=np.linalg.norm(locations,axis=1)
    sum_angle_counts=np.zeros(2)
    mark_summary=[]
    for k in range(32):
        angles=rng.uniform(0,2*np.pi,len(marks))
        random_xy=radii[:,None]*np.column_stack((np.cos(angles),np.sin(angles)))
        sum_angle_counts+=np.histogram(pair_dist(random_xy),bins=bins)[0]
        permutation=marks.copy()
        for region in (radii<79,radii>=79):
            permutation[region]=rng.permutation(permutation[region])
        mf=permutation[pairs[0]]*permutation[pairs[1]]
        mark_summary.append(mf[(d>=104)&(d<208)].sum()/mf.sum())
    ratios=(observed+.5)/(sum_angle_counts/32+.5)
    return [*f,*ratios,f[0]-np.mean(mark_summary)],len(marks)


def measure(image,coarse,unit,phase,rng):
    fine,sigma=sky_subtract(image,phase)
    broad,sigma2=sky_subtract(coarse,phase)
    samples=np.square(SUBPOINTS-phase).sum(axis=-1)
    r2=np.square(POINTS-phase).sum(axis=-1)
    a26,a104=[(samples<=r**2).mean(axis=-1) for r in (26,104)]
    ff=(fine*a104).sum()
    cf=(broad*a104).sum()
    x=(fine*a26).sum()
    y=(broad*a26).sum()
    local=(r2<=104**2)
    high=(fine-broad)[local]
    rms=np.std(high)/max(ff,1)
    pairs,npeaks=pair_fields(fine,broad,phase,sigma,rng)
    def moment(signal,flux): return (signal*a104*r2).sum()/max(flux,1)
    ub=to_coarse(unit)
    result=[np.log(max(ff,1)), np.max(fine[local])/max(ff,1), y/max(cf,1)-x/max(ff,1),
        (moment(fine,ff)-moment(unit,(a104*unit).sum()))/(FINE**2),
        (moment(broad,cf)-moment(ub,(a104*ub).sum()))/(COARSE**2),rms,*pairs]
    return ff, cf, np.array(result), {'npeaks':npeaks,'sigma_fine_sky':sigma,'sigma_coarse_sky':sigma2}


def dataset(seed,n):
    rows=[]
    base=np.random.SeedSequence(seed)
    for seq, flux, crowded in zip(base.spawn(4), (160.,160.,1600.,1600.), (False,True,False,True),strict=True):
        for rowid, case_seed in enumerate(seq.spawn(n)):
            shape_seed=[int(q) for q in case_seed.generate_state(4)]
            owned_maps=None
            for case_idx,case in enumerate(CASE_NAMES):
                rng=np.random.default_rng(shape_seed)
                image,coarse,unit,truth,phase=stamp(rng,case,flux,crowded)
                features_rng=np.random.default_rng([*shape_seed,10])
                ff,cf,features,witness=measure(image,coarse,unit,phase,features_rng)
                equality=None
                if case=='point_leakage':
                    owned_maps=(image.copy(),coarse.copy(),features.copy())
                if case=='same_photons_owned':
                    equality=(np.array_equal(image,owned_maps[0]) and np.array_equal(coarse,owned_maps[1]) and
                              np.array_equal(features,owned_maps[2],equal_nan=True))
                    assert equality
                row={'case':case,'class':CLASS[case_idx],'crowded':crowded,'nominal_flux':flux,'pair_id':rowid,
                     'flux_fine':ff,'flux_coarse':cf,'features':features,'witness':witness,'truth':truth,'equality':equality}
                rows.append(row)
    return rows


def conditional_distance(a,c,scale):
    valid=np.isfinite(a)&np.isfinite(c)&np.isfinite(scale)
    return np.sqrt(np.mean(((a[valid]-c[valid])/scale[valid])**2)) if valid.any() else np.inf


def wilson(n,total):
    p=n/total
    z=1.95996398454
    mid=(p+z**2/(2*total))/(1+z**2/total)
    half=z*np.sqrt(p*(1-p)/total+z**2/(4*total**2))/(1+z**2/total)
    return [max(0.,mid-half),min(1.,mid+half)]


def q(x):
    x=np.asarray(x,dtype=float)
    x=x[np.isfinite(x)]
    return np.quantile(x,[.1,.5,.9]).tolist() if len(x) else None


def score(train,calibration,held):
    output=[]
    for flux in FLUXES:
        for crowded in (False,True):
            mask=lambda r:r['nominal_flux']==flux and r['crowded']==crowded
            train_sel=list(filter(mask,train))
            cal=list(filter(mask,calibration))
            test=list(filter(mask,held))
            blanks=np.array([r['flux_fine'] for r in cal if r['class']==-1])
            blank_coarse=np.array([r['flux_coarse'] for r in cal if r['class']==-1])
            thresh=5*1.4826*np.median(abs(blanks-np.median(blanks)))
            vals=np.array([r['features'] for r in train_sel if r['class']!=-1 and r['flux_fine']>thresh])
            center=np.nanmedian(vals,axis=0)
            scales=np.maximum(1.4826*np.nanmedian(abs(vals-center),axis=0),1e-5)
            proto=[np.nanmedian([r['features'] for r in train_sel if r['class']==cls and r['flux_fine']>thresh],axis=0) if any(
                 r['class']==cls and r['flux_fine']>thresh for r in train_sel) else np.full(len(FEATURES),np.nan) for cls in range(len(LABELS))]
            measures={'nominal_flux':flux,'crowded':crowded,'detection_threshold':thresh,
                      'blank_pair_aperture_correlation':np.corrcoef(blanks,blank_coarse)[0,1], 'scorers':{}}
            for method,cols in SCALES:
                k=list(cols)
                cal_dist=[[conditional_distance(r['features'][k],vec[k],scales[k]) for r in cal if r['class']==cls and r['flux_fine']>thresh]
                          for cls,vec in enumerate(proto)]
                res={case:[] for case in CASE_NAMES}
                for r in test:
                    detected=bool(r['flux_fine']>thresh)
                    pvalues=[]
                    for c,vec in enumerate(proto):
                        s=conditional_distance(r['features'][k],vec[k],scales[k])
                        values=cal_dist[c]
                        pvalues.append(float((1+np.sum(np.asarray(values)>=s))/(len(values)+1)) if values and np.isfinite(s) else 1.0)
                    # An unsupported label has no rejection evidence. It cannot turn into a singleton call.
                    found=tuple(i for i,p in enumerate(pvalues) if p>.10) if detected and all(len(v)>0 for v in cal_dist) else ()
                    res[r['case']].append((r, detected, found,pvalues))
                for a,b in zip(res['point_leakage'],res['same_photons_owned'],strict=True):
                    assert a[1:]==b[1:]
                summaries={}
                for case,values in res.items():
                    nt=len(values)
                    counts={ 'detected':sum(v[1] for v in values),
                        'unique_and_correct':sum(v[2]==(v[0]['class'],) for v in values),
                        'unique_and_wrong':sum(len(v[2])==1 and v[2][0]!=v[0]['class'] for v in values),
                        'compatible_multiple':sum(len(v[2])>1 for v in values),
                        'detected_empty':sum(v[1] and not v[2] for v in values),
                        'not_detected':sum(not v[1] for v in values),
                        'contains_true':sum(v[0]['class'] in v[2] for v in values)}
                    summaries[case]={'n':nt,'counts':counts, 'wilson_95':{k:wilson(n,nt) for k,n in counts.items()},
                        'singleton_label_count':{LABELS[i]:sum(v[2]==(i,) for v in values) for i in range(len(LABELS))},
                        'compatible_label_count':{LABELS[i]:sum(i in v[2] for v in values) for i in range(len(LABELS))},
                        'features_p10_p50_p90':{name:q([v[0]['features'][r] for v in values]) for r,name in enumerate(FEATURES)},
                        'compatible_set_count':{','.join(LABELS[i] for i in t):sum(v[2]==t for v in values) for t in sorted({v[2] for v in values})}}
                measures['scorers'][method]={'training_detected':sum(r['flux_fine']>thresh for r in train_sel if r['class']!=-1),
                    'calibration_detected_by_class':{LABELS[i]:len(v) for i,v in enumerate(cal_dist)},'cases':summaries}
            output.append(measures)
    return output


def main():
    assert sha256((OUT/'protocol.md').read_bytes()).hexdigest()==PROTOCOL
    train=dataset(24601,32)
    print('training complete',flush=True)
    calibration=dataset(24602,40)
    print('calibration complete',flush=True)
    held=dataset(24603,64)
    print('held complete',flush=True)
    all_rows=train+calibration+held
    covariance_differences=[]
    for i in range(0,len(all_rows),len(CASE_NAMES)):
        group=all_rows[i:i+len(CASE_NAMES)]
        hierarchy=group[2]['truth']; smooth=group[3]['truth']
        covariance_differences.append(np.linalg.norm(np.array(hierarchy['analytic_convolved_covariance_pc2'])-smooth['analytic_convolved_covariance_pc2']))
    invariant={name:max(r['truth'][name] for r in all_rows) for name in ('native_fraction_error','coarse_fraction_error','centroid_error_pc')}
    invariant['analytic_covariance_pair_max_Frobenius_pc2']=max(covariance_differences)
    invariant['identical_maps_and_ownership_pair_feature_count']=sum(r['equality'] is True for r in all_rows)
    assert invariant['native_fraction_error']<5e-4 and invariant['coarse_fraction_error']<5e-4 and invariant['centroid_error_pc']<.03
    result={'protocol_sha256':PROTOCOL,'source_sha256':sha256(Path(__file__).read_bytes()).hexdigest(),
        'num_stamps':{'train':len(train),'calibration':len(calibration),'held':len(held)}, 'bounded_invariants':invariant,
        'held_results':score(train,calibration,held),
        'blank_background':{'held_fine_sigma_p10_p50_p90':q([r['witness']['sigma_fine_sky'] for r in held if r['class']==-1]),
                            'held_coarse_sigma_p10_p50_p90':q([r['witness']['sigma_coarse_sky'] for r in held if r['class']==-1])},
        'oversampling':{'fine_FWHM_pc':52,'coarse_FWHM_pc':104,'pixel_pc':PIX},
        'held_ground_truth':{case:{
            'ground_pairs_52_to_104_104_to_208_208_to_416_pc':np.sum([r['truth']['ground_pairs'] for r in held if r['case']==case],axis=0).tolist(),
            'continuous_trace_covariance_pc2_q10_q50_q90':q([np.trace(r['truth']['analytic_convolved_covariance_pc2']) for r in held if r['case']==case]),
            'sampled_trace_covariance_pc2_q10_q50_q90':q([np.trace(r['truth']['sampled_covariance_pc2']) for r in held if r['case']==case]),
            } for case in CASE_NAMES},
        }
    (OUT/'report.json').write_text(json.dumps(result,indent=2,allow_nan=False,default=lambda value:value.item())+'\n')


if __name__=='__main__':
    main()
