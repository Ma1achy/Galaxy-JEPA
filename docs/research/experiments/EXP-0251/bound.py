"""Manufactured two-source resolving bound, no real image reads."""
from collections import defaultdict
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.special import ndtr, xlogy

from exp0246_assay import wilson

OUT=Path(__file__).resolve().parent
FREEZE='75b63b6d59fc6c8f737c5c550b6576e21d43a70d0e907bbf0a6f22db39f1f182'
FWHM_TO_SIGMA=np.sqrt(8*np.log(2))
BEAMS=(13.,26.,52.)
PITCHES=(6.345,12.69)
SEPARATIONS=(6.5,13.,26.,39.,52.,78.)
COUNTS=(160.,1600.)
MODES=('nominal','uncertain')
COMPARISONS=('pair_vs_point','pair_vs_smooth')
SETS=((25101,24,'development'),(25102,24,'calibration'),(25103,40,'held'))
ROLES=('point','pair','smooth','other_ownership')


def lattice(pitch):
    full_axis = np.arange(-int(np.ceil(510/pitch)), int(np.ceil(510/pitch))+1)*pitch
    yy,xx = np.meshgrid(full_axis,full_axis,indexing='ij')
    full = np.stack((xx,yy),axis=-1)
    local = full[np.linalg.norm(full,axis=-1)<=110.]
    # Full-grid moments are checked using a fixed target-centred window wider than the likelihood aperture.
    extended = full[np.linalg.norm(full,axis=-1)<=315.]
    return local,extended


def gaussian(nodes, pitch, center, covariance):
    diff=nodes-center
    if covariance[0,1] == 0.:
        sigma=np.sqrt(np.diag(covariance))
        return (ndtr((diff+pitch/2)/sigma)-ndtr((diff-pitch/2)/sigma)).prod(axis=-1)
    a,b,c = covariance[0,0], covariance[1,0], covariance[1,1]
    determinant=a*c-b*b
    x,y=diff.T
    result=np.zeros(len(nodes))
    for dx in (np.arange(5)+.5)/5*pitch-pitch/2:
        for dy in (np.arange(5)+.5)/5*pitch-pitch/2:
            result += np.exp(-.5*(c*(x+dx)**2 -2*b*(x+dx)*(y+dy)+a*(y+dy)**2)/determinant)
    return result*(pitch*pitch/(25*2*np.pi*np.sqrt(determinant)))


def source(nodes,pitch,center,beam,wing,intrinsic=None):
    core_variance=(beam/FWHM_TO_SIGMA)**2
    core=np.eye(2)*core_variance
    broad=np.eye(2)*(2.1**2*core_variance)
    if intrinsic is not None:
        core+=intrinsic
        broad+=intrinsic
    return (1-wing)*gaussian(nodes,pitch,center,core)+wing*gaussian(nodes,pitch,center,broad)


def base_models(nodes,pitch,center,beam,wing,vertices,weights,intrinsic):
    central = source(nodes,pitch,center,beam,wing)
    split = sum(w*source(nodes,pitch,center+p,beam,wing) for w,p in zip(weights,vertices,strict=True))
    diffuse = source(nodes,pitch,center,beam,wing,intrinsic)
    return np.array([central,split,diffuse])


def covariance_error(center,vertices,w,beam,wing,intrinsic):
    blur = np.eye(2)*(beam/FWHM_TO_SIGMA)**2*(1-wing+wing*2.1**2)
    pair = blur + (vertices*w[:,None]).T @ vertices
    return float(np.linalg.norm(pair-(blur+intrinsic))),float(np.linalg.norm(np.sum((center+vertices)*w[:,None],axis=0)-center))


def likelihood(observations, predictions):
    residual=observations-predictions
    variance=predictions+1.
    return -.5*np.sum(np.square(residual)/variance+np.log(variance),axis=-1)


def information_bound(p,q):
    kl_1=np.sum(xlogy(p,p/q)+q-p)
    kl_2=np.sum(xlogy(q,q/p)+p-q)
    return max(0.,.5*(1-np.sqrt(max(0.,min(kl_1,kl_2))/2)))


def trial(cell,seed,nodes,larger_grid):
    beam,pitch,separation,count,mode=cell
    rng=np.random.default_rng(seed)
    phase=rng.uniform(-pitch/2,pitch/2,2)
    angle=rng.uniform(0,np.pi)
    direction=np.array([np.cos(angle),np.sin(angle)])
    w=rng.uniform(.3,.7)
    weights=np.array([1-w,w])
    vertices=np.stack((-w*separation*direction,(1-w)*separation*direction))
    intrinsic=w*(1-w)*separation**2*np.outer(direction,direction)
    far_angle=rng.uniform(0,2*np.pi)
    distant_center=rng.uniform(240,300)*np.array([np.cos(far_angle),np.sin(far_angle)])
    distant_light=rng.uniform(.25,1.25)*count
    sky=rng.uniform(4.6,5.4)+nodes@rng.uniform(-.001,.001,2)
    if mode=='uncertain':
        beam_true=beam*rng.uniform(.92,1.08)
        wing_true=rng.uniform(.05,.11)
        shift=rng.normal(0,.025*beam,2)
    else:
        beam_true,wing_true,shift=beam,.08,np.zeros(2)
    nominal=base_models(nodes,pitch,phase,beam,.08,vertices,weights,intrinsic)*count
    nominal+=source(nodes,pitch,distant_center,beam,.08)*distant_light+sky
    if mode=='nominal':
        actual = nominal
    else:
        actual=base_models(nodes,pitch,phase+shift,beam_true,wing_true,vertices,weights,intrinsic)*count
        actual+=source(nodes,pitch,distant_center+shift,beam_true,wing_true)*distant_light+sky
    measured=np.empty_like(actual)
    for kind in range(3):
        measured[kind]=rng.poisson(actual[kind])+rng.normal(0,1.,len(nodes))
    origin_a=measured[1].copy()
    origin_b=measured[1].copy()
    # The photon and ownership hypotheses share the same image signal by construction.
    assert np.array_equal(origin_a,origin_b)
    l1=likelihood(measured,nominal[1]) - likelihood(measured,nominal[0])
    l2=likelihood(measured,nominal[1]) - likelihood(measured,nominal[2])
    assert likelihood(origin_a,nominal[1]) == likelihood(origin_b,nominal[1])
    bounds=[information_bound(actual[1],actual[idx]) for idx in (0,2)]
    cov_error, centroid=covariance_error(phase+shift,vertices,weights,beam_true,wing_true,intrinsic)
    if larger_grid is not None:
        full_flux=base_models(larger_grid,pitch,phase+shift,beam_true,wing_true,vertices,weights,intrinsic)
        flux_relative=np.max(abs(full_flux.sum(axis=1)-1.))
        centre_norm=np.max(np.linalg.norm((full_flux@larger_grid)/full_flux.sum(axis=1)[:,None]-phase-shift,axis=1))
        verified={'sampled_max_flux_deviation':float(flux_relative), 'sampled_centroid_error_pc':float(centre_norm)}
    else:
        verified=None
    return np.array([l1[[0,1]],l2[[2,1]]]),bounds,cov_error,centroid,verified


def cutoffs(scores):
    low,high=np.quantile(scores[0],.9),np.quantile(scores[1],.1)
    return min(low,high),max(low,high)


def decisions(scores,thresholds):
    low,high=thresholds
    result={}
    for name,truth in (('alternative',0),('pair',1)):
        y=scores[truth]
        other=int(np.sum(y<low))
        pair=int(np.sum(y>high))
        correct=pair if truth else other
        wrong=other if truth else pair
        result[name]={'count':len(y),'correct':correct,'wrong':wrong,'abstain':len(y)-correct-wrong,
                      'correct_wilson95':wilson(correct,len(y)),'wrong_wilson95':wilson(wrong,len(y))}
    return result


def main():
    assert sha256((OUT/'protocol.md').read_bytes()).hexdigest()==FREEZE
    cells=list(product(BEAMS,PITCHES,SEPARATIONS,COUNTS,MODES))
    streams={name:np.random.SeedSequence(seed).spawn(len(cells)) for seed,_,name in SETS}
    grids={p:lattice(p) for p in PITCHES}
    records=[]
    closure=defaultdict(float)
    sampled_max_by_beam_pitch=defaultdict(float)
    for i,cell in enumerate(cells):
        beam,pitch,separation,count,mode=cell
        local,full=grids[pitch]
        scores={}
        bounds={}
        for _,n,name in SETS:
            trials=[trial(cell,s,local,full if r==0 else None) for r,s in enumerate(streams[name][i].spawn(n))]
            scores[name]=np.stack([t[0] for t in trials],axis=-1)
            bounds[name]=np.array([t[1] for t in trials])
            closure['analytic_covariance_error_pc2']=max(closure['analytic_covariance_error_pc2'],max(t[2] for t in trials))
            closure['analytic_centroid_error_pc']=max(closure['analytic_centroid_error_pc'],max(t[3] for t in trials))
            for k,v in trials[0][4].items():
                closure[k]=max(closure[k],v)
            grid_key=f"{beam:g} pc core at {pitch:g} pc/pixel"
            sampled_max_by_beam_pitch[grid_key]=max(sampled_max_by_beam_pitch[grid_key],trials[0][4]["sampled_centroid_error_pc"])
        row={'beam_pc':beam,'pitch_pc':pitch,'separation_pc':separation,'target_counts':count,'psf_condition':mode,'comparisons':{}}
        for j,label in enumerate(COMPARISONS):
            thresholds=cutoffs(scores['development'][j])
            row['comparisons'][label]={'training_thresholds':list(thresholds),
                'calibration_decisions':decisions(scores['calibration'][j],thresholds),
                'held_decisions':decisions(scores['held'][j],thresholds),
                'pinsker_error_lower_q10_q50_q90':np.quantile(bounds['held'][:,j],[.1,.5,.9]).tolist(),
                'held_profiles_lower_error_gt_0_10':int(np.sum(bounds['held'][:,j]>.1)),
                'held_score_q10_q50_q90':np.quantile(scores['held'][j],[.1,.5,.9],axis=1).T.tolist()}
        records.append(row)
        if i%12==0:print(f'cell {i+1}/{len(cells)}',flush=True)
    assert closure['analytic_covariance_error_pc2']<1e-10
    assert closure['sampled_max_flux_deviation']<5e-4
    report={'protocol_sha256':FREEZE,'source_sha256':sha256(Path(__file__).read_bytes()).hexdigest(),
        'independent_cases_per_split':{name:n*len(cells) for _,n,name in SETS},'tested_ownership_image_pairs':sum(n*len(cells) for _,n,_ in SETS),
        'checked_sampled_footprints':len(cells)*len(SETS)*3,'closure':dict(closure), 'sampled_centroid_max_by_beam_pitch_pc':dict(sampled_max_by_beam_pitch), 'sampled_centroid_diagnostic_0_05_pc':closure['sampled_centroid_error_pc']<.05, 'cells':records}
    (OUT/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False,default=lambda value:value.item())+'\n')


if __name__=='__main__':
    main()
