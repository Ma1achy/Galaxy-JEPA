"""Compare actual generator response and optically thin macro witnesses on the EXP-0076 grid."""
from argparse import ArgumentParser
from hashlib import sha256
import gzip
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'EXP-0076'))
from phase_scan import DISK_X, DISK_Y, ARCSEC_PER_HR, PHI, RADIUS, FWHM, measure


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def projected_axes(inclination):
    i=np.deg2rad(inclination)
    return np.array([[1.,0.,0.],[0.,np.cos(i),-np.sin(i)]])


def gaussian_sums(position, cov, weights, samples):
    means = np.zeros((len(samples),weights.shape[1]),dtype=float)
    lookup=cKDTree(samples)
    # 5-sigma bound with a circular enclosure of each covariance support.
    bound=5*np.sqrt(np.linalg.eigvalsh(cov)[:,-1])
    chunks=lookup.query_ball_point(position,bound)
    prec=np.linalg.inv(cov)
    norm=1/(2*np.pi*np.sqrt(np.linalg.det(cov)))
    for i,inds in enumerate(chunks):
        if not len(inds):
            continue
        d=samples[inds]-position[i]
        md2=np.einsum('ni,ij,nj->n',d,prec[i],d)
        keep=md2<=25
        sel=np.array(inds)[keep]
        means[sel] += (norm[i]*np.exp(-.5*md2[keep]))[:,None] * weights[i]
    return means


def thin_projection(packed, incl):
    position=np.array([r['xyz'] for r in packed])
    sig=np.array([r['sigma'] for r in packed])
    q=np.array([r['q'] for r in packed])
    R=Rotation.from_quat(q).as_matrix()
    c3=(R*sig[:,None,:]**2) @ np.swapaxes(R,1,2)
    P=projected_axes(incl)
    centre=position @ P.T
    c2=P @ c3 @ P.T
    psf_var=(FWHM/ARCSEC_PER_HR)**2/(8*np.log(2))
    c2 += psf_var*np.eye(2)
    continuum=np.array([r['continuum'] for r in packed])
    line=np.array([r['line'] for r in packed])
    group=np.array([r['group'] for r in packed])
    weights=np.column_stack((
        continuum*(group=='mature_disc'),
        continuum*(group=='younger_disc'),
        line*(group!='hii'),
        line*(group=='hii'),
    ))
    coords=np.column_stack((DISK_X.ravel(),DISK_Y.ravel()*np.cos(np.deg2rad(incl))))/ARCSEC_PER_HR
    maps=gaussian_sums(centre,c2,weights,coords).reshape(*DISK_X.shape,weights.shape[1])
    keys=['mature_disc_f814w','younger_disc_f814w','diffuse_neb_f657n','hii_f657n']
    total={k:float(weights[:,i].sum()) for i,k in enumerate(keys)}
    fields={k:maps[:,:,i] for i,k in enumerate(keys)}
    fields['all_diffuse_disc_f814w']=maps[:,:,0]+maps[:,:,1]
    fields['selected_macro_neb_f657n']=maps[:,:,2]+maps[:,:,3]
    return fields,total,{k:int(np.count_nonzero(group==k)) for k in np.unique(group)}


def Gaussian_control():
    cov=np.array([[[2,1],[1,1.5]]],dtype=float)
    p=np.array([[.4,-.25]])
    w=np.array([[1.7]])
    dx=.08
    x=np.arange(-12,12,dx)
    xx,yy=np.meshgrid(x,x)
    samples=np.column_stack((xx.ravel(),yy.ravel()))
    d=gaussian_sums(p,cov,w,samples)[:,0]
    integrated=d.sum()*dx*dx
    measured=(d[:,None]*samples).sum(axis=0)*dx*dx/integrated
    assert abs(integrated-1.7)<1e-5 and np.allclose(measured,p[0],atol=2e-5)
    return {'assigned_flux':1.7,'integrated_flux':float(integrated),
            'centroid_error_max':float(np.max(np.abs(measured-p[0])))}


def brief(d):
    return {k:d[k] for k in ('n_reliable_phase_bins','n_local_pitch_bins',
                'local_pitch_deg_q10_q50_q90','local_m2_phase_slope_rad_per_ln_radius_q10_q50_q90',
                'phase_m2_over_angular_rms_q10_q50_q90','cross_validated_main_run',
                'candidate_sector_aligned_radial_ridges')}


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('source_input',type=Path)
    parser.add_argument('parent_report',type=Path)
    parser.add_argument('--packed-hashes',type=Path,default=Path(__file__).with_name('prior-packed-sha256.json'))
    args=parser.parse_args()
    reader=gzip.open if args.source_input.suffix=='.gz' else open
    with reader(args.source_input,'rt') as f:
        source=json.load(f)
    reference=json.loads(args.parent_report.read_text())
    assert digest(args.parent_report)==source['parentMeasurementsSha256']
    np.testing.assert_allclose(RADIUS,source['radiusArcsec'])
    np.testing.assert_allclose(PHI,source['theta'],atol=1e-14)
    assert source['hr']==ARCSEC_PER_HR
    common = np.array(reference['common_unmasked_fraction_by_radius'])
    # The signed parent experiment measures full support at every polar radius.
    assert (common == 1).all()
    mask=np.ones_like(DISK_X, dtype=bool)
    wedge=mask & ~((PHI>=np.deg2rad(70)) & (PHI<np.deg2rad(124)))[None,:]
    prior=json.loads(args.packed_hashes.read_text())
    output={}
    for seed,row in source['rows'].items():
        assert prior[f'spiral-{seed}']==row['allPackedMacroSha256']
        out={
            'packed_matches_exp0039':True,
            'packed_macro_sha256':row['allPackedMacroSha256'],'macro_count':row['macroCount'],
            'angles':{'unconvolved_response':{}},
            'parent_rendered_nebular':brief(reference['maps'][f'synthetic_{seed}_nebular']['winsorized']),
            'parent_rendered_continuum':brief(reference['maps'][f'synthetic_{seed}_continuum']['winsorized']),
        }
        for k,v in row['fields'].items():
            a=np.asarray(v)
            out['angles']['unconvolved_response'][k]={'nominal':measure(a,mask,True),'masked':measure(a,wedge,True)}
        for inc in (0,22):
            fields,flux,counts=thin_projection(row['packed'],inc)
            out['retained_group_counts']=counts
            out['sum_intrinsic_spectral_weights']=flux
            out['angles'][f'packed_gaussians_{inc}deg']={
                k:{'nominal':measure(v,mask,True),'masked':measure(v,wedge,True)}
                    for k,v in fields.items()
            }
        output[seed]=out
    print(json.dumps({
        'input_sha256':{str(args.source_input):digest(args.source_input),str(args.parent_report):digest(args.parent_report),
                        str(args.packed_hashes):digest(args.packed_hashes)},
        'source_provenance':{k:v for k,v in source.items() if k not in ('theta','rows')},
        'radius_arcsec':RADIUS.tolist(),
        'analysis_gaussian_fwhm_arcsec':FWHM,
        'manufactured_gaussian_control':Gaussian_control(),
        'seeds':output,
    },indent=2,allow_nan=False))


if __name__=='__main__':
    main()
