"""Isolated CPU witness for group-conditioned finite stellar arm phase."""
import argparse
import copy
import gzip
from hashlib import sha256
from pathlib import Path
import json

import numpy as np
from scipy.spatial.transform import Rotation

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "EXP-0079"))
from compare_source import gaussian_sums, projected_axes, thin_projection, brief
from phase_scan import DISK_X, PHI, ARCSEC_PER_HR, FWHM, measure


RADIAL_CORRELATION_HR = .18
ARC_CAP_HR = .18
DEVELOPMENT = {7,628,941}
VALIDATION = {731,1709,2531}
X = np.arange(-2.4,2.4001,.025)
Y = np.arange(-.5,.5001,.01)
EDGE_X, EDGE_Y = np.meshgrid(X,Y)


def wrap(a):
    return (a+np.pi)%(2*np.pi)-np.pi


def smooth(lo,hi,v):
    t=np.clip((v-lo)/(hi-lo),0,1)
    return t*t*(3-2*t)


def bounded_latent(seed,parent):
    token=f'finite-gma-phase-v1:{seed}:{parent["id"]}:{parent["arm"]}'
    value=int.from_bytes(sha256(token.encode()).digest()[:8],'big')/2**64
    return 2*value-1


def displacements(seed,row):
    # Fixed independent group priors. Group centres and arm membership come
    # from the real procedural hierarchy and have no fitted phase shifts.
    centres=np.stack([np.array(curve) for curve in row['curves']])
    groups={arm:[] for arm in range(len(centres))}
    for parent in row['parents']:
        groups[parent['arm']].append((parent['r'],bounded_latent(seed,parent)))
    lengths=np.sin(np.deg2rad(row['pitchDeg']))
    all_shifts=[]
    all_gates=[]
    for src in row['packed']:
        x,y,_=src['xyz']
        radius=np.hypot(x,y)
        age=10**(src['age']-6)
        if src['group']!='younger_disc' or src['line']!=0 or not (20.<age<140.) or not (.56<radius<2.2):
            all_gates.append(0.)
            all_shifts.append(0.)
            continue
        angles=np.array([np.interp(radius,curve[:,0],curve[:,1]) for curve in centres])
        off=wrap(np.arctan2(y,x)-angles)
        arm=int(np.argmin(np.abs(off)))
        near=radius*abs(off[arm])*lengths
        arm_gate=1-smooth(.18,.35,near)
        age_gate=smooth(20,35,age)*(1-smooth(100,140,age))
        radius_gate=smooth(.56,.74,radius)*(1-smooth(1.9,2.2,radius))
        nearby=np.array(groups[arm]).reshape(-1,2)
        if not len(nearby):
            all_gates.append(0.)
            all_shifts.append(0.)
            continue
        relative_radius=(radius-nearby[:,0])/RADIAL_CORRELATION_HR
        w=np.exp(-.5*relative_radius**2)
        cover=w.max()
        # Use L2 normalization to avoid reducing variance solely because
        # more independent formation groups happen to occupy one arm.
        phase_field=w @ nearby[:,1] / np.sqrt(w @ w)
        full_gate=radius_gate*age_gate*arm_gate*cover
        all_gates.append(full_gate/radius)
        all_shifts.append(ARC_CAP_HR*full_gate*np.tanh(phase_field)/radius)
    return np.array(all_shifts),np.array(all_gates),groups


def rotate(packed, offsets):
    shifted=copy.deepcopy(packed)
    for src,delta in zip(shifted,offsets,strict=True):
        if delta==0.:
            continue
        rot=Rotation.from_euler('z',delta)
        x,y,z=src['xyz']
        nx,ny,_=rot.apply([x,y,0.])
        src['xyz']=[float(nx),float(ny),z]
        src['q']=(rot*Rotation.from_quat(src['q'])).as_quat().tolist()
    return shifted


def assert_invariants(initial, updated, shift):
    max_radius_change=0.
    for before,after,delta in zip(initial,updated,shift,strict=True):
        if delta==0 or before['line']!=0 or before['group']!='younger_disc':
            assert before==after
        assert before.keys()==after.keys()
        assert all(before[k]==after[k] for k in before if k not in ('xyz','q'))
        assert before['xyz'][2]==after['xyz'][2]
        dr=abs(np.hypot(*before['xyz'][:2])-np.hypot(*after['xyz'][:2]))
        max_radius_change=max(max_radius_change,dr)
    assert max_radius_change<1e-12
    return max_radius_change


def edge_witness(sources):
    disc=[row for row in sources if row['group']!='hii']
    sig=np.array([row['sigma'] for row in disc])
    R=Rotation.from_quat(np.array([row['q'] for row in disc])).as_matrix()
    C=(R*sig[:,None,:]**2) @ np.swapaxes(R,1,2)
    pos=np.array([row['xyz'] for row in disc])
    P=projected_axes(90.)
    w=np.array([row['continuum'] for row in disc])
    psf_var=(FWHM/ARCSEC_PER_HR)**2/(8*np.log(2))
    continuum=gaussian_sums(pos @ P.T,P @ C @ P.T+psf_var*np.eye(2),w[:,None],
                           np.column_stack((EDGE_X.ravel(),EDGE_Y.ravel())))
    image=continuum.reshape(EDGE_X.shape)
    pz=np.average(pos[:,2],weights=w)
    z_rms=float(np.sqrt(np.average((pos[:,2]-pz)**2+C[:,2,2],weights=w)))
    radial=float(np.average((pos[:,:2]**2).sum(axis=1)+C[:,0,0]+C[:,1,1],weights=w))
    return image,z_rms,radial


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('input',type=Path)
    cli.add_argument('--packed-hashes',type=Path,default=Path(__file__).with_name('independent-packed-hashes.json'))
    args=cli.parse_args()
    reader=gzip.open if args.input.suffix=='.gz' else open
    with reader(args.input,'rt') as f:
        cfg=json.load(f)
    mask=np.ones(DISK_X.shape,bool)
    wedge=mask & ~((PHI>=np.deg2rad(70)) & (PHI<np.deg2rad(124)))[None,:]
    prior=json.loads(args.packed_hashes.read_text())
    result={}
    assert set(map(int,cfg['rows']))==DEVELOPMENT|VALIDATION
    for seed_str,row in cfg['rows'].items():
        seed=int(seed_str)
        assert prior[seed_str]==row['allPackedMacroSha256']
        baseline=row['packed']
        shifts,gates,groups=displacements(seed,row)
        w=np.array([v['continuum'] for v in baseline])
        assert (gates>=0).all() and np.any(shifts)
        null_amp=np.sqrt(np.sum(w*shifts**2)/np.sum(w*gates**2))
        null_sign=1 if np.sum(w*shifts)>=0 else -1
        shift_null=null_sign*null_amp*gates
        np.testing.assert_allclose(np.sum(w*shifts**2),np.sum(w*shift_null**2),rtol=1e-14)
        extinct=rotate(baseline,shifts*0)
        assert extinct==baseline
        edge0,z0,r0=edge_witness(baseline)
        baseline_maps,flux0,counts0=thin_projection(baseline,22.)
        primary_phase=measure(baseline_maps['all_diffuse_disc_f814w'],mask,True)['phase_rad_unwrapped_within_runs']
        wedge_phase=measure(baseline_maps['all_diffuse_disc_f814w'],wedge,True)['phase_rad_unwrapped_within_runs']
        polar={}
        for key,offsets in (('baseline',np.zeros_like(shifts)),('finite_groups',shifts),('coherent_shift_null',shift_null)):
            variant=rotate(baseline,offsets)
            radius_error=assert_invariants(baseline,variant,offsets)
            maps,flux,counts=(baseline_maps,flux0,counts0) if key=='baseline' else thin_projection(variant,22.)
            assert flux==flux0 and counts==counts0
            for k in ('mature_disc_f814w','hii_f657n','diffuse_neb_f657n'):
                np.testing.assert_array_equal(maps[k],baseline_maps[k])
            profile,zm,rm=(edge0,z0,r0) if key=='baseline' else edge_witness(variant)
            np.testing.assert_allclose([zm,rm],[z0,r0],rtol=2e-15)
            pk=maps['all_diffuse_disc_f814w']
            by_r = [np.mean(p[:,np.abs(X)<.8],axis=1) for p in (edge0,profile)]
            edge_l1=np.sum(np.abs(profile-edge0))/edge0.sum()
            z_l1=np.sum(np.abs(by_r[1]-by_r[0]))/by_r[0].sum()
            primary=measure(pk,mask,True)
            masked=measure(pk,wedge,True)
            def paired_phase(trial,control):
                diffs=[np.rad2deg(wrap(2*(a-b))/2)
                       for a,b in zip(trial['phase_rad_unwrapped_within_runs'],control,strict=True)
                       if a is not None and b is not None]
                return {'ngood':len(diffs),'sense_q10_q50_q90_deg':np.quantile(diffs,[.1,.5,.9]).tolist(),
                        'rms_deg':float(np.sqrt(np.mean(np.array(diffs)**2)))}
            polar[key]={
                'annular':brief(primary), 'masked':brief(masked),
                'paired_full_phase':paired_phase(primary,primary_phase),
                'paired_masked_phase':paired_phase(masked,wedge_phase),
                'younger_subset':brief(measure(maps['younger_disc_f814w'],mask,True)),
                'moved_records':int(np.count_nonzero(offsets)),
                'moved_f814w_in_old_plus_young':float(np.sum(w[offsets!=0])/w.sum()),
                'luminosity_weighted_rms_shift_deg':float(np.rad2deg(np.sqrt(np.average(offsets**2,weights=w)))),
                'maximum_radius_error_hR':radius_error,
                'edge_on_image_relative_l1':float(edge_l1),
                'edge_on_central_vertical_profile_relative_l1':float(z_l1),
                'global_intrinsic_vertical_rms_hR':zm,
                'global_intrinsic_radial_second_moment_hR_squared':rm,
            }
        result[seed_str]={'cohort':'development' if seed in DEVELOPMENT else 'validation',
                          'mature_disc_and_hii_and_diffuse_line_maps_exact':True,
                          'equal_spectra_source_counts_and_moment_totals':True,
                          'gma_parents_by_arm':{k:len(v) for k,v in groups.items()},
                          'packed_baseline_sha256':row['allPackedMacroSha256'],'variants':polar}
    print(json.dumps({'input_sha256':digest(args.input),'independent_hashes_sha256':digest(args.packed_hashes),
                      'all_macro_inputs_reproduced_by_uninstrumented_control':True,'radial_bandwidth_hR':RADIAL_CORRELATION_HR,
                      'arc_cap_hR':ARC_CAP_HR,'scenes':result},indent=2,allow_nan=False))


if __name__=='__main__':
    main()
