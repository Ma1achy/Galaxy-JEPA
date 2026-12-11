"""Exploratory source-only ordered rotation. No generator implementation or fitting."""
import copy
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from compare_source import thin_projection
from phase_scan import DISK_X, measure


def smooth(lo,hi,v):
    t=np.clip((v-lo)/(hi-lo),0,1)
    return t*t*(3-2*t)


def drift(row,max_arc):
    packed=copy.deepcopy(row['packed'])
    moved=[]
    for record in packed:
        if record['group']!='younger_disc' or record['line']>0:
            continue
        age=10**(record['age']-6)
        if not 20<age<140:
            continue
        x,y,z=record['xyz']
        r=np.hypot(x,y)
        gate_r=smooth(.56,.74,r) * (1-smooth(1.9,2.2,r))
        gate_age=smooth(20,35,age) * (1-smooth(100,140,age))
        if not gate_r or not gate_age:
            continue
        drift=row['winding']*(row['omegaPattern'] - 1/np.hypot(max(r,.06),row['coreRot']))
        raw=(age-20)*.034*drift
        theta=gate_r*gate_age*(max_arc/r)*np.tanh(r*raw/max_arc)
        if theta==0:
            continue
        rot=Rotation.from_euler('z',theta)
        record['xyz']=rot.apply(record['xyz']).tolist()
        record['q']=(rot*Rotation.from_quat(record['q'])).as_quat().tolist()
        moved.append((r*theta,record['continuum']))
    return packed,np.asarray(moved)


def quick(values, mask):
    out=measure(values,mask,True)
    return {
        'coherence':[v['coherence'] for v in out['cross_validated_main_run']],
        'local_slope_q10_q50_q90':out['local_m2_phase_slope_rad_per_ln_radius_q10_q50_q90'],
        'm2_over_mapq10_q50_q90':out['phase_m2_amplitude_over_map_robust_range_q10_q50_q90'],
        'phase':out['phase_rad_unwrapped_within_runs'],
    }


source=json.loads(Path('drift-input.json').read_text())
mask=np.ones_like(DISK_X,bool)
output={}
for seed,row in source['rows'].items():
    candidate,moved=drift(row,.12)
    control,flux,_=thin_projection(row['packed'],22)
    trial,trial_flux,_=thin_projection(candidate,22)
    assert flux==trial_flux
    base=quick(control['all_diffuse_disc_f814w'],mask)
    sensitivity=quick(trial['all_diffuse_disc_f814w'],mask)
    phase_diff=np.rad2deg(np.asarray(sensitivity.pop('phase'))-np.asarray(base.pop('phase')))
    output[seed]={'control':base, 'trial':sensitivity,
                  'n_moved':len(moved),'max_arc_hR':float(abs(moved[:,0]).max()),
                  'f814w_moved_fraction':float(moved[:,1].sum()/(flux['mature_disc_f814w']+flux['younger_disc_f814w'])),
                  'min_median_max_phase_diff_deg':np.quantile(phase_diff,[0.,.5,1.]).tolist()}
print(json.dumps(output,indent=2))
