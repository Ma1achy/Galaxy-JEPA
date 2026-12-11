"""Test fixed compact interpolation policies for positive H II spectral budgets."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from scipy.interpolate import PchipInterpolator

from moments import WAVELENGTHS, measured, phase, points, tint_coefficients

prior_path, texture_path = map(Path, sys.argv[1:])
reference = json.loads(prior_path.read_text())
texture = np.load(texture_path)
assert sha256(texture.tobytes()).hexdigest() == reference['inputs']['cpu_texture_sha256']
assert reference['truncated_gaussian_importance_measure']
anchors = np.asarray(reference['scales_anchors'])
knots = np.array([3.75,4.5,5.4,6.0,6.6,7.4,8.0,9.0])
extra_probe = [4.875,5.8125,6.125,8.3125,9.4375]
hold = np.array(sorted(set(reference['held_scale_midpoints']) | set(extra_probe)))
assert not any(np.isin(hold,anchors)) and not any(np.isin(hold,knots))
projection = tint_coefficients(WAVELENGTHS)
primary = (2,3)
cxyz,cweight = points(*reference['calibration_qmc'],True)
vxyz,vweight = points(*reference['validation_qmc'],True)


def evaluate(values, fitted, method, x):
    if method=='linear':
        return np.array([np.interp(x, fitted, values[:,index]) for index in range(values.shape[1])])
    return PchipInterpolator(fitted,values,axis=0)(np.clip(x,fitted.min(),fitted.max()))


def pair(m):
    return np.array([m['positive_moments'],m['signed_moments']])


policies = {'original_linear':(anchors,'linear'), 'original_pchip':(anchors,'pchip'),
            'profile_linear':(knots,'linear'), 'profile_pchip':(knots,'pchip')}
records = []
for case in reference['cases']:
    source=case['source']
    existing={float(k):v for k,v in case['scales'].items()}
    angle=phase(source['phase_seed'])

    def calibration(x):
        if x in existing:
            return pair(existing[x]['calibration'])
        return pair(measured(texture,cxyz,cweight,angle,x))

    def validation(x):
        if x in existing:
            return pair(existing[x]['validation'])
        return pair(measured(texture,vxyz,vweight,angle,x))

    samples={x:calibration(x) for x in sorted(set(anchors)|set(knots))}
    row={'source':source,'knots':{str(x): v.tolist() for x,v in samples.items()},'measurements':{}}
    for x in hold:
        actual = validation(x) @ projection
        fixed = calibration(x).astype(np.float32).astype(float) @ projection
        assert np.all(actual>0) and np.all(fixed>0)
        estimates={'fixed_profile':fixed}
        for name,(k,method) in policies.items():
            weights = np.array([samples[t].reshape(-1) for t in k])
            estimate = evaluate(weights,k,method,x).reshape(2,3).astype(np.float32).astype(float)
            estimates[name] = estimate @ projection
        result = {}
        for name,pred in estimates.items():
            assert np.all(pred>0)
            result[name]={'assigned':(actual[0]/pred[0]-1).tolist(),
                          'signed_compatibility':(actual[0]*pred[1]/(pred[0]*actual[1])-1).tolist()}
        row['measurements'][str(x)]={'actual_bands_by_target':actual.tolist(),'relative_errors':result}
    records.append(row)

aggregate={}
for name in (*policies,'fixed_profile'):
    aggregate[name]={}
    for target in ('assigned','signed_compatibility'):
        all_errors = [
            (r['source']['slot'],x,np.abs(v['relative_errors'][name][target]))
            for r in records for x,v in r['measurements'].items()
        ]
        slot,x,bands = max(all_errors,key=lambda q:np.max(q[2][list(primary)]))
        values=np.stack([v[list(primary)] for _,_,v in all_errors])
        aggregate[name][target]={'cases':len(all_errors),
            'cases_under_1pct':int(np.count_nonzero(np.max(values,axis=1)<=.01)),
            'worst_primary':float(values.max()),
            'worst_all_bands':float(max(v.max() for _,_,v in all_errors)),
            'worst_primary_slot':slot,'worst_primary_profile':float(x)}
out={'prior_report_sha256':sha256(prior_path.read_bytes()).hexdigest(),
     'calibration_qmc':reference['calibration_qmc'],'validation_qmc':reference['validation_qmc'],
     'profiles_original':anchors.tolist(),'profiles_based_on_shader_transitions':knots.tolist(),
     'held_profiles':hold.tolist(),'summary':aggregate,'records':records}
print(json.dumps(out,indent=2,allow_nan=False))
