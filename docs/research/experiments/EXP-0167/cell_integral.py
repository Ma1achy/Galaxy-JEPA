"""Separate atlas sampling error from its field representation with ray-cell quadrature."""
from contextlib import redirect_stdout
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import brentq

reference_dir = Path(sys.argv[1])
source = reference_dir/'compare.py'
spec = importlib.util.spec_from_file_location('atlas_control_0162',source)
core = importlib.util.module_from_spec(spec)
spec.loader.exec_module(core)
original = core.evaluate
reference_path = reference_dir/'report.json'
reference = json.loads(reference_path.read_text())
rows = []
FINE_END = brentq(lambda m: 1-float(core.smooth(.76,.96,m))-.001,.76,.96)


def breaks(eye, ray, centre, extent, lo, hi, fine):
    intercept = (eye-centre)/extent
    slope = ray/extent
    xy = np.r_[2*(np.arange(96)+.5)/96-1,2*.0053-1,2*.9947-1]
    z = np.linspace(-1,1,30)
    bounds = np.array([.76,FINE_END] if fine else [.88,1.])
    candidates = [lo,hi]
    for d,grid in enumerate((xy,xy,z)):
        if abs(slope[d]) > 1e-14:
            positions = np.r_[grid,[-1.,0.,1.],bounds,-bounds]
            times = (positions-intercept[d])/slope[d]
            candidates.extend(times[(times>lo)&(times<hi)])
    # On each remaining interval the axis and sign of max(abs(d)) are fixed.
    for d in range(3):
        for e in range(d+1,3):
            for sign in (-1.,1.):
                denominator = slope[d]-sign*slope[e]
                if abs(denominator)>1e-14:
                    crossing = (sign*intercept[e]-intercept[d])/denominator
                    if lo<crossing<hi:
                        candidates.append(crossing)
    boundaries = np.unique(np.round(candidates,14))
    l,r = boundaries[:-1],boundaries[1:]
    keep = r-l > 1e-13
    return l[keep],r[keep]


def cell_integral(atlas,eye,ray,centre,extent,lo,hi,fine):
    left,right = breaks(eye,ray,centre,extent,lo,hi,fine)
    centre_t = (left+right)/2
    half_width = (right-left)/2
    # The sampler is a nonnegative convex combination of fixed texel corners
    # inside each linear cell. A zero midpoint identifies a zero interval.
    active = core.sample_cascade(atlas,eye+centre_t[:,None]*ray,centre,extent,fine)>0
    centre_t,half_width = centre_t[active],half_width[active]
    answer = {}
    for n in (1,2,4):
        offsets,weights = np.polynomial.legendre.leggauss(n)
        points = centre_t[:,None] + half_width[:,None]*offsets
        sampled = core.sample_cascade(atlas,eye+points.reshape(-1,1)*ray,centre,extent,fine).reshape(-1,n)
        answer[str(n)] = float(((sampled@weights)*half_width).sum())
    # Merge adjacent occupied intervals and reuse the same fixed node
    # budget inside the occupied spans. Counts exclude the occupancy pass.
    occupied = np.flatnonzero(active)
    intervals = [a for a in np.split(occupied,np.flatnonzero(np.diff(occupied)>1)+1) if a.size]
    focused = {}
    for budget in (5,8):
        if not intervals:
            focused[str(budget)] = (0.,0)
            continue
        starts = np.array([left[g[0]] for g in intervals])
        stops = np.array([right[g[-1]] for g in intervals])
        lengths = stops-starts
        requested = max(budget,len(intervals))-len(intervals)
        expected = lengths/lengths.sum()*requested
        counts = np.floor(expected).astype(int)+1
        counts[np.argsort(-(expected-np.floor(expected)),kind='stable')[:requested-int(np.floor(expected).sum())]] += 1
        all_points = []
        all_weights = []
        for a,length,n in zip(starts,lengths,counts,strict=True):
            all_points.extend(a+length*(np.arange(n)+.5)/n)
            all_weights.extend(np.full(n,length/n))
        at=np.asarray(all_points)
        values=core.sample_cascade(atlas,eye+at[:,None]*ray,centre,extent,fine)
        focused[str(budget)] = (float(values@all_weights),len(at))
    return answer,int(len(active)),len(centre_t),len(intervals),focused


def evaluated(clouds, eye, direction, anchor, centre, extent, k_ext, phase, fraction, section):
    expected = original(clouds,eye,direction,anchor,centre,extent,k_ext,phase,fraction,section)
    coarse,_ = core.make_cascade(clouds,np.zeros(3),core.COARSE_EXTENT,centre,extent,False)
    fine,_ = core.make_cascade(clouds,centre,extent,centre,extent,True)
    for parent in expected:
        lo,hi = parent['ray_bounds_hr']
        parts = [cell_integral(*args,lo,hi,is_fine) for args,is_fine in
                 (((coarse,eye,direction,np.zeros(3),core.COARSE_EXTENT),False),
                  ((fine,eye,direction,centre,extent),True))]
        v = {'source_case':parent,'cascade_cells':[{'event_intervals':total,'positive_intervals':active, 'connected_spans':spans}
             for _,total,active,spans,_ in parts],'rules':{}}
        for n in (1,2,4):
            components = np.array([x[0][str(n)] for x in parts])
            reference_tau = np.array(parent['atlas_dense_tau_v_coarse_fine'])
            tr = np.exp(-np.minimum(components.sum()*k_ext,28.))
            v['rules'][str(n)] = {'tau_v_components':components.tolist(),
                'max_tau_component_delta':float(np.abs(components-reference_tau).max()),
                'point_transmission':tr.tolist(),
                'max_transmission_delta':float(np.abs(tr-parent['transmission']['atlas_dense']).max()),
                'density_taps_excluding_occupancy':int(sum(x[2] for x in parts)*n),
                'density_taps_with_literal_midpoint_occupancy':int(sum(x[1]+x[2]*n for x in parts))}
        for budget in (5,8):
            tau = np.array([x[4][str(budget)][0] for x in parts])
            tr = np.exp(-np.minimum(tau.sum()*k_ext,28.))
            v['rules'][f'occupied-span-{budget}'] = {'tau_v_components':tau.tolist(),
                'max_transmission_delta':float(np.abs(tr-parent['transmission']['atlas_dense']).max()),
                'density_taps_excluding_occupancy':int(sum(x[4][str(budget)][1] for x in parts)),
                'density_taps_with_literal_midpoint_occupancy':int(sum(x[1]+x[4][str(budget)][1] for x in parts))}
        rows.append(v)
    return expected

if __name__ == "__main__":
    core.evaluate = evaluated
    with open('/dev/null','w') as quiet, redirect_stdout(quiet):
        core.main()
    originals = reference['rows']+reference['zero_controls']
    assert len(originals)==len(rows)
    for a,b in zip(originals,rows,strict=True):
        replayed = b['source_case']
        expected = {k:v for k,v in a.items() if k!='scene'}
        assert expected.keys()==replayed.keys()
        for field, value in expected.items():
            actual = replayed[field]
            if field in ('section','routing_coarse_fine'):
                assert value==actual, field
            else:
                if field=='transmission':
                    assert value.keys()==actual.keys()
                    actual = list(actual.values())
                    value = list(value.values())
                np.testing.assert_allclose(value,actual,atol=2e-13,rtol=2e-13,err_msg=field)
        b['source_case'] = {'scene':a.get('scene','zero'), 'section':a['section'],
             'grid_phase_depth_cell':a['grid_phase_depth_cell'],
             'eye_translation_depth_cell':a['eye_translation_depth_cell'],
             'point_depth_ray_sigma':a['point_depth_ray_sigma'],
             'atlas_5':a['transmission']['atlas_5'],'atlas_dense':a['transmission']['atlas_dense'],
             'analytic':a['transmission']['analytic']}
    assert max(r['rules']['4']['max_tau_component_delta'] for r in rows)<2e-6
    result={'reference_sha256':sha256(reference_path.read_bytes()).hexdigest(),
            'reference_code_sha256':sha256(source.read_bytes()).hexdigest(),
            'rules':['1-node midpoint per cell','2-node Gauss per cell','4-node Gauss per cell','5 midpoints focused within occupied spans per cascade','8 midpoints focused within occupied spans per cascade'],
            'fine_taper_gate_extent':FINE_END,'cases':rows}
    print(json.dumps(result,indent=2,allow_nan=False))
