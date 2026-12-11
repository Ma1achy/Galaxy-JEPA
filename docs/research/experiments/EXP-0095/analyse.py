"""Verify and quantify actual frozen pressure-tile raster changes."""
import hashlib
import json
from pathlib import Path

import numpy as np

root=Path(__file__).parent
results=root/'results'
d=json.loads((results/'raw.json').read_text())
assert d['validation'] and not d['errors']
assert d['native']['baselineHash']==d['native']['restoredHash']
moved={q['id']:q for q in d['native']['tiles']}
ids=list(moved)


def read(row,dtype='<u4'):
    b=(results/row['file']).read_bytes()
    assert len(b)==row['bytes'] and hashlib.sha256(b).hexdigest()==row['sha256']
    return np.frombuffer(b,dtype=dtype)


def as_set(data):
    return set(map(int,data))


eligible=[]
for id in ids:
    b=(root/'input'/f'packed-{id}.u32').read_bytes()
    eligible.append(as_set(np.frombuffer(b,dtype='<u4')))
shared=eligible[0]&eligible[1]
baseline_stock=[read(row) for row in d['native']['originalWords']]
initial_shared_split=len(shared & (as_set(baseline_stock[0])^as_set(baseline_stock[1])))
repaired_list_hashes=[]
repaired_fg_hashes=[]
case_outputs=[]


def relative(numer,denom):
    return [float(y/x) if x else None for x,y in zip(denom,numer)]


def linear_metrics(first,second):
    # Files pack all raster emission RGBA f32, then all transmission RGBA f32.
    assert len(first)==len(second)
    n=len(first)//2
    ae=first[:n].view('<f4').reshape(-1,4).astype(np.float64)
    be=second[:n].view('<f4').reshape(-1,4).astype(np.float64)
    at=first[n:].view('<f4').reshape(-1,4).astype(np.float64)
    bt=second[n:].view('<f4').reshape(-1,4).astype(np.float64)
    assert np.isfinite(ae).all() and np.isfinite(be).all() and np.isfinite(at).all() and np.isfinite(bt).all()
    sum_before=ae[:,:3].sum(axis=0)
    sum_after=be[:,:3].sum(axis=0)
    return {'before_emission_band_sums':sum_before.tolist(),'after_emission_band_sums':sum_after.tolist(),
            'signed_emission_flux_fraction':relative(sum_after-sum_before,sum_before),
            'emission_L1_over_baseline_flux':relative(np.abs(ae[:,:3]-be[:,:3]).sum(axis=0),sum_before),
            'emission_pixels_changed':int(np.count_nonzero(np.any(ae!=be,axis=1))),
            'transmission_pixels_changed':int(np.count_nonzero(np.any(at!=bt,axis=1)))}


first_pre=None
for case in d['cases']:
    assert all(case[key]['outside']['words']==0 for key in ('beforeDelta','afterDelta','within'))
    assert all(x['exactBytes'] and x['signedBandDelta']==[0,0,0] for x in case['neighbors'])
    bs=[read(row) for row in case['beforeLists']]
    new=[read(row) for row in case['finalLists']]
    assert all(len(words)==moved[id]['cap']and np.all(words[:-1]<words[1:]) for id,words in zip(ids,new))
    assert all(as_set(words).issubset(eligible_set) for words,eligible_set in zip(new,eligible))
    before=[read(row) for row in case['beforePixels']]
    after=[read(row) for row in case['afterPixels']]
    if first_pre is None:
        first_pre=before
    repaired_list_hashes.append([r['sha256'] for r in case['finalLists']])
    repaired_fg_hashes.append([r['sha256'] for r in case['afterPixels']])
    case_outputs.append({
        'name':case['name'],
        'original_list_differing_words_as_sets':[len(as_set(a)^as_set(b)) for a,b in zip(baseline_stock,bs)],
        'stock_input_shared_eligible_split':len(shared & (as_set(bs[0])^as_set(bs[1]))),
        'repaired_shared_eligible_split':len(shared & (as_set(new[0])^as_set(new[1]))),
        'target_details':[
            {'id':id,'selection_membership_symmetric_difference':len(as_set(w)^as_set(z)),
             'change_due_to_repair':linear_metrics(a,b),'stock_variation_vs_original':linear_metrics(c,a)}
            for id,w,z,a,b,c in zip(ids,bs,new,before,after,first_pre)
        ],
    })
assert all(q==repaired_list_hashes[0] for q in repaired_list_hashes)
assert all(q==repaired_fg_hashes[0] for q in repaired_fg_hashes)
print(json.dumps({'validation':True,'targets':list(moved.values()),
                  'adjacent_no_overflow':d['native']['adjacentNonOverflow'],
                  'all_non_target_words_preserved':True, 'stock_restored':True,
                  'shared_eligible_count':len(shared),'native_original_split':initial_shared_split,
                  'repaired_words_identical_all_orders':True,'repaired_pixels_identical_all_orders':True,
                  'scenarios':case_outputs},indent=2))
