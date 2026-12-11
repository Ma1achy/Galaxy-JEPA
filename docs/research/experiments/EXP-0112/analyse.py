"""Recheck the selected-source debit, exact gates, and native band closure."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('capture',type=Path)
parser.add_argument('--earlier-captures',type=Path)
args=parser.parse_args()
base=args.capture
metadata_raw=(base/'output-manifest.json').read_bytes()
metadata=json.loads(metadata_raw)
prior=json.loads((base/'exp0110-reference.json').read_bytes())
side=prior['targets'][0]['camera']['width']


def totals(a):
    return a.sum(axis=(1,2))


def divide(a,b):
    return np.divide(a,b,out=np.zeros_like(a),where=np.abs(b)>0.)


def l1(a,b,scale):
    return divide(totals(np.abs(a-b)),np.asarray(scale))


def load(path,checksum):
    contents=path.read_bytes()
    assert sha256(contents).hexdigest()==checksum
    plane=np.frombuffer(contents,dtype='<f4').reshape(3,side,side).astype(float)
    assert np.isfinite(plane).all() and (plane>=0).all()
    np.testing.assert_array_equal(plane[0],plane[1])
    return plane


def science_ref(plane,ref,scale):
    return {'relative_L1_against_archived_changed_probe':l1(plane,ref,scale).tolist(),
            'absolute_native_integral_difference':totals(plane-ref).tolist()}


def support_for(x,reference):
    mask=np.abs(x)>np.max(np.abs(x),axis=(1,2),keepdims=True)*1e-5
    return {'significant_margin_pixels_F657N_F657N_F814W':np.sum(mask,axis=(1,2)).tolist(),
            'negative_margin_relative_L1':divide(totals(np.maximum(-x,0.)),reference).tolist()}


assert metadata['farControlSha256']==metadata['oldFarControlSha256']
report={}
for pose,item in metadata['cases'].items():
    case=item['captures']
    assert case['nominal']['sha256']==case['restore']['sha256']==prior['captures'][pose]['stock']['sha256']
    images={name:load(base/f'{pose}-{name}.f32',rec['sha256'])
            for name,rec in case.items() if name!='restore'}
    background=images['all-off']
    p0=images['unfaded-parent-only']-background
    p=images['stock-parent-only']-background
    c=images['nominal']-images['stock-parent-only']
    stock=images['nominal']-background
    base_sum=totals(p0)
    stock_sum=totals(stock)
    assert (base_sum>0).all() and (stock_sum>0).all()
    nominal=item['prior']['kept_parent_fraction']
    slots=case['nominal']['witness']['ownedChildren']
    result={
        'slot':item['slot'],'zoom':item['zoom'],
        'band_order':['hst.wfc3.f657n','hst.wfc3.f657n_duplicate','hst.acs.f814w'],
        'native_direct_margins':{
            'unfaded_parent':base_sum.tolist(),'stock_parent':totals(p).tolist(),
            'stock_owned_children':totals(c).tolist(),'stock_parent_and_owned_children':stock_sum.tolist(),
            'parent_gate_relative_L1':l1(p,nominal*p0,base_sum*nominal).tolist(),
            'stock_parent_fraction_of_unfaded_parent':divide(totals(p),base_sum).tolist(),
            'stock_children_fraction_of_unfaded_parent':divide(totals(c),base_sum).tolist(),
            'stock_family_fraction_of_unfaded_parent':divide(stock_sum,base_sum).tolist(),
            'children_signal_support':support_for(c,base_sum),
        },
        'children':{'ids':[slot['id'] for slot in slots],
                    'nonzero_post_cull_bounds':[
                        any(case['nominal']['projectedEach'][i+1]['bounds']) for i in range(len(slots))],
                    'independent_packed_and_weights_sha_verified':True},
        'debits':{},
    }
    for mode in ['balanced']+(['half-debit-stress'] if item['zoom']==36 else []):
        witness=case[mode]['witness']
        p_factor=witness['gpuParentScale']
        c_factor=witness['gpuChildScale']
        B=witness['parentBudget']
        C=witness['childrenBudget']
        D=witness['debit']
        envelope=(1-nominal)*B
        expected_debit=min(C,envelope)*(0.5 if mode=='half-debit-stress' else 1.)
        np.testing.assert_allclose(D,expected_debit,atol=1e-12,rtol=0)
        actual=images[mode]-background
        predicted=p_factor*p0+c_factor*c
        sums=totals(actual)
        native_closure=l1(actual,predicted,sums)
        ledger_actual=p_factor*B+c_factor*C
        ledger_relative=(ledger_actual-B)/B
        assert abs(ledger_relative)<2e-7
        assert native_closure[2]<2e-5
        result['debits'][mode]={
            'intrinsic_continuum_r_Lr_parent_B':B,
            'intrinsic_continuum_r_Lr_owned_scheduled_C':C,
            'intrinsic_continuum_r_Lr_debit_D':D,
            'r_band_Lr_budget_relative_closure_using_GPU_scales':ledger_relative,
            'parent_and_child_GPU_scales':[p_factor,c_factor],
            'native_family_integral':sums.tolist(),
            'native_family_per_band_fraction_of_unfaded_parent':divide(sums,base_sum).tolist(),
            'native_family_per_band_ratio_to_stock':divide(sums,stock_sum).tolist(),
            'native_superposition_relative_L1':native_closure.tolist(),
            'native_superposition_max_absolute':np.max(np.abs(actual-predicted),axis=(1,2)).tolist(),
            'native_superposition_signed_integral_fraction':divide(totals(actual-predicted),sums).tolist(),
        }
    if args.earlier_captures and item['zoom']==4:
        omit=load(args.earlier_captures/f'{pose}-omit.f32',item['archiveOmitSha256'])
        restored=load(args.earlier_captures/f'{pose}-no-fade.f32',item['archiveNoFadeSha256'])
        result['prior_changed_comparison']={
            'omit':science_ref(background,omit,np.maximum(base_sum,totals(omit))),
            'no_fade':science_ref(images['unfaded-parent-only'],restored,base_sum),
        }
    report[pose]=result
print(json.dumps({
    'capture_metadata_sha256':sha256(metadata_raw).hexdigest(),
    'description':'Archived native raster and after-sort emitted flux multipliers. No geometry, sorting, shared extinction or transfer change.',
    'cases':report,
},indent=2,allow_nan=False))
