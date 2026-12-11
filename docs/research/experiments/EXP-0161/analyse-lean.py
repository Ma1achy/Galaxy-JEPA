"""Check root-removal, positivity and per-profile scaling against signed raw frames."""
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parent
capture=json.loads((root/'root-witness.json').read_text())
profile=json.loads((root/'profile-readout.json').read_text())['cases']['48']
cal=json.loads((root/'calibration-3106.json').read_text())
case=capture['cases']['48']
arms=case['variants']
assert capture['disabledFar']=="43dc4c4043d209ebf14c4fda9af8dad2e1f5909331cd81aa6f9eb157a6f49ed0"
assert case['stock_nominal_sha256']==profile['stock_sha256']
assert case['parent_removed_sha256']==profile['parent_removed_sha256']==case['restored_sha256']
assert all(x['trans_sha256']==arms['stock']['trans_sha256'] for x in arms.values())
signed={}
for key,obj in arms.items():
    p=root/(key+'.f32')
    assert sha256(p.read_bytes()).hexdigest()==obj['signed_sha256']
    data=np.fromfile(p,dtype='<f4').reshape(-1,4)
    assert len(data)==1280**2 and np.isfinite(data).all()
    signed[key]=data
assert sha256((root/'restored.f32').read_bytes()).hexdigest()==arms['stock']['signed_sha256']
assert all(a[:,3].tobytes()==signed['stock'][:,3].tobytes() for a in signed.values())
rgb={k:x[:,1:3].astype(float) for k,x in signed.items()}
stock,other,floor,compat=[rgb[k] for k in ('stock','removed','floor','compat')]
root_stock=stock-other
root_floor=floor-other
root_compat=compat-other
assert np.all(root_floor>=0) and np.all(root_compat>=0)
f_pred=np.maximum(signed['stock'][:,1:3],signed['removed'][:,1:3])
assert f_pred.tobytes()==signed['floor'][:,1:3].tobytes()
rs=root_stock.sum(axis=0)
total=np.abs(stock).sum(axis=0)
coefs=np.array([x['phase_relative_budget_scale_signed_compatibility'] for x in cal['runs']])
res_by_profile=root_floor[:,None,:]*coefs[None,:,:]-root_compat[:,None,:]
best=np.argmin(np.sum(np.abs(res_by_profile)/np.maximum(np.abs(root_floor).max(axis=0),1e-8),axis=2),axis=1)
res=res_by_profile[np.arange(len(best)),best]
ferr=np.abs(res).sum(axis=0)/total
rerr=np.abs(res).sum(axis=0)/root_floor.sum(axis=0)
assert np.max(ferr)<2e-6
selected=np.array([x['pixel'] for x in arms['stock']['trace']])
assert all([x['pixel'] for x in a['trace']]==selected.tolist() for a in arms.values())
sx=root_stock[selected]; fx=root_floor[selected]; cx=root_compat[selected]
pos=sx>1e-5; neg=sx<-1e-5
assert pos.any(axis=0).all() and neg.any(axis=0).all()
assert np.array_equal(fx[pos],sx[pos]) and np.array_equal(fx[neg],np.zeros_like(fx[neg]))
assert np.array_equal(cx[neg],np.zeros_like(cx[neg]))
fractions=[]
for j in range(2):
    rr=cx[:,j][pos[:,j]]/sx[:,j][pos[:,j]]
    near=np.abs(rr[:,None]-coefs[None,:,j]).min(axis=1)
    fractions.append({'min_ratio':float(rr.min()),'max_ratio':float(rr.max()),'maximum_match_error':float(near.max())})
changes={}
for k,raw in rgb.items():
    difference=raw-stock
    changes[k]={
        "full_frame_delta_over_absolute_stock":(difference.sum(axis=0)/total).tolist(),
        "isolated_root_delta_over_stock_root_net":(difference.sum(axis=0)/rs).tolist(),
        "changed_pixels":np.count_nonzero(difference,axis=0).tolist(),
        "decreased_pixels":np.count_nonzero(difference<0,axis=0).tolist(),
    }
out={
    'bands':['F657N','F814W'],'48x_verified_slot':profile['slot'],
    'archived_stock_and_restore_exact':True,'complete_optical_depth_and_transmittance_overdraw_exact':True,
    'full_signed_floor_superposition_l1_over_full_raster':[0.0,0.0],
    'full_signed_compatibility_superposition_l1_over_full_raster':ferr.tolist(),
    'full_signed_compatibility_superposition_l1_over_isolated_positive_root':rerr.tolist(),
    'compatibility_check_scope':'Per pixel match to either prescribed profile factor jointly across bands. No independent branch-ID or extra emitted-root buffer; signed direct field is inferred by controlled removal.',
    'compatibility_factors_f657n_f814w':coefs.tolist(),
    'full_frame_signed_stock_root_fraction_of_absolute_total':(rs/total).tolist(),
    'trace_pixel_count':len(selected),'trace_positive_above_1e_5':pos.sum(axis=0).tolist(),
    'trace_negative_below_minus_1e_5':neg.sum(axis=0).tolist(),
    'trace_positive_frame_ratio':fractions,'changes':changes,
}
print(json.dumps(out,allow_nan=False,indent=2))
