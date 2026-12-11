"""Recheck same-scene F657N source split and continuum-only debit."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('capture',type=Path)
parser.add_argument('--figure',type=Path)
args=parser.parse_args()
base=args.capture
witness_bytes=(base/'output-manifest.json').read_bytes()
witness=json.loads(witness_bytes)
ref=json.loads((base/'exp0115-reference.json').read_bytes())
ref_target=next(row for row in ref['targets'] if row['slot']==3418)
size=witness['side']
assert witness['stockFarSha256']==witness['probeFarSha256']
browser_lut=json.loads((base/'live-lut.json').read_bytes())
cpu_lut=json.loads((base/'cpu-lut.json').read_bytes())
b=np.array(browser_lut['words'],dtype='<u4')
a=np.array(cpu_lut['words'],dtype='<u4')
bf=b.view('<f4').astype(float)
af=a.view('<f4').astype(float)
assert np.array_equal(b,np.array(witness['lutWords'],dtype='<u4'))
delta_lut=bf-af
lut_evidence={
    'browser_sha256':browser_lut['sha'],
    'cpu_sha256':cpu_lut['sha'],
    'browser_compile_key':browser_lut['key'],
    'different_raw_words':int(np.count_nonzero(a!=b)),
    'different_numeric_values':int(np.count_nonzero(delta_lut)),
    'max_absolute_difference':float(np.abs(delta_lut).max()),
    'largest_numeric_word':int(np.abs(delta_lut).argmax()),
}


def sum_frame(frame):
    return frame.sum(axis=(-2,-1))


def l1(a,b,scale):
    return sum_frame(np.abs(a-b))/np.asarray(scale)


def spectral_words(record):
    return np.array(record['projectedEach'][0]['projection'][16:19],dtype='<u4').view('<f4').astype(float)


def read(case,zoom,label):
    raw=(base/f'z{zoom}-{label}.f32').read_bytes()
    rec=case['captures'][label]
    assert sha256(raw).hexdigest()==rec['sha256']
    data=np.frombuffer(raw,dtype='<f4').reshape(3,size,size).astype(float)
    assert np.isfinite(data).all() and (data>=0.).all()
    return data


output={}
if args.figure:
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(len(witness['cases']),3,figsize=(8,10),layout='constrained')
for j,(zoom,case) in enumerate(witness['cases'].items()):
    caps=case['captures']
    assert len({caps[x]['sha256'] for x in ('stock','stock-repeat','nominal','restore')})==1
    cpu=next(row for row in ref_target['rows'] if row['zoom']==int(zoom))
    for label,c in caps.items():
        if label in ('stock','stock-repeat'):
            continue
        assert c['dynamicSha256']==cpu['packedSha']
        assert c['weightSha256']==cpu['weightsSha']
        assert c['ownersSha256']==cpu['ownersSha']
        assert c['lutSha256']==c['compiledLutSha']==browser_lut['sha']
        assert c['rootSha256']==ref['baseMacroSha256']
        assert c['witness']['owner']==ref_target['anchorId']
        assert c['witness']['children']==caps['nominal']['witness']['children']

    raw={x:read(case,zoom,x) for x in ('stock','family-off','parent','continuum-y','nebular-y',
                                     'unfaded-parent','continuum-debit','scalar-debit')}
    off=raw['family-off']
    duplicates={}
    for name,image in raw.items():
        if name in ('continuum-y','nebular-y'):
            continue
        difference=image[0]-image[1]
        if name!='continuum-debit':
            np.testing.assert_array_equal(difference,0)
        duplicates[name]={
            'different_pixels':int(np.count_nonzero(difference)),
            'full_frame_relative_L1':float(np.abs(difference).sum()/image[0].sum()),
        }
    for name in ('continuum-y','nebular-y'):
        np.testing.assert_array_equal(raw[name][[0,2]],raw['parent'][[0,2]])
    p=raw['parent']-off
    continuum=raw['continuum-y'][1]-off[1]
    nebular=raw['nebular-y'][1]-off[1]
    p_total=p[1].sum()
    assert continuum.sum()>0 and nebular.sum()>0 and p_total>0
    spectral_l1=l1(continuum+nebular,p[1],p_total)
    split_precision_pass=bool(spectral_l1<2e-5)
    projected=spectral_words(caps['parent'])
    fraction_c=spectral_words(caps['continuum-y'])[1]/projected[1]
    fraction_n=spectral_words(caps['nebular-y'])[1]/projected[1]
    assert abs(fraction_c+fraction_n-1)<5e-7
    cpu_c,cpu_n,*_=ref_target['spectrum']['flux']
    cpu_fraction=cpu_n/(cpu_c+cpu_n)
    assert abs(cpu_fraction-fraction_n)<1e-6
    removed_children=raw['stock']-raw['parent']
    if not caps['nominal']['witness']['children']:
        np.testing.assert_array_equal(removed_children,0)
    sum_removed_children=sum_frame(removed_children)
    unfaded=raw['unfaded-parent']-off
    unfaded_sums=sum_frame(unfaded)
    assert (unfaded_sums>0.).all()
    pterms=cpu['fade']
    uniform=caps['continuum-debit']['witness']
    B=uniform['parentLr']
    C=uniform['ownedLr']
    D=uniform['debit']
    effective_no_fade=caps['unfaded-parent']['witness']['projectedContinuumMultiplier']*pterms
    gpu_covered_cont=uniform['projectedContinuumMultiplier']*pterms
    gpu_preserved_neb=uniform['projectedNebularMultiplier']*pterms
    gpu_children=uniform['childMultiplier']
    # F657N after subtraction, using independent native split and child readbacks.
    cont0=continuum*effective_no_fade/pterms
    neb0=nebular*effective_no_fade/pterms
    split_prediction=cont0*gpu_covered_cont/effective_no_fade+neb0*gpu_preserved_neb/effective_no_fade+gpu_children*removed_children[1]
    scalar_prediction=unfaded*(gpu_covered_cont/effective_no_fade)+gpu_children*removed_children
    scalar_integrated=sum_frame(raw['scalar-debit']-off)
    candidate_integrated=sum_frame(raw['continuum-debit']-off)
    scalar_l1=l1(raw['scalar-debit']-off,scalar_prediction,scalar_integrated)
    candidate_l1=l1(raw['continuum-debit'][1]-off[1],split_prediction,candidate_integrated[1])
    delta=raw['continuum-debit']-raw['scalar-debit']
    expect_delta=neb0*((gpu_preserved_neb-gpu_covered_cont)/effective_no_fade)
    # Residual can dominate the tiny difference when the donor debit vanishes.
    observed_change_norm=np.abs(delta[1]).sum()
    expected_change_norm=np.abs(expect_delta).sum()
    compare_delta=l1(delta[1],expect_delta,p_total)
    prediction_pass=bool(scalar_l1.max()<2e-5 and candidate_l1<2e-5 and compare_delta<2e-5)
    residual=continuum+nebular-p[1]
    max_location=np.unravel_index(np.abs(residual).argmax(),residual.shape)
    output[zoom]={
        'stock_raster_sha256':caps['stock']['sha256'],
        'fade':pterms,'native_owned_child_count':len(uniform['children']),
        'native_owned_radiative_child_margin':sum_removed_children.tolist(),
        'F657N_duplicate_channel_comparison':duplicates,
        'F657N_parent_component_flux':{'continuum':float(continuum.sum()),'nebular':float(nebular.sum()),'total':float(p_total)},
        'F657N_parent_native_nebular_fraction':float(nebular.sum()/p_total),
        'F657N_projection_nebular_fraction':float(fraction_n),
        'F657N_packed_LUT_nebular_fraction':float(cpu_fraction),
        'F657N_parent_split_relative_L1':float(spectral_l1),
        'F657N_split_precision_gate_pass':split_precision_pass,
        'F657N_split_signed_integral_residual_fraction':float(residual.sum()/p_total),
        'F657N_split_worst_pixel_xy':[int(max_location[1]),int(max_location[0])],
        'F657N_split_worst_pixel_absolute_residual':float(np.max(np.abs(residual))),
        'F657N_split_pixels_with_absolute_residual_gt_1e_5':int(np.count_nonzero(np.abs(residual)>1e-5)),
        'F657N_parent_split_predicted_ratios_shape_L1':[
            float(np.abs(continuum-fraction_c*p[1]).sum()/p_total),
            float(np.abs(nebular-fraction_n*p[1]).sum()/p_total),
        ],
        'full_native_F657N_X_and_F814W_split_controls_exact':True,
        'intrinsic_r_debit_fraction':D/B,'scheduled_owned_r_fraction':C/B,
        'observed_family_continuum_debit_native_integrals':candidate_integrated.tolist(),
        'observed_family_scalar_debit_native_integrals':scalar_integrated.tolist(),
        'F657N_debit_prediction_gate_pass':prediction_pass,
        'scalar_native_superposition_relative_L1':scalar_l1.tolist(),
        'continuum_only_F657N_native_superposition_relative_L1':float(candidate_l1),
        'F657N_continuum_debit_minus_scalar_observed_signed_integral':float(delta[1].sum()),
        'F657N_continuum_debit_minus_scalar_model_signed_integral':float(expect_delta.sum()),
        'F657N_debit_difference_error_relative_L1_over_stock_parent':float(compare_delta),
        'F657N_debit_difference_observed_L1':float(observed_change_norm),
        'F657N_debit_difference_model_L1':float(expected_change_norm),
        'F657N_debit_difference_signed_integral_ratio_to_unfaded_parent':float(delta[1].sum()/unfaded_sums[1]),
    }
    if args.figure:
        active= (continuum+nebular) > p[1].max()*1e-5
        yy,xx=np.nonzero(active)
        a,b=np.min(yy),np.max(yy)
        c,d=np.min(xx),np.max(xx)
        view=(slice(max(0,a-2),b+3),slice(max(0,c-2),d+3))
        scale=p[1].max()
        for col,(name,img) in enumerate((('Continuum F657N',continuum),('Nebular F657N',nebular),('Total parent F657N',p[1]))):
            ax=axes[j,col]
            ax.imshow(np.arcsinh(img[view]/(.2*scale)),cmap='gray',origin='lower',vmin=0,vmax=np.arcsinh(5))
            ax.set(xticks=[],yticks=[])
            if j==0:ax.set_title(name)
            if col==0:ax.set_ylabel(zoom+'×')
if args.figure:
    fig.suptitle('EXP-0118 · Native F657N parent terms · identical stretch per pose')
    fig.savefig(args.figure,dpi=120)
print(json.dumps({'capture_manifest_sha256':sha256(witness_bytes).hexdigest(),
                  'audit_precision_threshold_relative_L1':2.e-5,
                  'spectral_LUT_CPU_browser_comparison':lut_evidence,'cases':output},indent=2,allow_nan=False))
