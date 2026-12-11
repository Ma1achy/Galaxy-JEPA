"""Verify near-camera native selected-root fade and its support."""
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
manifest_bytes=(base/'output-manifest.json').read_bytes()
manifest=json.loads(manifest_bytes)
cpu=json.loads((base/'exp0109-reference.json').read_bytes())
far=json.loads((base/'reference-manifest.json').read_bytes())
side=far['side']
assert manifest['stockFarControlSha256']==manifest['probeFarControlSha256']==far['captures']['control']['628']
assert len(manifest['targets'])==6
if args.figure:
    import matplotlib.pyplot as plt
    fig, axes=plt.subplots(6,2,figsize=(7,14),layout='constrained')

results=[]
for case_i,case in enumerate(manifest['targets']):
    slot,zoom=case['slot'],case['zoom']
    label=f'{slot}-z{zoom}'
    c=manifest['captures'][label]
    numeric=next(x for x in cpu['targets'] if x['slot']==slot)
    prior=next(row for row in numeric['rows'] if row['zoom']==zoom)
    assert len(set(c[k]['sha256'] for k in ('stock','stock-repeat','probe','restore')))==1
    assert len(set(w['dynamicPoints'] for w in c.values()))==1
    assert c['stock']['dynamicPoints']>0
    assert all(w['geometry']==c['stock']['geometry'] for w in c.values())
    assert c['stock']['geometry']['persp']==c['stock']['geometry']['pinhole']==0
    assert all(c[w]['tileAudit']==c['probe']['tileAudit'] for w in ('omit','no-fade','restore'))
    tile_witness=c['probe']['tileAudit']
    p_words=np.array(tile_witness['projectedWords'],dtype='<u4')
    p=p_words.view('<f4').astype(float)
    arch_word=int(p_words[19])
    assert arch_word&7==3 and arch_word&(1<<23)==0
    log_diam=(arch_word>>24)/16
    t=np.clip((log_diam-3.6)/2.2,0.,1.)
    fade=float(1.-.94*t*t*(3.-2.*t))
    np.testing.assert_allclose(fade,prior['kept_parent_fraction'],atol=1e-9,rtol=0)
    scale=c['stock']['geometry']['scalePx']
    a=p.reshape(5,4)[1:4,:3]
    z=a[:,2]/np.linalg.norm(a[:,2])
    q_transform=(a[:,:2]-z[:,None]*(z@a[:,:2]))/scale
    q_metric=q_transform.T@q_transform
    centre=p[:2]*scale+(side-1)*.5
    # Half-pixel centred proof uses true projected support and carries a pad.
    np.testing.assert_allclose(centre,[(side-1)*.5]*2,atol=.001,rtol=0)
    projected_extent=np.sqrt(p[3]*np.diag(np.linalg.inv(q_metric)))
    lo=np.maximum(0,np.floor(centre-projected_extent-3).astype(int))
    hi=np.minimum(side,np.ceil(centre+projected_extent+3).astype(int)+1)
    crop=(slice(lo[1],hi[1]),slice(lo[0],hi[0]))

    def load(mode):
        raw=(base/f'{label}-{mode}.f32').read_bytes()
        assert sha256(raw).hexdigest()==c[mode]['sha256']
        image=np.frombuffer(raw,dtype='<f4').reshape(3,side,side)
        assert np.isfinite(image).all() and (image>=0).all()
        return image[2].astype(float)

    unchanged,omit,bypass=map(load,('stock','omit','no-fade'))
    nominal_full=unchanged-omit
    no_fade_full=bypass-omit
    normal=nominal_full[crop]
    bare=no_fade_full[crop]
    assert nominal_full.sum()>0 and no_fade_full.sum()>0
    outside=(np.abs(no_fade_full).sum()-np.abs(bare).sum())/np.abs(no_fade_full).sum()
    yy,xx=np.mgrid[lo[1]:hi[1],lo[0]:hi[0]]
    q=np.sum((np.stack((xx,yy),axis=2)-centre)@q_transform.T *
             ((np.stack((xx,yy),axis=2)-centre)@q_transform.T),axis=2)
    geometric=q<p[3]
    expected_tiles=set(((yy[geometric]//16)*(side//16)+xx[geometric]//16).tolist())
    retained=set(tile_witness['admittedTiles'])
    ratio=nominal_full.sum()/no_fade_full.sum()
    relative_l1=np.abs(nominal_full-fade*no_fade_full).sum()/np.abs(nominal_full).sum()
    support=bare>max(1e-4*bare.max(),0.)
    transfer_support=bare[geometric]
    metrics={
        'root_slot':slot,'zoom':zoom,'projected_centre_x_y_px':centre.tolist(),
        'projected_radius_cutoff_x_y_px':projected_extent.tolist(),
        'rounded_log2_diameter_px':log_diam,'expected_shader_parent_fade':fade,
        'tracked_CPU_owner_descendants_positive':prior['child_positive_weight_count'],
        'tracked_CPU_owner_descendant_weighted_parent_Lr_fraction':prior['child_fraction_of_parent_Lr'],
        'unchanged_note_CPU_owner_and_native_schedule_have_different_probe_histories':True,
        'native_dynamic_points_total':c['stock']['dynamicPoints'],
        'native_parent_nominal_F814W_sum':float(nominal_full.sum()),
        'native_parent_without_fade_F814W_sum':float(no_fade_full.sum()),
        'native_flux_ratio_nominal_over_no_fade':float(ratio),
        'native_relative_L1_against_expected_fade_times_no_fade':float(relative_l1),
        'strong_support_pixel_ratio_p10_50_90':np.percentile(normal[support]/bare[support],[10,50,90]).tolist(),
        'nonzero_source_supported_pixels':int(np.count_nonzero(bare>0)),
        'analytic_q_support_pixels':int(geometric.sum()),
        'q_support_zero_margin_pixels':int(np.count_nonzero(transfer_support==0)),
        'q_geometry_contributing_tile_count':len(expected_tiles),
        'q_geometry_tiles_absent_from_admission':sorted(expected_tiles-retained),
        'admitted_tiles_count':tile_witness['admittedTilesCount'],
        'capped_admitted_tiles_count':tile_witness['cappedAdmittedTilesCount'],
        'L1_outside_predicted_padded_support_fraction':float(outside),
    }
    results.append(metrics)
    if args.figure:
        mx=bare.max()
        for j,(arr,title) in enumerate(((normal,'Archive fade'),(bare,'No parent fade'))):
            ax=axes[case_i,j]
            ax.imshow(arr,cmap='gray',origin='lower',vmin=0,vmax=mx)
            ax.set(xticks=[],yticks=[])
            if j==0:
                ax.set_ylabel(f'{slot} / {zoom}×')
            if case_i==0:
                ax.set_title(title)
if args.figure:
    fig.suptitle('EXP-0110 · Native parent F814W margins · fixed per-pose stretch')
    fig.savefig(args.figure,dpi=120)
print(json.dumps({'capture_manifest_sha256':sha256(manifest_bytes).hexdigest(),
                  'primary_band':'hst.acs.f814w', 'results':results},indent=2,allow_nan=False))
assert max(abs(r['native_flux_ratio_nominal_over_no_fade']-r['expected_shader_parent_fade']) for r in results)<2.e-5
assert max(abs(r['L1_outside_predicted_padded_support_fraction']) for r in results)<2.e-5
