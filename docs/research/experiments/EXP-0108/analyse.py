"""Measure selected-root F814W attenuation, granulation, and factorial closure."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('capture',type=Path)
parser.add_argument('--figure',type=Path)
options = parser.parse_args()
base = options.capture
manifest_bytes = (base/'output-manifest.json').read_bytes()
manifest = json.loads(manifest_bytes)
source = json.loads((base/'exp0107-reference.json').read_bytes())
selection = json.loads((base/'selection.json').read_bytes())
captures = manifest['captures']['628']
references = source['captures']['628']
assert manifest['projectedWords'] == source['projectedWords']
for name in ('control','without-base','without-base-young','masked-restore','restore'):
    assert captures[name]['sha256'] == references[name]['sha256']
size = manifest['side']
scale = manifest['camera']['baseScale256']*manifest['camera']['zoom']*size/256
px_area = (256./size)**2
sigma_match = 2.5 / (np.sqrt(8*np.log(2))*manifest['scenePixelArcsec'])


def band(name):
    raw = (base/f'{name}-628.f32').read_bytes()
    record = captures[name]
    assert record['sha256'] == sha256(raw).hexdigest()
    assert record['slots'] == {'macro':8951,'macroAndLodSlots':41719,'base':26000,'activeTotalSlots':67719}
    assert record['rootSha256'] == references['control']['rootSha256']
    n = np.frombuffer(raw,dtype='<f4').reshape(3,size,size)[2]
    assert np.isfinite(n).all() and (n>=0).all()
    return n


def smoothstep(lo,hi,x):
    z = np.clip((x-lo)/(hi-lo),0.,1.)
    return z*z*(3.-2.*z)


def weights_stats(raw,xy,nominal):
    total = raw.sum()
    mean = (raw[...,None]*xy).sum(axis=(0,1))/total
    dx = xy-mean
    covariance = np.einsum('ij,ija,ijb->ab',raw,dx,dx)/total
    return {
        'flux':float(total),'sampled_peak':float(raw.max()),
        'offset_px':(mean-nominal).tolist(),
        'equivalent_FWHM_px':float(np.sqrt(8*np.log(2))*np.linalg.det(covariance)**.25),
    }


def l1(a,b):
    return float(np.abs(a-b).sum()/np.abs(b).sum())


def shape_l1(a,b):
    return float(np.abs(a/a.sum()-b/b.sum()).sum())


def percentiles(a):
    return np.percentile(a,[0,10,50,90,100]).tolist()


background = band('without-base-young')
records = []
if options.figure:
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(len(selection['slots']),3,figsize=(8,14),layout='constrained')

for num,item in enumerate(selection['slots']):
    slot = item['slot']
    suffix = '-root-'+str(slot)
    assert captures['restore'+suffix]['sha256'] == references['restore'+suffix]['sha256']
    metadata = np.array(manifest['projectedWords'][str(slot)],dtype='<u4')
    p = metadata.view('<f4').astype(float)
    arch_word = int(metadata[19])
    assert arch_word & 7 == 3 and arch_word & (1<<23) == 0
    centre = p[:2]*scale+(size-1)*.5
    pos = np.round(centre).astype(int)
    lo,hi=pos-40,pos+41
    area = (slice(lo[1],hi[1]),slice(lo[0],hi[0]))
    yy,xx = np.mgrid[lo[1]:hi[1],lo[0]:hi[0]]
    xy = np.stack((xx,yy),axis=2).astype(float)
    delta = xy-centre
    a = p.reshape(5,4)[1:4,:3]
    z = a[:,2]
    chord = 1./np.linalg.norm(z)
    n = z*chord
    b = (a[:,:2]-n[:,None]*(n@a[:,:2]))/scale
    q = np.sum((delta@b.T)**2,axis=-1)
    q_max = p[3]
    log_diameter=(arch_word >> 24)/16
    taper = 1.-smoothstep(.45*q_max,q_max,q)
    fade = 1.-.94*smoothstep(3.6,5.8,log_diameter)
    analytic = p[18]*chord*px_area*fade*taper*(1.364*np.exp(-1.1*q)+.247*np.exp(-.36*q))
    names = {'normal':'restore','attenuation_bypass':'no-trans','granulation_off':'no-gran',
             'both_off':'no-both'}
    margins = {}
    support_records = {}
    precisions = {}
    residual_ref = background[area].astype(np.float64)
    for name, capture in names.items():
        frame = band(capture+suffix)
        full_l1 = np.abs(frame-background).sum(dtype=np.float64)
        crop = frame[area]
        margin = crop.astype(np.float64)-residual_ref
        assert full_l1 > 0.
        outside_fraction = abs(full_l1-np.abs(margin).sum())/full_l1
        negative_fraction = -np.minimum(margin,0.).sum()/full_l1
        off_q_fraction = np.abs(margin[q>q_max+1e-4]).sum()/full_l1
        assert outside_fraction < 1e-6 and negative_fraction < 1e-6 and off_q_fraction < 1e-6
        support_records[name]={
            'positive_difference_pixels':int((margin>0).sum()),
            'supported_q_outside_fraction':float(off_q_fraction),
            'L1_outside_81px_crop_fraction':float(outside_fraction),
            'negative_margin_L1_fraction':float(negative_fraction),
        }
        margins[name]=np.maximum(margin,0.)
        precisions[name]=np.maximum(np.spacing(crop),np.spacing(background[area])).astype(float)
    u=margins['both_off']
    tg=margins['normal']
    g=margins['attenuation_bypass']
    t=margins['granulation_off']
    # A signal must exceed 64 local f32 ULPs and at least 1e-4 of the
    # brightest smooth, bypassed pixel before fitting ratios. The condition is
    # based on denominators and is independent of the unresolved location.
    u_support=(u>np.maximum(64*precisions['both_off'],1e-4*u.max()))
    support=u_support & (g>64*precisions['attenuation_bypass']) & (t>64*precisions['granulation_off'])
    attenuation = np.full_like(u,np.nan)
    granulation = np.full_like(u,np.nan)
    attenuation[support]=(t[support]/u[support])
    granulation[support]=(g[support]/u[support])
    closure_num = np.abs(tg[support]*u[support]-g[support]*t[support])
    closure_den = np.maximum(tg[support]*u[support],g[support]*t[support])
    closure = float(closure_num.sum()/closure_den.sum())
    fluxes = {key:weights_stats(values,xy,centre) for key,values in margins.items()}
    recorder={
        **item,
        'rounded_log2_diameter_px':log_diameter,
        'texture_warp_scale':float(1.25*smoothstep(2.6,5.0,log_diameter)),
        'cutoff_qmax':q_max,
        'granulation_base_octave_lattice_step_per_screen_pixel_xy':
            (4.*1.45*np.linalg.norm(b,axis=0)).tolist(),
        'analytic_taper_fade_F814W':weights_stats(analytic,xy,centre),
        'native_F814W':fluxes,
        'matched_F814W':{key:weights_stats(gaussian_filter(values,sigma_match,mode='constant'),xy,centre)
                         for key,values in margins.items()},
        'capture_flux_coverage':{
            'geometric_taper_positive_pixels':int((analytic>0).sum()),
            'positive_both_off_pixels':int((u>0).sum()),
            'optic_present_ratio_support_pixels':int(support.sum()),
            'supported_both_off_flux_fraction':float(u[support].sum()/u.sum()),
            'analytic_flux_where_both_off_zero_fraction':float(analytic[u==0].sum()/analytic.sum()),
            'maximum_precision_ulp_in_supported_margin':max(float(values[support].max()) for values in precisions.values()),
            **support_records,
        },
        'independent_factor_checks':{
            'cross_product_relative_L1':closure,
            'cross_product_relative_max_where_supported':float(np.max(closure_num/closure_den)),
            'estimated_T_direct_min_10_50_90_max':percentiles(attenuation[support]),
            'estimated_G_min_10_50_90_max':percentiles(granulation[support]),
            'estimated_T_difference_max_by_two_paths':float(np.abs(tg[support]/g[support]-attenuation[support]).max()),
            'estimated_G_difference_max_by_two_paths':float(np.abs(tg[support]/t[support]-granulation[support]).max()),
            'attenuation_flux_ratio_with_granulation':float(tg.sum()/g.sum()),
            'attenuation_flux_ratio_without_granulation':float(t.sum()/u.sum()),
            'granulation_flux_ratio_with_attenuation':float(tg.sum()/t.sum()),
            'granulation_flux_ratio_bypassed':float(g.sum()/u.sum()),
            'both_off_to_analytic_flux_ratio':float(u.sum()/analytic.sum()),
            'both_off_to_analytic_relative_L1':l1(u,analytic),
            'normal_to_analytic_shape_L1':shape_l1(tg,analytic),
            'attenuation_bypass_to_analytic_shape_L1':shape_l1(g,analytic),
            'granulation_off_to_analytic_shape_L1':shape_l1(t,analytic),
            'both_off_to_analytic_shape_L1':shape_l1(u,analytic),
        },
    }
    records.append(recorder)
    if options.figure:
        crop=np.s_[26:55,26:55]
        for col,(name,values,style) in enumerate((
            ('Nominal F814W',tg,{'vmin':0,'vmax':tg.max(),'cmap':'gray'}),
            ('Recovered transmittance',attenuation,{'vmin':0,'vmax':1,'cmap':'viridis'}),
            ('Recovered granulation',granulation,{'vmin':.5,'vmax':1.85,'cmap':'magma'}),
        )):
            ax=axes[num,col]
            shown=ax.imshow(values[crop],origin='lower',**style)
            ax.set(xticks=[],yticks=[])
            if col==0:
                ax.set_ylabel(str(slot)+' '+item['diameter_bin']+' '+item['brightness_group'])
            if num==0:
                ax.set_title(name)
                if col:
                    fig.colorbar(shown,ax=ax,shrink=.65)

if options.figure:
    fig.suptitle('EXP-0108 · Independent emitter-local F814W factors')
    fig.savefig(options.figure,dpi=120)

print(json.dumps({
    'capture_manifest_sha256':sha256(manifest_bytes).hexdigest(),
    'scope':'Six archived young roots in fixed DEV seed 628, ordinary live traversal and transfer preserved',
    'analysis_resolution_fwhm_arcsec':2.5,
    'method':'Four paired F814W margins from original, T=1, gran=1, T=gran=1. Ratios only within stated support.',
    'profiles':records,
},indent=2,allow_nan=False))

assert max(row['independent_factor_checks']['cross_product_relative_L1'] for row in records)<2e-6
