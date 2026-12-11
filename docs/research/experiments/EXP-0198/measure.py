"""Analyze only admitted immutable Orion plane payloads and published apertures."""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io.fits import Header
from astropy.wcs import WCS
import numpy as np

root = Path(__file__).resolve().parent
local_raw = root/'local-raw'
local_raw.mkdir(exist_ok=True)
inputs = Path(os.environ.get('ORION_EXP0198_RAW', local_raw))
prereg, cache, plan_dir = map(Path,sys.argv[1:4])
plan_bytes=(plan_dir/'plan.json').read_bytes()
plan=json.loads(plan_bytes)
record=json.loads((root/'acquisition.json').read_text())
assert sha256(plan_bytes).hexdigest()==record['plan_sha256']
hash_design=(root/'design.sha256').read_text().split()[0]
assert hash_design==sha256((root/'DESIGN.md').read_bytes()).hexdigest()
if record['result']!='all exact ranges accepted':
    (root/'report.json').write_text(json.dumps({'state':'unavailable: 16-range acquisition gate failed',
                                               'readable_payloads':len(record['ranges'])},indent=2)+'\n')
    raise SystemExit
assert len(record['ranges'])==16 and record['accepted_payload_bytes']==97_553_904
config=json.loads((prereg/'design.json').read_text())
apertures=json.loads((prereg/'apertures.json').read_text())['fields']
data={}
for gotten, span in zip(record['ranges'],plan['complete_plane_requests'],strict=True):
    assert gotten['state']=='accepted'
    assert gotten['response']=={'http_status':206,'etag':span['etag'],'content_range':span['expected_content_range'],
                                'content_length':str(span['payload_bytes'])}
    blob=(inputs/f"{gotten['tag']}.bin").read_bytes()
    assert len(blob)==gotten['bytes']==span['payload_bytes'] and sha256(blob).hexdigest()==gotten['sha256']
    band=span['grating']
    product=plan['parent_existing_positive_cap_footprint_proof'][band]
    _,ny,nx=product['shape_zyx']
    ext=span['extension']
    z0,z1=span['zero_based_inclusive_planes']
    h=Header.fromfile(cache/'fits-headers'/f'{band}-01-SCI.header')
    shape=(z1-z0+1,ny,nx)
    dtype='>i4' if ext=='DQ' else '>f4'
    a=np.frombuffer(blob,dtype=dtype).reshape(shape)
    if ext=='DQ':
        assert plan['complete_plane_requests'][gotten['index']]['extension']=='DQ'
        a=(a.astype(np.int64)+2**31).astype(np.uint32)
    else:
        a=a.astype(np.float64)
    stored=data.setdefault(span['line'],{'wcs':WCS(h,fix=False).celestial,
                                       'wave':h['CRVAL3']+(np.arange(z0,z1+1)+1-h['CRPIX3'])*h['CDELT3'],
                                       'step':h['CDELT3'],'range_actual_wave_um':span['covered_wave_centres_first_last_um']})
    stored[ext]=a

def sky_grid(info,step):
    c=SkyCoord(*info['centre_icrs_deg'],unit='deg')
    width,height=info['rectangle_arcsec']
    t=np.radians(info['position_angle_deg'])
    nx,ny=(int(np.ceil(length/step)) for length in (width,height))
    across,along=np.meshgrid(np.linspace(-width/2,width/2,nx,endpoint=False)+width/(2*nx),
                             np.linspace(-height/2,height/2,ny,endpoint=False)+height/(2*ny))
    east=(across*np.cos(t)+along*np.sin(t)).ravel()*u.arcsec
    north=(-across*np.sin(t)+along*np.cos(t)).ravel()*u.arcsec
    return c.spherical_offsets_by(east,north)


def extract(ap,lines,step):
    sky=sky_grid(apertures[ap],step)
    allowed=np.ones(len(sky),dtype=bool)
    mappings={}
    local_quality={}
    for line in lines:
        v=data[line]
        xf,yf=v['wcs'].world_to_pixel(sky)
        x=np.floor(xf+.5).astype(int)
        y=np.floor(yf+.5).astype(int)
        _,ny,nx=v['SCI'].shape
        assert np.all((x>=0)&(x<nx)&(y>=0)&(y<ny))
        j=y*nx+x
        mappings[line]=j
        seen,inv=np.unique(j,return_inverse=True)
        a={ext:v[ext].reshape(len(v['wave']),-1)[:,seen] for ext in ('SCI','ERR','DQ','WMAP')}
        local = (a['DQ']==0)&np.isfinite(a['SCI'])&np.isfinite(a['ERR'])&(a['ERR']>0)&np.isfinite(a['WMAP'])&(a['WMAP']>0)
        allowed &= local.all(axis=0)[inv]
        local_quality[line]={'spaxels':len(seen),'good_voxel_fraction':float(local.mean()),
                             'spaxels_complete_fraction':float(local.all(axis=0).mean()),
                             'fraction_dq_nonzero':float((a['DQ']!=0).mean()),
                             'fraction_wmap_nonpositive_or_nonfinite':float((~np.isfinite(a['WMAP'])|(a['WMAP']<=0)).mean())}
    coverage=float(allowed.mean())
    result={'common_coverage':coverage,'sample_count':len(sky),'quality':local_quality,'spectra':{}}
    if coverage<.9:
        return result
    for line in lines:
        v=data[line]
        pixels,count=np.unique(mappings[line][allowed],return_counts=True)
        weight=count/count.sum()
        s=v['SCI'].reshape(len(v['wave']),-1)[:,pixels]
        e=v['ERR'].reshape(len(v['wave']),-1)[:,pixels]
        # Pipeline uncertainty extremes for uncorrelated or undocumented fully
        # correlated spatial errors. Use exact fractional aperture mean.
        result['spectra'][line]=(s@weight,np.linalg.norm(e*weight,axis=1),e@weight)
    return result


def line_measure(line, spectrum,degree):
    s, independent, bound=spectrum
    v=data[line]
    w=v['wave']
    step=v['step']
    c=next(item['rest_vacuum_um'] for item in config['targets'] if item['transition']==line)
    x=(w-c)/(c/config['line_resolution_lambda_over_delta_lambda'])
    side=(np.abs(x)>=5)&(np.abs(x)<=12)
    core=np.abs(x)<=3
    if min((side&(x<0)).sum(),(side&(x>0)).sum())<4 or core.sum()<3:
        return {'state':'unavailable: too few continuum or line-core channels'}
    sv=np.vander(x[side],degree+1,increasing=True)
    cv=np.vander(x[core],degree+1,increasing=True)
    coef=np.linalg.pinv(sv)
    resid=s[side]-sv@(coef@s[side])
    obs_line=s[core]-cv@(coef@s[side])
    # 1 MJy is 1e-20 W m^-2 Hz^-1. Convert W→mW once and integrate dν.
    dnu=299792458e6*(1/(w[core]-step/2)-1/(w[core]+step/2))
    transform=dnu*1e-17
    est=np.r_[transform,-transform@cv@coef]
    fitted=transform@obs_line
    empirical_sigma=1.4826*np.median(np.abs(resid-np.median(resid)))
    errors=np.r_[independent[core],independent[side]]
    upper=np.maximum(np.r_[bound[core],bound[side]],empirical_sigma)
    iid=np.linalg.norm(est*np.maximum(errors,empirical_sigma))
    worst=np.abs(est)@upper
    peak=float(w[core][np.argmax(obs_line)])
    return {'state':'measured','integrated_mw_m2_sr':float(fitted),'unc_independent_mw_m2_sr':float(iid),
            'unc_correlation_bound_mw_m2_sr':float(worst),'snr_correlation_bound':float(fitted/worst),
            'sideband_robust_noise_mjy_sr':float(empirical_sigma),'core_channels':int(core.sum()),
            'continuum_channels':int(side.sum()),'peak_um':peak,
            'peak_offset_resolution_elements':float((peak-c)/(c/config['line_resolution_lambda_over_delta_lambda']))}


groups={'HII':tuple(list(data)[:2]),'DF3':tuple(data)}
analysis={}
series={}
for ap,names in groups.items():
    primary=extract(ap,names,.005)
    check=extract(ap,names,.01)
    report={k:v for k,v in primary.items() if k!='spectra'}
    report['coarser_sample_coverage']=check['common_coverage']
    report['lines']={}
    series[ap]={}
    for name in names:
        if name not in primary['spectra'] or name not in check['spectra']:
            report['lines'][name]={'state':'unavailable: inadequate matched aperture coverage'}
            continue
        a=line_measure(name,primary['spectra'][name],1)
        b=line_measure(name,primary['spectra'][name],2)
        alt=line_measure(name,check['spectra'][name],1)
        report['lines'][name]={'linear':a,'quadratic':b,'coarser_quadrature':alt}
        series[ap][name]={'wave_um':data[name]['wave'].tolist(),
                          'surface_brightness_mjy_sr':primary['spectra'][name][0].tolist(),
                          'pipeline_err_independent_mjy_sr':primary['spectra'][name][1].tolist(),
                          'pipeline_err_correlation_bound_mjy_sr':primary['spectra'][name][2].tolist()}
    analysis[ap]=report


def ratio(ap,a,b):
    source=analysis[ap]['lines']
    pair=[source[k] for k in (a,b)]
    if any(c.get('linear',{}).get('state')!='measured' or c.get('quadratic',{}).get('state')!='measured'
           or c.get('coarser_quadrature',{}).get('state')!='measured' for c in pair):
        return {'state':'unavailable','reason':'Missing line or aperture support'}
    s=[p['linear']['snr_correlation_bound'] for p in pair]
    if min(s)<5:
        return {'state':'unavailable','reason':'At least one line fails ≥5σ conservative detection','line_snr_bounds':s}
    intensities=[p['linear']['integrated_mw_m2_sr'] for p in pair]
    v=intensities[0]/intensities[1]
    alternative={}
    for key in ('quadratic','coarser_quadrature'):
        y=[p[key]['integrated_mw_m2_sr'] for p in pair]
        alternative[key]=y[0]/y[1] if min(y)>0 else None
    literal_peak_check = max(abs(p['linear']['peak_offset_resolution_elements']) for p in pair)<=1
    return {'state':'observed fixed-window quotient; not a deblended or PSF-homogenized ratio','ratio':v,
            'literal_frozen_centre_peak_check':literal_peak_check,
            'position_note':'H II Paδ fails a one-resolution-element diagnostic with the mislabeled frozen air centre' if not literal_peak_check else None,
            'conditional_stat_unc_independent_grating':float(v*np.linalg.norm(1/np.asarray(s))),
            'conditional_stat_unc_cross_grating_bound':float(v*sum(1/t for t in s)),
            'sensitivity_ratios':alternative,'line_snr_bounds':s}


vacuum_pa=1.00521
pa_delta='H I Pa delta'
pa_peaks={ap:lines['lines'][pa_delta]['linear'].get('peak_um') for ap,lines in analysis.items()
          if lines['lines'][pa_delta].get('linear',{}).get('state')=='measured'}
identity={'pa_delta_reference_vacuum_um':vacuum_pa,
          'pa_delta_reference_source':'https://www2.gemini.edu/observing/resources/near-ir-resources/spectroscopy/hydrogen-recombination-lines',
          'pa_delta_measured_peak_um':pa_peaks,
          'pa_delta_peak_distance_from_vacuum_in_nominal_resels':{
              ap:float((peak-vacuum_pa)/(vacuum_pa/config['line_resolution_lambda_over_delta_lambda']))
              for ap,peak in pa_peaks.items()},
          'br_gamma_core_contains_nominal_feii_2_1644_um':True,
          'analysis_gate':'No recentering, recropping, or deblending applied; line-identity interpretation is post hoc'}
result={'state':'remeasurement on independently calibrated public archive cubes','apertures':analysis,'line_identity_diagnostic':identity,
        'ratios':{'hii_pa_delta_over_br_gamma':ratio('HII',*list(data)[:2]),
                  'df3_pa_delta_over_br_gamma':ratio('DF3',*list(data)[:2]),
                  'df3_h2_s1_over_o5':ratio('DF3',*list(data)[2:])}}
(root/'report.json').write_text(json.dumps(result,indent=2)+'\n')
(local_raw/'aperture-spectra.json').write_text(json.dumps(series,indent=2)+'\n')
