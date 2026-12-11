"""Bounded Orion template line ratios and empirical statistics, with unavailable outcomes."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re

from astropy.io.votable import parse
import numpy as np

from acquire import parse_response

root = Path(__file__).resolve().parent
design = json.loads((root/'design.json').read_text())
acquisition = json.loads((root/'acquisition.json').read_text())['checks']
targets = design['targets']
transitions = [target['transition'] for target in targets]
# Validate physical identity independently of a wave-window hit.
patterns = (
    r'(?:(?:hi|h1)?pa(?:schen)?(?:delta|d)|(?:hi|h1)(?:73|7to3))',
    r'(?:(?:hi|h1)?br(?:ackett)?(?:gamma|g)|(?:hi|h1)(?:74|7to4))',
    r'h2(?:10s1|v10s1)',
    r'h2(?:10o5|v10o5)',
)


def get_table(tag, fields, limit):
    info = acquisition[tag]
    if info['state']!='accepted':
        return None
    data = (root/'local-raw'/f'{tag}.xml').read_bytes()
    assert len(data)==info['bytes'] and sha256(data).hexdigest()==info['sha256']
    parse_response(data,fields,limit,info['request']['QUERY'])
    return parse(BytesIO(data),verify='warn').get_first_table().to_table(use_names_over_ids=True)


def continuum_measure(wave,flux,centre,element,degree):
    x=(wave-centre)/element
    side=(np.abs(x)>=5) & (np.abs(x)<=12)
    core=np.abs(x)<=3
    if (side&(x<0)).sum()<4 or (side&(x>0)).sum()<4 or core.sum()<3:
        return {'state':'unavailable: insufficient valid continuum or line-core samples'}
    wl=wave[core]
    if wl.min()>centre-element or wl.max()<centre+element:
        return {'state':'unavailable: incomplete line-core coverage'}
    fit=np.vander(x[side],degree+1,increasing=True)
    fc=np.vander(x[core],degree+1,increasing=True)
    B=np.linalg.pinv(fit)
    beta=B@flux[side]
    residual=flux[side]-fit@beta
    scatter=1.4826*np.median(np.abs(residual-np.median(residual)))
    if not np.isfinite(scatter) or scatter<=0:
        return {'state':'unavailable: sidebands do not estimate local noise'}
    widths=np.empty(len(wl))
    widths[1:-1]=(wl[2:]-wl[:-2])/2
    widths[0]=(wl[1]-wl[0])/2
    widths[-1]=(wl[-1]-wl[-2])/2
    # MJy/sr → W m^-2 sr^-1, then mW m^-2 sr^-1 after dν integration.
    weights=1e-17*299792458.*1e6*widths/(wl*wl)*1000.
    line_data=flux[core]-fc@beta
    intensity=weights@line_data
    obs_weights=np.r_[weights,-weights@fc@B]
    iid_unc=scatter*np.linalg.norm(obs_weights)
    contiguous_unc=scatter*np.abs(obs_weights).sum()
    peak=float(x[core][np.argmax(line_data)])
    centroid=float(np.sum(wl*np.maximum(line_data,0))/np.sum(np.maximum(line_data,0))) if np.any(line_data>0) else None
    return {'state':'measured','intensity_mw_m2_sr':float(intensity),'iid_stat_unc_mw_m2_sr':float(iid_unc),
            'unknown_correlation_bound_unc_mw_m2_sr':float(contiguous_unc),'peak_offset_resolution_elements':peak,
            'positive_centroid_um':centroid,'continuum_samples':int(side.sum()),'core_samples':int(core.sum())}


def value(data):
    return float(data) if not np.ma.is_masked(data) and np.isfinite(float(data)) else None


inventory = get_table('inventory',design['line_inventory_fields'],design['line_inventory_max_rows'])
measurements={}
for idx, target in enumerate(targets):
    line=target['transition']
    measurements[line]={}
    spectrum=get_table(f'window-{idx}',design['spectrum_fields'],design['spectrum_max_rows_per_window'])
    centre=target['rest_vacuum_um']
    element=centre/design['line_resolution_lambda_over_delta_lambda']
    candidates=[]
    if inventory is not None:
        candidates=[row for row in inventory
                    if abs(float(row['Wave'])-centre)<=design['row_id_halfwindow_um'] and
                    re.fullmatch(patterns[idx], re.sub(r'[^a-z0-9]','',str(row['Line']).lower()))]
    for template in ('HII','DF3'):
        inventory_state = ('unavailable: archive inventory not accepted' if inventory is None
                           else 'matched' if len(candidates)==1 else 'unavailable: no unique eligible physical line ID')
        d={'inventory_state':inventory_state,
           'spectrum_state':'available' if spectrum is not None else 'unavailable: archive window not accepted'}
        if len(candidates)==1:
            candidate=candidates[0]
            d['matched_line_id']=str(candidate['Line'])
            d['observed_intensity_mw_m2_sr']=value(candidate[f'{template}Int'])
            d['inventory_fit_wave_um']=value(candidate[f'{template}wavefit'])
            if d['inventory_fit_wave_um'] is None or abs(d['inventory_fit_wave_um']-centre)>3*element:
                d['inventory_state']='unavailable: no supported fit centroid'
        if spectrum is not None:
            wav=np.ma.filled(spectrum['Wave'].astype(float),np.nan)
            flx=np.ma.filled(spectrum[f'{template}-SB'].astype(float),np.nan)
            ok=np.isfinite(wav)&np.isfinite(flx)
            a=continuum_measure(wav[ok],flx[ok],centre,element,1)
            b=continuum_measure(wav[ok],flx[ok],centre,element,2)
            d['linear']=a
            d['quadratic']=b
            if a['state']==b['state']=='measured':
                diff=abs(a['intensity_mw_m2_sr']-b['intensity_mw_m2_sr'])
                u=a['unknown_correlation_bound_unc_mw_m2_sr']
                d['continuum_systematic_mw_m2_sr']=diff
                d['empirical_stat_snr_bound']=a['intensity_mw_m2_sr']/u
                d['continuum_stable']=bool(diff<=u)
        measurements[line][template]=d


def ratio(template,a,b):
    da,db=(measurements[transitions[i]][template] for i in (a,b))
    unavailable={'state':'unavailable'}
    if inventory is None:
        return {**unavailable,'reason':'Preregistered line-inventory request returned no accepted response',
                'archive_outcome':acquisition['inventory']['reason']}
    if any(d['inventory_state']!='matched' for d in (da,db)):
        return {**unavailable,'reason':'Required released line intensities or exact line identification unavailable'}
    observed=[d.get('observed_intensity_mw_m2_sr') for d in (da,db)]
    if any(v is None or v<=0 for v in observed):
        return {**unavailable,'reason':'Required positive observed intensity unavailable'}
    candidate=observed[0]/observed[1]
    if any(d.get('linear',{}).get('state')!='measured' or not d.get('continuum_stable') or
           d.get('empirical_stat_snr_bound',0)<design['per_line_report_hurdle_sigma'] for d in (da,db)):
        return {**unavailable,'reason':'Required line uncertainty, continuum stability or ≥5σ support unavailable',
                'released_flux_quotient_unqualified':candidate}
    # If the observed catalogue and independent integrations disagree at the combined
    # continuum/correlation envelope, the profile may be blended or misidentified.
    if any(abs(d['linear']['intensity_mw_m2_sr']-v)>d['linear']['unknown_correlation_bound_unc_mw_m2_sr']+
        d['continuum_systematic_mw_m2_sr'] for v,d in zip(observed,(da,db))):
        return {**unavailable,'reason':'Independent core intensity disagrees with released fit',
                'released_flux_quotient_unqualified':candidate}
    u1,u2=(d['linear']['unknown_correlation_bound_unc_mw_m2_sr']/v for v,d in zip(observed,(da,db)))
    cont1,cont2=(d['continuum_systematic_mw_m2_sr']/v for v,d in zip(observed,(da,db)))
    return {'state':'measured; statistical uncertainty only, calibration covariance unavailable',
            'ratio':candidate,'stat_unc_independent_gratings':candidate*np.hypot(u1,u2),
            'stat_unc_unknown_cross_grating_bound':candidate*(u1+u2),
            'continuum_choice_bound':candidate*(cont1+cont2)}


result={'state':'bounded public observed-template test',
        'ratios':{'hii_pa_delta_over_br_gamma':ratio('HII',0,1),'df3_pa_delta_over_br_gamma':ratio('DF3',0,1),
                  'df3_h2_s1_over_o5':ratio('DF3',2,3)},'lines':measurements}
(root/'report.json').write_text(json.dumps(result,indent=2)+'\n')
