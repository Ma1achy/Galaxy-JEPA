"""Fit preregistered channel-integrated line profiles to verified EXP-0198 apertures."""
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import ndtr

root = Path(__file__).resolve().parent
prior = Path(sys.argv[1])
assert sha256((root/'DESIGN.md').read_bytes()).hexdigest()==(root/'design.sha256').read_text().split()[0]
observed=json.loads((prior/'local-raw'/'aperture-spectra.json').read_text())
prior_stats=json.loads((prior/'report.json').read_text())
assert all(g['common_coverage']==1 for g in prior_stats['apertures'].values())
centres={'H I Pa delta':(1.00521,1.00494),'H I Br gamma':(2.16612,2.16612),
         'H2 1-0 S(1)':(2.12183,2.12183),'H2 1-0 O(5)':(3.23499,3.23499)}
fe=2.16440
C_KMS=299792.458
C=299792458.
area_unit=1e-3


def profile(wave, step, centre, R, shift):
    c=centre*(1+shift/C_KMS)
    sigma=c/R/(2*np.sqrt(2*np.log(2)))
    upper=wave+step/2
    lower=wave-step/2
    isolated=(ndtr((upper-c)/sigma)-ndtr((lower-c)/sigma))
    dnu=C*1e6*(1/lower-1/upper)
    return isolated*area_unit/(dnu*1e-17)


def solve(X, lines, linear_cols, whitening, yf):
    y=whitening@X
    best=None
    for n in range(lines+1):
        for kept_line in combinations(range(lines),n):
            cols=[*range(linear_cols),*(linear_cols+i for i in kept_line)]
            mat=y[:,cols]
            coeff,*_=np.linalg.lstsq(mat,yf,rcond=None)
            if np.any(coeff[linear_cols:]<0):
                continue
            residual=yf-mat@coeff
            chi=float(residual@residual)
            if best is None or chi<best['chi2']:
                param=np.zeros(X.shape[1])
                param[cols]=coeff
                cov=np.linalg.pinv(mat.T@mat)
                errs=np.zeros(lines)
                for local,k in enumerate(kept_line):
                    errs[k]=np.sqrt(cov[linear_cols+local,linear_cols+local])
                best={'chi2':chi,'params':param,'errors':errs,'active_components':list(kept_line),
                      'prediction':X@param,'cov_condition':float(np.linalg.cond(mat))}
    return best


def fit(ap,line,series):
    true,frozen=centres[line]
    w=np.asarray(series['wave_um'])
    y=np.asarray(series['surface_brightness_mjy_sr'])
    n=len(w)
    step=np.median(np.diff(w))
    assert np.allclose(np.diff(w),step,rtol=0,atol=1e-10) and 5<n<=96
    x=2700*(w-frozen)/frozen
    side=(abs(x)>=5)&(abs(x)<=12)
    Xs=np.column_stack([np.ones(n),x/12,(x/12)**2])
    resid=y[side]-Xs[side,:2]@np.linalg.lstsq(Xs[side,:2],y[side],rcond=None)[0]
    scatter=1.4826*np.median(np.abs(resid-np.median(resid)))
    noise=np.maximum(scatter,np.asarray(series['pipeline_err_independent_mjy_sr']))
    assert np.all(noise>0)

    shifts=np.arange(-100,101,5)
    Rs=(2200,2700,3300,4000,4500)
    mains={(R,d):profile(w,step,true,R,d) for R in Rs for d in shifts}
    extra=((-30,0,30) if line=='H I Br gamma' else ())
    neighbors={(R,d,f): profile(w,step,fe,R,d+f) for R in Rs for d in shifts for f in extra}
    applications=[]
    native={}
    for rho in (0.,.6):
        COV=noise[:,None]*noise[None,:]*rho**np.abs(np.subtract.outer(np.arange(n),np.arange(n)))
        whitening=solve_triangular(np.linalg.cholesky(COV),np.eye(n),lower=True)
        yf=whitening@y
        for degree in (1,2):
            lc=degree+1
            for mode in ('one','fe') if extra else ('one',):
                offsets=extra if mode=='fe' else (None,)
                for R in Rs:
                    for off in offsets:
                        best=None
                        for delta in shifts:
                            comp=[mains[(R,delta)]]
                            if mode=='fe':
                                comp.append(neighbors[(R,delta,off)])
                            X=np.column_stack([Xs[:,:lc],*comp])
                            trial=solve(X,len(comp),lc,whitening,yf)
                            if best is None or trial['chi2']<best['chi2']:
                                best={**trial,'shift_km_s':int(delta)}
                        p=best['params']
                        delta=best['shift_km_s']
                        nparams=lc+len(comp)+2
                        err=best['errors']*area_unit
                        rawres=y-best['prediction']
                        outside=abs(w-true*(1+delta/C_KMS))>2*true/R
                        item={'cov_lag1':rho,'baseline_order':degree,'mode':mode,'resolving_power':R,
                              'fe_relative_offset_km_s':off,'shift_km_s':delta,
                              'chi2':best['chi2'],'bic':best['chi2']+nparams*np.log(n),
                              'component_intensities_mw_m2_sr':(p[lc:]*area_unit).tolist(),
                              'component_conditional_sigmas_mw_m2_sr':err.tolist(),
                              'active_components':best['active_components'],'design_condition':best['cov_condition'],
                              'peak_marginal_standardized_residual':float(np.max(np.abs(rawres/noise))),
                              'rms_outside_main_mjy_sr':float(np.sqrt(np.mean(rawres[outside]**2)))}
                        applications.append(item)
                        native[(rho,degree,mode,R,off)]=(best['prediction'],rawres)
    choices={}
    plot={}
    for rho in (0.,.6):
        for mode in ('one','fe') if extra else ('one',):
            key=f'{rho}-{mode}'
            variants=[q for q in applications if q['cov_lag1']==rho and q['baseline_order']==1 and q['mode']==mode and q['fe_relative_offset_km_s'] in (None,0)]
            chosen=min(variants,key=lambda z:z['chi2'])
            choices[key]=chosen
            vals=native[(rho,1,mode,chosen['resolving_power'],chosen['fe_relative_offset_km_s'])]
            plot[key]={'fitted_mjy_sr':vals[0].tolist(),'residual_mjy_sr':vals[1].tolist()}
    usable_area=[a['component_intensities_mw_m2_sr'][0] for a in applications]
    sensible=[a for a in applications if a['chi2'] - min(b['chi2'] for b in applications if b['cov_lag1']==a['cov_lag1']) <= 9]
    metrics={'prior_window_mw_m2_sr':prior_stats['apertures'][ap]['lines'][line]['linear']['integrated_mw_m2_sr'],
             'primary_by_covariance_and_component_family':choices,'all_models':applications,
             'all_models_main_intensity_envelope':[min(usable_area),max(usable_area)],
             'competitive_models_delta_chi2_le_9':len(sensible),
             'competitive_main_intensity_envelope':[min(a['component_intensities_mw_m2_sr'][0] for a in sensible),
                                                    max(a['component_intensities_mw_m2_sr'][0] for a in sensible)]}
    if extra:
        for rho in (0.,.6):
            alt=choices[f'{rho}-fe']
            value=alt['component_intensities_mw_m2_sr'][1]
            error=alt['component_conditional_sigmas_mw_m2_sr'][1]
            delta_bic=choices[f'{rho}-one']['bic']-alt['bic']
            metrics[f'fe_conditional_support_rho_{rho}']={'delta_bic':float(delta_bic),'fe_conditional_snr':float(value/error) if error>0 else 0.,
                                                        'threshold_pass':bool(delta_bic>=6 and error>0 and value/error>=3)}
    return metrics,{'wavelength_um':w.tolist(),'observed_mjy_sr':y.tolist(),'unc_mjy_sr':noise.tolist(),'fits':plot}


result={}
series_result={}
for ap,lines in observed.items():
    result[ap]={}
    series_result[ap]={}
    for line,source in lines.items():
        result[ap][line],series_result[ap][line]=fit(ap,line,source)


def ratio(ap,a,b,bmode):
    A,B=result[ap][a],result[ap][b]
    out={}
    for rho in (0.,.6):
        f=A['primary_by_covariance_and_component_family'][f'{rho}-one']
        g=B['primary_by_covariance_and_component_family'][f'{rho}-{bmode}']
        x,y=(t['component_intensities_mw_m2_sr'][0] for t in (f,g))
        if min(x,y)<=0:
            out[str(rho)]=None
            continue
        s,t=(v['component_conditional_sigmas_mw_m2_sr'][0] for v in (f,g))
        amp=x/y
        out[str(rho)]={'quotient':float(amp),'sigma_independent_gratings':float(amp*np.hypot(s/x,t/y)),
                      'unknown_cross_grating_stat_covariance_bound':float(amp*(s/x+t/y))}
    def bounds(models, mode):
        family=[x for x in models if x['mode']==mode]
        minima={rho:min(g['chi2'] for g in family if g['cov_lag1']==rho) for rho in (0.,.6)}
        all_intensities=[g['component_intensities_mw_m2_sr'][0] for g in family]
        selected=[g['component_intensities_mw_m2_sr'][0] for g in family
                  if g['chi2']-minima[g['cov_lag1']]<=9]
        return min(all_intensities),max(all_intensities),min(selected),max(selected)

    lo1,hi1,lo3,hi3=bounds(A['all_models'],'one')
    lo2,hi2,lo4,hi4=bounds(B['all_models'],bmode)
    return {'fixed_window_quotient':A['prior_window_mw_m2_sr']/B['prior_window_mw_m2_sr'],
            'native_fitted_quotient_by_noise_family':out,
            'conservative_all_models_quotient_envelope':[lo1/hi2,hi1/lo2] if lo1>0 and lo2>0 else None,
            'competitive_model_quotient_envelope':[lo3/hi4,hi3/lo4] if lo3>0 and lo4>0 else None}


report={'state':'native profile sensitivity only; instrument PSF and cross-grating calibration unresolved',
        'inputs':{'prior_report_sha256':sha256((prior/'report.json').read_bytes()).hexdigest(),
                  'prior_aperture_spectra_sha256':sha256((prior/'local-raw'/'aperture-spectra.json').read_bytes()).hexdigest()},
        'profiles':result,'ratios':{
            'HII_pa_over_br_one':ratio('HII','H I Pa delta','H I Br gamma','one'),
            'HII_pa_over_br_fe':ratio('HII','H I Pa delta','H I Br gamma','fe'),
            'DF3_pa_over_br_one':ratio('DF3','H I Pa delta','H I Br gamma','one'),
            'DF3_pa_over_br_fe':ratio('DF3','H I Pa delta','H I Br gamma','fe'),
            'DF3_H2_s1_over_o5':ratio('DF3','H2 1-0 S(1)','H2 1-0 O(5)','one')}}
(root/'report.json').write_text(json.dumps(report,indent=2)+'\n')
private=root/'local-raw'
private.mkdir(exist_ok=True)
(private/'diagnostic-series.json').write_text(json.dumps(series_result,indent=2)+'\n')
