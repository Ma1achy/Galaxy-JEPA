"""Blind fixed-design Gaussian ridge recovery; no observational profiles read."""
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

root = Path(__file__).resolve().parent
design_bytes = (root/"design.json").read_bytes()
design_sha256 = sha256(design_bytes).hexdigest()
assert (root/"design.sha256").read_text().split()[0] == design_sha256
d = json.loads(design_bytes)
ymin,ymax,step = d["sample_y_arcsec"]
y = np.linspace(ymin,ymax,round((ymax-ymin)/step)+1)
side = np.abs(y)>=d["sideband_abs_y_arcsec"]-1e-8
X = np.stack([y,np.ones_like(y)],axis=-1)
R = np.eye(len(y))
R[:,side] -= X @ np.linalg.pinv(X[side])
z = y[:,None]-y[None,:]
rng_calibration, rng_test, rng_coupling = [np.random.default_rng(x) for x in np.random.SeedSequence(d["seed"]).spawn(3)]

def beam(center,width,psf):
    # Unit intrinsic peak and conserved Gaussian area.
    total = np.hypot(width,psf)
    return width/total*np.exp(-.5*((y-center)*2.354820045/total)**2)

def truth_profile(psf,width,mid,sep,ratio,curved):
    center = mid-sep/2
    primary = beam(center,width,psf)
    signal = primary+ratio*beam(mid+sep/2,width,psf)
    norm = 1/((1-d["manufactured_f210m_leakage"])*width/np.hypot(width,psf))
    # Broadband continuum gradient exists in both products; a differential
    # colour term remains after subtraction and the frozen sidebands remove linear part.
    continuum = 1+d["linear_continuum_slope_mjy_sr_per_arcsec"]*y
    colour = .08*continuum
    if curved:
        colour += d["curved_continuum_scale_relative_to_stronger_peak"]*np.exp(-.5*((y-.48)/.27)**2)
    first = signal*norm+continuum+colour
    medium = d["manufactured_f210m_leakage"]*signal*norm+continuum
    return first-d["manufactured_flat_alpha"]*medium

class Model:
    def __init__(self,psf,cov):
        self.psf = psf
        self.C = (1-cov["correlation_fraction"])*np.eye(len(y))+cov["correlation_fraction"]*np.exp(-.5*(z/cov["correlation_length_arcsec"])**2)
        self.L = np.linalg.cholesky(self.C)
        observed = R@self.C@R.T
        ev,U = np.linalg.eigh(observed)
        valid = ev>max(ev)*1e-12
        assert int(valid.sum())==len(y)-2
        self.T = (U[:,valid]/np.sqrt(ev[valid])).T @ R
        lo,hi,step = d["fit_one_centres_arcsec"]
        cx = np.linspace(lo,hi,round((hi-lo)/step)+1)
        self.one = tuple(product(cx,d["fit_one_intrinsic_fwhm_arcsec"]))
        basis = self.T @ np.stack([beam(c,w,psf) for c,w in self.one],axis=1)
        self.norm = np.linalg.norm(basis,axis=0)
        self.B = basis/self.norm
        ids = {p:k for k,p in enumerate(self.one)}
        self.double = [(l,r,w) for l,r in combinations(cx,2) for w in d["fit_double_equal_intrinsic_fwhm_arcsec"]]
        self.i,self.j = np.array([(ids[l,w],ids[r,w]) for l,r,w in self.double]).T
        self.rho = np.sum(self.B[:,self.i]*self.B[:,self.j],axis=0)
        self.inv_den = 1/(1-self.rho**2)
        assert np.all(self.inv_den>0)
        self.seps = np.array([r-l for l,r,_ in self.double])
        assert np.max(np.abs(self.T@self.C@self.T.T-np.eye(np.sum(valid)))) < 1e-10
    def fit(self,profiles,noise_scale):
        normalized = profiles@self.T.T/noise_scale
        p = normalized @ self.B
        q = np.maximum(0.,p)
        improvement1 = np.max(q*q,axis=1)
        pi,pj = p[:,self.i],p[:,self.j]
        a = (pi-self.rho*pj)*self.inv_den
        b = (pj-self.rho*pi)*self.inv_den
        legal = (a>0)&(b>0)
        improvement = np.where(legal,a*pi+b*pj,-np.inf)
        best = np.argmax(improvement,axis=1)
        rows = np.arange(len(best))
        ampl = np.stack((a[rows,best]/self.norm[self.i[best]],b[rows,best]/self.norm[self.j[best]]),axis=1)
        ratio = np.divide(ampl.min(axis=1),ampl.max(axis=1),out=np.zeros(len(best)),where=ampl.max(axis=1)>0)
        score = np.maximum(0.,improvement[rows,best]-improvement1)
        assert np.all(np.isfinite(score))
        return score,self.seps[best],ratio

def error(count, model, rng):
    return rng.normal(size=(count,len(y))) @ model.L.T

def count_ci(flags):
    n = len(flags)
    k = int(np.sum(flags))
    ci = binomtest(k,n).proportion_ci(confidence_level=.95,method="wilson")
    return {"count":k,"n":n,"fraction":k/n,"mc_wilson_95":[float(ci.low),float(ci.high)]}

def explicit_double(profile):
    from scipy.signal import find_peaks
    f = R@profile
    ids = find_peaks(f)[0]
    main = ids[np.abs(y[ids])<=d["peak_window_abs_y_arcsec"]]
    if not len(main):
        return False
    peak = main[np.argmax(f[main])]
    rival = ids[(np.abs(y[ids]-y[peak])>=d["competing_ridge_gate"]["minimum_separation_arcsec"])
                &(np.abs(y[ids])<d["sideband_abs_y_arcsec"])]
    return bool(np.any(f[rival]>=d["competing_ridge_gate"]["peak_fraction"]*f[peak]))

def scenario(model,threshold,snr,width,sep,ratio,curved,fit_as=None):
    m = model if fit_as is None else fit_as
    n = d["validation_draws_per_scenario"]
    p = truth_profile(model.psf,width,d["truth_midpoint_arcsec"],sep,ratio,curved)
    e = error(n,model,rng_test) / snr
    scores, separations, ratios = m.fit(p[None,:]+e,1/snr)
    flag = scores>threshold
    accurate = (abs(separations-sep)<=d["separation_recovery_tolerance_arcsec"]+1e-8)&(abs(ratios-ratio)<=d["ratio_recovery_tolerance"])
    return dict(psf=model.psf,snr=snr,true_width=width,true_sep=sep,true_ratio=ratio,curved_continuum=curved,
                selected_two=count_ci(flag),selected_and_correct_two=count_ci(flag&accurate) if sep>0 else None,
                noise_free_competing_peak_gate_triggered=explicit_double(p),
                noise_free_score=float(m.fit(p[None,:],1/snr)[0][0]))

covariances = d["nominal_sample_error_covariance"]
models = {(psf,cov["id"]):Model(psf,cov) for psf,cov in product(d["psf_fwhm_arcsec"],covariances)}
thresholds = {}
for (psf,cov),model in models.items():
    for snr in d["primary_peak_to_nominal_sample_sigma"]:
        samples = []
        for w in d["true_single_intrinsic_fwhm_arcsec"]:
            count = d["calibration_draws_per_width_per_condition"]
            p = truth_profile(psf,w,d["truth_midpoint_arcsec"],0.,0.,False)
            draws = p+error(count,model,rng_calibration)/snr
            samples.append(model.fit(draws,1/snr)[0])
        thresholds[(psf,cov,snr)] = float(np.quantile(np.concatenate(samples),d["calibration_quantile"],method="higher"))

paired, width_test, main, null, corner, mismatched = [],[],[],[],[],[]
for (psf,cov),model in models.items():
    for snr in d["primary_peak_to_nominal_sample_sigma"]:
        threshold = thresholds[(psf,cov,snr)]
        for w,curved in product(d["true_single_intrinsic_fwhm_arcsec"],(False,True)):
            null.append({"covariance":cov,**scenario(model,threshold,snr,w,0.,0.,curved)})
        for sep,ratio in product(d["double_intrinsic_separations_arcsec"],d["double_intrinsic_amplitude_ratios"]):
            main.append({"covariance":cov,**scenario(model,threshold,snr,d["true_double_intrinsic_fwhm_arcsec"],sep,ratio,False)})
        for w,sep in product(d["width_stress_intrinsic_fwhm_arcsec"],(.30,.60)):
            width_test.append({"covariance":cov,**scenario(model,threshold,snr,w,sep,.85,False)})
        corner.append({"covariance":cov,**scenario(model,threshold,snr,.36,.60,.60,True)})
        if cov!="independent":
            wrong_model = models[(psf,"independent")]
            wrong_threshold = thresholds[(psf,"independent",snr)]
            mismatched.append({"covariance_truth":cov,"covariance_fit":"independent",
                               **scenario(model,wrong_threshold,snr,.36,0.,0.,False,fit_as=wrong_model)})
    n = d["validation_draws_per_scenario"]
    snr = 16
    p = truth_profile(psf,.36,d["truth_midpoint_arcsec"],.45,.60,False)
    same = error(n,model,rng_coupling)
    first = model.fit(p+same/snr,1/snr)[0]>thresholds[(psf,cov,snr)]
    for rho in (0.,.65):
        sample = rho*same+np.sqrt(1-rho**2)*error(n,model,rng_coupling)
        second = model.fit(p+sample/snr,1/snr)[0]>thresholds[(psf,cov,snr)]
        paired.append({"psf":psf,"within_cut_covariance":cov,"across_cut_correlation":rho,
                       "first_selected":count_ci(first),"second_selected":count_ci(second),
                       "both_selected":count_ci(first&second)})

# Analytic linear nuisance check with no observational inputs.
p = truth_profile(.30,.36,.025,.45,.85,False)
assert np.max(np.abs(R@p-R@(p+.6-.7*y)))<1e-12
print(json.dumps({"stage":"manufactured case only; no observed profile opened or fitted",
                  "preregistered_design_sha256":design_sha256,
                  "thresholds":[{"psf":psf,"covariance":cov,"snr":snr,"delta_chi_square_threshold":v}
                                for (psf,cov,snr),v in thresholds.items()],
                  "verified_baseline_cancels_linear_gradient":True,
                  "main_two_ridge_grid":main,"single_ridge_false_positive_controls":null,
                  "intrinsic_width_stress":width_test,"curved_colour_two_ridge_stress":corner,
                  "mis_modelled_covariance_controls":mismatched,
                  "shared_parallel_cut_sensitivity":paired},indent=2))
