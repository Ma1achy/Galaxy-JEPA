"""EX-0105: summarize archived, optically thin CLUMP/STAR_CLUSTER source roots."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import spearmanr
from scipy.optimize import brentq

repo, data, role_json = map(Path, sys.argv[1:])
exp = repo / 'docs/research/experiments'
sys.path[:0] = [str(exp / 'EXP-0094'), str(exp / 'EXP-0090'), str(exp / 'EXP-0076')]
from attribute import band, checked_buffer, label
from compact import KPC_PER_ARCSEC, PIX, PSF, exact_distances


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def weighted_quantile(values, flux, quantiles=(.1, .5, .9)):
    ordering = np.argsort(values)
    w = flux[ordering]
    return np.interp(quantiles, (np.cumsum(w) - .5*w) / w.sum(), values[ordering]).tolist()


def summarize(select, values, w):
    select &= w > 0
    if not select.any():
        return {'records': 0, 'model_pretransfer_f814w_nmgy': 0}
    f = w[select]
    total = f.sum()
    ordered = np.sort(f)[::-1]
    q = [.1, .5, .9]
    features = {name: {'number_q10_q50_q90': np.quantile(value[select], q).tolist(),
                        'flux_q10_q50_q90': weighted_quantile(value[select], f, q)}
                for name, value in values.items()}
    return {
        'records': int(select.sum()), 'model_pretransfer_f814w_nmgy': total,
        'top_n_flux_fraction': {str(n): ordered[:n].sum() / total for n in (1, 10, 50)},
        'top_decile_flux_fraction': ordered[:int(np.ceil(len(ordered)/10))].sum() / total,
        'effective_number_flux_second_moment': total**2 / np.sum(f*f), 'features': features,
    }


def same_environment_sensitivity(seed, roles, positions, age, strength, strength_luminosity, tally, variances, corridor):
    gal_radius_bin = np.floor(np.hypot(positions[:,0],positions[:,1])/.5).astype(int)
    age_bin = np.floor((age-6.35)/.3).astype(int)
    keys = list(zip(roles, gal_radius_bin, age_bin, corridor, strict=True))
    unique = sorted(set(keys))
    chunks = [np.flatnonzero([q==k for q in keys]) for k in unique]
    rng=np.random.default_rng(105000+int(seed))
    effective_area = np.sqrt(np.linalg.det(variances))
    packed_size = np.asarray(strength)
    assert np.all(effective_area>0)
    base_peak = tally/effective_area
    def metrics(peak):
        s=np.sort(peak)[::-1]
        return [s[:10].sum(),s[:50].sum(), np.percentile(s,99), np.sum(peak*peak), np.sum(peak*peak*corridor)]
    ratios=[]
    for _ in range(256):
        var=np.array(effective_area, copy=True)
        for incl in chunks:
            var[incl] = effective_area[rng.permutation(incl)]
        ratios.append(np.array(metrics(tally/var))/np.array(metrics(base_peak)))
    rows=[]
    for k, incl in zip(unique,chunks,strict=True):
        if len(incl)<8:
            continue
        rho_lr = spearmanr(packed_size[incl], strength_luminosity[incl]).statistic
        rho_bw = spearmanr(packed_size[incl], tally[incl]).statistic
        rows.append({'branch':str(k[0]),'model_radius_bin_hR':int(k[1]), 'model_log_age_bin':int(k[2]),
                     'in_arm_corridor':bool(k[3]),'n':len(incl), 'spearman_size_Lr':rho_lr, 'spearman_size_F814W':rho_bw})
    byrole = {
        str(role): {'counts_in_conditioned_groups_ge8':sum(x['n'] for x in rows if x['branch']==role),
                    'spearman_size_Lr':float(spearmanr(packed_size[roles==role],strength_luminosity[roles==role]).statistic),
                    'spearman_size_F814W':float(spearmanr(packed_size[roles==role],tally[roles==role]).statistic),
                    'within_group_rho_Lr_q10_q50_q90':np.quantile([x['spearman_size_Lr'] for x in rows if x['branch']==role],[.1,.5,.9]).tolist(),
                    'within_group_rho_F814W_q10_q50_q90':np.quantile([x['spearman_size_F814W'] for x in rows if x['branch']==role],[.1,.5,.9]).tolist()}
        for role in np.unique(roles)
    }
    return {'by_role':byrole,'groups':rows,
            'isolated_peak_permutation_relative_to_exact_q10_q50_q90':dict(zip(
               ('sum_top10','sum_top50','q99','sum_squared','sum_squared_arm'),np.quantile(ratios,[.1,.5,.9],axis=0).T.tolist(),strict=True))}


meta = json.loads((data/'inputs.json').read_bytes())
expected = dict((name, checksum) for checksum, name in
                (line.split(maxsplit=1) for line in (exp/'EXP-0094/manifest.sha256').read_text().splitlines()))
assert digest(data/'inputs.json') == expected['inputs.json']
lut = checked_buffer(data, meta['compiledLut'])
roles = json.loads(role_json.read_bytes())
audit = json.loads((exp/'EXP-0072/results.json').read_bytes())
assert meta['compiledLut']['sha256'] == audit['lutSha256']
camera = np.array(meta['cameraMatrix']).reshape(3, 3)[:2]
arcsec_hr = meta['cameraScalePx'] * meta['scenePixelArcsec']
pc_arcsec = 1000*KPC_PER_ARCSEC
pc_hr = pc_arcsec*arcsec_hr
pc_pix = pc_arcsec*PIX
fwhm_sigma = np.sqrt(8*np.log(2))
beam = np.hypot(PSF/fwhm_sigma/PIX,np.sqrt(.09))
raster_key = 'macroYoungCluster'
# Archived 2D radial emission path at unit chord with warp/granulation/taper/fade off.
profile_exp_coeff = np.array([1.1,.36]); profile_peak_weights=np.array([.62*2.2,.38*.65])
profile_integrals = profile_peak_weights/(2*profile_exp_coeff)
profile_flux_weights = profile_integrals/profile_integrals.sum()
profile_half_light_axis_units = brentq(lambda t:sum(profile_flux_weights*np.exp(-profile_exp_coeff*t*t))-.5,0,5)
profile_fwhm_axis_units = 2*brentq(lambda t:sum(profile_peak_weights*np.exp(-profile_exp_coeff*t*t))-.5*profile_peak_weights.sum(),0,5)

report = {'meta_sha256': digest(data/'inputs.json'), 'roles_sha256': digest(role_json),
          'pc_per_model_hR': pc_hr, 'match_psf_arcsec': PSF,
          'archived_cluster_radial_basis_before_taper_granulation_and_fade': {
              'unmatched_profile_integral_relative_to_unit_gaussian':profile_integrals.sum(),
              'normalised_component_flux_weights':profile_flux_weights.tolist(),
              'central_intensity_relative_to_unit_gaussian':profile_peak_weights.sum(),
              'half_light_in_packed_projected_axis_units': profile_half_light_axis_units,
              'fwhm_in_packed_projected_axis_units': profile_fwhm_axis_units,
          }, 'per_seed': {}}
for c in audit['cases']:
    if c['variant']!='baseline':
        continue
    seed = str(c['seed'])
    md = meta['seeds'][seed]
    assert md['stats']['dynamicPrimCount']==0
    assert md['paths']['roots']['sha256']==c['macro']['sha256']==roles[seed]['sha256']
    roots = checked_buffer(data, md['paths']['roots']).reshape(-1,meta['stride'])
    names, flags, point = label(roots, 'roots', meta)
    cont, neb = band(roots, flags, lut)
    chosen = names == raster_key
    assert not point[chosen].any()
    scene_root_e = cont.sum()+neb.sum()
    basemodel = checked_buffer(data,md['paths']['base']).reshape(-1,meta['stride'])
    _, fx, _ = label(basemodel, 'base', meta)
    scene_base_e = sum(f.sum() for f in band(basemodel,fx,lut))
    r = roots[chosen]
    f, g = cont[chosen],neb[chosen]
    w = f+g
    spec = c['macro']['groups'][raster_key]
    np.testing.assert_allclose([f.sum(),g.sum()],[spec['continuumF814W'],spec['nebularF814W']],rtol=2e-6)
    lr = np.logaddexp(0,r[:,12].astype(float))
    np.testing.assert_allclose(lr.sum(), spec['lrAmp'], rtol=2e-6)
    age = r.view('<u4')[:,13].copy().view('<f2').reshape(-1,2)[:,0].astype(float)
    case_roles=np.array([roles[seed]['roles'][str(n)] for n in r.view('<u4')[:,15]])
    pos = r[:,:3].astype(float) @ camera.T * arcsec_hr
    pos[:,1] /= np.cos(np.deg2rad(meta['camera']['inclDeg']))
    profile = repo / 'datasets/splat_realism_bench/iteration16_takeover/synthetic_m51_profiles' / f'analysis-{seed}' / 'continuum_tracks.npz'
    with np.load(profile) as a:
        rad=a['radius_arcsec'];theta=a['arm_angle_rad'];lines=np.stack((rad*np.cos(theta),rad*np.sin(theta)),axis=-1)
    d,i=zip(*(exact_distances(pos,line) for line in lines),strict=True)
    arm=np.argmin(d,axis=0);sep=np.choose(arm,d)
    # Use the established EXP-0099 rounded-radius geometric support.
    radius = rad[np.rint(np.choose(arm,i)).astype(int)]
    radial=(radius>=65)&(radius<125)
    corridor = radial & (sep<=6)
    side=radial&(sep>=12)&(sep<=20)
    rot = camera @ Rotation.from_quat(r[:,8:12]).as_matrix()
    scale_pc = r[:,4:7].astype(float)*pc_hr
    projected_variance=(rot*scale_pc[:,None,:]**2) @ np.swapaxes(rot,1,2)
    shape = np.linalg.det(projected_variance)**.25
    footprint = np.maximum(r[:,4:7].astype(float),.008)*pc_hr
    clamped_variance=(rot*footprint[:,None,:]**2) @ np.swapaxes(rot,1,2)
    resolution = clamped_variance + np.eye(2)*(beam*pc_pix)**2
    matched_eq_fwhm_arcsec = np.linalg.det(resolution)**.25*fwhm_sigma/pc_arcsec
    # Pointwise Gaussian sensitivity at the original projected centre. Keep flux fixed.
    # Compact and diffuse terms carry identical SSP/line fractions in this scenario.
    compact_r50 = 3
    age_cov = resolution - clamped_variance
    compact_var = age_cov + np.eye(2) * (compact_r50/np.sqrt(2*np.log(2)))**2
    def relative_peak(core_fraction, add_pc):
        broad = resolution + np.eye(2)*add_pc**2
        return np.sqrt(np.linalg.det(resolution))*(core_fraction/np.sqrt(np.linalg.det(compact_var)) + (1-core_fraction)/np.sqrt(np.linalg.det(broad)))
    def normalized_king_peak(extra_axis_pc):
        broad_king = np.stack([clamped_variance/(2*p) + age_cov + np.eye(2)*extra_axis_pc**2 for p in profile_exp_coeff])
        return np.sum(profile_flux_weights[:,None]/np.sqrt(np.linalg.det(broad_king)),axis=0)
    def relative_king_peak(core_fraction, add_pc):
        split = core_fraction/np.sqrt(np.linalg.det(compact_var)) + (1-core_fraction)*normalized_king_peak(add_pc)
        return split/normalized_king_peak(0)
    values = {
        'model_age_myr': 10**(age-6), 'packed_axis_sigma_pc': scale_pc[:,0],
        'packed_projected_gaussian_equivalent_half_light_pc': np.sqrt(2*np.log(2))*shape,
        'packed_projected_analytic_king_basis_half_light_pc': profile_half_light_axis_units*shape,
        'matched_exp0094_gaussian_fwhm_arcsec':matched_eq_fwhm_arcsec,
        'apparent_model_pretransfer_ab': 22.5-2.5*np.log10(w),
        'flux_density_relative_peak_all_compact_3pc_rhalf': relative_peak(1.0,0),
    }
    extras = {f'compact_{c:.2f}_added_axis_sigma_pc_{k}':weighted_quantile(relative_peak(c,k),w)
              for c in (0,.15,.30) for k in (20,30,45)}
    report['per_seed'][seed] = {
        'macro_sha256':c['macro']['sha256'], 'track_sha256':digest(profile),
        'stellar_root_lr_1e6_solar':lr.sum(),'anchor_lr_1e6_solar_exact_source':roles[seed]['anchorLum'],
        'packed_root_minus_anchor_fraction':(lr.sum()-roles[seed]['anchorLum'])/lr.sum(),
        'macro_young_stellar_lr_fraction':lr.sum()/c['totalLrModel'],
        'young_fraction_of_f814w_macro_plus_camera_base':w.sum()/(scene_root_e+scene_base_e),
        'macro_young_nebular_f814w_fraction':g.sum()/w.sum(),
        'fneb_nonzero_count': int(np.count_nonzero(r[:,7])),
        'axis_scale_below_proxy_floor_count': int(np.count_nonzero(r[:,4] < .008)),
        'full_scene':summarize(w>0,values,w), 'arm':summarize(corridor,values,w), 'side':summarize(side,values,w),
        'by_age_all':{f'[{low},{high})':summarize((age>=low)&(age<high),values,w)
                      for low,high in ((0,6.75),(6.75,7),(7,7.5),(7.5,8))},
        'by_generator_role_all':{n:summarize(case_roles==n,values,w) for n in np.unique(case_roles)},
        'by_generator_role_arm':{n:summarize(corridor & (case_roles==n),values,w) for n in np.unique(case_roles)},
        'analytic_peak_ratio_mixture_phase_space_flux_quantiles':extras,
        'analytic_peak_ratio_mixture_king_basis_flux_quantiles':{
            f'compact_{c:.2f}_added_axis_sigma_pc_{k}':weighted_quantile(relative_king_peak(c,k),w)
              for c in (0,.15,.30,1) for k in (0,20,30,45)
        },
        'size_luminosity_conditional_rank_and_area_permutation':same_environment_sensitivity(seed,case_roles,r[:,:3],age,r[:,4],lr,w,resolution,corridor),
    }
print(json.dumps(report,indent=2,allow_nan=False))
