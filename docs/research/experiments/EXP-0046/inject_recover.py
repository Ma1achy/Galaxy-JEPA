"""Bounded Field D line-proxy injection sensitivity. Never writes the input directory."""
import argparse
import csv
import json
from hashlib import sha256
from pathlib import Path

from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS
import numpy as np
from scipy import ndimage, signal
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

CENTRE = SkyCoord(13.654650, -37.681180, unit='deg', frame='fk5', equinox='J2000')
SCALE = .2
NSIG = (3.0, 5.0, 8.0)
WIDTHS = (0., .8, 2.0)
FLUXES = (3e-18, 1e-17, 3e-17, 1e-16, 3e-16)
PAIR_SEPS = (.5, .8, 1.2, 2.0, 3.0)
UNIT = 1e-20
SAMPLE_SEED = 460044
N_SINGLE = 32
N_PAIR = 16
EXTRACT_GUARD = 3.0
INJECT_GUARD = 6.2


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def gaussian_kernel(sigma_px, half_width):
    xy = np.arange(-half_width, half_width+1)
    h = np.exp(-.5*(xy/sigma_px)**2)
    return np.outer(h,h) / h.sum()**2


def kernels():
    size = 14
    foreground = gaussian_kernel(1.25, size)
    background = gaussian_kernel(.9/SCALE, size)
    return foreground, foreground-background


def extent_distance(valid):
    return ndimage.distance_transform_edt(np.pad(valid,1))[1:-1,1:-1]*SCALE - .5*SCALE


def best_peaks(score, valid, min_score, min_sep):
    mask = valid & (score >= min_score)
    regions, _ = ndimage.label(mask)
    areas = np.bincount(regions.ravel())
    groups = np.flatnonzero(areas[1:] >= 10) + 1
    if not len(groups):
        empty = np.empty((0, 2))
        return {'one_per_island': empty, 'separated_maxima': empty}
    one = np.array(ndimage.maximum_position(score, regions, groups))
    local = mask & (ndimage.maximum_filter(score, size=3, mode='constant', cval=-np.inf) == score)
    separately = []
    bounding = ndimage.find_objects(regions)
    min_d2 = (min_sep/SCALE)**2
    for group in groups:
        ry, rx = bounding[group-1]
        island = regions[ry,rx] == group
        candidates = np.argwhere(local[ry,rx] & island)
        if not len(candidates):
            continue
        strengths = score[ry,rx][tuple(candidates.T)]
        kept = []
        for pixel in candidates[np.argsort(-strengths, kind='stable')]:
            if all(np.sum((pixel-previous)**2) >= min_d2 for previous in kept):
                kept.append(pixel)
        kept = np.array(kept)
        pixels = np.argwhere(island)
        _, assigned = cKDTree(kept).query(pixels)
        keep = np.bincount(assigned, minlength=len(kept)) >= 10
        separately.extend((kept[keep] + [ry.start,rx.start]).tolist())
    return {'one_per_island': one, 'separated_maxima': np.array(separately).reshape(-1,2)}


def spacing(peaks, clear, beam):
    n = len(peaks)
    out = {'n': n, 'median_nn_arcsec': None, 'n_clear_and_above_two_fwhm': 0,
           'median_clear_and_above_two_fwhm_arcsec': None}
    if n < 2:
        return out
    nn = cKDTree(peaks).query(peaks,k=2)[0][:,1]*SCALE
    uncensored = (nn < clear[tuple(peaks.astype(int).T)] - EXTRACT_GUARD) & (nn >= 2*beam)
    out['median_nn_arcsec'] = float(np.median(nn))
    out['n_clear_and_above_two_fwhm'] = int(uncensored.sum())
    if uncensored.any():
        out['median_clear_and_above_two_fwhm_arcsec'] = float(np.median(nn[uncensored]))
    return out


def get_catalogue(p, wcs, valid):
    text = [l for l in p.read_text().splitlines() if l.strip() and not l.startswith('#')]
    good = []
    for row in csv.DictReader([text[0],*text[3:]],delimiter='\t'):
        if row['Type'].strip() != 'HII':
            continue
        try:
            ha_error = float(row['e_Halpha'])
            sii_error = np.hypot(float(row['e_SII6716']),float(row['e_SII6731']))
            if not (ha_error > 0 and sii_error > 0):
                continue
            ha = float(row['Halpha']) / ha_error
            sii = (float(row['SII6716']) + float(row['SII6731'])) / sii_error
        except (ValueError, ZeroDivisionError):
            continue
        if not (ha >= 5 and sii >= 5):
            continue
        sky = SkyCoord(float(row['_RAJ2000']), float(row['_DEJ2000']), unit='deg', frame='fk5', equinox='J2000')
        assert sky.separation(CENTRE).arcsec <= 25.01
        x,y = wcs.world_to_pixel(sky)
        ix,iy = np.rint([x,y]).astype(int)
        if 0 <= ix < valid.shape[1] and 0 <= iy < valid.shape[0] and valid[iy,ix]:
            good.append([y,x])
    return np.array(good).reshape(-1,2)


def nearest_match(one, other, within_arcsec):
    if not len(one) or not len(other):
        return []
    distance = np.linalg.norm(np.asarray(one)[:,None,:]-np.asarray(other)[None,:,:],axis=2)*SCALE
    # High cost for infeasible edges prioritises the number of feasible matches.
    cost = np.where(distance <= within_arcsec, distance, 1e3)
    a,b = linear_sum_assignment(cost)
    return [(int(i),int(j)) for i,j in zip(a,b,strict=True) if cost[i,j] < 1e3]


def deposited(shape, specs, fwhm_instrument):
    data = np.zeros(shape)
    for centre, flux, width in specs:
        sigma = np.hypot(np.hypot(width, fwhm_instrument)/np.sqrt(8*np.log(2)), SCALE/np.sqrt(12))/SCALE
        reach = int(np.ceil(4.5*sigma))
        b = np.rint(centre).astype(int)
        yy = np.arange(b[0]-reach,b[0]+reach+1)
        xx = np.arange(b[1]-reach,b[1]+reach+1)
        assert yy[0]>=0 and xx[0]>=0 and yy[-1]<shape[0] and xx[-1]<shape[1]
        Y,X = yy[:,None]-centre[0], xx[None,:]-centre[1]
        kernel = np.exp(-.5*(X**2+Y**2)/sigma**2)
        data[np.ix_(yy,xx)] += kernel * (flux/UNIT/kernel.sum())
    return data


def forced_aperture_signal(image, changed, centre):
    y,x = np.ogrid[:image.shape[0],:image.shape[1]]
    radial = np.hypot(y-centre[0], x-centre[1])*SCALE
    a = radial <= 1.
    b = (radial >= 1.5) & (radial <= 2.5)
    change_in_background = np.median(image[b]+changed[b]) - np.median(image[b])
    return (changed[a].sum() - a.sum()*change_in_background) * UNIT


def summary(items):
    if not items:
        return None
    return list(map(float,np.quantile(items,[.1,.5,.9])))


def injections(image, control, find, spots, psf, mode):
    result = []
    cases = [(width,flux,None) for width in WIDTHS for flux in FLUXES] if mode=='single' else [
        (width,flux,sep) for width,flux in ((0.,3e-17),(2.,3e-17),(0.,1e-16),(2.,3e-16)) for sep in PAIR_SEPS]
    if mode=='psf_bracket':
        cases = [(width,flux,None) for width in (0.,2.) for flux in (1e-17,1e-16)]
    for width,flux,sep in cases:
        half_sep = (sep/2) if sep else 0
        tolerance = max(.40,.45*np.hypot(psf,width))
        for index, (strata, pos) in enumerate(spots.items()):
            rng = np.random.default_rng(SAMPLE_SEED + index + ((mode == 'pair') * 1_000))
            if mode == 'pair':
                pos = pos[:N_PAIR]
            elif mode == 'psf_bracket':
                pos = pos[:N_PAIR]
            entries = []
            for anchor in pos:
                phase = rng.uniform(0,2*np.pi)
                direction = np.array([np.cos(phase),np.sin(phase)])
                # Same independent subpixel translations across paired extraction methods.
                pivot = anchor + rng.uniform(-.45,.45,2)
                source = [pivot] if sep is None else [pivot + s*half_sep/SCALE*direction for s in (-1, 1)]
                injected = deposited(image.shape,[(loc,flux,width) for loc in source],psf)
                np.testing.assert_allclose(injected.sum(),len(source)*flux/UNIT,rtol=2e-14)
                peaks = find(image + injected)
                source = np.array(source)
                entries.append({
                    'centre_yx': pivot.tolist(),
                    'measured_fixed_ap_flux_fraction': forced_aperture_signal(image,injected,pivot)/flux if sep is None else None,
                    'outcomes': [
                        (method, threshold,
                         nearest_match(source, control[(method,threshold)], tolerance),
                         nearest_match(source, peaks[(method,threshold)], tolerance),
                         peaks[(method,threshold)])
                        for method,threshold in control
                    ]})
            for method, threshold in control:
                empty_truth = 0
                recovered = 0
                confused = 0
                recovered_sep = []
                deltas = []
                for e in entries:
                    _,_,before,after,peaks = next(o for o in e['outcomes'] if o[:2] == (method,threshold))
                    deltas.append(len(peaks)-len(control[(method,threshold)]))
                    if before:
                        confused += 1
                    else:
                        empty_truth += 1
                        if len(after)==(2 if sep is not None else 1):
                            recovered += 1
                            if sep is not None:
                                i,j = [p[1] for p in after]
                                recovered_sep.append(np.linalg.norm(peaks[i]-peaks[j])*SCALE)
                result.append({
                    'extractor': method, 'threshold_sigma_star': threshold,
                    'psf_fwhm_arcsec': psf, 'width_fwhm_arcsec': width, 'flux_per_source_erg_s_cm2': flux,
                    'injected_pair_separation_arcsec': sep, 'environment': strata, 'n_trials': len(entries),
                    'preexisting_detection_overlap': confused,
                    'n_baseline_clear': empty_truth, 'n_recovered_all_given_clear': recovered,
                    'recovery_fraction_given_clear': recovered/empty_truth if empty_truth else None,
                    'catalogue_peak_count_delta_q10_q50_q90': summary(deltas),
                    'recovered_separations_q10_q50_q90_arcsec': summary(recovered_sep),
                    'aperture_differential_flux_fraction_q10_q50_q90':
                         summary([e['measured_fixed_ap_flux_fraction'] for e in entries]) if sep is None else None,
                })
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('approved_halpha_dir', type=Path)
    args = parser.parse_args()
    p = args.approved_halpha_dir/'field_d_ha_proxy.fits'
    metadata_path = args.approved_halpha_dir/'proxy_provenance.json'
    cat = args.approved_halpha_dir/'field_d_25arcsec.tsv'
    files = (p, metadata_path,cat)
    before = {f.name:digest(f) for f in files}
    provenance = json.loads(metadata_path.read_text())
    assert before[p.name] == provenance['output_fits_sha256']
    with fits.open(p,mode='readonly',checksum=True) as hdu:
        sky = WCS(hdu['H_ALPHA_PROXY'].header)
        nx,ny = sky.pixel_shape
        box = sky.pixel_to_world([-.5,nx-.5,nx-.5,-.5],[-.5,-.5,ny-.5,ny-.5])
        max_corner = max(box.separation(CENTRE).arcsec)
        assert max_corner < 25.0
        image = hdu['H_ALPHA_PROXY'].data.astype(float)
        valid = hdu['VALID'].data.astype(bool)
        variance = hdu['DIAG_VAR'].data.astype(float)
    valid &= np.isfinite(image) & np.isfinite(variance) & (variance > 0)
    clear = extent_distance(valid)
    extraction_mask = clear >= EXTRACT_GUARD
    injection_mask = clear >= INJECT_GUARD
    small, highpass = kernels()
    observed = np.where(valid,image,0.0)
    assumed_variance = signal.fftconvolve(np.where(valid,variance,0),highpass**2,mode='same')
    sigma0 = np.sqrt(np.maximum(assumed_variance,1e-7))
    residual0 = signal.fftconvolve(observed,highpass,mode='same')
    raw = residual0 / sigma0
    neg = raw[extraction_mask & (raw < 0)]
    sigma_star = float(np.median(-neg) / .674489750196)
    # Preserve background, variance and calibration from the original image.
    smoothed = signal.fftconvolve(observed, small, mode='same')
    surface = np.quantile(smoothed[injection_mask],[1/3,2/3])
    rng = np.random.default_rng(SAMPLE_SEED)
    spots = {}
    for strata in ('low_Halpha','high_Halpha'):
        zone = smoothed < surface[0] if strata=='low_Halpha' else smoothed > surface[1]
        candidates = np.argwhere(zone & injection_mask)
        spots[strata] = candidates[rng.choice(len(candidates),N_SINGLE,replace=False)]
    selected_catalogue = get_catalogue(cat,sky,extraction_mask)

    def make_detector(psf):
        effective = np.sqrt(psf**2 + 8*np.log(2)*((1.25*SCALE)**2+SCALE**2/12))
        def find(img):
            score = signal.fftconvolve(img,highpass,mode='same') / (sigma0*sigma_star)
            return {(k,t):v for t in NSIG for k,v in best_peaks(score,extraction_mask,t,effective).items()}
        return effective, find

    bracket = provenance['qc_parent_geometric_fwhm_arcsec_min_q25_median_q75_max']
    nominal = bracket[2]
    beam, detector = make_detector(nominal)
    baseline = detector(observed)
    for k,v in detector(observed + np.zeros_like(observed)).items():
        np.testing.assert_array_equal(v,baseline[k])
    base_report = []
    for (method,threshold), peaks in baseline.items():
        distances = (cKDTree(peaks).query(selected_catalogue)[0]*SCALE).tolist() if len(peaks) else []
        bright_peaks = smoothed[tuple(peaks.astype(int).T)] if len(peaks) else np.array([])
        base_report.append({
            'method':method, 'threshold_sigma_star':threshold,
            'catalogue_to_closest_extracted_peak_arcsec': distances,
            'number_of_peaks_in_upper_background_tertile': int(np.count_nonzero(bright_peaks > surface[1])),
            'catalogue_hii_peaks_in_identical_guarded_pocket':len(selected_catalogue),
            'one_to_one_near_catalogue_points':len(nearest_match(peaks,selected_catalogue,0.7)),
            **spacing(peaks,clear,beam)
        })
    singles = injections(observed,baseline,detector,spots,nominal,'single')
    pairs = injections(observed,baseline,detector,spots,nominal,'pair')
    sensitivity = []
    for psf in (bracket[0],bracket[-1]):
        _, detector = make_detector(psf)
        sensitivity.extend(injections(observed,detector(observed),detector,spots,psf,'psf_bracket'))
    assert before == {f.name:digest(f) for f in files}
    out = {
        'input_hashes_before_after_equal':before,
        'maximum_map_corner_arcsec':float(max_corner),
        'crop_shape':list(image.shape),
        'measured_parent_continuum_plane_angstrom':provenance['qc_parent_plane_angstrom'],
        'measured_continuum_fwhm_bracket_arcsec':bracket,
        'applied_nominal_detection_beam_eff_arcsec':beam,
        'n_unique_source_insertions': {'nominal_single_cutouts': len(WIDTHS)*len(FLUXES)*2*N_SINGLE,
                                      'nominal_pair_cutouts': 4*len(PAIR_SEPS)*2*N_PAIR,
                                      'additional_psf_bracket_cutouts': 2*4*2*N_PAIR},
        'extraction_guard_arcsec':EXTRACT_GUARD,
        'injection_guard_arcsec':INJECT_GUARD,
        'internal_negative_side_noise_scale_over_diagonal_filtered_variance':sigma_star,
        'injection_strata_tertile_bounds_1e_minus_20_erg_s_cm2_per_spaxel':surface.tolist(),
        'baseline':base_report,
        'single_injections':singles,
        'pair_injections':pairs,
        'psf_extreme_sensitivity':sensitivity,
    }
    print(json.dumps(out,indent=2))


if __name__ == '__main__':
    main()
