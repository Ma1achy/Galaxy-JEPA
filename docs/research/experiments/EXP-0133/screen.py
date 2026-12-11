"""Screen relative line-contrast troughs on already approved M51 continuum tracks."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS
import numpy as np
from scipy.ndimage import binary_erosion, gaussian_filter, map_coordinates

TRACK_HASH = 'e2eb54f85bef9e542621f5ee47dbd5a355b0d79ef245b852bf14ae259a95b367'


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def arm_cells(track, along_pc, row_values, row_ok, x_pixels, y_pixels, wcs, shift):
    records = []
    edges = np.r_[0, (along_pc[:-1] + along_pc[1:]) / 2, along_pc[-1]]
    cell_starts = np.arange(shift, along_pc[-1] - 250 + 1e-8, 250)
    for start in cell_starts:
        overlap = np.maximum(0., np.minimum(edges[1:], start + 250) - np.maximum(edges[:-1], start))
        pick = overlap > 0
        if not np.any(pick) or not np.all(row_ok[pick]):
            continue
        middle = start + 125
        centre = wcs.pixel_to_world(np.interp(middle, along_pc, x_pixels), np.interp(middle, along_pc, y_pixels))
        assert np.isclose(overlap.sum(), 250.)
        records.append({
            'centre_icrs_deg': [float(centre.ra.deg), float(centre.dec.deg)],
            'start_pc': float(start),
            'radius_arcsec_range': [float(v) for v in track[pick][[0, -1]]],
            'n_rows': int(pick.sum()),
            'contrast_by_sensitivity': np.average(row_values[:, :, pick], axis=2, weights=overlap[pick]).T.tolist(),
        })
    return records


def classify(records):
    if not records:
        return None
    contrast = np.asarray([r['contrast_by_sensitivity'] for r in records])
    continuum = np.all(contrast[:, :, 0] > 0, axis=1)
    line = contrast[:, :, 1]
    nonpositive = continuum & np.all(line <= 0, axis=1)
    unstable = continuum & np.any(line > 0, axis=1) & np.any(line <= 0, axis=1)
    positive = continuum & np.all(line > 0, axis=1)
    lower = np.zeros(len(continuum), dtype=bool)
    if np.any(continuum):
        threshold = np.quantile(line[continuum], .20, axis=0)
        lower = continuum & np.all(line <= threshold, axis=1)
    for i, row in enumerate(records):
        row.update(continuum_positive=bool(continuum[i]),
                   consistently_nonpositive_line=bool(nonpositive[i]),
                   consistently_lower_quintile_line=bool(lower[i]))
    grid = np.asarray([r['start_pc'] for r in records])
    linked_weak = nonpositive & np.r_[False, np.diff(grid) == 250] & np.r_[False, nonpositive[:-1]]
    return {'n_cells': len(records), 'continuum_positive': int(continuum.sum()),
            'line_nonpositive': int(nonpositive.sum()), 'line_positive': int(positive.sum()),
            'line_sign_sensitive': int(unstable.sum()), 'line_low_quintile': int(lower.sum()),
            'n_nonpositive_runs': int(nonpositive.sum() - linked_weak.sum()),
            'cells': records}


def measure(paths):
    meta = json.loads(paths.provenance.read_text())
    assert digest(paths.fits) == meta['common_artifact_sha256']
    assert digest(paths.tracks) == TRACK_HASH
    with fits.open(paths.fits, checksum=True) as hdus:
        continuum = hdus['I'].data.astype(float)
        line = hdus['HA_SUB'].data.astype(float)
        valid = hdus['ANALYSIS_ANNULUS'].data.astype(bool)
        wcs = WCS(hdus['I'].header)
    with np.load(paths.tracks) as cached:
        radii = cached['radius_arcsec'].copy()
        tracks = cached['arm_angle_rad'].copy()
    assert np.all(np.isfinite(continuum[valid])) and np.all(np.isfinite(line[valid]))
    radius = (radii >= 65) & (radii <= 152)
    scale = meta['geometry']['native_pixel_arcsec']
    pc_per_arcsec = meta['distance_mpc'] * 1e6 * np.pi / (180 * 3600)
    xc, yc = wcs.world_to_pixel(SkyCoord(202.469575, 47.195258, unit='deg'))
    pa = np.radians(meta['geometry']['pa_deg'])
    inc = np.radians(meta['geometry']['inclination_deg'])
    cross = np.arange(-24, 24.01, .5)
    cx = radii * np.cos(tracks)
    cy = radii * np.sin(tracks)
    dx = np.gradient(cx, radii, axis=1)
    dy = np.gradient(cy, radii, axis=1)
    norm = np.hypot(dx, dy)
    xx = cx[:, :, None] - dy[:, :, None] * cross / norm[:, :, None]
    yy = cy[:, :, None] + dx[:, :, None] * cross / norm[:, :, None]
    px = xc - (xx * np.sin(pa) - yy * np.cos(pa) * np.cos(inc)) / scale
    py = yc + (xx * np.cos(pa) + yy * np.sin(pa) * np.cos(inc)) / scale
    # Four sigma of the broadest added convolution, plus bilinear interpolation.
    largest_kernel_sigma = np.sqrt(3.0**2 - 1.4**2) / (2.35482 * scale)
    edge = int(np.ceil(4 * largest_kernel_sigma)) + 2
    grid = np.arange(-edge, edge + 1)
    support = binary_erosion(valid, structure=np.hypot(grid[:, None], grid) <= edge)
    eligible = map_coordinates(support.astype(float), [py, px], order=0, mode='constant') > 0
    use = np.all(eligible, axis=2)[:, radius]
    settings = []
    rows = []
    for fwhm, native_line in [(2.05, 1.6), (2.5, 1.4), (2.5, 2.0), (3.0, 1.6)]:
        samples = []
        for image, native in [(continuum, 1.553), (line, native_line)]:
            sig = np.sqrt(fwhm**2 - native**2) / (2.35482 * scale)
            filtered = gaussian_filter(image, sig)
            samples.append(map_coordinates(filtered, [py, px], order=1, mode='constant', cval=np.nan))
        profile = np.stack(samples)[:, :, radius]
        for core, inner, outer in [(8, 12, 20), (11, 16, 24)]:
            a = np.abs(cross)
            settings.append({'common_fwhm_arcsec': fwhm, 'assumed_line_fwhm_arcsec': native_line,
                             'core_half_width_arcsec': core, 'side_abs_ranges_arcsec': [inner, outer]})
            rows.append(profile[:, :, :, a <= core].mean(axis=3)
                        - profile[:, :, :, (a >= inner) & (a <= outer)].mean(axis=3))
    rows = np.asarray(rows)
    result = {'fits_sha256': digest(paths.fits), 'tracks_sha256': digest(paths.tracks),
              'provenance_sha256': digest(paths.provenance), 'radial_window_arcsec': [65, 152],
              'astrometry': 'EXP-0065 disk coordinates, same fixed I-band tracks',
              'edge_erosion_pix': edge, 'pc_per_arcsec': pc_per_arcsec, 'cell_length_pc': 250,
              'contrast_units': 'native per-band DN/pix/s, core minus flank; bands not numerically differenced',
              'settings': settings, 'arms': {}}
    for arm in range(tracks.shape[0]):
        distance_steps = pc_per_arcsec * np.hypot(np.diff(cx[arm, radius]), np.diff(cy[arm, radius]))
        along = np.r_[0, np.cumsum(distance_steps)]
        result['arms'][arm] = {
            'track_length_pc': float(along[-1]), 'source_annulus_covered_rows': int(use[arm].sum()),
            'maximum_track_step_pc': float(distance_steps.max()),
            'cases': {str(o): classify(arm_cells(radii[radius], along, rows[:, :, arm], use[arm],
                                                px[arm, radius, 48], py[arm, radius, 48], wcs, o))
                      for o in [0, 125]},
        }
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('fits', type=Path)
    p.add_argument('tracks', type=Path)
    p.add_argument('provenance', type=Path)
    print(json.dumps(measure(p.parse_args()), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
