"""Metadata-only PAWS footprint screen and bounded M51 comparison proposal."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.io.fits import Header
from astropy.wcs import WCS
import numpy as np


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def all_angles(c, vertices):
    frame = c.skyoffset_frame()
    sky = SkyCoord(lon=vertices[:, 0], lat=vertices[:, 1], frame=frame, unit='arcsec')
    return sky.icrs


def print_rows(a):
    previous_path = a.worktree / 'docs/research/experiments/EXP-0060/m51_candidate_manifest.json'
    previous = json.loads(previous_path.read_text())
    screen_json = json.loads(a.screen.read_text())
    center = SkyCoord(*previous['centre_icrs_deg'], unit='deg')
    arm = screen_json['arms']['1']['cases']['125']['cells']
    wanted = [4625., 4875., 5125.]
    anchors = [next(row for row in arm if row['start_pc'] == start) for start in wanted]
    assert anchors[1]['consistently_nonpositive_line'] and all(x['continuum_positive'] for x in anchors)
    assert all(min(s[1] for s in row['contrast_by_sensitivity']) > 0 for row in anchors[::2])
    pivot = SkyCoord(*anchors[1]['centre_icrs_deg'], unit='deg')

    # Metadata quoted from IRAM's GILDAS tutorial for the named PAWS cube and moment map.
    phase = SkyCoord('13:29:52.532', '+47:11:41.98', unit=('hourangle', 'deg'), frame='fk5').icrs
    published_layout = WCS(naxis=2)
    published_layout.wcs.crpix = [468., 301.]
    published_layout.wcs.crval = [phase.ra.deg, phase.dec.deg]
    published_layout.wcs.cdelt = [-.3 / 3600, .3 / 3600]
    published_layout.wcs.ctype = ['RA---TAN','DEC--TAN']
    nx, ny = 935, 601
    native = {}
    if a.native is not None:
        probe = json.loads((a.native / 'native_probe.json').read_text())
        vectors = {}
        for product in ('moment','cube'):
            raw = a.native / f'{product}.header'
            assert digest(raw) == probe[product]['clean_header_sha256']
            header = Header.fromstring(raw.read_text('ascii'))
            assert [header['NAXIS1'],header['NAXIS2']] == [nx,ny]
            assert (header['CTYPE1'],header['CTYPE2']) == ('RA---ARC','DEC--ARC')
            grid = WCS(header,naxis=2)
            native[product] = probe[product]
            vectors[product] = grid
        native_grid = vectors['moment']
        assert native_grid.wcs.compare(vectors['cube'].wcs, tolerance=1e-10)
    else:
        native_grid = published_layout
    corners_px = np.array([[-.5, -.5], [-.5, ny-.5], [nx-.5, ny-.5], [nx-.5, -.5]])
    corners = native_grid.pixel_to_world(*corners_px.T).icrs
    exact_corners_max = float(center.separation(corners).arcsec.max())
    # Bound the full published grid by triangle inequality and add a metadata margin.
    nominal_radius = np.hypot(nx * .3 / 2, ny * .3 / 2)
    published_cap = float(nominal_radius + phase.separation(center).arcsec + 3.)
    assert exact_corners_max < published_cap < previous['full_sings_envelope_radius_arcsec']

    split_margin = {}
    for filename, old in previous['split_checks'].items():
        path = a.worktree / 'datasets/splat_realism_bench' / filename
        current_sha = digest(path)
        assert current_sha == old['sha256'], 'Frozen manifest differs from admitted M51 check'
        j = json.loads(path.read_text())
        entries = j.get('entries', []) + j.get('extended_cutouts', []) + j.get('roman_first_images', [])
        aliases = lambda e: re.sub('[^a-z0-9]','',str(e.get('object_id') or e.get('target') or '').lower())
        rows = [r for r in entries if any(re.search(p, aliases(r)) for p in previous['alias_regex'])]
        positive = sum(r.get("split") == 'DEV' for r in rows)
        protected_alias = sum(r.get("split") == 'HOLDOUT' for r in rows)
        assert positive == old['positive_dev_object_or_alias_rows'] > 0
        assert protected_alias == 0
        protected = [r for r in entries if r.get("split") == 'HOLDOUT']
        metadata_center = SkyCoord([r['ra'] for r in protected], [r['dec'] for r in protected], unit='deg')
        half_diagonal = np.array([r['fov_deg'] * 3600 / np.sqrt(2) for r in protected])
        margin = float(np.min(center.separation(metadata_center).arcsec - half_diagonal - published_cap))
        assert margin > previous['protected_minimum_required_margin_arcsec']
        split_margin[filename] = {'sha256': current_sha, 'positive_dev_rows': positive,
                                  'protected_alias_matches': protected_alias,
                                  'min_separation_of_bounding_footprints_arcsec': margin}

    # Reconstruct the same normal strips from known, hash-verified DEV continuum track.
    assert digest(a.tracks) == screen_json['tracks_sha256']
    assert digest(a.fits) == screen_json['fits_sha256']
    with np.load(a.tracks) as cached:
        radii = cached['radius_arcsec']
        track = cached['arm_angle_rad'][1]
    with fits.open(a.fits) as hdus:
        optical = WCS(hdus['I'].header)
    cx, cy = radii*np.cos(track), radii*np.sin(track)
    dx, dy = np.gradient(cx,radii), np.gradient(cy,radii)
    norm = np.hypot(dx, dy)
    row_slice = (radii >= anchors[0]['radius_arcsec_range'][0]) & (radii <= anchors[2]['radius_arcsec_range'][1])
    rmin,rmax = radii[row_slice][[0,-1]]
    cross = np.arange(-24.,24.01,.5)
    xx = cx[row_slice,None] - dy[row_slice,None] * cross / norm[row_slice,None]
    yy = cy[row_slice,None] + dx[row_slice,None] * cross / norm[row_slice,None]
    px0,py0 = optical.world_to_pixel(center)
    pa,inc = np.radians([173.,22.])
    grid = optical.pixel_to_world(px0-(xx*np.sin(pa)-yy*np.cos(pa)*np.cos(inc))/.305,
                                  py0+(xx*np.cos(pa)+yy*np.sin(pa)*np.cos(inc))/.305).icrs
    offset = grid.transform_to(pivot.skyoffset_frame())
    halfwidths = np.max(np.abs([offset.lon.wrap_at("180d").arcsec,offset.lat.arcsec]).reshape(2,-1), axis=1)
    # Add three common FWHM and round outward to a whole arcsecond.
    needed = np.ceil(halfwidths + 9.)
    report_corners = all_angles(pivot, np.array([[-needed[0],-needed[1]],[-needed[0],needed[1]],
                                               [needed[0],needed[1]],[needed[0],-needed[1]]]))
    pixel_corners = np.asarray(native_grid.world_to_pixel(report_corners)).T
    margin_nominal = np.min(np.column_stack([pixel_corners[:,0]+.5, nx-.5-pixel_corners[:,0],
                                              pixel_corners[:,1]+.5, ny-.5-pixel_corners[:,1]])) * .3
    assert margin_nominal > 3.
    return {
        'gate_status': 'PAWS exact native footprints pass frozen split; valid sensitivity remains separate' if native else
                       'published PAWS nominal footprint clears frozen split; native header pending',
        'previous_DEV_admission_manifest_sha256': digest(previous_path), 'exp0133_report_sha256': digest(a.screen),
        'partition': split_margin,
        'archive': {'moment_name':'paws-pdbi+30m-12co10-1as-mom0.fits.gz',
                    'cube_name':'paws-pdbi+30m-12co10-1as-cube.fits.gz',
                    'directory':'https://www.iram.fr/ILPA/LP003/30M%2BPDBI/1ARCSEC/',
                    'published_conversion_metadata':'https://www.iram.fr/~gildas/demos/sic-greg/demo-sic.pdf',
                    'decoded_science_pixels_accessed_for_this_gate': False,
                    'file_header_release_metadata': native,
                    'converted_beam_fwhm_arcsec': [1.16,.97], 'converted_beam_PA_degrees': 73.,
                    'release_readme_cube_beam_fwhm_arcsec': [1.11,.97],
                    'layout_shape_xy': [nx,ny], 'layout_CRPIX1_CRPIX2': [468,301],
                    'layout_arcsec_per_pixel': .3, 'layout_phase_ref_icrs_deg': [phase.ra.deg,phase.dec.deg],
                    'layout_corners_icrs_deg': np.column_stack([corners.ra.deg,corners.dec.deg]).tolist(),
                    'max_raster_corner_distance_from_M51_centre_arcsec': exact_corners_max,
                    'published_spatial_grid_conservative_cap_arcsec_from_M51_centre': published_cap},
        'candidate': {'centre_icrs_deg':[pivot.ra.deg,pivot.dec.deg],
                      'arclength_cells_starts_pc':wanted,
                      'radial_row_arcsec_limits':[float(rmin),float(rmax)],
                      'proposed_tangent_box_width_arcsec':[float(v) for v in 2*needed],
                      'exact_box_corners_icrs_deg':np.column_stack([report_corners.ra.deg,report_corners.dec.deg]).tolist(),
                      'margin_to_raster_boundary_arcsec': float(margin_nominal),
                      'exact_valid_CO_mask_and_rms': 'unknown'},
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('worktree',type=Path)
    p.add_argument('screen',type=Path)
    p.add_argument('fits',type=Path)
    p.add_argument('tracks',type=Path)
    p.add_argument('--native',type=Path)
    print(json.dumps(print_rows(p.parse_args()), indent=2, allow_nan=False))


if __name__=='__main__':
    main()
