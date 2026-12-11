"""Derive a bounded Field D H-alpha band-sum proxy with diagonal variance."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS
import numpy as np
from PIL import Image

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('input_dir', type=Path, help='Approved bounded SODA FITS cube and catalogue rows')
parser.add_argument('output_dir', type=Path, help='New derived product location')
args = parser.parse_args()
root = args.input_dir
output = args.output_dir
output.mkdir(parents=True, exist_ok=True)
source = root / 'field_d_ha_soda.fits'
centre = SkyCoord(13.654650,-37.681180,unit='deg',frame='fk5',equinox='J2000').icrs
approved_arcsec = 25
with fits.open(source, checksum=True) as hdus:
    header = hdus[0].header
    data_hdu, stat_hdu = hdus['DATA'], hdus['STAT']
    wcs = WCS(data_hdu.header)
    nx, ny, nw = wcs.pixel_shape
    corners = wcs.celestial.pixel_to_world([-.5,nx-.5,nx-.5,-.5],[-.5,-.5,ny-.5,ny-.5])
    radii = centre.separation(corners).arcsec
    assert radii.max() < approved_arcsec and len(radii) == 4
    assert header['OBJECT'] == 'NGC300-d' and header['SPECSYS'] == 'BARYCENT'
    assert data_hdu.header['CTYPE3'] == 'AWAV'
    band = wcs.spectral.pixel_to_world(np.arange(nw)).to_value(u.AA)
    assert data_hdu.data.shape == stat_hdu.data.shape and 6554.5 < band.min() < band.max() < 6583.5
    density = data_hdu.data.astype(np.float64)
    variance = stat_hdu.data.astype(np.float64)

wave_id = band - 6567
wavelength_step = float(np.median(np.diff(band)))
line = (band >= 6564) & (band <= 6570.1)
blue = (band >= 6555.0) & (band <= 6560.1)
red = (band >= 6573.7) & (band <= 6582.7)
side = blue | red
design = np.column_stack([np.ones(nw), wave_id])
weights = np.zeros(nw)
weights[line] = wavelength_step
weights[side] = -wavelength_step * (design[line].sum(axis=0) @ np.linalg.pinv(design[side]))
involved = weights != 0
valid = np.all(np.isfinite(density[involved]) & np.isfinite(variance[involved]) & (variance[involved] > 0), axis=0)
image = np.tensordot(weights[involved], density[involved], axes=1)
diagonal_variance = np.tensordot(weights[involved]**2,variance[involved],axes=1)
image[~valid] = np.nan
diagonal_variance[~valid] = np.nan
out_header = wcs.celestial.to_header()
out_header['BUNIT'] = '10**(-20)*erg/s/cm**2'
out_header['PROXY'] = ('HALPHA','Observed band-sum minus local spectral baseline')
out_header['COVAR'] = ('OMITTED','Pipeline covariance not in STAT variance')
out_header.add_history('ESO SCIENCE.CUBE.IFS ADP.2017-03-28T15:28:24.124 bounded SODA cutout')
out_header.add_history('Spectral axis barycentric air. No dust, telluric, or stellar absorption fitting.')
variance_header = out_header.copy()
variance_header['BUNIT'] = '(10**(-20)*erg/s/cm**2)**2'
fits.HDUList([fits.PrimaryHDU(),fits.ImageHDU(image.astype('f4'),out_header,name='H_ALPHA_PROXY'),
              fits.ImageHDU(diagonal_variance.astype('f4'),variance_header,name='DIAG_VAR'),
              fits.ImageHDU(valid.astype('uint8'),wcs.celestial.to_header(),name='VALID')]).writeto(
                  output/'field_d_ha_proxy.fits',overwrite=True,checksum=True)

rows_text = [l for l in (root.parent/'field_d_25arcsec.tsv').read_text().splitlines() if l.strip() and not l.startswith('#')]
rows = [r for r in csv.DictReader([rows_text[0], *rows_text[3:]],delimiter='\t') if r['Type'] == 'HII']
yy, xx = np.mgrid[:ny,:nx]
aperture_rows = []
for row in rows:
    point = SkyCoord(float(row['_RAJ2000']),float(row['_DEJ2000']),unit='deg',frame='fk5',equinox='J2000')
    x, y = wcs.celestial.world_to_pixel(point)
    # Small fixed source aperture and local diffuse annulus. Keep both fully inside the returned cube.
    if not (13 <= x < nx-13 and 13 <= y < ny-13):
        continue
    separation_arcsec = np.hypot(xx-x,yy-y)*.2
    inner = separation_arcsec <= 1.0
    annulus = (separation_arcsec >= 1.5) & (separation_arcsec <= 2.5)
    if not valid[inner | annulus].all():
        continue
    local_background = np.median(image[annulus])
    observed = 1e-20*float(np.sum(image[inner]-local_background))
    # Diagonal inner-pixel term only. Excludes resampling and spatial annulus uncertainty.
    sigma_lower_bound = 1e-20*float(np.sqrt(np.sum(diagonal_variance[inner])))
    aperture_rows.append({'catalogue_x_y_peak':[float(row['Xpeak']),float(row['Ypeak'])],
        'aperture_flux_erg_s_cm2':observed,'aperture_diagonal_inner_noise_only_erg_s_cm2':sigma_lower_bound,
        'catalogue_dendrogram_halpha_erg_s_cm2':float(row['Halpha']),
        'aperture_spaxels':int(inner.sum()),'background_spaxels':int(annulus.sum())})

qc = np.array([[header[f'ESO QC EXPCOMB FWHM{i} {axis}'] for axis in 'XY'] for i in range(1,15)])
geometric_fwhm = np.sqrt(np.prod(qc,axis=1))
report = {'publication_sources':['https://arxiv.org/html/1806.04280','https://arxiv.org/html/2210.04786'],
          'download':{'endpoint':'https://dataportal.eso.org/dataPortal/soda/sync','ID':'ivo://eso.org/ID?ADP.2017-03-28T15:28:24.124',
                      'CIRCLE':'13.654650 -37.681180 0.004444444444','BAND':'6.555e-7 6.583e-7'},
          'source_sha256':sha256(source.read_bytes()).hexdigest(),
          'output_fits_sha256':sha256((output/'field_d_ha_proxy.fits').read_bytes()).hexdigest(),
          'max_actual_pixel_outer_corner_arcsec':float(radii.max()),'spaxel_arcsec':.2,'spectral_step_angstrom':wavelength_step,
          'exptime_effective_s':header['EXPTIME'],'shape_zyx':[nw,ny,nx],'qc_parent_plane_angstrom':header['ESO QC EXPCOMB LAMBDA'],
          'qc_parent_geometric_fwhm_arcsec_min_q25_median_q75_max':np.quantile(geometric_fwhm,[0,.25,.5,.75,1]).tolist(),
          'qc_parent_axes_arcsec':qc.tolist(),'line_plane_centres_air_angstrom':band[line].tolist(),
          'continuum_plane_centres_air_angstrom':band[side].tolist(),'valid_fraction':float(valid.mean()),
          'source_aperture_radius_arcsec':1.0,'background_annulus_arcsec':[1.5,2.5],
          'apertures':aperture_rows,'proxy_limitations':'A finite observed band-sum. Local baseline and annulus are not the published segmentation, pPXF extraction, deblending, extinction correction or completeness selection. Aperture uncertainties omit resampling covariance, annulus error and continuum-fit systematics. Use profile and overlap only on this DEV patch.'}
(output/'proxy_provenance.json').write_text(json.dumps(report,indent=2)+'\n')
lo,hi = np.quantile(image[valid],[.2,.99])
z = np.zeros(valid.shape)
z[valid] = np.arcsinh(np.clip((image[valid]-lo)/(hi-lo),0,1)*10)/np.arcsinh(10)
Image.fromarray(np.uint8(np.round(z[::-1]*255))).resize((640,640),resample=Image.Resampling.NEAREST).save(output/'field_d_ha_proxy_preview.png')
print('shape',density.shape,'valid fraction',valid.mean(),'max corner',radii.max(),'line',band[line])
print('N flux apertures',len(aperture_rows))
for r in aperture_rows: print(r)
