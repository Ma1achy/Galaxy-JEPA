"""Reproduce the Field D DEV peak-spacing check using bounded public metadata."""
import argparse
import csv
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from astropy.coordinates import SkyCoord
from scipy.spatial.distance import cdist

arguments = argparse.ArgumentParser(description=__doc__)
arguments.add_argument('catalogue_dir', type=Path, help='Bounded TSV and archive metadata CSV directory')
root = arguments.parse_args().catalogue_dir
catalogue = root / 'field_d_25arcsec.tsv'
exposures = root / 'eso_obs_metadata.csv'
lines = [line for line in catalogue.read_text().splitlines() if line and not line.startswith('#')]
rows = list(csv.DictReader([lines[0], *lines[3:]], delimiter='\t'))
centre = SkyCoord(13.654650, -37.681180, unit='deg', frame='fk5', equinox='J2000')
point = SkyCoord([float(r['_RAJ2000']) for r in rows], [float(r['_DEJ2000']) for r in rows],
                 unit='deg', frame='fk5', equinox='J2000')
assert all(r['Field'] == 'D' for r in rows)
assert centre.separation(point).arcsec.max() <= 25.01
def offsets(origin, coordinates):
    return np.array([d.arcsec for d in origin.spherical_offsets_to(coordinates)]).T

positions = offsets(centre, point)
field_products = [r for r in csv.DictReader(exposures.open()) if r['target_name'].casefold() == 'ngc300-d']
assert len(field_products) == 7
with (root / 'field_d_exposures.json').open('w') as output:
    json.dump(field_products, output, indent=2)
window_clearance = []
radius = 25
for exposure in field_products:
    pre, frame, *coordinates = exposure['s_region'].split()
    assert (pre, frame) == ('POLYGON', 'J2000')
    ra, dec = np.array(coordinates, dtype=float).reshape(-1, 2).T
    polygon = offsets(centre, SkyCoord(ra, dec, unit='deg', frame='fk5', equinox='J2000'))
    edges = np.roll(polygon, -1, axis=0) - polygon
    signed = (edges[:, 0] * -polygon[:, 1] - edges[:, 1] * -polygon[:, 0]) / np.linalg.norm(edges, axis=1)
    assert np.all(signed > 0) or np.all(signed < 0)
    clearance = float(np.min(np.abs(signed)) - radius)
    assert clearance > 0
    window_clearance.append(clearance)

def val(key):
    return np.array([float(r[key]) if r[key].strip() else np.nan for r in rows])

type_ = np.array([r['Type'].strip() for r in rows])
ha, e_ha = val('Halpha'), val('e_Halpha')
sii = val('SII6716') + val('SII6731')
e_sii = np.hypot(val('e_SII6716'), val('e_SII6731'))
with np.errstate(divide='ignore', invalid='ignore'):
    sii_ha = sii / ha
    ratio_err = sii_ha * np.hypot(e_sii / sii,e_ha / ha)
    line_support = (ha > 0) & (e_ha > 0) & (e_sii > 0) & (ha / e_ha >= 5) & (sii / e_sii >= 5)
catalogue_hii = (type_ == 'HII') & line_support
# Secondary conservative shock-line cut from the source discussion. The archive labels remain authoritative.
sii_limit = 10**-0.5
low_sii_hii = catalogue_hii & (sii_ha < sii_limit)
footprint_inner = centre.separation(point).arcsec <= 22
sky_scale = 1_880_000 / 206264.806
pa, inc = np.radians([114.3,39.8])
disk = np.column_stack([positions[:,0]*np.sin(pa) + positions[:,1]*np.cos(pa),
                        (positions[:,0]*np.cos(pa) - positions[:,1]*np.sin(pa)) / np.cos(inc)])
def nn(pos):
    distance = cdist(pos,pos)
    np.fill_diagonal(distance,np.inf)
    return distance.min(axis=-1)

def summarize(mask, query_limit=25):
    pos = positions[mask]
    assert len(np.unique(pos, axis=0)) == len(pos)
    if len(pos) < 3:
        return {'n':len(pos),'spacing_status':'fewer than three detections'}
    distances = nn(pos)
    median = float(np.median(distances))
    clearance = query_limit - centre.separation(point[mask]).arcsec
    interior = distances < clearance
    loo = [float(np.median(nn(np.delete(pos, i, axis=0)))) for i in range(len(pos))]
    perturbed = pos + np.random.default_rng(8062).normal(0,.2,size=(4000,*pos.shape))
    jitter = [np.median(nn(frame)) for frame in perturbed]
    return {'n':len(pos),'sky_nn_arcsec_min_q25_median_q75':np.quantile(nn(pos),[0,.25,.5,.75]).tolist(),
            'disk_nn_pc_min_q25_median_q75':np.quantile(nn(disk[mask])*sky_scale,[0,.25,.5,.75]).tolist(),
            'leave_one_peak_out_sensitivity_arcsec':[min(loo),max(loo)],
            'positional_sensitivity_q025_q975_arcsec_at_assumed_0p2_arcsec_per_axis':np.quantile(jitter,[.025,.975]).tolist(),
            'sky_median_arcsec':median,'anchors_for_which_observed_nearest_neighbor_beats_cone_boundary':int(interior.sum()),
            'interior_anchor_descriptive_median_arcsec':float(np.median(distances[interior])) if interior.any() else None}
result = {'replay':{'catalogue_query':next(l for l in catalogue.read_text().splitlines() if l.startswith('#INFO\trequest=')),
                    'eso_endpoint':'https://archive.eso.org/tap_obs/sync',
                    'eso_query':"SELECT TOP 100 target_name,obs_id,obs_publisher_did,s_ra,s_dec,s_region,t_min,t_exptime,instrument_name FROM ivoa.obscore WHERE instrument_name='MUSE' AND 1=CONTAINS(POINT('ICRS',s_ra,s_dec),CIRCLE('ICRS',13.7228,-37.6844,0.085))"},
          'data_sha256':{'cds':sha256(catalogue.read_bytes()).hexdigest(),'eso':sha256(exposures.read_bytes()).hexdigest()},
          'manifest_sha256':{'frozen':'c1e6343c9e01da6b73ee19ff67172c902faae082b6ff91112aecb654602a0dbd',
                             'extended':'c4853c817356cf3c0513c55c7b8cc299d98ebe21fbef6967cc47897897dfeb53'},
          'dev_object':'NGC300_Spiral','positive_extended_dev_rows':4,'protected_alias_matches':0,
          'parent_bounding_margin_arcsec':{'frozen':74003.479,'extended':41244.573},
          'cds_release':'https://doi.org/10.26093/cds/vizier.36680074',
          'sources':['https://arxiv.org/html/2210.04786','https://arxiv.org/html/1806.04280'],
          'aperture_fk5_j2000_deg':[13.654650,-37.681180],'aperture_arcsec':radius,
          'minimum_aperture_polygon_clearance_arcsec':min(window_clearance),
          'parent_angular_separation_arcsec':float(centre.separation(SkyCoord(13.7228,-37.6844,unit='deg',frame='fk5',equinox='J2000')).arcsec),
          'covers_exposure_polygons':len(window_clearance),'archive_field_d_combined_product':'ADP.2017-03-28T15:28:24.124',
          'type_counts':dict(Counter(type_)),'archive_hii_ha_sii_snr_ge_5':summarize(catalogue_hii),
          'low_sii_secondary_cut':summarize(low_sii_hii),
          'sii_over_ha_below_0p4':summarize(catalogue_hii & (sii_ha < 0.4)),
          'catalogue_hii_inner_22arcsec':summarize(catalogue_hii & footprint_inner, query_limit=22),
          'archive_hii_sii_ha_quantiles':np.quantile(sii_ha[catalogue_hii],[0,.25,.5,.75,1]).tolist(),
          'low_sii_inner_22arcsec':summarize(low_sii_hii & footprint_inner, query_limit=22),
          'notes':['Catalogue peak pixel positions and HII designations, not centroids or stellar single objects.',
                   'DIG rings can share peaks with HII. Excluded DIG. The secondary cut applies [S II]/Halpha < 0.316 as a conservative shock-line sensitivity, not a guaranteed pure HII classification.',
                   'Dendrogram HII peak distributions conditional on one deliberately selected arm field, proximity to robust local coverage, and no empirical completeness weights.',
                   'Exposure polygons are archive footprints, not a pixel weight map or proof of equal completeness. No FITS cube accessed.',
                   'Point jitter intervals assume independent positional perturbation for sensitivity only. Neither jitter nor peak deletion ranges describe field-to-field population uncertainty.']}
(root/'measurement.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if k in ('type_counts','minimum_aperture_polygon_clearance_arcsec','covers_exposure_polygons','archive_hii_ha_sii_snr_ge_5','low_sii_secondary_cut','low_sii_inner_22arcsec','sii_over_ha_below_0p4','catalogue_hii_inner_22arcsec','archive_hii_sii_ha_quantiles')},indent=2))
