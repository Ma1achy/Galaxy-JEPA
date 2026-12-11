"""Screen M51 paired products using header-only metadata against both frozen split registries."""
from hashlib import sha256
import json
from pathlib import Path
import re

from astropy.coordinates import SkyCoord
from astropy.io.fits import Header
from astropy.wcs import WCS
import numpy as np

out = Path(__file__).parent
bench = Path('datasets/splat_realism_bench')
main = bench/'manifest.json'
other = bench/'manifest_iter13_extended.json'
centre = SkyCoord(202.469575,47.195258,unit='deg')
patterns = [
    r'ngc0*519[45](?![0-9])',r'(messier|m)0*51(?![0-9])',r'whirlpool|questionmarkgalaxy|rossegalaxy|arp0*85|apg0*85',
    r'(leda|pgc)0*(47404|47413)',r'ugc0*849[34]|kpg0*379|holm0*526|vv0*(403|1ab|1a|1b)',
    r'mcg0*80250*1[24]|cgcg0*2460*0[89]',
]
reference='https://simbad.u-strasbg.fr/simbad/sim-basic?Ident=m51'
reference_b='https://simbad.cds.unistra.fr/simbad/sim-id?Ident=NGC5195'
check=120
rcut=165
header_data = json.loads((out/'header_probe.json').read_text())
wcs_results={}
for name in ('sings_HA_SUB','sings_R','sings_I','hst_h','hst_v','hst_i'):
 p=out/f'{name}.header'
 if not p.exists(): continue
 hd=Header.fromstring(p.read_text())
 w=WCS(hd,naxis=2)
 nx,ny=int(hd['NAXIS1']),int(hd['NAXIS2'])
 xx=np.linspace(-.5,nx-.5,4097)
 yy=np.linspace(-.5,ny-.5,4097)
 edge=w.pixel_to_world(np.r_[xx,xx,np.full_like(yy,-.5),np.full_like(yy,nx-.5)],
                        np.r_[np.full_like(xx,-.5),np.full_like(xx,ny-.5),yy,yy]).icrs
 distances=centre.separation(edge).arcsec
 corners=w.pixel_to_world([-.5,nx-.5,nx-.5,-.5],[-.5,-.5,ny-.5,ny-.5]).icrs
 wcs_results[name]={'product_url':header_data[name]['url'],'header_sha256':sha256(p.read_bytes()).hexdigest(),
     'shape_nx_ny':[nx,ny],'bounds_icrs_vertices_deg':np.column_stack([corners.ra.deg,corners.dec.deg]).tolist(),
     'max_source_envelope_radius_arcsec':float(np.max(distances)+1.0),
     'min_angular_distance_to_full_mosaic_boundary_arcsec':float(np.min(distances)),
     'angular_sampling_arcsec':[float(x.to_value("arcsec")) for x in w.proj_plane_pixel_scales()],
     'frame':w.wcs.radesys,'projection':list(w.wcs.ctype),'verified_science_bytes':False}
radius=max(wcs_results[f'sings_{key}']['max_source_envelope_radius_arcsec'] for key in ('HA_SUB','R','I'))
protected={}
for p in (main,other):
 a=json.loads(p.read_text())
 rows=a.get('entries',[])+a.get('extended_cutouts',[])+a.get('roman_first_images',[])
 matching={}
 for e in rows:
  n=re.sub('[^a-z0-9]','',str(e.get('object_id') or e.get('target') or '').lower())
  if any(re.search(pattern,n) for pattern in patterns):
   matching[e['split']]=matching.get(e['split'],0)+1
 h=[e for e in rows if e.get('split')=='HOLDOUT']
 assert len(h) in (2151,129)
 assert matching.get('DEV',0)>0 and matching.get('HOLDOUT',0)==0
 assert all(e.get('ra') is not None and e.get('dec') is not None and e.get('fov_deg') for e in h)
 ds=centre.separation(SkyCoord([e['ra'] for e in h],[e['dec'] for e in h],unit='deg')).arcsec
 rs=np.array([e['fov_deg']*3600/np.sqrt(2) for e in h])
 margin=float(np.min(ds-rs-radius))
 assert margin>check
 protected[p.name]={'sha256':sha256(p.read_bytes()).hexdigest(),'positive_dev_object_or_alias_rows':matching['DEV'],
  'protected_alias_matches':matching.get('HOLDOUT',0),'protected_metadata_rows_checked':len(h),
  'min_angular_bounding_footprint_margin_arcsec':margin}
assert all(wcs_results[f'sings_{key}']['min_angular_distance_to_full_mosaic_boundary_arcsec']>rcut for key in ('HA_SUB','R','I'))
report={'state':'SINGS DR4 paired sources pass DEV object and full FITS sky-envelope screening, positive object already admitted. HST specificity assessed separately.',
        'object':'M51 (NGC 5194 and NGC 5195; paired physical split unit)','alias_regex':patterns,
        'alias_sources':[reference,reference_b],'centre_icrs_deg':[centre.ra.deg,centre.dec.deg],
        'annulus_radius_deg_in_sky_not_deprojected':[35/3600,160/3600],
        'protected_minimum_required_margin_arcsec':check,'full_sings_envelope_radius_arcsec':radius,
        'products':wcs_results,'split_checks':protected}
(out/'m51_candidate_manifest.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({'radius':radius,'split':protected,'items':{k:(d['min_angular_distance_to_full_mosaic_boundary_arcsec'],d['max_source_envelope_radius_arcsec']) for k,d in wcs_results.items()}},indent=2))
