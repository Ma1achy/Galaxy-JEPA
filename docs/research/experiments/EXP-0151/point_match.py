"""Locate approved stamp peak candidates in DR17 CAS without new imaging."""
import json
from pathlib import Path
import sys

from astropy.coordinates import SkyCoord
from astropy.io.fits import Header
from astropy.nddata import Cutout2D
from astropy.wcs import WCS
import numpy as np
import requests

out=Path(sys.argv[1])
rowid='1237667293192782023'
pre=json.loads((out/'preflight.json').read_text())
exact=json.loads((out/'exact_gate.json').read_text())
assert exact['verified'][rowid]['eligible']
row=next(x for x in pre['tested'] if x['object_id']==rowid)
points=json.loads((out/'backup_points.json').read_text())[rowid]['profile_candidates']
h=Header.fromstring((out/f'{rowid}-frame.header').read_text())
w=WCS(h)
centre=SkyCoord(row['ra'],row['dec'],unit='deg')
cut=Cutout2D(np.zeros((h['NAXIS2'],h['NAXIS1']),dtype=np.uint8),centre,256,wcs=w,mode='partial',fill_value=0.)
assert cut.shape==(256,256) and cut.slices_cutout==(slice(0,256),slice(0,256))
url='https://skyserver.sdss.org/dr17/SkyServerWS/SearchTools/SqlSearch'
report={'cutout_origin_native_xy_px':cut.origin_original,'source_object_id':rowid,'point_matches':[]}
for point in points:
    px,py=np.array(point['xy_stamp_px_0_indexed'])+point['bands']['r']['fitted_offsets_xy_px']
    sky=cut.wcs.pixel_to_world(px,py).icrs
    sx,sy=cut.to_original_position((float(px),float(py)))
    q=f"""SELECT TOP 5 objID,type,clean,mode,nChild,ra,dec,psfMag_r,rowc_r,colc_r FROM PhotoObjAll WHERE
 run={row['run']} AND rerun={row['rerun']} AND camcol={row['camcol']} AND field={row['field']}
 AND colc_r BETWEEN {sx-2:.5f} AND {sx+3:.5f} AND rowc_r BETWEEN {sy-2:.5f} AND {sy+3:.5f}"""
    try:
        response=requests.get(url,params={'cmd':q,'format':'json'},timeout=8)
        response.raise_for_status()
        matches=response.json()[0]['Rows']
        attempts={'request_url':response.url}
    except (requests.RequestException,KeyError,ValueError) as error:
        attempts={'status':'Metadata unavailable','error_type':type(error).__name__,'query':q}
        matches=[]
    for star in matches:
        star['separation_arcsec']=float(sky.separation(SkyCoord(star['ra'],star['dec'],unit='deg')).arcsec)
    report['point_matches'].append({'xy_stamp_px_0_indexed':point['xy_stamp_px_0_indexed'],
                                    'WCS_fitted_r_source_icrs_deg':[sky.ra.deg,sky.dec.deg],
                                    'provenance_query':attempts,'matches':matches})
(out/'point_matches.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
