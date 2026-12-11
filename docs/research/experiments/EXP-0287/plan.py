"""Offline plan for a known ESO SODA route. No science request or payload."""
from hashlib import sha256
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET
import warnings

from astropy.coordinates import SkyCoord
from astropy.io.fits import Header
from astropy.wcs import WCS,FITSFixedWarning
import numpy as np
from html.parser import HTMLParser

OUT=Path(__file__).resolve().parent
DI='ADP.2017-06-13T09:14:28.967'
EXPECTED={'arp-geometry-report.json':'4e863ed9221ac74d4a09b553d90552f3d8b7b5dd4cf770781304183040e26fa2',
          'arp256-south-combined-hdr.html':'35e0e31ad7e62fdb5573404624a9c8b010728c1ac32e302e15f356c537ece5d9',
          'arp256-south-datalink.xml':'7cb8ffbec8ff7725e299e847a2fe28ea8b16976e4b4cfc737ddac97b90a8e2fa'}
class ESOText(HTMLParser):
    def __init__(self):super().__init__();self.inside=False;self.text=[]
    def handle_starttag(self,t,a):
        if t=='pre':self.inside=True
    def handle_endtag(self,t):
        if t=='pre':self.inside=False
    def handle_data(self,d):
        if self.inside:self.text.append(d)


def get_cards(path):
    p=ESOText(); p.feed(path.read_text())
    lines=''.join(p.text).splitlines()
    records=[];now=[]
    for line in lines:
        if not line.strip():continue
        now.append(line[:80].ljust(80))
        if line.strip()=='END':
            records.append(Header.fromstring('\n'.join(now),sep='\n'))
            now=[]
    assert len(records)==3 and all(not q.strip() for q in now)
    assert records[0]['ARCFILE']==DI+'.fits' and records[1]['EXTNAME']=='DATA' and records[2]['EXTNAME']=='STAT'
    return records


def sha(path):return sha256(path.read_bytes()).hexdigest()


def main():
    assert all(sha(OUT/name)==digest for name,digest in EXPECTED.items())
    g=json.loads((OUT/'arp-geometry-report.json').read_text())
    assert g['south_north_anchor_sep_arcsec']<40 and g['images_or_cube_voxels_read']==0
    approved=np.array(g['metadata_regions']['south_only']['south_frame_bbox_xy_half_open'])
    primary,data,stat=get_cards(OUT/'arp256-south-combined-hdr.html')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',FITSFixedWarning)
        w=WCS(data).celestial
    xyc=np.mean(np.array(g['cube_metadata']['arp256-south-combined']['south_north_xy']),axis=0)
    center=w.pixel_to_world(*xyc).icrs
    for radius in range(20,15,-1):
        edge=center.directional_offset_by(np.linspace(0,360,4097)*np.pi/180,radius*np.pi/(180*3600))
        x,y=w.world_to_pixel(edge)
        bbox=np.array([math.floor(min(x))-2,math.floor(min(y))-2,math.ceil(max(x))+3,math.ceil(max(y))+3])
        if np.all(bbox[:2]>=approved[:2]) and np.all(bbox[2:]<=approved[2:]):break
    else:raise AssertionError('Unable to bound a single guarded both-nucleus circle')
    assert np.linalg.norm(np.asarray(g['cube_metadata']['arp256-south-combined']['south_north_xy'])-xyc,axis=1).max()*.2<radius
    desc=ET.parse(OUT/'arp256-south-datalink.xml')
    service=next(v for v in desc.iter() if v.tag.split('}')[-1]=='RESOURCE' and v.get('ID')==DI+'_soda')
    param={node.get('name'):node for node in service.iter() if node.tag.split('}')[-1]=='PARAM'}
    assert param['CIRCLE'].get('unit')=='deg' and param['BAND'].get('unit')=='m'
    assert param['ID'].get('value')=='ivo://eso.org/ID?'+DI
    bbox_area=int(np.prod(bbox[2:]-bbox[:2]))
    windows={}
    total=0
    for name,indices in {'blue':[1517,1542],'line':[1565,1624],'red':[1649,1673]}.items():
        lo,hi=indices
        origin=data['CRVAL3']; shift=data['CRPIX3']; step=data['CD3_3']
        band=[(origin+(lo+.5-shift)*step)*1e-10,(origin+(hi+.5-shift)*step)*1e-10]
        bytes_planes=8*bbox_area*(hi-lo)
        total+=bytes_planes
        windows[name]={'channel_half_open':indices,'BAND_observed_air_m':band,'planned_float32_DATA_plus_STAT_sample_bytes_ceiling':bytes_planes}
    assert total<40*1024**2
    names=['ESO QC EXPCOMB LAMBDA','ESO QC EXPCOMB NDET','ESO QC EXPCOMB FWHM NVALID','ESO QC EXPCOMB FWHM MEDIAN',
           'ESO QC EXPCOMB FWHM MAD','SKY_RES','SKY_RERR','ESO TEL IA FWHM','ESO OCS SGS FWHM AVG']
    source_candidates=[]
    for i in range(1,1+primary['ESO QC EXPCOMB NDET']):
        positions=[primary[f'ESO QC EXPCOMB POS{i} {q}'] for q in ('X','Y')]
        widths=[primary[f'ESO QC EXPCOMB FWHM{i} {q}'] for q in ('X','Y')]
        allowed=[bool(np.linalg.norm(np.array(positions)-offset-xyc)*.2<=radius) for offset in (0,1)]
        source_candidates.append({'id':i,'header_xy':positions,'header_FWHM_axes_arcsec':widths,
            'inside_future_circle_assuming_zero_then_one_based':allowed,'star_identity_independently_verified':False})
    result={'source':DI,'source_public_header_receipts_sha256':EXPECTED,'archive_publisher_did':param['ID'].get('value'),
        'archive_soda_sync_url':param['accessURL'].get('value'),'circle_icrs_deg':[center.ra.deg,center.dec.deg,radius/3600],
        'radius_arcsec':radius,'guarded_south_xy_half_open':approved.tolist(),'future_circle_bbox_plus_2pix_xy_half_open':bbox.tolist(),
        'predicted_upper_float32_DATA_STAT_sample_bytes':total,'frozen_upper_sample_bytes':40*1024**2,'windows':windows,
        'conditions_metadata':{k:primary[k] for k in names},'QC_detected_sources':source_candidates,
        'progenitor_exposure_names':[primary[f'PROV{i}'] for i in range(1,7)],
        'approved_science_data_access_granted':False,'actual_valid_mask_known':False,'line_continuum_local_epsf_known':False}
    (OUT/'plan.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':main()
