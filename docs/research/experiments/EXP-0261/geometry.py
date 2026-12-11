"""Exact parsed header WCS and frozen metadata caps only. No science arrays."""
from hashlib import sha256
from html.parser import HTMLParser
from itertools import product
from pathlib import Path
import json
import math
import re
import sys
import warnings

import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.io.fits import Header
from astropy.wcs import WCS, FITSFixedWarning
import numpy as np

OUT=Path(__file__).resolve().parent
ROOT=Path(sys.argv[1]).resolve()
PROV=ROOT/'docs/research/experiments/EXP-0060/m51_candidate_manifest.json'
DATA=ROOT/'datasets/splat_realism_bench'
REGISTRY_PATHS=(DATA/'manifest.json',DATA/'manifest_iter13_extended.json')
RA0=180.4711
DEC0=-18.8768
ANCHORS=SkyCoord(['12h01m53.0s','12h01m53.6s'],['-18d52m10s','-18d53m11s'])
GUARD_AS=10.
RED_SHIFT=.005
SIDE_WINDOWS=((6470.,6500.),(6630.,6660.))
ADPS={'713':'ADP.2017-03-28T13:08:20.713','697':'ADP.2017-03-28T13:08:20.697',
      '689':'ADP.2017-03-28T13:08:20.689','681':'ADP.2017-03-28T13:08:20.681',
      'center05':'ADP.2017-03-28T13:08:20.705','center08':'ADP.2017-06-06T12:55:03.992'}
SIP_WARNINGS=[]


class PreParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts=[]
        self.current=None
    def handle_starttag(self,tag,attrs):
        if tag=='pre':self.current=[]
    def handle_endtag(self,tag):
        if tag=='pre' and self.current is not None:
            self.parts.append(''.join(self.current))
            self.current=None
    def handle_data(self,data):
        if self.current is not None:self.current.append(data)


def hash_file(path):return sha256(path.read_bytes()).hexdigest()


def parse_eso(path,adp):
    html=path.read_text()
    assert adp in html and 'ESO Archive - Header Display' in html
    parser=PreParser(); parser.feed(html)
    text='\n'.join(parser.parts)
    chunks=re.split(r'^END\s*$',text,flags=re.MULTILINE)
    headers=[]
    for chunk in chunks:
        if not chunk.strip():continue
        assert chunk.lstrip().startswith(('SIMPLE','XTENSION'))
        cards=[line[:80].ljust(80) for line in chunk.strip('\n').splitlines() if line.strip()]
        headers.append(Header.fromstring('\n'.join([*cards,'END']),sep='\n'))
    assert headers[0]['NAXIS']==0 and len(headers)==3
    assert headers[1]['EXTNAME']=='DATA' and headers[2]['EXTNAME']=='STAT' and headers[1]['ERRDATA']=='STAT'
    return headers


def spatial_wcs(h):
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter('always',FITSFixedWarning)
        w=WCS(h).celestial
    SIP_WARNINGS.extend(str(row.message) for row in seen)
    return w


def edge_sky(h,w):
    nx,ny=h['NAXIS1'],h['NAXIS2']
    x=np.linspace(-.5,nx-.5,4097)
    y=np.linspace(-.5,ny-.5,4097)
    return w.pixel_to_world(np.r_[x,x,np.full_like(y,-.5),np.full_like(y,nx-.5)],
                            np.r_[np.full_like(x,-.5),np.full_like(x,ny-.5),y,y]).icrs


def covered(x,y,nx,ny,margin):
    return (x>=-.5+margin)&(x<=nx-.5-margin)&(y>=-.5+margin)&(y<=ny-.5-margin)


def registries(alias=r'antennae|(?:arp|apg)0*244|ngc0*403[89]'):
    required=json.loads(PROV.read_text())['split_checks']; groups={}
    for path in REGISTRY_PATHS:
        assert hash_file(path)==required[path.name]['sha256']
        d=json.loads(path.read_text()); rows=d.get('entries',[])+d.get('extended_cutouts',[])+d.get('roman_first_images',[])
        count={'DEV_alias_count':0,'HOLDOUT_alias_count':0}
        geometry=[]
        for e in rows:
            label=re.sub('[^a-z0-9]','',str(e.get('object_id') or e.get('target') or '').lower())
            if re.search(alias,label) and e.get('split') in ('DEV','HOLDOUT'):
                count[f'{e["split"]}_alias_count']+=1
            if e.get('split')=='HOLDOUT':
                geometry.append((e['ra'],e['dec'],e['fov_deg']))
        assert count['HOLDOUT_alias_count']==0
        groups[path.name]=(np.array(geometry),count)
    assert sum(count['DEV_alias_count'] for _,count in groups.values())>0
    return groups


def clearance(records,nominal,cap):
    result={}
    for name,(geometry,count) in records.items():
        sky=SkyCoord(geometry[:,0],geometry[:,1],unit='deg')
        margin=nominal.separation(sky).arcsec-cap-geometry[:,2]*3600./math.sqrt(2.)
        result[name]={**count,'protected_metadata_rows':len(geometry),'guarded_bounding_cap_arcsec':cap,
                      'min_nominal_margin_arcsec':float(margin.min()),'above_120_arcsec':bool(np.min(margin)>120)}
    return result


def geometry():
    records=registries()
    nominal=SkyCoord(RA0,DEC0,unit='deg')
    probe=json.loads((OUT/'probe-report.json').read_text())
    aip={}
    for name in ('Antennae_AIP_gauss','Antennae_AIP_filter','Antennae_AIP_velocity'):
        path=OUT/f'{name}-hdu0.header'
        receipt=probe[name]['headers'][0]
        assert hash_file(path)==receipt['sha256']
        h=Header.fromstring(path.read_text()); w=spatial_wcs(h)
        points=edge_sky(h,w)
        cap=float(nominal.separation(points).arcsec.max())+GUARD_AS+1
        sizes=[round(p.to_value(u.arcsec),9) for p in w.proj_plane_pixel_scales()]
        cip=w.pixel_to_world([-.5,h['NAXIS1']-.5,h['NAXIS1']-.5,-.5],[-.5,-.5,h['NAXIS2']-.5,h['NAXIS2']-.5]).icrs
        aip[name]={'naxis':[h['NAXIS1'],h['NAXIS2']], 'BUNIT':h['BUNIT'], 'pixel_arcsec':sizes,'object':h['OBJECT'],
             'source_header_sha256':receipt['sha256'],'corners_icrs':np.array([cip.ra.deg,cip.dec.deg]).T.tolist(),
             'protected_clearances':clearance(records,nominal,cap)}
    base=Header.fromstring((OUT/'Antennae_AIP_gauss-hdu0.header').read_text()); aw=spatial_wcs(base)
    yy,xx=np.indices((base['NAXIS2'],base['NAXIS1']),dtype=float)
    ashape=xx.shape
    air=aw.pixel_to_world(xx,yy)
    ax,ay=aw.world_to_pixel(ANCHORS)
    axy=np.column_stack((ax,ay))
    line=axy[1]-axy[0]; norm=np.linalg.norm(line)
    tangent=line/norm; normal=np.array([-tangent[1],tangent[0]])
    arclength=(xx-ax[0])*tangent[0]+(yy-ay[0])*tangent[1]
    cross=(xx-ax[0])*normal[0]+(yy-ay[0])*normal[1]
    near_line=(arclength>=-GUARD_AS/.2)&(arclength<=norm+GUARD_AS/.2)&(abs(cross)<=GUARD_AS/.2)
    ref_guard=covered(xx,yy,base['NAXIS1'],base['NAXIS2'],GUARD_AS/.2)
    test_overlap={}
    for name in ('Antennae_AIP_filter','Antennae_AIP_velocity'):
        h=Header.fromstring((OUT/f'{name}-hdu0.header').read_text()); w=spatial_wcs(h)
        x,y=w.world_to_pixel(air[::100,::100]); d=np.hypot(x-xx[::100,::100],y-yy[::100,::100])
        test_overlap[name]={'max_AIP_gauss_grid_offset_px':float(d.max()),'samples':int(d.size)}
    cubes={}
    guarded_union=np.zeros(ashape,bool)
    for suffix,adp in ADPS.items():
        url=f'https://archive.eso.org/hdr?DpId={adp}'
        file=OUT/(f'antennae-{suffix}-hdr.html' if suffix.startswith('center') else f'eso-hdr-{suffix}.html')
        primary,h,stat=parse_eso(file,adp)
        assert all(h[k]==stat[k] for k in ('NAXIS1','NAXIS2','NAXIS3','CRVAL1','CRVAL2','CRVAL3','CRPIX1','CRPIX2','CRPIX3','CD3_3'))
        assert h['CTYPE3']=='AWAV' and h['CUNIT3']=='Angstrom'
        w=spatial_wcs(h)
        x,y=w.world_to_pixel(air)
        size=w.proj_plane_pixel_scales()[0].to_value(u.arcsec)
        overlap=covered(x,y,h['NAXIS1'],h['NAXIS2'],0)
        guards=covered(x,y,h['NAXIS1'],h['NAXIS2'],GUARD_AS/size)&ref_guard
        guarded_union|=guards
        ux,uy=w.world_to_pixel(ANCHORS)
        mask_count=np.argwhere(guards)
        assert len(mask_count)
        lo=mask_count.min(axis=0); hi=mask_count.max(axis=0)+1
        yy0,xx0=lo; yy1,xx1=hi
        corner_array=w.pixel_to_world([-.5,h['NAXIS1']-.5,h['NAXIS1']-.5,-.5],[-.5,-.5,h['NAXIS2']-.5,h['NAXIS2']-.5]).icrs
        reference=nominal.separation(edge_sky(h,w)).arcsec.max()
        wavelength=h['CRVAL3']+(np.arange(h['NAXIS3'])+1.-h['CRPIX3'])*h['CD3_3']
        windows=[]
        for a,b in SIDE_WINDOWS:
            loc=np.flatnonzero((wavelength>=a*(1+RED_SHIFT))&(wavelength<b*(1+RED_SHIFT)))
            windows.append({'rest_air_half_open_A':[a,b],'spectral_index_half_open':[int(loc[0]),int(loc[-1])+1], 'channels_before_sky_and_line_masks':len(loc)})
        cubes[suffix]={'ADP':adp,'header_only_url':url,'header_html_sha256':hash_file(file),
            'raw_progenitor_ids':[primary[k] for k in primary if re.fullmatch(r'PROV\d+',k)],
            'OBS':primary.get('OBJECT'),'program_id':primary.get('PROG_ID',primary.get('ESO OBS PROG ID')),
            'exptime_s':primary.get('TEXPTIME'),'header_delivered_seeing_keyword_arcsec':primary.get('ESO TEL IA FWHM'),
            'BUNIT':h['BUNIT'],'cube_axes_x_y_wavelength':[h['NAXIS1'],h['NAXIS2'],h['NAXIS3']],
            'pixel_arcsec':size,'wavelength_air_A_min_max_step':[float(wavelength[0]),float(wavelength[-1]),h['CD3_3']],
            'continuum_windows':windows, 'matched_data_stat_WCS_fields':True,
            'cube_corners_icrs':np.array([corner_array.ra.deg,corner_array.dec.deg]).T.tolist(),
            'protected_clearances':clearance(records,nominal,float(reference)+GUARD_AS+1),
            'AIP_centres_in_continuum_WCS_rectangle':int(overlap.sum()),'AIP_centres_in_both_10arcsec_guarded_rectangles':int(guards.sum()),
            'AIP_bbox_xy_half_open_of_guarded_WCS_centres':[int(xx0),int(yy0),int(xx1),int(yy1)],
            'guarded_intersection_bbox_is_fully_sampling_eligible':bool(guards[yy0:yy1,xx0:xx1].all()),
            'AIP_guarded_bridge_fixture_centres_covered':int((near_line&guards).sum()),
            'both_anchor_centres_pass_cube_10arcsec_border':bool(covered(ux,uy,h['NAXIS1'],h['NAXIS2'],GUARD_AS/size).all())}
    result={'AIP':aip,'continuum_candidate_cubes':cubes,'AIP_line_product_spatial_grid_checks':test_overlap,
            'guard_arcsec_each_product':GUARD_AS,'candidate_cube_union_AIP_centres':int(guarded_union.sum()),
            'AIP_bridge_fixture_centres_total':int(near_line.sum()),'AIP_bridge_fixture_covered_in_union_of_guarded_cube_rectangles':int((guards if len(cubes)==1 else guarded_union)[near_line].sum()),
            'reference_nuclei_xy_pixel_in_AIP_gauss':axy.tolist(), 'diagnostic_nuclei_separation_arcsec':float(ANCHORS[0].separation(ANCHORS[1]).arcsec),
            'same_exposure_provenance_as_AIP_line':'unresolved_AIP_deep_v4_mosaic_vs_public_partial_center_2017_ADP',
            'science_bytes_read':0,'exact_product_payload_verified':False,'FITS_wcs_warnings':sorted(set(SIP_WARNINGS))}
    (OUT/'geometry-report.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':geometry()
