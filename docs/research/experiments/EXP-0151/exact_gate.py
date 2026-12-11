"""Check exact native SDSS corrected-frame geometry against split metadata."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from astropy.coordinates import SkyCoord
from astropy.io.fits import Header
from astropy.wcs import WCS
import numpy as np
import pandas as pd

from preflight import split


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def rectangle_distance(w,sky,nx,ny):
    x,y=w.world_to_pixel(sky)
    low=np.array([-.5,-.5])[:,None]
    high=np.array([nx-.5,ny-.5])[:,None]
    positions=np.array([x,y])
    delta=np.maximum(low-positions,positions-high)
    outside=np.linalg.norm(np.maximum(delta,0.),axis=0)
    inside=np.max(delta,axis=0)
    result=np.where(outside>0,outside,inside)*min(s.to_value("arcsec") for s in w.proj_plane_pixel_scales())
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('worktree','source','package'):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    pre=json.loads((a.package/'preflight.json').read_text())
    assert digest(a.source/'manifest.json')==pre['corpus_manifest_sha256']
    prior=json.loads((a.package/'native_headers.json').read_text())
    cas=json.loads((a.package/'cas.json').read_text())['identities']['data'][0]['Rows']
    cas={str(r['objID']):r for r in cas}
    root=a.worktree/'datasets/splat_realism_bench'
    byid={row['object_id']:row for row in pre['tested']}
    fields={}
    metadata=pd.read_csv(a.source/'metadata.csv',usecols=['object_id','ra','dec'],dtype={'object_id':str})
    assert len(metadata)==pre['metadata_count']
    sky_all=SkyCoord(metadata.ra,metadata.dec,unit='deg')
    for oid,record in prior.items():
        row=byid[oid]
        object_meta=cas[oid]
        result={'object_id':oid,'protected_ids_suppressed':True,'parent_release':'DR17-301'}
        if 'headers' not in record['frame'] or 'headers' not in record['psfield']:
            result['eligible']=False; result['blocked']='FITS header not accessible'; fields[oid]=result; continue
        for product in ('frame','psfield'):
            header=a.package/f'{oid}-{product}.header'
            assert record[product]['header_sha256']==digest(header)
        header=Header.fromstring((a.package/f'{oid}-frame.header').read_text('ascii'))
        ps=Header.fromstring((a.package/f'{oid}-psfield.header').read_text('ascii'))
        for label in ('RUN','CAMCOL','RERUN'):
            if label in header: assert int(header[label])==row[label.lower()]
            if label in ps: assert int(ps[label])==row[label.lower()]
        for label in ('FRAME','FIELD'):
            if label in header: assert int(header[label])==row['field']
            if label in ps: assert int(ps[label])==row['field']
        expected=['run','camcol','rerun','field']
        assert all(int(object_meta[k])==row[k] for k in expected)
        nx,ny=header['NAXIS1'],header['NAXIS2']
        assert (nx,ny)==(2048,1489)
        w=WCS(header)
        assert w.has_celestial
        ctr=SkyCoord(object_meta['ra'],object_meta['dec'],unit='deg')
        x,y=w.world_to_pixel(ctr)
        assert -.5<x<nx-.5 and -.5<y<ny-.5
        corners=w.pixel_to_world([-.5,nx-.5,nx-.5,-.5],[-.5,-.5,ny-.5,ny-.5])
        cap=float(ctr.separation(corners).arcsec.max()+3.)
        # Use geometry in a local TAN plane and subtract 3 arcsec for metadata/small distortions.
        result.update(field={k:row[k] for k in expected},native_frame_cap_arcsec=cap,
                      native_corners_icrs_deg=np.c_[corners.icrs.ra.deg,corners.icrs.dec.deg].tolist(),
                      center_CAS_radec_deg=[object_meta['ra'],object_meta['dec']],WCS_target_xy_px=[float(x),float(y)],
                      PhotoObjAll_centroid_row_col_px=[object_meta['rowc_r'],object_meta['colc_r']],
                      target_CAS_minus_frame_WCS_xy_px=[float(object_meta['colc_r']-x),float(object_meta['rowc_r']-y)],
                      native_pixel_scale_arcsec=w.proj_plane_pixel_scales()[0].to_value('arcsec'))
        result['frozen_benchmark_bounds_margin_arcsec']={}
        for name,old in row['margins'].items():
            path=root/name
            assert digest(path)==old['sha256']
            result['frozen_benchmark_bounds_margin_arcsec'][name]=old['frame_clearance_arcsec']+pre['candidate_frame_bound_arcsec']-cap
        dr=ctr.separation(sky_all).arcsec
        nearby=np.flatnonzero(dr<2500)
        protect=[i for i in nearby if split(metadata.object_id[i],0,'probe')>=.7 or split(metadata.object_id[i],1729,'s0_splats_gz2')>=.5]
        if protect:
            geometry=rectangle_distance(w,sky_all[protect],nx,ny)
            support=geometry-pre['corpus_protected_cutout_corner_bound_arcsec']-3
            minimum=float(np.min(support))
            intersect=int(np.count_nonzero(support<=0))
            total=int(np.count_nonzero(support<=120))
            # The existing local stamp is centred from truncated acquisition metadata.
            stamp_ctr=SkyCoord(row['ra'],row['dec'],unit='deg')
            stamp_margin=float(np.min(stamp_ctr.separation(sky_all[protect]).arcsec)-2*pre['corpus_protected_cutout_corner_bound_arcsec']-3)
        else:
            minimum=float(2500.-cap-pre['corpus_protected_cutout_corner_bound_arcsec']); intersect=0; total=0; stamp_margin=2200.
        result.update(minimum_GZ2_JEPA_field_clearance_arcsec=minimum,GZ2_JEPA_protected_footprint_intersection_count=intersect,
                      GZ2_JEPA_protected_footprint_within_120_arcsec_count=total,existing_DEV_stamp_minimum_GZ2_JEPA_clearance_arcsec=stamp_margin,
                      eligible=minimum>120 and min(result['frozen_benchmark_bounds_margin_arcsec'].values())>120)
        fields[oid]=result
    passing=[v for v in fields.values() if v['eligible']]
    ranking=max(passing,key=lambda x:x['minimum_GZ2_JEPA_field_clearance_arcsec']) if passing else None
    print(json.dumps({'source_preflight_sha256':digest(a.package/'preflight.json'),'verified':fields,'selected':ranking},indent=2,allow_nan=False))


if __name__=='__main__':
    main()
