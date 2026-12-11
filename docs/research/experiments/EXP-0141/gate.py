"""Metadata-only split, WCS and common-footprint screen for M51 FEAST."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS
from matplotlib.path import Path as Polygon
import numpy as np


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def offsets(world,pivot):
    offset=world.icrs.transform_to(pivot.skyoffset_frame())
    return np.stack([offset.lon.wrap_at('180d').arcsec,offset.lat.arcsec],axis=-1)


def region_points(stcs,pivot):
    fields=stcs.replace('POLYGON','').replace('ICRS','').split()
    points=np.array([float(v) for v in fields]).reshape(-1,2)
    return offsets(SkyCoord(*points.T,unit='deg'),pivot)


def signed_to_polygon(points,outline):
    starts=outline
    ends=np.roll(outline,-1,axis=0)
    vectors=ends-starts
    rel=points[:,None,:]-starts
    norm2=np.sum(vectors**2,axis=1)
    fractions=np.clip(np.sum(rel*vectors,axis=2)/norm2,0,1)
    distances=np.min(np.linalg.norm(rel-fractions[:,:,None]*vectors,axis=2),axis=1)
    inside=Polygon(np.vstack([outline,outline[:1]])).contains_points(points)
    return np.where(inside,distances,-distances)


def geometry(a):
    rows=json.loads((a.package/'records.json').read_text())
    headers=json.loads((a.package/'headers.json').read_text())
    prior=json.loads(a.exp0136.read_text())
    continuum=json.loads(a.exp0133.read_text())
    assert digest(a.exp0133)==prior['exp0133_report_sha256']
    assert digest(a.fits)==continuum['fits_sha256']
    assert digest(a.tracks)==continuum['tracks_sha256']
    prior_split_path=a.worktree/'docs/research/experiments/EXP-0060/m51_candidate_manifest.json'
    assert digest(prior_split_path)==prior['previous_DEV_admission_manifest_sha256']
    previous=json.loads(prior_split_path.read_text())
    pivot=SkyCoord(*prior['candidate']['centre_icrs_deg'],unit='deg')
    centre=SkyCoord(*previous['centre_icrs_deg'],unit='deg')
    box=SkyCoord(*np.array(prior['candidate']['exact_box_corners_icrs_deg']).T,unit='deg')
    hw=np.asarray(prior['candidate']['proposed_tangent_box_width_arcsec'])/2
    coverage_mesh=np.stack(np.meshgrid(np.arange(-hw[0]+.125,hw[0],.25),
                                        np.arange(-hw[1]+.125,hw[1],.25)),axis=-1).reshape(-1,2)
    result={'footprint_only':True,'exact_pixels_opened':False,'M51_exp0136_gate_sha256':digest(a.exp0136),'exp0133_report_sha256':digest(a.exp0133),
            'target_box_icrs_deg':[pivot.ra.deg,pivot.dec.deg],'box_halfwidth_arcsec':hw.tolist(),
            'previous_split_replayed':{},'details':{},'cell_coverage':{}}
    mesh_dist=[]
    jw_polygons=[]
    envelope_max=0.
    for row in rows['observations']:
        band=row['filters']
        assert row['target_name']=='NGC5194-NIRCAM' and row['dataRights']=='PUBLIC'
        h= a.package/f'{band}-hdu1.header'
        assert digest(h)==headers[band]['hdu1_sha256']
        source=fits.Header.fromstring(h.read_text('ascii'))
        w=WCS(source)
        nx,ny=source['NAXIS1'],source['NAXIS2']
        corner_x=[-.5,nx-.5,nx-.5,-.5]
        corner_y=[-.5,-.5,ny-.5,ny-.5]
        local_corners=w.pixel_to_world(corner_x,corner_y).icrs
        cap=float(centre.separation(local_corners).arcsec.max()+3.)
        envelope_max=max(envelope_max,cap)
        footprint=region_points(source['S_REGION'],pivot)
        archive_polygon=region_points(row['s_region'],pivot)
        pixel_box=np.column_stack(w.world_to_pixel(box)).tolist()
        footprint_clearance=signed_to_polygon(coverage_mesh,footprint)
        archive_clearance=signed_to_polygon(coverage_mesh,archive_polygon)
        distance=np.minimum(footprint_clearance,archive_clearance)
        mesh_dist.append(distance)
        jw_polygons.extend([footprint,archive_polygon])
        result['details'][band]={'dataURL':row['dataURL'],'nominal_mast_exposure_s':row['t_exptime'],
                                 'WCS_corner_icrs_deg':np.column_stack([local_corners.ra.deg,local_corners.dec.deg]).tolist(),
                                 'max_whole_raster_envelope_cap_arcsec':cap,
                                 'native_arcsec_per_pixel':float(abs(source['CDELT1']*3600)),
                                 'target_pixel_xy_0_indexed':[float(v) for v in w.world_to_pixel(pivot)],
                                 'target_POLYGON_clearance_arcsec':float(min(signed_to_polygon(np.zeros((1,2)),f)[0] for f in [footprint,archive_polygon])),
                                 'target_box_corner_xy_0_indexed':pixel_box,
                                 'target_box_area_fraction_inside_archived_footprints':float((distance>0).mean())}
    assert len(result['details'])==3
    assert envelope_max<previous['full_sings_envelope_radius_arcsec']
    for name,old in previous['split_checks'].items():
        current=a.worktree/'datasets/splat_realism_bench'/name
        assert digest(current)==old['sha256']
        assert old['positive_dev_object_or_alias_rows']>0 and old['protected_alias_matches']==0
        result['previous_split_replayed'][name]={'sha256':old['sha256'],'approved_object_rows':old['positive_dev_object_or_alias_rows'],
                                               'minimum_new_clearance_bound_arcsec':old['min_angular_bounding_footprint_margin_arcsec']+
                                               previous['full_sings_envelope_radius_arcsec']-envelope_max}
    common=np.min(mesh_dist,axis=0)
    result['common_target_box_fraction_by_footprint_margin_arcsec']={str(v):float((common>v).mean()) for v in [0.,.2,6.]}
    with np.load(a.tracks) as cached:
        r=cached['radius_arcsec']
        phase=cached['arm_angle_rad'][1]
    with fits.open(a.fits) as data:
        optical=WCS(data['I'].header)
    subset=(r>=65.)&(r<=152.)
    cx=r*np.cos(phase)
    cy=r*np.sin(phase)
    dx=np.gradient(cx,r); dy=np.gradient(cy,r)
    n=np.hypot(dx,dy)
    along=np.r_[0.,np.cumsum(continuum['pc_per_arcsec']*np.hypot(np.diff(cx[subset]),np.diff(cy[subset]))) ]
    edges=np.r_[0.,(along[1:]+along[:-1])/2,along[-1]]
    cross=np.arange(-24.,24.01,.5)
    x=cx[subset,None]-dy[subset,None]*cross/n[subset,None]
    y=cy[subset,None]+dx[subset,None]*cross/n[subset,None]
    pa,inc=np.radians([173.,22.])
    x0,y0=optical.world_to_pixel(centre)
    sky=optical.pixel_to_world(x0-(x*np.sin(pa)-y*np.cos(pa)*np.cos(inc))/.305,
                               y0+(x*np.cos(pa)+y*np.sin(pa)*np.cos(inc))/.305)
    shape=x.shape
    points=offsets(sky,pivot).reshape(-1,2)
    signed=np.min([signed_to_polygon(points,p) for p in jw_polygons],axis=0).reshape(shape)
    prefixed = {row['start_pc']: row for row in continuum['arms']['1']['cases']['125']['cells']}
    result['compact_10arcsec_box_minimum_footprint_margin_arcsec']={}
    for start in prior['candidate']['arclength_cells_starts_pc']:
        known_centre=SkyCoord(*prefixed[start]['centre_icrs_deg'],unit='deg')
        local=np.arange(-5,5.01,.2)
        off=np.stack(np.meshgrid(local,local),axis=-1).reshape(-1,2)
        known_sky=SkyCoord(lon=off[:,0],lat=off[:,1],frame=known_centre.skyoffset_frame(),unit='arcsec')
        points=offsets(known_sky,pivot)
        result['compact_10arcsec_box_minimum_footprint_margin_arcsec'][str(start)]=float(
            min(signed_to_polygon(points,p).min() for p in jw_polygons))
        overlap=np.maximum(0.,np.minimum(edges[1:],start+250)-np.maximum(edges[:-1],start))
        data={}
        for margin in [.2,6.]:
            rows_at_margin={}
            for half,far in [(8,(12,20)),(11,(16,24))]:
                strips={'core':np.abs(cross)<=half,'positive_flank':(cross>=far[0])&(cross<=far[1]),
                        'negative_flank':(cross<=-far[0])&(cross>=-far[1])}
                rows_at_margin[str(half)]={label:float(np.average((signed[:,use]>margin).mean(axis=1),weights=overlap))
                                           for label,use in strips.items()}
            rows_at_margin['symmetric_core_only']={str(half):float(np.average(
                (signed[:,np.abs(cross)<=half]>margin).mean(axis=1),weights=overlap))
                for half in [6.,7.,7.5]}
            data[str(margin)]=rows_at_margin
        result['cell_coverage'][str(start)]=data
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('worktree','package','exp0136','exp0133','fits','tracks'):
        p.add_argument(name,type=Path)
    print(json.dumps(geometry(p.parse_args()),indent=2,allow_nan=False))


if __name__=='__main__':
    main()
