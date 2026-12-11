"""Replay frozen M51 split and bound the exact LEGUS catalogue reference grid."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from astropy.coordinates import SkyCoord
from astropy.io.fits import Header
from astropy.wcs import WCS
import numpy as np


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('worktree','package','prior','tracks'):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    experiment=a.worktree/'docs/research/experiments/EXP-0060/m51_candidate_manifest.json'
    earlier=json.loads(experiment.read_text())
    prior=json.loads(a.prior.read_text())
    assert digest(a.tracks)==prior['tracks_sha256']
    archive=json.loads((a.package/'archive.json').read_text())
    assert digest(a.package/'legus.readme')==archive['catalogue_readme_sha256']
    assert archive['catalogue']['table'].endswith('v1_padagb-mwext-avgapcor.tab')
    assert archive['catalogue_table_head']['status']==200
    center=SkyCoord(*earlier['centre_icrs_deg'],unit='deg')
    info={}
    wcs={}
    for band,v in archive['headers'].items():
        assert v['result']=='exact header only' and 'ngc5194_ngc5195' in v['url']
        path=a.package/f'{band}.header'
        assert digest(path)==v['header_sha256']
        h=Header.fromstring(path.read_text('ascii'))
        w=WCS(h)
        nx,ny=h['NAXIS1'],h['NAXIS2']
        assert w.has_celestial and abs(h['CRVAL1']-202.4642)<.001
        positions=w.pixel_to_world([-.5,nx-.5,nx-.5,-.5],[-.5,-.5,ny-.5,ny-.5]).icrs
        distances=center.separation(positions).arcsec
        info[band]={'arcsec_per_pixel_xy':[s.to_value('arcsec') for s in w.proj_plane_pixel_scales()],
                    'shape_xy':[nx,ny],'corner_angles_icrs_degrees':np.c_[positions.ra.deg,positions.dec.deg].tolist(),
                    'max_corner_separation_arcsec':float(distances.max()),'header_sha256':v['header_sha256']}
        wcs[band]=w
    assert len(info)==5
    cap=max(v['max_corner_separation_arcsec'] for v in info.values())+3.
    assert cap<earlier['full_sings_envelope_radius_arcsec']
    split={}
    for name,records in earlier['split_checks'].items():
        path=a.worktree/'datasets/splat_realism_bench'/name
        assert digest(path)==records['sha256']
        assert records['positive_dev_object_or_alias_rows']>0 and records['protected_alias_matches']==0
        clearance=records['min_angular_bounding_footprint_margin_arcsec']+earlier['full_sings_envelope_radius_arcsec']-cap
        assert clearance>earlier['protected_minimum_required_margin_arcsec']
        split[name]={'manifest_sha256':records['sha256'],'positive_object_or_alias_rows':records['positive_dev_object_or_alias_rows'],
                     'protected_alias_matches':0,'bounding_margin_arcsec':clearance}
    with np.load(a.tracks) as f:
        radii=f['radius_arcsec']; phase=f['arm_angle_rad']
    xi=radii*np.cos(phase)
    yi=radii*np.sin(phase)
    dx=np.gradient(xi,radii,axis=1)
    dy=np.gradient(yi,radii,axis=1)
    norm=np.hypot(dx,dy)
    offsets=np.arange(-20,20.01,1.)
    xx=xi[:,:,None]-dy[:,:,None]*offsets/norm[:,:,None]
    yy=yi[:,:,None]+dx[:,:,None]*offsets/norm[:,:,None]
    pa,inc=np.deg2rad([173,22])
    east=xx*np.sin(pa)-yy*np.cos(pa)*np.cos(inc)
    north=xx*np.cos(pa)+yy*np.sin(pa)*np.cos(inc)
    places=SkyCoord(lon=east,lat=north,frame=center.skyoffset_frame(),unit='arcsec').icrs
    cover={}
    for arm in range(2):
        cover[str(arm)]={}
        for lo,hi in [(65.,95.),(95.,125.)]:
            strip=(radii>=lo)&(radii<hi)
            sky=places[arm,strip]
            band_min={}
            for band, w in wcs.items():
                x,y=w.world_to_pixel(sky)
                nx,ny=info[band]['shape_xy']
                edge=np.min(np.stack([x+.5,nx-.5-x,y+.5,ny-.5-y]),axis=0)
                band_min[band]=float(np.min(edge)*min(info[band]['arcsec_per_pixel_xy']))
            cover[str(arm)][f'{int(lo)}-{int(hi)}']={'nearest_geometric_raster_edge_arcsec':band_min}
    output={'catalogue_sky_partition':'DEV, exact released mosaic reference grid verified',
            'm51_admission_sha256':digest(experiment),'preexisting_tracks_sha256':digest(a.tracks),
            'EXP0133_report_sha256':digest(a.prior),'catalogue_documented_reference_grid':'Aligned F555W, NGC 5194/5195 mosaic pair',
            'the_full_field_envelope_arcsec':cap,'split':split,'native_mosaics':info,
            'fixed_arm_track_raster_envelope_coverage_only':cover,'no_new_pixels_or_catalogue_rows_for_this_gate':True,
            'valid_depth_and_chips':'Unknown from raster geometry, filter detection flags and published sensitivity are required'}
    print(json.dumps(output,indent=2,allow_nan=False))


if __name__=='__main__': main()
