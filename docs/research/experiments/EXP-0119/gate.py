"""Verify M61 approved WCS and freeze bounded ESO public catalogue and cube scopes."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS
import numpy as np

OUT=Path(__file__).resolve().parent
CENTER=SkyCoord(185.4788,4.4736,unit="deg")
CENTROID_RADIUS=65.
MAX_SCIENCE_RADIUS=82.
COPT_FWHM=.78
PIXEL=.2
POLY_RA=[185.503948,185.453741,185.453739,185.503949]
POLY_DEC=[4.448735,4.448735,4.498568,4.498568]
MUSE_AP_ID="ADP.2021-07-16T10:20:56.489"
ESO_CAT_ID="ADP.2025-05-14T09:12:30.239"
ESO_COORD="CIRCLE('ICRS',185.4788,4.4736,0.01805555555)"
TABLE="safcat.PHANGS_DR1_NebCat"
TAP="https://archive.eso.org/tap_cat/sync"
COLUMNS=["GAL_NAME","SOURCE_ID","REGION_ID","RAJ2000","DECJ2000","FLAG_EDGE","FLAG_STAR",
         "REGION_AREA","ENVIRONMENT","BPT_NII","BPT_SII","BPT_OI","HA6562_FLUX",
         "HA6562_FLUX_ERR","HA6562_LUM_CORR","HA6562_VEL","HA6562_VEL_ERR"]

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def geom_check(root):
    assets=root/"datasets/splat_realism_bench"
    observation=assets/"iteration16_takeover/m61_matched_resolved_continuum/m61-dr10-south-r.fits"
    docs=root/"docs/research/experiments/EXP-0084"
    prior=docs/"provenance.json"
    prior_meta=json.loads(prior.read_text())
    sys.dont_write_bytecode=True
    sys.path.insert(0,str(docs))
    import verify
    checks=verify.screen(root)
    assert checks==prior_meta["split"]
    frozen=[]
    for item in checks['checked']:
        assert item["sha256"]==digest(assets/item["manifest"])
        assert item['edge_clearance_arcsec']>120
        frozen.append({k:item[k] for k in ('manifest','sha256','edge_clearance_arcsec')})
    assert digest(observation)==prior_meta['data']['sha256']
    with fits.open(observation,mode='readonly') as f:
        sel=WCS(f[0].header).celestial
        nx,ny=tuple(sel.pixel_shape)
        sx=np.arange(-.5,nx+.5,1)
        sy=np.arange(-.5,ny+.5,1)
        edges=sel.pixel_to_world(np.r_[sx,sx,np.repeat([-.5,nx-.5],len(sy))],
                                 np.r_[np.repeat([-.5,ny-.5],len(sx)),sy,sy])
        actual=float(CENTER.separation(edges).arcsec.max())
        assert abs(actual-prior_meta['data']['max_edge_radius_arcsec'])<1e-5
    def margin(sky):
        x,y=sel.world_to_pixel(sky)
        edges_px=np.stack([x+.5,nx-.5-x,y+.5,ny-.5-y],axis=0)
        # The approved gnomonic WCS's exact angular scale near this tiny field.
        pix_scale=float(prior_meta['data']['sampling_arcsec'])
        outcome=float(edges_px.min()*pix_scale)
        assert np.all(np.isfinite(edges_px)) and outcome>0
        return outcome
    angles=np.linspace(0,2*np.pi,8193)*u.rad
    tight_margin=margin(CENTER.directional_offset_by(angles,MAX_SCIENCE_RADIUS*u.arcsec))
    catalogue_margin=margin(CENTER.directional_offset_by(angles,CENTROID_RADIUS*u.arcsec))
    muse=SkyCoord(POLY_RA,POLY_DEC,unit='deg')
    position=muse.transform_to(CENTER.skyoffset_frame())
    x,y=position.lon.arcsec,position.lat.arcsec
    axis_bounds=[float(x.min()),float(x.max()),float(y.min()),float(y.max())]
    minimum_muse_half_side=min(-axis_bounds[0],axis_bounds[1],-axis_bounds[2],axis_bounds[3])
    assert minimum_muse_half_side>MAX_SCIENCE_RADIUS+3*COPT_FWHM
    assert tight_margin>30 and catalogue_margin>50
    statement="SELECT "+",".join(COLUMNS)+" FROM "+TABLE
    requested=(statement+" WHERE GAL_NAME='NGC4303' AND "
        "1=CONTAINS(POINT('ICRS',RAJ2000,DECJ2000),"+ESO_COORD+")"
        " ORDER BY REGION_ID")
    return {"id":"EXP-0119", "centre_icrs_deg":[CENTER.ra.deg,CENTER.dec.deg],
            "catalogue_max_sky_radius_arcsec":CENTROID_RADIUS,
            "cube_max_sky_radius_arcsec":MAX_SCIENCE_RADIUS,
            "catalogue_vs_cube_aperture_margin_arcsec":MAX_SCIENCE_RADIUS-CENTROID_RADIUS,
            "nearest_exp0084_edge_to_catalogue_radius_tan_arcsec":catalogue_margin,
            "nearest_exp0084_edge_to_cube_cap_tan_arcsec":tight_margin,
            "exp0084_actual_max_circumradius_arcsec":actual,
            "exp0084_fits_sha256":digest(observation),"exp0084_provenance_sha256":digest(prior),
            "approved_dev_rows":checks["approved_dev_rows"],"frozen_safety":frozen,
            "bounding_muse_polygon_icrs_degrees":list(zip(POLY_RA,POLY_DEC)),
            "muse_obs_core_approx_axis_bounds_east_north_arcsec":axis_bounds,
            "nominal_muse_envelope_margin_beyond_82_arcsec":minimum_muse_half_side-MAX_SCIENCE_RADIUS,
            "nominal_muse_full_polygon_margin_to_exp0084_tan_edges_arcsec":margin(muse),
            "muse_copt_psf_fwhm_arcsec":COPT_FWHM,
            "muse_nominal_sampling_arcsec":PIXEL,
            "prospective_containment_margin_arcsec":3*COPT_FWHM,
            "tap_endpoint":TAP,"exact_bounded_adql":requested,
            "muse_artifact_id":MUSE_AP_ID,"muse_catalogue_file_id":ESO_CAT_ID,
            "cube_service_scope":"No request made. Bound full returned WCS, including square corners and pixel rounding, inside 82 arcsec. A centred 57 arcsec circle yields up to ~81 arcsec corner reach if the service crops to its enclosing square.",
            "full_region_status":"Blocking for true regions: no verified bounded segmentation-mask service or identical valid spaxel mask. Catalogue REGION_AREA cannot prove full containment."}

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("worktree",type=Path)
    a=p.parse_args()
    result=geom_check(a.worktree.resolve())
    (OUT/"gate.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))
