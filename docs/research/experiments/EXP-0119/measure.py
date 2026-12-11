"""Count bounded, quality-filtered M61 nebular centres and describe their spacing."""
import argparse
import hashlib
import json
from pathlib import Path

from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS
import numpy as np
import astropy.units as u
from scipy.ndimage import distance_transform_edt, map_coordinates
from scipy.spatial import cKDTree
import matplotlib.pyplot as plt

OUT=Path(__file__).resolve().parent
GALACTIC_CENTER=SkyCoord(185.47888,4.47374,unit="deg")
DISTANCE_MPC=17.
PA,INC=np.deg2rad([312.4,23.5])
SEED=1190084

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def summarize(x):
    z=np.asarray(x)
    z=z[np.isfinite(z)]
    return np.quantile(z,[.16,.5,.84]).tolist() if len(z) else None

def point_distribution(points, sky_edge, disk_edge, select, rng):
    inside=points[select]
    if len(inside)<2:
        return {"count":len(inside)}
    distance=cKDTree(inside).query(inside,k=2)[0][:,1]
    secure=(distance<sky_edge[select])&(distance<disk_edge[select])
    # Spatial sensitivity only; this is an assumed error, not catalogue calibration.
    med=[]
    for _ in range(240):
        perturbed=inside+rng.normal(0,.1,size=inside.shape)
        med.append(np.median(cKDTree(perturbed).query(perturbed,k=2)[0][:,1]))
    return {"count":len(inside),"nearest_disk_separation_min_arcsec":float(distance.min()),
            "nearest_disk_separation_16_50_84_arcsec_uncensored":summarize(distance),
            "num_nearest_distances_within_known_optical_and_aperture_support":int(secure.sum()),
            "internal_nearest_disk_separation_16_50_84_arcsec":summarize(distance[secure]),
            "median_disk_nn_under_0p10arcsec_per_coord_noise_16_50_84":summarize(med)}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("worktree",type=Path)
    a=p.parse_args()
    g=json.loads((OUT/"gate.json").read_text())
    provenance=json.loads((OUT/"catalogue_provenance.json").read_text())
    source=OUT/"m61-nebulae-65arcsec.csv"
    assert digest(source)==provenance["csv_sha256"]
    assert digest(OUT/"gate.json")==provenance["gate_sha256"]
    cat=np.genfromtxt(source,delimiter=",",names=True,dtype=None,encoding="utf-8")
    sky=SkyCoord(cat["RAJ2000"],cat["DECJ2000"],unit="deg")
    centre=SkyCoord(*g["centre_icrs_deg"],unit="deg")
    radial_sky=centre.separation(sky).arcsec
    assert radial_sky.max()<=g["catalogue_max_sky_radius_arcsec"]
    pixels=a.worktree/"datasets/splat_realism_bench/iteration16_takeover/m61_matched_resolved_continuum/m61-dr10-south-r.fits"
    assert digest(pixels)==g["exp0084_fits_sha256"]
    with fits.open(pixels) as f:
        im,ivar,bits=[hd.data for hd in f]
        w=WCS(f[0].header).celestial
        quality=np.isfinite(im)&np.isfinite(ivar)&(ivar>0)
        quality&=(bits&sum(1<<i for i in (1,3,6,11)))==0
    x,y=w.world_to_pixel(sky)
    xi,yi=np.rint(x).astype(int),np.rint(y).astype(int)
    good=np.array(quality[yi,xi],dtype=bool)
    shape=quality.shape
    canvas_margin=np.minimum.reduce([x+.5,y+.5,shape[1]-.5-x,shape[0]-.5-y])*.30
    distance=distance_transform_edt(quality)*.30
    # Subtract a full pixel from EDT to leave clearance for subpixel evaluation and cell edges.
    optical_around=np.minimum(canvas_margin,map_coordinates(distance,(y,x),order=0)-.30)
    roundtrip=w.pixel_to_world(x,y).separation(sky).arcsec
    physical_pc_arcsec=DISTANCE_MPC*1e6*np.deg2rad(1/3600)
    offsets=sky.transform_to(GALACTIC_CENTER.skyoffset_frame())
    east,north=offsets.lon.arcsec,offsets.lat.arcsec
    major=east*np.sin(PA)+north*np.cos(PA)
    minor=(-east*np.cos(PA)+north*np.sin(PA))/np.cos(INC)
    points=np.column_stack((major,minor))
    disk_rad=np.linalg.norm(points,axis=1)
    cube_boundary_clearance=np.minimum(optical_around,g["cube_max_sky_radius_arcsec"]-radial_sky)
    flag=(cat["FLAG_EDGE"]==0)&(cat["FLAG_STAR"]==0)
    bpt=(cat["BPT_NII"]==0)&(cat["BPT_SII"]==0)&(cat["BPT_OI"]==0)
    flux,err=cat["HA6562_FLUX"],cat["HA6562_FLUX_ERR"]
    velocity,velocity_err=cat["HA6562_VEL"],cat["HA6562_VEL_ERR"]
    finite=(np.isfinite(flux)&np.isfinite(err)&(flux>0)&(err>0)&np.isfinite(velocity)
            &np.isfinite(velocity_err)&(velocity_err>0)&np.isfinite(cat["REGION_AREA"])&(cat["REGION_AREA"]>0))
    snr=np.divide(flux,err,out=np.full_like(flux,np.nan),where=finite)
    eligible=flag&bpt&finite&(snr>=5)&good
    guard=g["prospective_containment_margin_arcsec"]
    sphere_clearance=np.minimum(optical_around-guard,g["catalogue_max_sky_radius_arcsec"]-radial_sky)
    proxy_radius=np.sqrt(cat["REGION_AREA"]/np.pi)*g["muse_nominal_sampling_arcsec"]
    safe_centroid=eligible&(cube_boundary_clearance>=guard)
    proxy_pass=safe_centroid&(proxy_radius+guard<=cube_boundary_clearance)
    luminosity=cat["HA6562_LUM_CORR"]
    loglum=np.log10(np.where(luminosity>0,luminosity,np.nan))
    strata={"all_qualified":safe_centroid,"archive_arm_5_or_6":safe_centroid&np.isin(cat["ENVIRONMENT"],[5,6]),
            "main_arm_environment_6_3p8_to_5p0_kpc":safe_centroid&(cat["ENVIRONMENT"]==6)&
              (disk_rad*physical_pc_arcsec>=3800)&(disk_rad*physical_pc_arcsec<5000),
            "interarm_environment_7_3p8_to_5p0_kpc":safe_centroid&(cat["ENVIRONMENT"]==7)&
              (disk_rad*physical_pc_arcsec>=3800)&(disk_rad*physical_pc_arcsec<5000)}
    rng=np.random.default_rng(SEED)
    center_x,center_y=w.world_to_pixel(centre)
    yy,xx=np.indices(quality.shape)
    radial_grid=np.hypot(xx-center_x,yy-center_y)*.30
    total_pixels=radial_grid<=g["catalogue_max_sky_radius_arcsec"]
    coverage={"sampling_note":"DECam TAN cell centres approximate fractional aperture area; MUSE valid spaxels not tested.",
              "nominal_65arcsec_pixel_count":int(total_pixels.sum()),
              "valid_DECam_quality_area_fraction_in_65arcsec":float(quality[total_pixels].mean()),
              "valid_DECam_quality_area_fraction_with_3MUSE_FWHM_margin_in_65arcsec":float(
                  np.count_nonzero(total_pixels&(distance-.30>=guard))/total_pixels.sum())}
    output={"footprint_coverage":coverage,"counts":{"all_source_centroids":len(cat),"on_valid_independent_DECam_r":int(good.sum()),
                      "unflagged":int(flag.sum()),"all_three_BPT_star_formation_unflagged":int((flag&bpt).sum()),
                      "valid_r_and_SNR5_uncertainties_and_strict_class":int(eligible.sum()),
                      "qualify_centroid_and_3FWHM_continuum_mask_margin":int(safe_centroid.sum()),
                      "also_pass_equivalent_area_radius_proxy":int(proxy_pass.sum()),
                      "full_segmentation_containment_verified":0},
            "beam_and_geometry":{"copt_fwhm_pc":g["muse_copt_psf_fwhm_arcsec"]*physical_pc_arcsec,
                                 "scale_pc_per_arcsec":physical_pc_arcsec,"inc_deg":float(np.rad2deg(INC)),
                                 "pa_deg":float(np.rad2deg(PA)),
                                 "sky_roundtrip_max_arcsec":float(roundtrip.max())},
            "catalogue_hash":digest(source),"reference_mask_continuum_hash":digest(pixels),
            "position_sensitivity_seed":SEED,"point_groups":{}}
    for key,select in strata.items():
        # A projected sky clearance is a conservative floor on distance
        # to the same sky boundary measured in the inclined galaxy plane.
        disk_cut=sphere_clearance.copy()
        if "3p8_to_5p0" in key:
            around=np.minimum(disk_rad-3800/physical_pc_arcsec,5000/physical_pc_arcsec-disk_rad)
            disk_cut=np.minimum(disk_cut,around)
        position=point_distribution(points,sphere_clearance,disk_cut,select,rng)
        # The arm and interarm environment-mask borders are unavailable.
        if key!="all_qualified":
            position.pop("num_nearest_distances_within_known_optical_and_aperture_support",None)
            position.pop("internal_nearest_disk_separation_16_50_84_arcsec",None)
        classification={str(int(v)):int(np.count_nonzero(select&(cat["ENVIRONMENT"]==v)))
                        for v in np.unique(cat["ENVIRONMENT"][select]) if np.isfinite(v)}
        output["point_groups"][key]={**position,"environment_counts":classification,
          "disk_radius_16_50_84_kpc":summarize(disk_rad[select]*physical_pc_arcsec/1000),
          "region_equivalent_area_radius_16_50_84_arcsec_proxy":summarize(proxy_radius[select]),
          "reported_flux_to_error_16_50_84":summarize(snr[select]),
          "velocity_offset_16_50_84_km_s":summarize(velocity[select]),
          "reported_velocity_uncertainty_16_50_84_km_s":summarize(velocity_err[select]),
          "catalogue_log_corrected_Halpha_lum_16_50_84":summarize(loglum[select]),
          "log_corrected_Halpha_lum_at_least_38p5_count":int(np.count_nonzero(select&(loglum>=38.5)))}
    plot(centre,w,im,quality,x,y,safe_centroid,cat["ENVIRONMENT"],g)
    (OUT/"measurement.json").write_text(json.dumps(output,indent=2,allow_nan=False)+"\n")
    print(json.dumps(output,indent=2,allow_nan=False))


def plot(centre,w,im,good,x,y,select,env,g):
    cx,cy=w.world_to_pixel(centre)
    yy,xx=np.indices(im.shape)
    radius=np.hypot(xx-cx,yy-cy)*.30
    display=np.where(good,im,np.nan)
    floor,high=np.nanpercentile(display[radius<85],[5,99.8])
    native=np.arcsinh(np.maximum((display-floor)/(high-floor),0)*4)
    f,ax=plt.subplots(1,1,figsize=(7,6.5),constrained_layout=True)
    ax.imshow(native,origin='lower',cmap='gray',vmin=0,vmax=np.arcsinh(4))
    for mask,name,color in [
        (select&np.isin(env,[5,6]),'Strict H II, arm labels 5–6','#ffd47b'),
        (select&(env==7),'Strict H II, interarm label 7','#88e6fa'),
        (select&~np.isin(env,[5,6,7]),'Strict H II, other labels','#b3f9ae')]:
        ax.scatter(x[mask],y[mask],s=8,facecolors='none',edgecolors=color,linewidths=.55,label=name)
    pa=np.linspace(0,2*np.pi,1025)
    for angular,label,sty in [(65,'65″ ESO centroid cone','-'),(82,'82″ envelope cap (metadata only)','--')]:
        feature=centre.directional_offset_by(pa*u.rad,angular*u.arcsec)
        bx,by=w.world_to_pixel(feature)
        ax.plot(bx,by,sty,color='white',alpha=.9,lw=.75,label=label)
    ax.set_xlim(cx-300,cx+300)
    ax.set_ylim(cy-300,cy+300)
    ax.set_xlabel("Approved DECam tangent grid x (east left)")
    ax.set_ylabel("Approved DECam tangent grid y (north up)")
    ax.set_title("M61 DEV • MUSE H II catalogue centres on DECam r")
    f.suptitle("Legacy Surveys / D. Lang (Perimeter Institute) • ESO PHANGS-MUSE", fontsize=9)
    legend=ax.legend(loc='upper right',fontsize=7,framealpha=.85)
    f.savefig(OUT/'centroid_overlay.png',dpi=145)
    plt.close(f)

if __name__=="__main__":
    main()
