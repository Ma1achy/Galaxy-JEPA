"""Matched optical rerun of the positively split-verified SDSS target and M51."""
import json
from pathlib import Path
import os
import sys

from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
import matplotlib.pyplot as plt
import numpy as np

from gz2_measure import ROOT,deproject_coords,light_major_axis,summarize,method

SPLAT=Path(sys.argv[1]).resolve()
OID="1237664837006262458"
ARCHIVE_URL=("https://www.legacysurvey.org/viewer/fits-cutout?"
             "ra=140.7243&dec=29.32902&size=256&pixscale=0.300&"
             "layer=ls-dr10-south&bands=r&invvar=1&maskbits=1")
SAMPLE_RADIUS=np.arange(2700.,6200.+1e-6,250.)
M51_SCALE=8.58e6*np.deg2rad(1./3600)
SCALE=.300

def get_planes(pixels,good,native,target,pa,inc,center,scale,phys):
    image,mask=method.analysis_image(pixels,good,np.sqrt(max(0,target**2-native**2)),scale)
    xy=deproject_coords(center,scale,phys,pa,inc)
    return method.polar(image,mask,xy)

def select_psf(image, ivar, valid, sampling):
    """Fit isolated candidate compact cores. Report effective image resolution."""
    detail = image - gaussian_filter(image, 5)
    margin = 12
    rows, cols = np.indices(image.shape)
    peaks = (detail == maximum_filter(detail, size=7)) & (detail > .013)
    peaks &= (rows > margin) & (cols > margin)
    peaks &= (rows < image.shape[0] - margin) & (cols < image.shape[1] - margin)
    cells = np.column_stack(np.where(peaks))
    distances = cKDTree(cells).query(cells, k=2)[0][:, 1]
    intensities = detail[tuple(cells.T)]
    # Avoid crowded galaxy center and select high-contrast finite candidates.
    outside = np.linalg.norm(cells - (np.array(image.shape) - 1) / 2, axis=1) > 48
    selected = cells[(distances > 13) & outside & (intensities > .014) & (intensities < 3.0)]
    grid_y, grid_x = np.mgrid[-6:7,-6:7]
    records = []
    for row, col in selected:
        slc = np.s_[row-6:row+7, col-6:col+7]
        if valid[slc].mean() < .99:
            continue
        z = image[slc]
        background = float(np.median(z[np.hypot(grid_x, grid_y) >= 5]))
        signal = float(z[6, 6]) - background
        if signal <= .014:
            continue
        weights = np.sqrt(ivar[slc])
        weights /= np.median(weights)
        def residual(params):
            center_x, center_y, amplitude, sx, sy, angle, base, bx, by = params
            dx, dy = grid_x - center_x, grid_y - center_y
            along = np.cos(angle) * dx + np.sin(angle) * dy
            across = -np.sin(angle) * dx + np.cos(angle) * dy
            model = base + bx * grid_x + by * grid_y
            model += amplitude * np.exp(-.5 * ((along / sx)**2 + (across / sy)**2))
            return ((model - z) * weights).ravel()
        fit = least_squares(residual,
                            [0, 0, signal, 1.5, 1.5, 0, background, 0, 0],
                            bounds=([-1.5,-1.5,.006,.8,.8,-np.pi,-np.inf,-np.inf,-np.inf],
                                    [1.5,1.5,4,4.5,4.5,np.pi,np.inf,np.inf,np.inf]),
                            loss="soft_l1", f_scale=.02)
        dx, dy, amp, sx, sy, _, _, _, _ = fit.x
        relative_rmse = np.sqrt(np.mean(fit.fun**2)) / amp
        if (not fit.success or relative_rmse > .22 or max(sx, sy) / min(sx, sy) > 1.35
            or min(sx, sy) < .85 or max(sx, sy) > 4 or max(abs(dx), abs(dy)) > 1.25):
            continue
        records.append([float(col+dx),float(row+dy),float(2.35482 * sampling * np.sqrt(sx * sy)),
                        float(relative_rmse)])
    detections = np.asarray(records)
    result = {"fit":"elliptical Gaussian plus local plane over 13x13 stamps",
              "potential_compact_sources":len(selected), "accepted_fits":len(records),
              "individual_columns":["x", "y", "geometric_fwhm_arcsec", "weighted_rms_over_peak"]}
    if len(records):
        result.update({"fwhm_p16_p50_p84_arcsec":np.percentile(detections[:,2],[16,50,84]).tolist(),
                       "median_fit_weighted_rms_over_peak":float(np.median(detections[:,3]))})
    return result, detections

def main():
    data=json.loads((ROOT/"gz2_measurements.json").read_text())["analyses"][OID]
    row=data["metadata"]
    assert row["positive_split"]=="probe-train / Splat DEV"
    assert row["min_existing_manifest_clearance_after_72arcsec_envelope_arcsec"]>120
    legacy=ROOT/"gz2-candidate-legacy-r.fits"
    with fits.open(legacy) as hdus:
        assert len(hdus)==3
        assert tuple(h.header["IMAGETYP"] for h in hdus)==("IMAGE","INVVAR","MASKBITS")
        assert hdus[0].header["BANDS"]=="r" and hdus[0].header["VERSION"]=="DR10-south"
        im,iv,maskbits=[h.data.astype(dtype) for h,dtype in zip(hdus,(float,float,int))]
        assert im.shape==(256,256) and im.shape==iv.shape==maskbits.shape
        corners=[[-.5,-.5],[255.5,-.5],[255.5,255.5],[-.5,255.5]]
        sky=WCS(hdus[0].header).celestial
        xs,ys=np.transpose(corners)
        exact=sky.pixel_to_world(xs,ys)
        for hdu in hdus[1:]:
            assert exact.separation(WCS(hdu.header).celestial.pixel_to_world(xs,ys)).arcsec.max()<1e-6
        aim=SkyCoord(row["ra"],row["dec"],unit="deg")
        fov=aim.separation(exact).arcsec.max()
        assert fov<55. and fov<72.
        point=sky.world_to_pixel(aim)
    rbits=sum(1<<i for i in (1,3,6,11))
    good=np.isfinite(im)&np.isfinite(iv)&(iv>0)&((maskbits&rbits)==0)
    # Fit compact cores outside 14.4 arcsec using a local contrast floor.
    fit,detections=select_psf(im,iv,good,SCALE)
    np.savetxt(ROOT/"legacy_compact_fits.csv",detections,delimiter=",",
               header="x,y,fwhm_arcsec,weighted_rms_over_peak")
    m51p=SPLAT/"datasets/splat_realism_bench/iteration16_takeover/m51_sings_dev/m51_sings_dev_common.fits"
    m51_manifest=SPLAT/"docs/research/experiments/EXP-0060/sings_analysis_provenance.json"
    assert method.digest(m51p)==json.loads(m51_manifest.read_text())["common_artifact_sha256"]
    with fits.open(m51p,checksum=True) as hdus:
        m51=hdus["R"].data.astype(float)
        m51_mask=hdus["ANALYSIS_ANNULUS"].data.astype(bool)&np.isfinite(m51)
        m51_center=WCS(hdus["R"].header).world_to_pixel(method.M51_CENTRE)
    sdss_src=Path(os.environ["ROSSE_GZ2_PROBE_ROOT"])/f"{OID}.fits"
    assert method.digest(sdss_src)==data["native_source_sha256"]
    with fits.open(sdss_src) as hdus:
        sdss=hdus[0].data[1].astype(float)
        sdss_quality=np.isfinite(hdus[0].data).all(axis=0)&~(hdus[0].data==0).all(axis=0)
    major,q=light_major_axis(im,point,row["petroRad_r"]*SCALE/.396)
    pc_per_arcsec=row["pc_per_arcsec_model"]
    method.RADIUS=SAMPLE_RADIUS
    method.U=np.log(method.RADIUS)
    method.DISK_X=method.RADIUS[:,None]*np.cos(method.PHI)
    method.DISK_Y=method.RADIUS[:,None]*np.sin(method.PHI)
    method.BLOCK_ID=np.floor((method.RADIUS-2700)/500).astype(int)
    method.STRATA=((2700.,3800.),(3800.,5000.),(5000.,6210.))
    inc=data["catalog_projected_exp_r_inclination_deg"]
    beam_products={
        "m51_src_sha256":method.digest(m51p),"m51_manifest_sha256":method.digest(m51_manifest),
        "source_url":ARCHIVE_URL,"acquired_utc_date":"2026-12-11",
        "source_legacy_sha256":method.digest(legacy),"source_sdss_sha256":method.digest(sdss_src),
        "source_prior_shortlist_sha256":method.digest(ROOT/"gz2_near_shortlist.json"),
        "legacy_sampling_arcsec":SCALE,"legacy_actual_max_corner_arcsec":fov,
        "legacy_actual_finite_image_fraction":float(np.isfinite(im).mean()),
        "legacy_quality_mask_positive_iv_reject_1_3_6_11_fraction":float(good.mean()),
        "legacy_empirical_compact_core_fit":fit,"sdss_objid":OID,
        "legacy_moment_image_PA_deg":major,"legacy_moment_image_axis_ratio":q,
        "radius_pc":SAMPLE_RADIUS.tolist(),"target_pc_to_result":{}}
    stc=fit.get("fwhm_p16_p50_p84_arcsec")
    if fit["accepted_fits"]<4:
        print("Too few pointlike fits for measured local PSF",fit)
        stc=None
    beam_list=[550]
    if stc and stc[-1]*pc_per_arcsec<450:
        beam_list.insert(0,450)
    fig,axes=plt.subplots(1,3,figsize=(12,4.3),constrained_layout=True)
    p=64
    adjusted=gaussian_filter(im,4)-gaussian_filter(im,25)
    for ax,values, title in [(axes[0],im,"DECam r continuum"),(axes[1],adjusted,"3–18″ scale-filtered structure")]:
        cut=values[128-p:128+p,128-p:128+p]
        lim=np.percentile(cut,[6,96])
        ax.imshow(cut,origin='lower',vmin=lim[0],vmax=lim[1],cmap='gray')
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
    if not stc or 550/pc_per_arcsec < stc[-1]:
        # A small field can leave only a few useful compact cores. Preserve QA
        # and keep the safer comparison on the survey-provided SDSS seeing.
        beam_products["legacy_limit"]="Insufficient local stellar-core evidence for controlled homogenization."
    for beam in beam_list:
        m51_image,m51_use=method.analysis_image(m51,m51_mask,
                                                  np.sqrt((beam/M51_SCALE)**2-1.596**2),.305)
        m51_xy=method.observed_xy(method.DISK_X/M51_SCALE,method.DISK_Y/M51_SCALE,m51_center,.305)
        base={"M51 SINGS R":method.polar(m51_image,m51_use,m51_xy)}
        if beam>=row["native_sdss_fwhm_pc_model"]:
            base["Target SDSS r"]=get_planes(sdss,sdss_quality,row["psfWidth_r"],beam/pc_per_arcsec,
                                              data["image_moment_major_axis_deg_relative_to_col"],
                                              inc,(127.5,127.5),.396,pc_per_arcsec)
        poses={}
        if stc and beam/pc_per_arcsec>=stc[-1]:
            for label,(dp,di) in {"nominal":(0,0),"PA +10":(10,0),"PA -10":(-10,0),
                               "incl +5":(0,5),"incl -5":(0,-5)}.items():
                poses[label]=get_planes(im,good,stc[1],beam/pc_per_arcsec,major+dp,inc+di,point,SCALE,pc_per_arcsec)
            base["Target DECam r"]=poses["nominal"]
        common=np.logical_and.reduce([v for _,v in base.values()])
        multiple=common.copy()
        for _,quality in poses.values():
            multiple &= quality
        measures={k:summarize(method.measure(v,multiple,True)) for k,(v,_) in base.items()}
        measure_pose={k:summarize(method.measure(v,multiple,True)) for k,(v,_) in poses.items()}
        beam_products["target_pc_to_result"][beam]={"data":measures,"legacy_poses":measure_pose,
                                                   "coverages":multiple.mean(axis=1).tolist()}
        if beam==550:
            for name,r in measures.items():
                trace=np.asarray(r["measurement"]["phase_rad_unwrapped_within_runs"],float)
                valid=np.isfinite(trace)
                offsets=np.rad2deg(trace-trace[np.flatnonzero(valid)[0]]) if valid.any() else trace
                axes[2].plot(SAMPLE_RADIUS/1000,offsets,'.-',label=name)
    axes[2].set_xlabel('Deprojected radius (kpc)')
    axes[2].set_ylabel('m=2 phase change (deg)')
    axes[2].legend(fontsize=8,loc='best')
    fig.suptitle("DEV GZ2 target SDSS 1237664837006262458 • continuum and 550 pc comparison",fontsize=12)
    fig.savefig(ROOT/"legacy_diagnostics.png",dpi=130)
    (ROOT/"legacy_measurements.json").write_text(json.dumps(beam_products,indent=2,allow_nan=False)+"\n")
    print("Legacy PSF",fit,"quality",good.mean(),"corner radius",fov)

if __name__=="__main__":
    main()
