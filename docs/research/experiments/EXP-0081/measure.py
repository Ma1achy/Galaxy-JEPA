"""Exploratory EXP-0081, reusing EXP-0076 on NGC 300 DEV linear values."""
from argparse import ArgumentParser
import json
import sys
from pathlib import Path

from astropy.io import fits
from astropy.wcs import WCS
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "EXP-0076"))
import phase_scan as method
RLO, RHI = 35., 210.
PA, INC = 114.3, 39.8
PC_ARCSEC = 1.88e6 * np.deg2rad(1./3600)
M51_MPC = 8.58
ARM_FWHM = 2.5
M51_MATCH_ARCSEC = ARM_FWHM*M51_MPC/1.88
BASE_MASK_REJECT = (1,4,7,11)


def set_geometry(radial_step):
    method.RADIUS = np.arange(RLO, RHI + 1e-6, radial_step)
    method.U = np.log(method.RADIUS)
    method.DISK_X = method.RADIUS[:,None]*np.cos(method.PHI)
    method.DISK_Y = method.RADIUS[:,None]*np.sin(method.PHI)
    method.STRATA = ((35.,105.), (105.,175.), (175.,212.))
    method.BLOCK_ID = np.floor((method.RADIUS-RLO)/(2*radial_step)+1e-8).astype(int)


def fit(field, support, winsorize):
    if not np.any(support):
        return {"error": "No uncontaminated polar samples"}
    result = method.measure(field, support, winsorize)
    coverage = support.mean(axis=1)
    result["support_fraction_q10_q50_q90"] = np.quantile(coverage,[.1,.5,.9]).tolist()
    result["n_bins_coverage_below_75pct"] = int(np.sum(coverage < .75))
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("acquisition", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    acquisition = json.loads((args.acquisition/"provenance.json").read_text())
    data = acquisition["data"]
    path = args.acquisition/data["file"]
    assert method.digest(path) == data["sha256"]
    with fits.open(path) as hdus:
        image, weights, flags = (hdu.data.astype(kind) for hdu,kind in zip(hdus,(float,float,int)))
        wcs = WCS(hdus[0].header).celestial
    centre = wcs.world_to_pixel_values(13.7228,-37.6844)
    sampling = data["sampling_arcsec"]
    native_beam = data["psf"]["fwhm_p16_p50_p84_arcsec"][1]
    quality = np.isfinite(image) & np.isfinite(weights) & (weights>0)
    results = {}
    for name, target_fwhm, step, reject, poses in (
        ("primary_2p5", 2.5, 2.5, BASE_MASK_REJECT, [(PA, INC), (PA-5, INC),
                                                    (PA+5, INC),(PA, INC-3),(PA, INC+3)]),
        ("narrow_1p6", 1.6, 2.5, BASE_MASK_REJECT, [(PA, INC)]),
        ("coarser_4", 4., 2.5, BASE_MASK_REJECT, [(PA, INC)]),
        ("m51_equal_sky_beam_physical", M51_MATCH_ARCSEC, M51_MATCH_ARCSEC,
         BASE_MASK_REJECT, [(PA, INC)]),
        # This is a mask stress only, including known medium-bright foreground.
        ("permissive_mask_2p5", 2.5, 2.5, (1,4,7), [(PA, INC)]),
    ):
        set_geometry(step)
        good = quality & ((flags & sum(1 << b for b in reject)) == 0)
        matched, valid = method.analysis_image(image,good,np.sqrt(target_fwhm**2-native_beam**2),sampling)
        planes = []
        for pa,inc in poses:
            coords = method.observed_xy(method.DISK_X,method.DISK_Y,centre,sampling,pa,inc)
            planes.append(method.polar(matched,valid,coords))
        group = {"target_sky_fwhm_arcsec":target_fwhm,
                 "target_sky_fwhm_pc":target_fwhm*PC_ARCSEC,
                 "max_target_disc_fwhm_pc_nominal":target_fwhm*PC_ARCSEC/np.cos(np.deg2rad(INC)),
                 "sample_radii_arcsec":method.RADIUS.tolist(),
                 "radial_sample_step_arcsec":step,
                 "ring_baseline_sigma_arcsec":3.2*step,
                 "ring_sector_pedestal_half_width_arcsec":4*step,
                 "rejected_bits":reject,"poses":{}}
        for (pa,inc),(plane,mask) in zip(poses,planes):
            group["poses"][f"PA={pa:.1f},inc={inc:.1f}"] = {"raw":fit(plane,mask,False),
                                                           "winsorized":fit(plane,mask,True)}
        common = np.logical_and.reduce([mask for _,mask in planes])
        if len(poses)>1:
            group["common_orientation_support"] = {
                f"PA={pa:.1f},inc={inc:.1f}":fit(plane,common,True)
                for (pa,inc),(plane,_) in zip(poses,planes)}
        r = method.RADIUS[:,None]
        phi = method.PHI[None,:]
        base = np.exp(-(r-35)/120) + np.zeros_like(phi)
        # Analytic polar fixtures test sampling/window sensitivity at the analysis scale.
        # They deliberately bypass atlas PSF and are neither matched renders nor injections.
        ring_center = 122.5 if step <= 2.5 else float(method.RADIUS[np.argmin(abs(method.RADIUS-122.5))])
        ring = base+.15*np.exp(-.5*((r-ring_center)/max(5,step))**2)
        slope = 1/np.tan(np.deg2rad(17.5))
        spiral = base*(1+.24*np.cos(2*(phi-.6-slope*np.log(r/100))))
        nominal_mask = planes[0][1]
        group["analytic_window_controls"] = {
            "ring_center_arcsec":ring_center,
            "ring":fit(ring,nominal_mask,False),
            "spiral":fit(spiral,nominal_mask,False)}
        # Check where a ring with fixed, declared strength could even be seen.
        # Use known m=0 to isolate the radial and sector acceptance geometry.
        angular_support = nominal_mask.mean(axis=1) >= .75
        for index in np.flatnonzero(angular_support):
            angular_support[index] = np.linalg.cond(method.HARMONICS[nominal_mask[index]]) <= 30
        test_points = method.RADIUS[4:-4:max(1,round(5 / step))]
        recovery = []
        for center in test_points:
            injected = base + .15*np.exp(-.5*((r-center)/max(5,step))**2)
            candidates, _, _ = method.radial_ridge(injected,nominal_mask,injected[:,0],angular_support)
            at_center = [v for v in candidates if abs(v["radius_arcsec"]-center) <= step+1e-8]
            recovery.append({"radius_arcsec":float(center),
                             "matching_sectors":max((v["matching_sectors"] for v in at_center),default=0),
                             "recovered":any(v["annular_witness"] for v in at_center)})
        group["ring_window_sensitivity"] = {"control_peak_increment":.15,
                                            "control_sigma_arcsec":max(5,step),
                                            "n_radius_probes":len(recovery),
                                            "n_recovered":sum(v["recovered"] for v in recovery),
                                            "probes":recovery}
        results[name] = group
    output = {"experiment":"EXP-0081","source_fits_sha256":data["sha256"],
              "acquisition_provenance_sha256":method.digest(args.acquisition/"provenance.json"),
              "method_0076_sha256":method.digest(Path(method.__file__)),
              "cutout_band":"DECam z, broad AB optical continuum",
              "source_native_empirical_psf_arcsec":native_beam,
              "distance_mpc":1.88,"results":results,
              "control_scope":"analytic polar window fixtures at declared analysis scale"}
    (args.output/"measurements.json").write_text(json.dumps(output,indent=2,allow_nan=False)+"\n")
    fig, axes = plt.subplots(3, 1, figsize=(8.,7.5), sharex=True, constrained_layout=True)
    for name, label in [("narrow_1p6","1.6″"),("primary_2p5","2.5″ nominal"),
                        ("coarser_4","4″"),("m51_equal_sky_beam_physical","11.4″ equal sky FWHM in pc")]:
        entry = results[name]
        radii = np.array(entry["sample_radii_arcsec"])
        measurement = next(iter(entry["poses"].values()))["winsorized"]
        axes[0].plot(radii,measurement["unmasked_fraction"],label=label)
        phase=np.array(measurement["phase_rad_unwrapped_within_runs"],dtype=float)
        axes[1].plot(radii,np.rad2deg(phase),'.-',markersize=3,label=label)
        radial=np.array(measurement["radial_excess_over_map_robust_range"],dtype=float)
        if measurement["n_radial_excess_bins"] > 0:
            axes[2].plot(radii,radial,'.-',markersize=3,label=label)
    axes[0].axhline(.75,color='gray',ls=':')
    axes[0].set_ylabel("Angular coverage")
    axes[0].legend(ncol=2,fontsize=8)
    axes[1].set_ylabel("m=2 phase (deg)")
    axes[2].axhline(.02,color='gray',ls=':')
    axes[2].set_ylabel("Radial excess / map range")
    axes[2].set_xlabel("Deprojected radius (arcsec)")
    fig.suptitle("NGC 300 DEV z continuum • EXP-0076 diagnostics")
    fig.savefig(args.output/"diagnostic.png",dpi=130)

if __name__ == "__main__":
    main()
