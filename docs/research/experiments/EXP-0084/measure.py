"""EXP-0084 CPU physical-scale continuum diagnostic on strictly approved DEV planes."""
import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from astropy.io import fits
from astropy.wcs import WCS

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "EXP-0076"))
import phase_scan as method

ROOT=Path(__file__).resolve().parent
M61_DISTANCE=17.
M51_DISTANCE=8.58
M61_PA,M61_INC=312.4,23.5
M61_CENTER=(185.47888,4.47374)
M51_PC=M51_DISTANCE*1e6*np.deg2rad(1/3600)
M61_PC=M61_DISTANCE*1e6*np.deg2rad(1/3600)
BASE_RADII=method.RADIUS.copy()
BEAMS=[200.,220.]


def arc(maximum):
    return {
        "outcomes":maximum,
        "annular_witnesses":[v for v in maximum["candidate_sector_aligned_radial_ridges"]
                              if v["annular_witness"]]}


def run(splat):
    result_root=splat/"datasets/splat_realism_bench/iteration16_takeover"
    m51_path=result_root/"m51_sings_dev/m51_sings_dev_common.fits"
    m51_prov_path=splat/"docs/research/experiments/EXP-0060/sings_analysis_provenance.json"
    m51_prov=json.loads(m51_prov_path.read_text())
    assert method.digest(m51_path)==m51_prov["common_artifact_sha256"]
    m61_prov=json.loads((ROOT/"provenance.json").read_text())
    m61_path=ROOT/m61_prov["data"]["file"]
    assert method.digest(m61_path)==m61_prov["data"]["sha256"]
    raw_inputs={str(m51_path):method.digest(m51_path),
                str(m51_prov_path):method.digest(m51_prov_path),
                m61_path.name:method.digest(m61_path),
                "provenance.json":method.digest(ROOT/"provenance.json"),
                "phase_scan_0076.py":method.digest(Path(method.__file__))}
    with fits.open(m61_path) as hdus:
        vals, ivar, bits = [hdu.data.astype(kind) for hdu,kind in zip(hdus,(float,float,int))]
        wcs = WCS(hdus[0].header).celestial
    mask = np.isfinite(vals)&np.isfinite(ivar)&(ivar>0)
    reject=m61_prov["data"]["image_bit_rejections"]
    mask &= (bits & sum(1<<i for i in reject)) == 0
    m61_c=wcs.world_to_pixel_values(*M61_CENTER)
    m61_psf=m61_prov["data"]["psf"]["fwhm_p16_p50_p84_arcsec"]
    m61_samp=m61_prov["data"]["sampling_arcsec"]
    with fits.open(m51_path,checksum=True) as hdus:
        wcs = WCS(hdus['R'].header).celestial
        m51_c = wcs.world_to_pixel(method.M51_CENTRE)
        m51_mask = hdus['ANALYSIS_ANNULUS'].data.astype(bool)
        m51_data = {band:hdus[band].data.astype(float) for band in ('R','I')}
    synthetic=result_root/"synthetic_m51_profiles"
    manifest_path=synthetic/"manifest.json"
    synthetic_manifest=json.loads(manifest_path.read_text())
    raw_inputs[str(manifest_path)]=method.digest(manifest_path)
    assert synthetic_manifest["scenePixelArcsec"]==.305
    camera=synthetic_manifest["camera"]
    assert camera["inclDeg"]==22 and camera["paDeg"]==camera["azDeg"]==camera["persp"]==0
    assert not camera["autoPersp"]
    side=synthetic_manifest["side"]
    center_s=((side-1)/2,)*2
    sims={}
    for seed, sha in synthetic_manifest["captures"]["probe"].items():
        filename=synthetic/"probe"/f"{seed}.f32"
        actual=method.digest(filename)
        assert actual==sha
        raw_inputs[str(filename)]=actual
        # Plane 2 is the retained F814W continuum in the capture manifest protocol.
        sims[f"Synthetic {seed} continuum"]=np.fromfile(filename,dtype='<f4').reshape(3,side,side)[2].astype(float)
    output={}
    for beam_mpc in BEAMS:
        for window,start_pc in [("m51_absolute_radial_support",0.),("beyond_m61_bar",3800.)]:
            sub=BASE_RADII*M51_PC>=start_pc
            method.RADIUS=BASE_RADII[sub]
            method.U=np.log(method.RADIUS)
            method.BLOCK_ID=np.floor((method.RADIUS-method.RADIUS[0])/5).astype(int)
            method.DISK_X=method.RADIUS[:,None]*np.cos(method.PHI)
            method.DISK_Y=method.RADIUS[:,None]*np.sin(method.PHI)
            method.STRATA=((65.,95.),(95.,125.),(125.,152.))
            term=beam_mpc/M61_PC
            fields={}
            f,m=method.analysis_image(vals,mask,np.sqrt(term**2-m61_psf[1]**2),m61_samp)
            m61_sensitivity={}
            for label,pa,inc in [("nominal",M61_PA,M61_INC),("PA -5",M61_PA-5,M61_INC),
                                 ("PA +5",M61_PA+5,M61_INC),("incl -3",M61_PA,M61_INC-3),
                                 ("incl +3",M61_PA,M61_INC+3)]:
                coordinates = method.observed_xy(method.DISK_X*M51_PC/M61_PC,
                                                  method.DISK_Y*M51_PC/M61_PC,
                                                  m61_c,m61_samp,pa,inc)
                m61_sensitivity[label]=method.polar(f,m,coordinates)
            fields["M61 r"]=m61_sensitivity["nominal"]
            for band,native in [('R',1.596),('I',1.553)]:
                data=m51_data[band]
                f,m=method.analysis_image(data,np.isfinite(data)&m51_mask,
                                           np.sqrt((beam_mpc/M51_PC)**2-native**2),.305)
                fields[f"M51 {band}"]=method.polar(f,m,method.observed_xy(method.DISK_X,method.DISK_Y,m51_c,.305))
            for label,data in sims.items():
                f,m=method.analysis_image(data,np.isfinite(data),beam_mpc/M51_PC,.305)
                fields[label]=method.polar(f,m,method.synthetic_xy(method.DISK_X,method.DISK_Y,center_s,.305))
            common=np.logical_and.reduce([m for _,m in fields.values()])
            common_orientation=common & np.logical_and.reduce([m for _,m in m61_sensitivity.values()])
            row={"r_pc":(method.RADIUS*M51_PC).tolist(),
                 "coverage_min_median_max":np.quantile(common.mean(axis=1),[0,.5,1]).tolist(),
                 "source_psf_fwhm_arcsec":m61_psf,"target_fwhm_pc":beam_mpc,
                 "m61_target_fwhm_arcsec":term,"m51_target_fwhm_arcsec":beam_mpc/M51_PC,
                 "data":{key:{"raw":arc(method.measure(field,common,False)),
                              "winsorized":arc(method.measure(field,common,True))}
                         for key,(field,_) in fields.items()},
                 "m61_common_orientation":{key:arc(method.measure(field,common_orientation,True))
                                            for key,(field,_) in m61_sensitivity.items()},
                 "orientation_coverage_min_median_max":np.quantile(common_orientation.mean(axis=1),[0,.5,1]).tolist()}
            output[f"{int(beam_mpc)}pc|{window}"]=row
    provenance={"experiment":"EXP-0084","linear_input_sha256":raw_inputs,
                "m61_center_deg_icrs":M61_CENTER,"m61_pa_inc_deg":[M61_PA,M61_INC],
                "m61_distance_mpc":M61_DISTANCE,"m51_distance_mpc":M51_DISTANCE,
                "radial_coordinates_in_inherited_per_map_outputs":"M51 equivalent arcsec",
                "mask_bits_rejected":reject,"m61_native_core_fwhm_arcsec":m61_psf,
                "target_fwhm_pc":BEAMS,"analyses":output}
    (ROOT/"measurements.json").write_text(json.dumps(provenance,indent=2,allow_nan=False)+"\n")
    plot(output)


def plot(output):
    row=output["200pc|m51_absolute_radial_support"]
    labels=list(row["data"])
    figure,axes=plt.subplots(3,1,figsize=(8.6,8.0),sharex=True,constrained_layout=True)
    radii=np.asarray(row["r_pc"])/1000
    for label in labels:
        m=row["data"][label]["winsorized"]["outcomes"]
        p=np.asarray(m["phase_rad_unwrapped_within_runs"],dtype=float)
        q=np.asarray(m["local_m2_phase_slope_rad_per_ln_radius"],dtype=float)
        r=np.asarray(m["radial_excess_over_map_robust_range"],dtype=float)
        axes[0].plot(radii,np.rad2deg(p),'o-',markersize=2,label=label)
        axes[1].plot(radii,q,'o-',markersize=2)
        axes[2].plot(radii,r,'o-',markersize=2)
    for ax in axes:
        ax.axvline(3.8,color="gray",ls=":",linewidth=1)
    axes[0].legend(fontsize=8,ncol=2)
    axes[0].set_ylabel("m=2 phase (deg)")
    axes[1].set_ylabel("m=2 local slope (rad / ln R)")
    axes[2].set_ylabel("Radial excess / map range")
    axes[2].axhline(.02,color='gray',ls=':')
    axes[2].set_xlabel("Deprojected radius (kpc)")
    figure.suptitle("Resolved optical DEV continuum winding at ~200 pc projected FWHM")
    figure.savefig(ROOT/"diagnostic.png",dpi=130)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("splat",type=Path)
    run(parser.parse_args().splat)
