"""Exact admitted EXP-0084 continuum replay on a 2D coordinate grid."""
from pathlib import Path
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from astropy.io import fits
from astropy.wcs import WCS
import numpy as np

ROOT=Path(sys.argv[1]).resolve()
OUT=Path(__file__).resolve().parent
DOCS=ROOT/"docs/research/experiments"
ARCH=ROOT/"datasets/splat_realism_bench/iteration16_takeover"
sys.path[:0]=[str(DOCS/"EXP-0076"),str(DOCS/"EXP-0084")]
import phase_scan as phase
import measure as source

GRID=35.
AZ=np.arange(-6650.,6650.1,GRID)
GRID_Y, GRID_X=np.meshgrid(AZ,AZ,indexing="ij")
R=np.hypot(GRID_X,GRID_Y)
CORRIDOR=(R>=2700.)&(R<=6240.)
POSES=("nominal","PA_m5","PA_p5","inc_m3","inc_p3")
PLOTS=("m51r","m51i","m61r")


def variants(a,i):
    return [(a,i),(a-5,i),(a+5,i),(a,i-3),(a,i+3)]


def load():
    m51=ARCH/"m51_sings_dev/m51_sings_dev_common.fits"
    p51=(DOCS/"EXP-0060/sings_analysis_provenance.json").read_text()
    m61_manifest=DOCS/"EXP-0084/provenance.json"
    p61=json.loads(m61_manifest.read_text())
    m61=ARCH/"m61_matched_resolved_continuum"/p61["data"]["file"]
    p51=json.loads(p51)
    inputs={}
    for source_name,path,expected in (("m51",m51,p51["common_artifact_sha256"]),("m61",m61,p61["data"]["sha256"])):
        actual=phase.digest(path)
        assert actual==expected
        inputs[source_name]={"relative_path":str(path.relative_to(ROOT)),"sha256":actual}
    bands={}
    with fits.open(m51,checksum=True) as hdus:
        center=WCS(hdus["R"].header).celestial.world_to_pixel(phase.M51_CENTRE)
        mask=hdus["ANALYSIS_ANNULUS"].data.astype(bool)
        for band,psf in (("R",1.596),("I",1.553)):
            im=hdus[band].data.astype(float)
            bands[f"m51{band.lower()}"]=(im,mask & np.isfinite(im),center,.305,source.M51_PC,psf,phase.PA,phase.INC)
    with fits.open(m61) as hdus:
        image,weight,bits=[h.data.astype(t) for h,t in zip(hdus,(float,float,int))]
        reject=sum(1<<b for b in p61["data"]["image_bit_rejections"])
        mask=np.isfinite(image)&np.isfinite(weight)&(weight>0)&((bits&reject)==0)
        center=WCS(hdus[0].header).celestial.world_to_pixel_values(*source.M61_CENTER)
        bands["m61r"]=(image,mask,center,p61["data"]["sampling_arcsec"],source.M61_PC,
            p61["data"]["psf"]["fwhm_p16_p50_p84_arcsec"][1],source.M61_PA,source.M61_INC)
    sims={}
    synthetic=ARCH/"synthetic_m51_profiles"
    manifest=json.loads((synthetic/"manifest.json").read_text())
    side=manifest["side"]
    center_s=((side-1)/2,)*2
    assert manifest["scenePixelArcsec"]==.305
    camera=manifest["camera"]
    assert camera["inclDeg"]==22 and camera["paDeg"]==camera["azDeg"]==camera["persp"]==0 and not camera["autoPersp"]
    for seed in ("7","628","941"):
        raw=synthetic/"probe"/f"{seed}.f32"
        sha=phase.digest(raw)
        assert sha==manifest["captures"]["probe"][seed]
        inputs[f"synthetic_{seed}"]={"relative_path":str(raw.relative_to(ROOT)),"sha256":sha,"purpose":"inherited common valid footprint only"}
        f=np.fromfile(raw,dtype="<f4").reshape((3,side,side))[2].astype(float)
        sims[seed]=(f,center_s)
    return bands,sims,inputs


def view(values,valid,beam):
    fig,axes=plt.subplots(1,3,figsize=(15,5.4),sharex=True,sharey=True)
    for name,ax in zip(PLOTS,axes):
        data=values[f"{name}/nominal"]
        mask=valid[f"{name}/nominal"] & CORRIDOR
        low,high=np.quantile(data[mask],[.15,.985])
        shown=np.where(mask,.15+.85*np.arcsinh(5*np.clip((data-low)/(high-low),0.,1.))/np.arcsinh(5),0.)
        ax.imshow(shown,cmap="gray",origin="lower",extent=[AZ[0]/1000,AZ[-1]/1000,AZ[0]/1000,AZ[-1]/1000],vmin=0,vmax=1)
        ax.set_xticks(np.arange(-6,7)); ax.set_yticks(np.arange(-6,7))
        ax.grid(color="#89aec5",alpha=.40,linewidth=.45)
        ax.set_title(name.upper(),fontweight="bold")
        ax.set_xlim(-6.3,6.3); ax.set_ylim(-6.3,6.3)
        circle=plt.Circle((0,0),3.8,fill=False,color="#bf804d",alpha=.85,linewidth=.65,linestyle="--")
        ax.add_patch(circle)
    axes[0].set_ylabel("Disk y (kpc)")
    fig.supxlabel("Disk x (kpc) · trace-free labelled endpoint nomination")
    fig.tight_layout()
    fig.savefig(OUT/f"nomination-{beam}.png",dpi=132)
    plt.close(fig)


def main():
    bands,sims,inputs=load()
    output={}
    for target in (200,220):
        values,masks={},{}
        for name,(raw,mask,center,sample,pc,native,pa,inc) in bands.items():
            image,valid=phase.analysis_image(raw,mask,np.sqrt((target/pc)**2-native**2),sample)
            for pose,(angle,inclination) in zip(POSES,variants(pa,inc)):
                coord=phase.observed_xy(GRID_X/pc,GRID_Y/pc,center,sample,angle,inclination)
                key=f"{name}/{pose}"
                values[key],masks[key]=phase.polar(image,valid,coord)
        masks_only=[]
        for raw,center in sims.values():
            image,valid=phase.analysis_image(raw,np.isfinite(raw),target/source.M51_PC,.305)
            coord=phase.synthetic_xy(GRID_X/source.M51_PC,GRID_Y/source.M51_PC,center,.305)
            masks_only.append(phase.polar(image,valid,coord)[1])
        nominal=CORRIDOR & np.logical_and.reduce([v for k,v in masks.items() if k.endswith("/nominal")]+masks_only)
        stringent=nominal & np.logical_and.reduce(list(masks.values()))
        for k in values:
            output[f"{target}/{k}/values"]=values[k].astype(np.float64)
            output[f"{target}/{k}/valid"]=masks[k] & CORRIDOR
        output[f"{target}/nominal_mask"]=nominal
        output[f"{target}/all_pose_mask"]=stringent
        view(values,masks,target)
    np.savez_compressed(OUT/"admitted-arrays.npz",**output)
    (OUT/"input-manifest.json").write_text(json.dumps({"sources":inputs,
        "canonical_method_sha256":phase.digest(Path(phase.__file__)),
        "matched_replay_method_sha256":phase.digest(Path(source.__file__)),"grid_pc":GRID,
        "target_projected_beam_pc":[200,220],"radial_support_pc":[2700,6240]},indent=2)+"\n")


if __name__=="__main__":
    main()
