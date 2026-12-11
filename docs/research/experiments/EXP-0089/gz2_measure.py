"""EXP-0089 exploratory controls on top three spatially approved nearby GZ2 stamps."""
import hashlib
import json
from pathlib import Path
import os
import sys

from astropy.io import fits
from scipy.ndimage import gaussian_filter
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "EXP-0076"))
import phase_scan as method

ROOT=Path(__file__).resolve().parent
CORPUS=Path(os.environ["ROSSE_GZ2_PROBE_ROOT"])
NATIVE_SCALE=.396
PC_PER_M51_ARCSEC=8.58e6*np.deg2rad(1/3600)
PHYSICAL_TARGET_PC=550.
PHYSICAL_STEP_PC=250.
R_LO_PC=2700.
R_HI_PC=6200.
BASE_RADII_PC=np.arange(R_LO_PC,R_HI_PC+1e-6,PHYSICAL_STEP_PC)

def deproject_coords(center, sx, pc_scale, phi, inclination):
    s,c=np.sin(np.deg2rad(phi)),np.cos(np.deg2rad(phi))
    x,y=method.DISK_X,method.DISK_Y*np.cos(np.deg2rad(inclination))
    return center[0]+(x*c-y*s)/sx/pc_scale, center[1]+(x*s+y*c)/sx/pc_scale

def light_major_axis(image, center, petro):
    iy,ix=np.indices(image.shape)
    dxy=np.stack([ix-center[0],iy-center[1]],axis=-1)
    r=np.linalg.norm(dxy,axis=-1)*NATIVE_SCALE
    choose=(r >= .55*petro)&(r <= 1.15*petro)&np.isfinite(image)
    sky=float(np.median(image[r>46]))
    weights=np.maximum(image[choose]-sky,0)
    weights=np.minimum(weights,np.quantile(weights,.98))
    pts=dxy[choose]
    cov=(pts.T*weights)@pts/np.sum(weights)
    eig,vectors=np.linalg.eigh(cov)
    x,y=vectors[:,-1]
    return float(np.rad2deg(np.arctan2(y,x))), float(np.sqrt(eig[0]/eig[1]))

def summarize(scan):
    phase=np.asarray(scan['phase_rad_unwrapped_within_runs'],float)
    usable=phase[np.isfinite(phase)]
    result={
      "phase_excursion_deg":None if len(usable)<2 else float(np.rad2deg(np.ptp(usable))),
      "net_endpoint_phase_deg":None if len(usable)<2 else float(np.rad2deg(usable[-1]-usable[0])),
      "measurement":scan}
    return result

def main():
    src=ROOT/"gz2_near_shortlist.json"
    data=json.loads(src.read_text())
    method.RADIUS=BASE_RADII_PC
    method.U=np.log(method.RADIUS)
    method.BLOCK_ID=np.floor((method.RADIUS-R_LO_PC)/(2*PHYSICAL_STEP_PC)).astype(int)
    method.DISK_X=method.RADIUS[:,None]*np.cos(method.PHI)
    method.DISK_Y=method.RADIUS[:,None]*np.sin(method.PHI)
    method.STRATA=((2700.,3800.),(3800.,5000.),(5000.,6250.))
    analyses={}
    fig, ax=plt.subplots(2,3,figsize=(12,7.2),constrained_layout=True)
    rejected=[]
    col=0
    for row in data["candidate_metadata"]:
        if col >= 3 or row["native_sdss_fwhm_pc_model"] >= PHYSICAL_TARGET_PC:
            break
        oid=row["object_id"]
        assert row["positive_split"]=="probe-train / Splat DEV"
        assert row["min_existing_manifest_clearance_after_72arcsec_envelope_arcsec"]>120
        source=CORPUS/f"{oid}.fits"
        digest=method.digest(source)
        with fits.open(source,mode="readonly") as hdus:
            assert len(hdus)==1 and hdus[0].data.shape==(3,256,256)
            assert not any(k in hdus[0].header for k in ("CTYPE1","BUNIT","FILTER"))
            pixels=hdus[0].data.astype(float)
        finite=np.isfinite(pixels).all(axis=0)&~(pixels==0).all(axis=0)
        if finite.mean() <= .99:
            rejected.append({"object_id":oid,"finite_nonzero_fraction":float(finite.mean()),
                             "reason":"geometric padding or nonfinite source data"})
            continue
        im=pixels[1]
        center=(127.5,127.5)
        major, q=light_major_axis(im,center,row['petroRad_r'])
        ad_q=row['expAB_r']
        inc=float(np.rad2deg(np.arccos(np.sqrt((ad_q**2-.18**2)/(1-.18**2)))))
        target=PHYSICAL_TARGET_PC/row["pc_per_arcsec_model"]
        extra=np.sqrt(target**2-row["psfWidth_r"]**2)
        image,mask=method.analysis_image(im,finite,extra,NATIVE_SCALE)
        views={}
        poses={'nominal':(0,0),'PA +10':(10,0),'PA -10':(-10,0),
               'incl +5':(0,5),'incl -5':(0,-5)}
        for k,(d_major,d_inc) in poses.items():
            xy=deproject_coords(center,NATIVE_SCALE,row["pc_per_arcsec_model"],major+d_major,inc+d_inc)
            views[k]=method.polar(image,mask,xy)
        common=np.logical_and.reduce([m for _,m in views.values()])
        measures={k:summarize(method.measure(plane,common,True)) for k,(plane,_) in views.items()}
        raw=summarize(method.measure(views['nominal'][0],common,False))
        analyses[oid]={"metadata":row,"native_source_sha256":digest,
                       "target_projected_fwhm_arcsec":target,
                       "image_moment_major_axis_deg_relative_to_col":major,
                       "image_moment_axis_ratio":q,
                       "catalog_projected_exp_r_inclination_deg":inc,
                       "common_quality_coverages":common.mean(axis=1).tolist(),
                       "nominal_raw":raw,"winsorized_orientation":measures}
        radius=row['radius_2p7_to_6p2_kpc_arcsec_model']
        bound=int(np.ceil(radius[-1]/NATIVE_SCALE*1.35))
        sl=np.s_[128-bound:128+bound,128-bound:128+bound]
        limits=np.quantile(im[sl],[.06,.97])
        ax[0,col].imshow(np.arcsinh(np.maximum((im[sl]-limits[0])/(limits[1]-limits[0]),0)*4),
                         origin='lower',cmap='gray',vmin=0,vmax=np.arcsinh(4))
        ax[0,col].set_title(f"GZ2 r-band candidate {col+1} • raw")
        ax[0,col].set_xticks([])
        ax[0,col].set_yticks([])
        for name,m in measures.items():
            phase=np.asarray(m['measurement']['phase_rad_unwrapped_within_runs'],float)
            ax[1,col].plot(BASE_RADII_PC/1000,np.rad2deg(phase),'.-',label=name,
                           lw=1.8 if name=='nominal' else .8)
        ax[1,col].set_xlabel('Deprojected radius (kpc)')
        col+=1
    ax[1,0].set_ylabel('m=2 phase (degrees)')
    ax[1,2].legend(loc='best',fontsize=7)
    fig.suptitle('SDSS/GZ2 DEV unbarred two-arm proximity screen at 550 pc projected FWHM')
    fig.savefig(ROOT/'gz2_diagnostics.png',dpi=130)
    out={"id":"EXP-0089","method_sha256":method.digest(Path(method.__file__)),
         "shortlist_sha256":method.digest(src),"bands":"SDSS r","beam_pc":PHYSICAL_TARGET_PC,
         "radial_grid_pc":BASE_RADII_PC.tolist(),"image_quality_rejects":rejected,"analyses":analyses}
    (ROOT/'gz2_measurements.json').write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")

if __name__=="__main__":
    main()
