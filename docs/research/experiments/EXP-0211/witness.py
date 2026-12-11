"""Cross-check printed PAWS H II labels on separately exposed admitted SINGS DEV."""
from pathlib import Path
import sys,json,csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

OUT=Path(__file__).resolve().parent
ROOT=Path(sys.argv[1]).resolve()
DOC=ROOT/"docs/research/experiments"
sys.path.insert(0,str(DOC/"EXP-0076"))
import phase_scan as method

SOURCE=ROOT/"datasets/splat_realism_bench/iteration16_takeover/m51_sings_dev/m51_sings_dev_common.fits"
META=DOC/"EXP-0060/sings_analysis_provenance.json"
FOOT=DOC/"EXP-0060/m51_candidate_manifest.json"
PSFS={"HA_SUB":1.6,"R":1.596,"I":1.553}
meta=json.loads(META.read_text())
assert method.digest(SOURCE)==meta["common_artifact_sha256"]
f=json.loads(FOOT.read_text())
assert "pass DEV object" in f["state"]
with (OUT/"labels.csv").open() as stream:
    labels=[{"spur":int(x["spur"]),"id":int(x["id"]),"ra_deg":float(x["ra_deg"]),"dec_deg":float(x["dec_deg"])}
            for x in csv.DictReader(stream)]
assert len(labels)==21 and len({r["id"] for r in labels})==21
assert {r["spur"] for r in labels} == {1,2,4,5,6,7,8,9}
pa,inc=np.deg2rad([meta["geometry"]["pa_deg"],meta["geometry"]["inclination_deg"]])
disc_to_sky=np.array([[np.sin(pa),-np.cos(pa)*np.cos(inc)],
                      [np.cos(pa),np.sin(pa)*np.cos(inc)]])
pixel=meta["geometry"]["native_pixel_arcsec"]
pc=meta["distance_mpc"]*1e6*np.deg2rad(1/3600.)


def measured(field,valid,xy,beam):
    x,y=xy
    scale=beam/pixel
    start=np.rint(np.array([x,y])).astype(int)
    r=int(np.ceil(2.25*scale))+2
    ys,xs=np.indices((2*r+1,2*r+1))
    ys+=start[1]-r
    xs+=start[0]-r
    if xs.min()<0 or ys.min()<0 or xs.max()>=field.shape[1] or ys.max()>=field.shape[0]:
        return {"status":"out_of_bounds","inner_valid_fraction":0.,"outer_valid_fraction":0.}
    distance=np.hypot(xs-x,ys-y)/scale
    aperture=distance<=.5
    outer=(distance>=1.5)&(distance<=2.25)
    ok=valid[ys,xs]
    f1=float(ok[aperture].mean())
    f2=float(ok[outer].mean())
    if min(f1,f2)<.95:
        return {"status":"insufficient_mask_support","inner_valid_fraction":f1,"outer_valid_fraction":f2}
    local=field[ys,xs]
    return {"status":"compared","aperture_mean_minus_median":float(local[aperture&ok].mean()-np.median(local[outer&ok])),
            "inner_valid_fraction":f1,"outer_valid_fraction":f2}


def summary(rows):
    match=[r for r in rows if r["status"]=="compared"]
    vals=np.array([r["label_minus_shift_mean"] for r in match])
    if not len(vals):
        return {"paired":0,"positive":0}
    pre={str(spur):[r["label_minus_shift_mean"] for r in match if r["spur"]==spur]
         for spur in sorted({r["spur"] for r in match})}
    return {"paired":len(vals),"positive":int((vals>0).sum()),"median":float(np.median(vals)),
            "range":[float(vals.min()),float(vals.max())],
            "by_spur":{k:{"count":len(v),"positive":sum(float(x)>0 for x in v),
                          "median":float(np.median(v))} for k,v in pre.items()}}


def plot(src,ok,orig):
    figs,axes=plt.subplots(1,3,figsize=(13,4.0),sharex=True,sharey=True)
    colors=plt.get_cmap("tab10")
    xx,yy=orig.T
    x0,y0=np.floor(orig.min(axis=0)-60).astype(int)
    x1,y1=np.ceil(orig.max(axis=0)+60).astype(int)
    for (k,(f,m)),ax in zip(src.items(),axes):
        data=f[y0:y1,x0:x1]; mask=m[y0:y1,x0:x1]
        lo,hi=np.quantile(data[mask],[.08,.995])
        stretch=np.arcsinh(8*np.clip((data-lo)/(hi-lo),0.,1.))/np.arcsinh(8)
        ax.imshow(np.ma.masked_where(~mask,stretch),vmin=0,vmax=1,
                  cmap="gray",origin="lower",extent=(x0-.5,x1-.5,y0-.5,y1-.5))
        for position,label in zip(orig,labels):
            x,y=position
            c=colors((label["spur"]-1)%10)
            ax.scatter([x],[y],s=11,facecolor="none",edgecolor=[c],linewidth=.75)
        ax.set_title(k)
    figs.supxlabel("EX-0060 common FITS pixel x · independently published H II points")
    figs.supylabel("FITS pixel y")
    figs.tight_layout()
    figs.savefig(OUT/"m51-spur-register.png",dpi=125)
    plt.close(figs)


def main():
    catalog=np.array([[r["ra_deg"],r["dec_deg"]] for r in labels])
    beams=(("104pc_reference",2.5),("200pc",200./pc),("220pc",220./pc))
    reports={}
    with fits.open(SOURCE,checksum=True) as hdus:
        wcs=WCS(hdus["I"].header).celestial
        orig=np.column_stack(wcs.world_to_pixel_values(*catalog.T))
        center=np.array(wcs.world_to_pixel(method.M51_CENTRE))
        # Check the exact placement model before reading source pixel arrays.
        sky=(orig-center)*[-pixel,pixel]
        disk=(np.linalg.inv(disc_to_sky)@sky.T).T
        rr=np.linalg.norm(disk,axis=1)
        omega=np.arctan2(disk[:,1],disk[:,0])
        lo,hi=meta["geometry"]["analysis_r_arcsec"]
        assert np.all((rr>=lo)&(rr<=hi))
        # EXP-0060 verified the full source; here masks enforce the documented usable annulus.
        allowed=hdus["ANALYSIS_ANNULUS"].data.astype(bool)
        for scope,beam in beams:
            pts=[]
            for sign in (-1,1):
                offset=omega+sign*2*np.arcsin(beam/rr)
                shifted=(disc_to_sky@np.array([rr*np.cos(offset),rr*np.sin(offset)])).T
                pts.append(shifted/[-pixel,pixel]+center)
            subsection={}
            draw={}
            for band,native in PSFS.items():
                image=hdus[band].data.astype(float)
                smooth,mask=method.analysis_image(image,np.isfinite(image)&allowed,
                    np.sqrt(beam**2-native**2),pixel)
                values=[]
                for k,label in enumerate(labels):
                    tests=[measured(smooth,mask,xy,beam) for xy in (orig[k],pts[0][k],pts[1][k])]
                    paired=all(t["status"]=="compared" for t in tests)
                    row={**label,"status":"compared" if paired else "unpaired","source_and_controls":tests}
                    if paired:
                        f1,f2,f3=(t["aperture_mean_minus_median"] for t in tests)
                        row["label_minus_shift_mean"]=float(f1-.5*(f2+f3))
                    values.append(row)
                subsection[band]={"summary":summary(values),"labels":values}
                if scope=="104pc_reference":
                    draw[band]=(smooth,mask)
            reports[scope]={"sky_beam_arcsec":beam,"projected_sky_beam_pc":beam*pc,"bands":subsection}
            if draw:
                plot(draw,allowed,orig)
    state={"source":str(SOURCE.relative_to(ROOT)),"source_sha256":method.digest(SOURCE),
           "source_provenance_sha256":method.digest(META),"footprint_sha256":method.digest(FOOT),
           "label_sha256":method.digest(OUT/"labels.csv"),
           "sky_label_footprint":{"deprojected_radius_arcsec_range":[float(rr.min()),float(rr.max())],
                                  "deprojected_radius_pc_range":[float(rr.min()*pc),float(rr.max()*pc)],
                                  "in_EXP0076_r_ge65arcsec":int((rr>=65.).sum()),
                                  "in_EXP0191_r_ge3800pc":int((rr*pc>=3800.).sum()),
                                  "registered_pixel_x_y_min":orig.min(axis=0).tolist(),
                                  "registered_pixel_x_y_max":orig.max(axis=0).tolist()},
           "results":reports}
    (OUT/"report.json").write_text(json.dumps(state,indent=2,allow_nan=False)+"\n")
    print(state["sky_label_footprint"])
    for scope,quality in reports.items():
        print(scope,{b:d["summary"] for b,d in quality["bands"].items()})


if __name__=="__main__":
    main()
