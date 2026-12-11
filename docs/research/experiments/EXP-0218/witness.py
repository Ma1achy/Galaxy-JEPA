"""Read only the EXP-0215 approved moment rectangle for EXP-0218 paired apertures."""
from hashlib import sha256
import csv,gzip,json,sys,warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.coordinates import SkyCoord
import astropy.units as u
from astropy.io import fits
from astropy.wcs import WCS,FITSFixedWarning
from scipy.ndimage import convolve,gaussian_filter

OUT=Path(__file__).resolve().parent
ROOT=Path(sys.argv[1]).resolve()
DOCS=ROOT/"docs/research/experiments"
BENCH=ROOT/"datasets/splat_realism_bench/iteration16_takeover"
MOM=BENCH/"paws_co_fixed_trough/m51_paws_mom0.fits.gz"
OPT=BENCH/"m51_sings_dev/m51_sings_dev_common.fits"
ADMISSION=OUT/"co-admission-0215.json"
PA_ARCH=DOCS/"EXP-0136"
OP_ARCH=DOCS/"EXP-0060/sings_analysis_provenance.json"
KERNEL=1.6
SHIFTS=[(x,y) for x in (-.5,0.,.5) for y in (-.5,0.,.5)]
FILENAMES={"hii-spurs.csv":"spur H II (HST)","hii-arm.csv":"arm H II (HST)","gmc-arm.csv":"arm GMC (PAWS)"}
GATE_SHA="17bde715b9b2ef5cde8c34a27d966eebb046d79bc09fab10452ff43242dca61c"


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def data_world():
    assert digest(ADMISSION)==GATE_SHA
    decision=json.loads(ADMISSION.read_text())
    optical_meta=json.loads(OP_ARCH.read_text())
    assert decision["science_array_values_read"]==0
    assert digest(OPT)==optical_meta["common_artifact_sha256"]
    assert digest(MOM)==decision["local_compressed_sha256"]
    assert MOM.stat().st_size==decision["payload"]["moment_local_compressed_verified_bytes"]
    original=(PA_ARCH/"moment.header").read_bytes()
    assert sha256(original).hexdigest()==decision["verified_local_fits_header_sha256"]
    h=fits.Header.fromstring(original.decode("ascii"))
    assert (h["NAXIS"],h["BITPIX"],h["BSCALE"],h["BZERO"])==(2,-32,1.,0.)
    assert "BLANK" in h
    del h["BLANK"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",FITSFixedWarning)
        w=WCS(h,naxis=2)
    x0,y0,x1,y1=decision["figure_with_common_beam_padding"]["source_x_y_half_open"]
    assert (x0,y0,x1,y1)==(262,378,709,599)
    assert 0<=x0<x1<=h["NAXIS1"] and 0<=y0<y1<=h["NAXIS2"]
    # Gzip transit may inflate skipped bytes internally. Only selected row spans are decoded as floats.
    with gzip.open(MOM,"rb") as stream:
        assert stream.read(len(original))==original
        crop=np.empty((y1-y0,x1-x0),dtype=np.float64)
        for j,y in enumerate(range(y0,y1)):
            stream.seek(len(original)+4*(y*h["NAXIS1"]+x0))
            row=stream.read(4*(x1-x0))
            assert len(row)==4*(x1-x0)
            crop[j]=np.frombuffer(row,dtype=">f4")
    assert crop.size*4==decision["figure_with_common_beam_padding"]["bytes_sole_plane_float32"]
    # Work inside the corresponding rectangular optical subsection; the optical product has a separate DEV gate.
    c=np.array(decision["figure_with_common_beam_padding"]["rounded_raster_corners_icrs_deg"])
    world=SkyCoord(c[:,0],c[:,1],unit="deg")
    with fits.open(OPT) as f:
        optical_WCS=WCS(f["HA_SUB"].header).celestial
        corners=optical_WCS.world_to_pixel(world)
        lower,upper=np.floor(np.min(corners,axis=1)).astype(int),np.ceil(np.max(corners,axis=1)).astype(int)+1
        xx1,yy1=upper
        xx0,yy0=lower
        assert np.all(lower>=0)
        assert xx1<=f["HA_SUB"].header["NAXIS1"] and yy1<=f["HA_SUB"].header["NAXIS2"]
        subset=np.s_[yy0:yy1,xx0:xx1]
        optical_values=np.asarray(f["HA_SUB"].section[subset],dtype=float)
        optical_mask=np.asarray(f["ANALYSIS_ANNULUS"].section[subset],dtype=bool)
    return {"co":(crop,np.isfinite(crop),w,np.array([x0,y0]),abs(h["CDELT1"])*3600.),
            "optical":(optical_values,optical_mask&np.isfinite(optical_values),optical_WCS,lower,.305)},h,optical_meta,{"co":[x0,y0,x1,y1],"optical":[*lower.tolist(),*upper.tolist()]}


def kernel(target,major,minor,pa,pixel):
    a=np.deg2rad(pa)
    u=np.array([-np.sin(a),np.cos(a)])
    v=np.array([np.cos(a),np.sin(a)])
    matrix=(np.eye(2)*target**2-major**2*np.outer(u,u)-minor**2*np.outer(v,v))/(2.354820045*pixel)**2
    radius=int(np.ceil(4*np.sqrt(np.linalg.eigvalsh(matrix).max())))
    delta=np.arange(-radius,radius+1)
    coords=np.stack(np.meshgrid(delta,delta,indexing="xy"),axis=-1)
    w=np.exp(-.5*np.einsum("...i,ij,...j->...",coords,np.linalg.inv(matrix),coords))
    return w/w.sum()


def smooth(val,ok,beam,native,pixel):
    p=kernel(beam,*native,pixel)
    weights=convolve(ok.astype(float),p,mode="constant")
    result=convolve(np.where(ok,val,0.),p,mode="constant")
    support=weights>=.995
    return np.divide(result,weights,out=np.full_like(result,np.nan),where=support),support


def sample(data,mask,xy,beam,pixel):
    x,y=xy
    b=beam/pixel
    i,j=np.rint([x,y]).astype(int)
    r=int(np.ceil(2.25*b))+2
    if min(i-r,j-r)<0 or i+r>=data.shape[1] or j+r>=data.shape[0]:
        return {"status":"outside_crop"}
    sub=np.s_[j-r:j+r+1,i-r:i+r+1]
    gy,gx=np.indices((2*r+1,2*r+1))
    dist=np.hypot(gx+i-r-x,gy+j-r-y)/b
    aper,ann=dist<=.5,(dist>=1.5)&(dist<=2.25)
    available=mask[sub]
    va,vc=available[aper].mean(),available[ann].mean()
    out={"aperture_valid_fraction":float(va),"annulus_valid_fraction":float(vc)}
    if min(va,vc)<.95:
        return {"status":"insufficient_support",**out}
    vals=data[sub]
    inside,outside=vals[aper&available],vals[ann&available]
    return {"status":"measured",**out,
            "aperture_mean":float(inside.mean()),"annulus_median":float(np.median(outside)),
            "local_contrast":float(inside.mean()-np.median(outside)),
            "positive_aperture_pixel_fraction":float((inside>0.).mean())}


def positions(rows,meta,beam):
    sky=SkyCoord([x["ra_deg"] for x in rows],[x["dec_deg"] for x in rows],unit="deg",frame="fk5").icrs
    m51=SkyCoord(202.469575,47.195258,unit="deg")
    g=sky.transform_to(m51.skyoffset_frame())
    p,i=np.deg2rad([meta["geometry"]["pa_deg"],meta["geometry"]["inclination_deg"]])
    projection=np.array([[np.sin(p),-np.cos(p)*np.cos(i)],[np.cos(p),np.sin(p)*np.cos(i)]])
    disk=np.linalg.solve(projection,np.array([g.lon.wrap_at("180d").arcsec,g.lat.arcsec]))
    radius=np.hypot(*disk)
    phi=np.arctan2(disk[1],disk[0])
    tests=[sky]
    for sign in (-1,1):
        shifted=phi+sign*2*np.arcsin(beam/radius)
        displacement=projection@np.array([radius*np.cos(shifted),radius*np.sin(shifted)])
        tests.append(SkyCoord(lon=displacement[0],lat=displacement[1],unit="arcsec",frame=m51.skyoffset_frame()).icrs)
    return tests


def measured_map(plane,test,array,valid,shift,beam):
    _,_,w,origin,pixel=plane
    if shift!=(0.,0.):
        a,b=shift
        test=[c.spherical_offsets_by(a*u.arcsec,b*u.arcsec) for c in test]
    coords=[np.column_stack(w.world_to_pixel(c))-origin for c in test]
    measured=[]
    for p in zip(*coords):
        d=[sample(array,valid,xy,beam,pixel) for xy in p]
        paired=all(row["status"]=="measured" for row in d)
        out={"status":"paired" if paired else "unpaired","sites":d}
        if paired:
            a,b,c=(x["local_contrast"] for x in d)
            out["label_minus_shift_mean"]=float(a-(b+c)/2.)
        measured.append(out)
    return measured,coords[0]


def compact(label_rows,co,op):
    results={}
    cohorts={r["cohort"] for r in label_rows}|{"S8 H II"}
    for name in sorted(cohorts):
        ind=[j for j,r in enumerate(label_rows) if r["cohort"]==name or (name=="S8 H II" and r["region"]=="8" and r["cohort"]==FILENAMES["hii-spurs.csv"])]
        members=[(co[i].get("label_minus_shift_mean"),op[i].get("label_minus_shift_mean")) for i in ind]
        keep=np.array([a is not None and b is not None for a,b in members])
        z=np.array([x for j,x in enumerate(members) if keep[j]])
        out={"rows":len(ind),"paired_both_bands":int(keep.sum())}
        if len(z):
            out.update({"co_positive":int((z[:,0]>0).sum()),
                        "optical_positive":int((z[:,1]>0).sum()),
                        "dual_positive":int(((z[:,0]>0)&(z[:,1]>0)).sum()),
                        "co_median_delta_K_km_s":float(np.median(z[:,0])),
                        "optical_median_delta_DN_px_s":float(np.median(z[:,1]))})
        results[name]=out
    return results


def make_plot(plots,records):
    fig,axs=plt.subplots(1,2,figsize=(11.5,4.6))
    palette=["#E69F00","#CC79A7","#56B4E9"]
    for ax,(name,(data,valid,xy)) in zip(axs,plots.items()):
        lo,hi=np.quantile(data[valid],[.1,.99])
        vals=np.arcsinh(6*np.clip((data-lo)/(hi-lo),0.,1.))/np.arcsinh(6)
        ax.imshow(np.ma.masked_where(~valid,vals),origin="lower",cmap="gray",vmin=0,vmax=1)
        for color,cohort in zip(palette,FILENAMES.values()):
            mark=xy[[i for i,r in enumerate(records) if r["cohort"]==cohort]]
            ax.scatter(*mark.T,facecolors="none",edgecolors=color,linewidths=.8,s=17,label=cohort)
        ax.set_title("PAWS CO(1–0)" if name=="co" else "SINGS Hα + [N II]")
        ax.set_xlabel("Local crop pixel x")
    axs[0].set_ylabel("Local crop pixel y")
    axs[1].legend(loc="upper center",fontsize=7,ncols=3)
    fig.suptitle("M51 northern set · 2.5 arcsecond matched sky beam")
    fig.tight_layout()
    fig.savefig(OUT/"paired-tracers.png",dpi=130)
    plt.close(fig)


def main():
    labels=[]
    for source,cohort in FILENAMES.items():
        with (OUT/source).open() as f:
            for r in csv.DictReader(f):
                labels.append({"region":r.get("spur") or r["region"],"cohort":cohort,
                               "id":int(r["id"]),"ra_deg":float(r["ra_deg"]),"dec_deg":float(r["dec_deg"])})
    assert len(labels)==53 and len({(r["cohort"],r["id"]) for r in labels})==53
    planes,h,meta,coords=data_world()
    co_native=(h["BMAJ"]*3600,h["BMIN"]*3600,h["BPA"])
    pc=meta["distance_mpc"]*1e6*np.deg2rad(1/3600.)
    outputs={}
    plots={}
    for name,beam in (("104pc",2.5),("200pc",200./pc),("220pc",220./pc)):
        test=positions(labels,meta,beam)
        values={}
        for key,plane in planes.items():
            vals,valid,_,_,pixel=plane
            native=co_native if key=="co" else (KERNEL,KERNEL,0.)
            values[key]=smooth(vals,valid,beam,native,pixel)
        op,op_xy=measured_map(planes["optical"],test,*values["optical"],(0.,0.),beam)
        subset={}
        for shift in SHIFTS:
            co,co_xy=measured_map(planes["co"],test,*values["co"],shift,beam)
            subset[str(shift)]={"summary":compact(labels,co,op),"co_points":co}
            if shift==(0.,0.) and name=="104pc":
                plots={"co":(*values["co"],co_xy),"optical":(*values["optical"],op_xy)}
        outputs[name]={"beam_arcsec":beam,"optical_points":op,"co_scenarios":subset}
        print(name,subset["(0.0, 0.0)"]["summary"],flush=True)
    source=planes["co"][0]
    output={"science_bounds_xy_half_open":coords,
            "co_selected_pixel_count":int(source.size),"co_interpreted_source_bytes_float32":int(source.size*4),
            "co_source_hash":digest(MOM),"optical_source_hash":digest(OPT),
            "registered_admission_sha256":digest(ADMISSION),"cube_opened":False,
            "co_native_finite_cells":int(np.isfinite(source).sum()),
            "co_native_delivered_zero_cells":int((source==0.).sum()),
            "co_native_negative_cells":int((source<0.).sum()),
            "labels":labels,"results":outputs}
    (OUT/"measurement.json").write_text(json.dumps(output,indent=2,allow_nan=False)+"\n")
    make_plot(plots,labels)


if __name__=="__main__":
    main()
