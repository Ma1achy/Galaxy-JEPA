"""Replay preregistered matched native apertures and produce a linear-flux image witness."""
import json
from hashlib import sha256
from pathlib import Path

from astropy.coordinates import SkyCoord, SkyOffsetFrame
import astropy.units as u
from astropy.wcs import WCS
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import maximum_filter

from header_gate import IDENTITIES, TARGET, PACKET, RAW, headers

native = json.loads((PACKET/"native-header-result.json").read_text())
receipts = json.loads((PACKET/"science-receipts.json").read_text())
bands = {}
for root, (band, tag) in IDENTITIES.items():
    entries, _ = headers(root,tag)
    sci, wht, ctx = entries[1:4]
    arrays = {}
    for entry,dtype in zip((sci,wht,ctx),(">f4",">f4",">i4"),strict=True):
        name = entry["name"]
        start = entry["data_offset"]
        end = start + entry["native_payload_bytes"]-1
        rec, = [r for r in receipts if r["root"]==root and r["plane"]==name]
        payload = (RAW/f"{root}.{start}-{end}.block").read_bytes()
        assert rec["inclusive_range"]==[start,end] and rec["etag"]==tag
        assert sha256(payload).hexdigest()==rec["payload_sha256"]
        assert entry["header"].get("BSCALE",1)==1 and entry["header"].get("BZERO",0)==0
        arrays[name]=np.frombuffer(payload,dtype=dtype).reshape(entry["shape_fits_order"][::-1]).astype(float)
    y,x=np.indices(arrays["SCI"].shape)
    w=WCS(sci["header"]).celestial
    sky=w.pixel_to_world(x,y)
    mask=np.isfinite(arrays["SCI"]) & np.isfinite(arrays["WHT"]) & (arrays["WHT"]>0) & (arrays["CTX"]>0)
    photflam=float(native[root]["science_photflam"])
    assert photflam>0 and native[root]["science_unit"]=="ELECTRONS/S"
    bands[band]={"wcs":w,"sky":sky,"mask":mask,"rate":arrays["SCI"],"units_flux_density":arrays["SCI"]*photflam,
                 "photflam":photflam,"context":arrays["CTX"],"weights":arrays["WHT"],"weight_type":entries[0]["header"].get("FINALWHT")}

sn=SkyCoord(202.521273125,47.169700750,unit="deg")
bl="F631N"
nl="F657N"
radii=(.70,.90,1.10)
scales=(.8,1.,1.2)

def native_measure(record, coord):
    distance=record["sky"].separation(coord).arcsec
    background=(distance>=1.6)&(distance<=2.35)
    union=distance<=2.35
    if not np.all(record["mask"][union]) or not np.any(background):
        return None
    science_in=record["units_flux_density"]
    bg=np.median(science_in[background])
    return {str(r): {"net_flux_density_erg_cm2_s_A": float(np.sum(science_in[distance<=r]-bg)),
                     "aperture_pixels": int(np.count_nonzero(distance<=r)),
                     "background_pixels": int(background.sum()),"background_median_per_pixel":float(bg)}
            for r in radii}

target_results={band:native_measure(data,TARGET) for band,data in bands.items()}
assert all(target_results.values()) and sn.separation(TARGET).arcsec > 4.35
left=bands[bl]
right=bands[nl]
assert left["sky"].shape==right["sky"].shape
wcs_delta=left["sky"].separation(right["sky"]).arcsec
assert float(np.max(wcs_delta)) < .003962
valid_both=left["mask"] & right["mask"]

# A source centroid check is a diagnostic, not a data-driven registration correction.
def compact_offset():
    f=left["rate"]
    med=float(np.median(f[valid_both]))
    signal=1.4826*np.median(np.abs(f[valid_both]-med))
    found=np.argwhere(valid_both & (f==maximum_filter(f,size=15)) & (f>=med+12*signal))
    shifts=[]
    for yy,xx in found:
        if yy<10 or xx<10 or yy>=f.shape[0]-10 or xx>=f.shape[1]-10:
            continue
        pos=left["sky"][yy,xx]
        if min(pos.separation(TARGET).arcsec,pos.separation(sn).arcsec)<3.:
            continue
        cut=(slice(yy-5,yy+6),slice(xx-5,xx+6))
        if not valid_both[cut].all():
            continue
        u0,v0=np.meshgrid(np.arange(-5,6),np.arange(-5,6))
        def cent(data):
            stamp=data["rate"][cut]
            rim=(np.hypot(u0,v0)>4)
            signal=np.maximum(0,stamp-np.median(stamp[rim]))*(np.hypot(u0,v0)<=4)
            if signal.sum()<=0:
                return None
            return np.array([np.sum(signal*u0),np.sum(signal*v0)])/signal.sum()
        a,b=cent(left),cent(right)
        if a is not None and b is not None and max(np.linalg.norm(a),np.linalg.norm(b))<1.5:
            shifts.append((b-a).tolist())
    return shifts

shifts=compact_offset()
centre=left["sky"][left["sky"].shape[0]//2,left["sky"].shape[1]//2]
frame=SkyOffsetFrame(origin=centre)
controls=[]
for dy in np.arange(-7.5,8.,2.5):
    for dx in np.arange(-7.5,8.,2.5):
        c=SkyCoord(lon=dx*u.arcsec,lat=dy*u.arcsec,frame=frame).icrs
        if c.separation(sn).arcsec <4.35 or c.separation(TARGET).arcsec <4.7:
            continue
        accepted=True
        for row in bands.values():
            sx,sy=row["wcs"].world_to_pixel(c)
            if min(sx+.5,sy+.5,row["mask"].shape[1]-.5-sx,row["mask"].shape[0]-.5-sy)*.03962 < 2.35:
                accepted=False
        if not accepted:
            continue
        a=native_measure(left,c)
        b=native_measure(right,c)
        if a and b:
            controls.append((c,a,b))

differences={}
for radius in radii:
    rad=str(radius)
    a=target_results[bl][rad]["net_flux_density_erg_cm2_s_A"]
    b=target_results[nl][rad]["net_flux_density_erg_cm2_s_A"]
    differences[rad]={}
    for scale in scales:
        term="net_flux_density_erg_cm2_s_A"
        values=np.array([cb[rad][term]-scale*ca[rad][term] for _,ca,cb in controls])
        background=np.median(values)
        scatter=1.4826*np.median(np.abs(values-background))
        net=b-scale*a
        differences[rad][str(scale)]={"target_net_flux_density_erg_cm2_s_A":float(net),
            "off_source_median":float(background),"off_source_robust_scatter":float(scatter),
            "target_delta_over_robust_scatter":float((net-background)/scatter) if scatter>0 else None}

result={"anchor_deg":[TARGET.ra.deg,TARGET.dec.deg],"distance_from_sn_arcsec":float(sn.separation(TARGET).arcsec),
        "native_masks":{band:{"WHT_typing": data["weight_type"],"valid_pixels":int(data["mask"].sum()),
           "total_pixels":data["mask"].size,"context_bit_values":np.unique(data["context"]).tolist(),
           "common_valid_pixels":int(valid_both.sum())} for band,data in bands.items()},
        "maximum_native_header_wcs_separation_arcsec":float(np.max(wcs_delta)),
        "compact_source_centroid_offsets_native_xy":shifts,
        "compact_source_centroid_offset_median_native_xy":np.median(shifts,axis=0).tolist() if shifts else None,
        "target":target_results,
        "control_count":len(controls),"subtracted":differences}
(PACKET/"measurement.json").write_text(json.dumps(result,indent=2)+"\n")

fig,ax=plt.subplots(1,3,figsize=(11.5,4.0),layout="constrained")
from matplotlib.patches import Circle
sx,sy=right["wcs"].world_to_pixel(TARGET)
extent=(sx-80,sx+80,sy-80,sy+80)
inner=(right["sky"].separation(TARGET).arcsec<3.1) & valid_both
pooled=np.concatenate((left["units_flux_density"][inner],right["units_flux_density"][inner]))*1e19
joint_lo,joint_hi=np.nanpercentile(pooled,[4,99.6])
for axes,label,img in zip(ax,(bl,nl,"F657N − F631N"),(left["units_flux_density"],right["units_flux_density"],right["units_flux_density"]-left["units_flux_density"]),strict=True):
    shown=np.where(valid_both,img,np.nan)*1e19
    lo,hi=joint_lo,joint_hi
    if label.startswith("F657N −"):
        hi=float(np.nanpercentile(np.abs(shown[inner]),99.6))
        lo=-hi
    artist=axes.imshow(shown,origin="lower",cmap="coolwarm" if lo<0 and label.startswith("F657N −") else "magma",vmin=lo,vmax=hi)
    axes.set(xlim=extent[:2],ylim=extent[2:],title=label,xticks=[],yticks=[])
    for rad in (.9,1.6,2.35):
        axes.add_patch(Circle((sx,sy),rad/.03962,fill=False,ec="white",alpha=.65,ls="-" if rad==.9 else ":"))
    fig.colorbar(artist,ax=axes,shrink=.8,orientation="horizontal",label=r"$10^{-19}$ erg cm$^{-2}$ s$^{-1}$ Å$^{-1}$ pixel$^{-1}$")
fig.savefig(PACKET/"m51-native-pair.png",dpi=155)
