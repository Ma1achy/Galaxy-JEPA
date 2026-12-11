"""Post hoc native-aperture centre sensitivity. Local receipts only, no interpolation."""
import json
from hashlib import sha256
from pathlib import Path
import sys
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.wcs import WCS

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from header_gate import IDENTITIES, TARGET, PACKET, RAW, headers

original=json.loads((PACKET/"measurement.json").read_text())
receipts=json.loads((PACKET/"science-receipts.json").read_text())
offset_x, offset_y=np.array(original["compact_source_centroid_offset_median_native_xy"])
radii=(.7,.9,1.1)
scales=(.8,1.,1.2)
signed={}
sn=SkyCoord(202.521273125,47.169700750,unit="deg")
for root,(band,tag) in IDENTITIES.items():
    entries,_=headers(root,tag)
    image_hdu=entries[1]
    sky_wcs=WCS(image_hdu["header"]).celestial
    native={}
    for layer,dtype in zip(entries[1:4],(">f4",">f4",">i4"),strict=True):
        start=layer["data_offset"]
        end=start+layer["native_payload_bytes"]-1
        receipt,=[r for r in receipts if r["root"]==root and r["plane"]==layer["name"]]
        payload=(RAW/f"{root}.{start}-{end}.block").read_bytes()
        assert receipt["inclusive_range"]==[start,end] and receipt["etag"]==tag
        assert len(payload)==layer["native_payload_bytes"] and sha256(payload).hexdigest()==receipt["payload_sha256"]
        native[layer["name"]]=np.frombuffer(payload,dtype=dtype).reshape(layer["shape_fits_order"][::-1])
    image = native["SCI"].astype(float)*float(image_hdu["header"]["PHOTFLAM"])
    y,x=np.indices(image.shape)
    sky=sky_wcs.pixel_to_world(x,y)
    valid=(np.isfinite(image) & np.isfinite(native["WHT"]) & (native["WHT"]>0) &
           (native["CTX"]>0))
    sx,sy=sky_wcs.world_to_pixel(TARGET)
    modes=(("nominal",0),) if band=="F631N" else (("negative",-1),("nominal",0),("positive",1))
    fixed={}
    for mode, sign in modes:
        px,py=sx+sign*offset_x,sy+sign*offset_y
        c=sky_wcs.pixel_to_world(px,py)
        distances=c.separation(sky).arcsec
        annulus=(distances>=1.6) & (distances<=2.35)
        valid_count = int(np.count_nonzero(valid & (distances<=2.35)))
        support_count = int(np.count_nonzero(distances<=2.35))
        min_detector_edge_px=min(px+.5,py+.5,image.shape[1]-.5-px,image.shape[0]-.5-py)
        assert min_detector_edge_px*.03962>2.35 and c.separation(sn).arcsec>4.35
        assert valid_count==support_count and support_count>0
        background=np.median(image[annulus])
        nets={str(r):float((image[distances<=r]-background).sum()) for r in radii}
        fixed[mode]={"aperture_centres_pixel_xy":[float(px),float(py)],"valid_support_pixels":valid_count,
             "annulus_pixels":int(np.count_nonzero(annulus)),
             "separation_from_nominal_arcsec":float(TARGET.separation(c).arcsec),"net_flux_density":nets}
    signed[band]=fixed

invariance=True
rows=[]
for radii_value in radii:
    radius=str(radii_value)
    for scale in scales:
        before=original["subtracted"][radius][str(scale)]["target_net_flux_density_erg_cm2_s_A"]
        fixed=signed["F631N"]["nominal"]["net_flux_density"][radius]
        values={mode:row["net_flux_density"][radius]-scale*fixed for mode,row in signed["F657N"].items()}
        assert np.isclose(before,values["nominal"],rtol=0,atol=1e-27)
        signs=[int(np.sign(v)) for v in values.values()]
        invariance &= all(sign==signs[0] for sign in signs)
        rows.append({"radius_arcsec":radii_value,"scale":scale,"flux_density_erg_cm2_s_A":values,
             "sign_unchanged":len(set(signs))==1})
out={"median_f657n_minus_f631n_offset_native_xy":[float(offset_x),float(offset_y)],
     "all_nine_signs_invariant":bool(invariance),"measurements":rows,"coverage":signed}
(HERE/"registration-sensitivity.json").write_text(json.dumps(out,indent=2)+"\n")
