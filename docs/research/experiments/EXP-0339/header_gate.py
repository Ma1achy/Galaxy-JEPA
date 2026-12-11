"""Validate only FITS header blocks of two fixed primary MAST association versions."""
from hashlib import sha256
from http.client import HTTPSConnection
import json
from pathlib import Path
from urllib.parse import urlencode
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS
from astropy import units as u

PACKET = Path(__file__).resolve().parent
RAW = PACKET / "raw"
HOST = "mast.stsci.edu"
TOTAL = 3_536_640
BLOCK = 2880
MAX_HEADER_BYTES = 80 * BLOCK
EXPECTED_MD5_CADC = {"id5p01040":"9addec66f0b828628524b9adc71dffcb",
                     "id5p01050":"109f670613de5bcfe4b3559d7c682eff"}
IDENTITIES = {
    "id5p01040": ("F631N", '"6a203a62-35f700"'),
    "id5p01050": ("F657N", '"6b103af6-35f700"'),
}
CENTRE = SkyCoord(202.469575, 47.195258, unit="deg")
PARENT = SkyCoord(202.4696,47.1952,unit="deg")
TARGET = SkyCoord(202.52388668253158, 47.16854528719661, unit="deg")

def transport(root, tag, start, length, *, allow_fetch=False):
    """Single conditional response, no fallback. Read only after verifying the envelope."""
    end = start + length - 1
    path = "/api/v0.1/Download/file?" + urlencode({"uri":f"mast:HST/product/{root}_drc.fits"})
    headers = {"If-Match":tag, "Range":f"bytes={start}-{end}", "Accept-Encoding":"identity"}
    conn = HTTPSConnection(HOST, timeout=10)
    stem=RAW/f"{root}.{start}-{end}"
    receipt_path=stem.with_suffix(stem.suffix+".receipt.json")
    payload_path=stem.with_suffix(stem.suffix+".block")
    if receipt_path.exists() and payload_path.exists():
        receipt=json.loads(receipt_path.read_text())
        payload=payload_path.read_bytes()
        assert receipt["etag"]==tag and receipt["content_range"]==f"bytes {start}-{end}/{TOTAL}"
        assert receipt["request_path"]==path and len(payload)==length and sha256(payload).hexdigest()==receipt["received_sha256"]
        assert receipt["status"]==206 and receipt["response_envelope_pass"]
        return payload
    if not allow_fetch:
        raise RuntimeError(f"{root}: local receipt/payload missing; offline replay stopped")
    try:
        conn.request("GET", path, headers=headers)
        reply = conn.getresponse()
        conditions = (
            reply.status == 206, reply.getheader("Content-Range") == f"bytes {start}-{end}/{TOTAL}",
            reply.getheader("Content-Length") == str(length), reply.getheader("ETag") == tag,
            not reply.getheader("Location"), reply.getheader("Content-Encoding","identity") == "identity",
        )
        receipt={"status": reply.status,"content_range":reply.getheader("Content-Range"),
                 "etag":reply.getheader("ETag"),"content_length":reply.getheader("Content-Length"),
                 "last_modified":reply.getheader("Last-Modified"),
                 "location_header_present":bool(reply.getheader("Location")),
                 "response_envelope_pass":all(conditions),"requested_bytes":[start,end],
                 "expected_etag":tag,"request_path":path}
        stem.with_suffix(stem.suffix+".receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
        if not all(conditions):
            raise RuntimeError(f"{root}: range contract rejected before payload read [{start},{end}]")
        payload=reply.read(length)
        if len(payload) != length:
            raise RuntimeError(f"{root}: short range payload [{start},{end}]")
        receipt["received_sha256"] = sha256(payload).hexdigest()
        stem.with_suffix(stem.suffix+".block").write_bytes(payload)
        stem.with_suffix(stem.suffix+".receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
        return payload
    finally:
        conn.close()

def headers(root, tag, *, allow_fetch=False):
    hdu_offset=0
    acquired=0
    records=[]
    while hdu_offset < TOTAL:
        raw=bytearray()
        while not any(raw[pos:pos+80]==b"END"+b" "*77 for pos in range(0,len(raw),80)):
            assert acquired+BLOCK <= MAX_HEADER_BYTES and hdu_offset+len(raw)+BLOCK <= TOTAL
            raw.extend(transport(root,tag,hdu_offset+len(raw),BLOCK,allow_fetch=allow_fetch))
            acquired+=BLOCK
        new=fits.Header.fromstring(bytes(raw).decode("ascii"),sep="")
        if not records:
            assert new.get("SIMPLE") is True and new.get("NAXIS")==0
        else:
            assert new.get("GCOUNT")==1 and new.get("PCOUNT")==0
            extension=new["XTENSION"].strip()
            if len(records)<4:
                assert extension=="IMAGE"
            else:
                assert len(records)==4 and extension=="BINTABLE" and new["BITPIX"]==8 and new["NAXIS"]==2
        shape=[int(new[f"NAXIS{x}"]) for x in range(1,new["NAXIS"]+1)]
        data_bytes=abs(new["BITPIX"])//8*int(np.prod(shape)) if shape else 0
        data_offset=hdu_offset+len(raw)
        records.append({"header":new,"name":new.get("EXTNAME","PRIMARY"),"shape_fits_order":shape,
                        "header_offset":hdu_offset,"data_offset":data_offset,"native_payload_bytes":data_bytes,
                        "header_sha256":sha256(raw).hexdigest()})
        hdu_offset=data_offset+((data_bytes+BLOCK-1)//BLOCK)*BLOCK
    assert hdu_offset==TOTAL
    return records,acquired

def verify_hdus(root,band,entries):
    primary=entries[0]["header"]
    assert {primary.get("ROOTNAME","").lower().removesuffix("_drc.fits"),primary.get("ASN_ID","").lower()} & {root}
    assert all(primary.get(k)==v for k,v in {"TELESCOP":"HST","INSTRUME":"WFC3","DETECTOR":"UVIS",
                 "FILTER":band, "PROPOSID":14763}.items())
    assert [entry["name"] for entry in entries] == ["PRIMARY","SCI","WHT","CTX","HDRTAB"]
    assert primary.get("NEXTEND")==4
    science,wht,ctx=entries[1:4]
    width,height=science["shape_fits_order"]
    assert wht["shape_fits_order"]==[width,height] and ctx["shape_fits_order"][:2]==[width,height]
    assert science["header"]["BITPIX"] == wht["header"]["BITPIX"] == -32 and ctx["header"]["BITPIX"]==32
    w=WCS(science["header"]).celestial
    sx,sy=w.world_to_pixel(TARGET)
    native_scale_arcsec=np.sqrt(abs(np.linalg.det(w.pixel_scale_matrix)))*3600
    assert .025 < native_scale_arcsec < .055
    x=np.linspace(-.5,width-.5,257)
    y=np.linspace(-.5,height-.5,257)
    edges_x=np.r_[x,x,np.full_like(y,-.5),np.full_like(y,width-.5)]
    edges_y=np.r_[np.full_like(x,-.5),np.full_like(x,height-.5),y,y]
    sky=w.pixel_to_world(edges_x,edges_y)
    parent_radius=float(np.max(PARENT.separation(sky).arcsec))
    assert np.isfinite(parent_radius) and parent_radius+2 <= 252.0
    assert np.max(CENTRE.separation(sky).arcsec)+2 <= 172.0
    target_edge=float(min(sx+.5,sy+.5,width-.5-sx,height-.5-sy)*native_scale_arcsec)
    assert target_edge>2.5
    for record in (wht,ctx):
        # Ancillary planes can inherit the SCI grid when the FITS extension has no WCS cards.
        h=record["header"]
        if all(key in h for key in ("CTYPE1","CTYPE2","CRPIX1","CRPIX2")):
            aux=WCS(h).celestial.pixel_to_world(edges_x,edges_y)
            assert float(np.max(aux.separation(sky).arcsec)) < .001
    keys=("ROOTNAME","ASN_ID","TELESCOP","INSTRUME","DETECTOR","FILTER","PROPOSID","TARGNAME",
          "EXPTIME","DATE-OBS","CAL_VER","CRDS_CTX","PHOTMODE","D001OUWE","D002OUWE","WCSNAME")
    return {"hdu_layout":[{k:v for k,v in e.items() if k!="header"} for e in entries],
            "native_pixel_scale_arcsec":native_scale_arcsec,"target_pixel_xy": [float(sx),float(sy)],
            "sky_parent_max_envelope_radius_arcsec":parent_radius,"target_min_edge_arcsec":target_edge,
            "sky_corners_icrs_deg":np.column_stack((w.pixel_to_world(
                [-.5,width-.5,width-.5,-.5],[-.5,-.5,height-.5,height-.5]).ra.deg,
                w.pixel_to_world([- .5,width-.5,width-.5,-.5],[-.5,-.5,height-.5,height-.5]).dec.deg)).tolist(),
            "primary_selected_header":{key:primary.get(key) for key in keys},
            "science_unit":science["header"].get("BUNIT"),"science_photflam":science["header"].get("PHOTFLAM")}

if __name__=="__main__":
    readback={}
    for root,(band,tag) in IDENTITIES.items():
        entries,received=headers(root,tag,allow_fetch="--fetch" in __import__("sys").argv)
        readback[root] = {"etag":tag,"header_bytes":received,**verify_hdus(root,band,entries)}
    (PACKET/"native-header-result.json").write_text(json.dumps(readback,indent=2)+"\n")
