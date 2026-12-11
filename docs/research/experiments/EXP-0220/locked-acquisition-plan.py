"""Map exact DF2 SCI/ERR contributors without accessing either array."""
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import runpy
import sys

import numpy as np

p0186,p0205,p0208,p0214,p0219,ws,p0180 = map(Path,sys.argv[1:8])
sys.path.insert(0,str(p0214))
from support import (bands, design, headers, names, Native, sample_shape, shifts,
                     specs, targets, xcol)

def params(path):
    return json.loads(path.read_text())

def checked(directory,name):
    data = (directory/name).read_bytes()
    manifest = (directory/"manifest.sha256").read_text().splitlines()
    assert f"{sha256(data).hexdigest()}  {name}" in manifest
    return json.loads(data),sha256(data).hexdigest()

observed,observed_hash = checked(p0219,"support-report.json")
support_plan,support_plan_hash = checked(p0214,"transfer-low-collateral.json")
assert support_plan_hash == "e93eb3727713e7f2d108a04a98acef7451685b0ae61ded0e1e63a8de80390f54"
acquisition,acq_hash = checked(p0219,"acquisition.json")
assert acquisition["state"]=="all exact support ranges verified" and acquisition["plan_sha256"]==support_plan_hash
assert acquisition["received_verified_ranges"]==768 and acquisition["received_verified_bytes"]==656064
coverage = observed["all_variant_common_cut_complete"]
assert coverage == {"DF1":[False,False,True],"DF2":[False,True,True],"DF3":[False,False,False]}
assert [name for name,cuts in coverage.items() if sum(cuts)>=2] == ["DF2"]
selected_offsets = [i for i,b in enumerate(coverage["DF2"]) if b]
site_indices = np.arange(np.prod(sample_shape)).reshape(sample_shape)
selected = site_indices[names.index("DF2"),selected_offsets].ravel()
assert selected.size==162 and np.array_equal(xcol[selected_offsets],[0.,.5])

retained = {}
variants = {}
for band in bands:
    model = Native.from_headers(band)
    full = np.array([],dtype=np.int64)
    details = []
    for target in targets:
        for dx,dy in shifts[band]:
            pixels,csr = model.prepare(target,dx,dy)
            active = np.unique(csr[selected].indices)
            exact = pixels[active]
            assert np.all(np.diff(exact)>0)
            full = np.union1d(full,exact)
            details.append({"target_psf_fwhm_arcsec":target,"map_shift_xy_arcsec":[dx,dy],
                            "exact_positive_stencil_pixels":len(exact),
                            "sha256_flat_big_endian_int64":sha256(exact.astype(">i8").tobytes()).hexdigest()})
    variants[band] = details
    retained[band] = full

def contiguous(pixels):
    cut = np.where(np.diff(pixels) > 1)[0]
    return list(zip(pixels[np.r_[0,cut+1]].tolist(),pixels[np.r_[cut,-1]].tolist()))

original_argv = sys.argv
sys.argv = [str(p0205/"plan.py"),str(ws/".worktrees/s0-splats"),str(p0180),str(p0186)]
with redirect_stdout(StringIO()):
    prior = runpy.run_path(str(p0205/"plan.py"))
sys.argv = original_argv
cap_proof,pixel_edges = prior["cap_proof"],prior["pixel_edges"]

product_docs,products_hash = checked(p0205,"products.json")
requests = []
proofs = {}
for band,indices in retained.items():
    m = headers[band]
    model = Native.from_headers(band)
    ext = {h["keywords"].get("EXTNAME","PRIMARY"):h for h in m["hdus"]}
    nx = model.nx
    chunks = contiguous(indices)
    support_ranges = [r["native_flat_indices_inclusive"] for r in support_plan["exact_2d_plan"]["ranges"]
                      if r["band"]==band and r["extension"]=="WHT"]
    covered = np.searchsorted([s for s,_ in support_ranges],indices,side="right")-1
    assert np.all(covered>=0) and np.all(indices<=np.array([e for _,e in support_ranges])[covered])
    margins,protect = [],[]
    for a,b in chunks:
        y0,x0 = divmod(a,nx)
        y1,x1 = divmod(b,nx)
        assert y0==y1
        proof = cap_proof(pixel_edges(model.wcs,x0,x1,y0,y1))
        margins.append(proof["parent_margin_arcsec"])
        protect.append(min(proof["protection_clearance_arcsec"].values()))
    assert min(margins)>0 and min(protect)>120
    proofs[band] = {"fits_product_uri":product_docs[band]["dataURL"],"archive_product_id":product_docs[band]["obsid"],
                    "native_union_pixels":len(indices),"native_rows":len(np.unique(indices//nx)),
                    "proof_margin_positive_parent_arcsec":min(margins),"proof_protected_clearance_arcsec":min(protect),
                    "native_xyxy":[int(min(indices%nx)),int(min(indices//nx)),int(max(indices%nx)),
                                    int(max(indices//nx))],
                    "native_union_sha256_flat_big_endian_int64":sha256(indices.astype(">i8").tobytes()).hexdigest()}
    for label in ("SCI","ERR"):
        h = ext[label]
        v = h["keywords"]
        assert h["data_bytes"]==4*model.nx*model.ny
        assert (v["NAXIS1"],v["NAXIS2"],v.get("NAXIS3",1),v["BITPIX"])==(model.nx,model.ny,1,-32)
        assert v.get("BSCALE",1)==1 and v.get("BZERO",0)==0
        assert v["BUNIT"]=="MJy/sr"
        for index,(a,b) in enumerate(chunks):
            lo = h["data_start"]+a*4
            hi = h["data_start"]+(b+1)*4-1
            assert h["data_start"]<=lo<=hi<h["data_start"]+h["data_bytes"]<m["file_bytes"]
            requests.append({"band":band,"extension":label,"native_flat_indices_inclusive":[a,b],
                             "filename":f"{band}-{label}-{index:03d}.bin","url":m["url"],"if_match":m["etag"],
                             "request_range":f"bytes={lo}-{hi}",
                             "expected_content_range":f"bytes {lo}-{hi}/{m['file_bytes']}",
                             "expected_content_length":hi-lo+1})
total = sum(row["expected_content_length"] for row in requests)
assert total==8*sum(len(indices) for indices in retained.values())
assert len({(r["url"],r["request_range"]) for r in requests})==len(requests)
assert len({r["filename"] for r in requests})==len(requests)
request_floor = sum(len(f"Range: {r['request_range']}\r\nIf-Match: {r['if_match']}\r\nAccept-Encoding: identity\r\n".encode()) for r in requests)
print(json.dumps({"state":"verified metadata-only SCI/ERR plan; no new array requests or reads",
                  "provenance":{"support_report_sha256":observed_hash,"support_plan_sha256":support_plan_hash,
                                "wht_con_acquisition_sha256":acq_hash,"product_records_sha256":products_hash},
                  "selected_template":"DF2","selected_cut_x_offsets_arcsec":xcol[selected_offsets].tolist(),
                  "rejected_fixed_cut_support":coverage,"positions_per_cut":81,
                  "unchanged_template_geometry":specs["DF2"],"native_variant_stencil_hashes":variants,
                  "transfer_plan":{"request_count":len(requests),"protected_margin_threshold_arcsec":120,
                                   "byte_cap":total,"collateral_bytes":0,"request_header_floor_bytes":request_floor,
                                   "bands":proofs,"ranges":requests}},indent=2))
