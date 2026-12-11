"""Cost-minimized support-only plan from exact native kernel contributors."""
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import runpy
import sys

import numpy as np

from support import headers, run

p0186,p0205,p0208,worktree,p0180 = map(Path,sys.argv[1:6])

def contiguous(arr):
    cut = np.where(np.diff(arr) > 1)[0]
    return list(zip(arr[np.r_[0,cut+1]].tolist(),arr[np.r_[cut,-1]].tolist()))

def coalesce(runs, merge):
    first,last = runs[0]
    survivors = []
    for index,(start,end) in enumerate(runs[1:]):
        if index not in merge:
            survivors.append((first,last))
            first = start
        last = end
    survivors.append((first,last))
    return survivors

def endpoint_check(ranges, exact):
    pos = np.array([lo for lo,_ in ranges])
    end = np.array([hi for _,hi in ranges])
    at = np.searchsorted(pos,exact,side="right")-1
    assert np.all(at>=0) and np.all(exact<=end[at])
    assert np.all(pos[1:] > end[:-1])

models,required,_,meta = run()
runs = {band:contiguous(pixels) for band,pixels in required.items()}
gaps = sorted((b-a-1,band,index) for band,pieces in runs.items()
              for index,((_,a),(b,_)) in enumerate(zip(pieces,pieces[1:])))
strict_count = sum(map(len,runs.values()))
pixel_bytes = 8*sum(map(len,required.values()))
original_argv = sys.argv
sys.argv = [str(p0205/"plan.py"),str(worktree),str(p0180),str(p0186)]
with redirect_stdout(StringIO()):
    prior = runpy.run_path(str(p0205/"plan.py"))
sys.argv = original_argv
cap_proof,pixel_edges = prior["cap_proof"],prior["pixel_edges"]

def optimized_option(request_cap, include=False):
    assert request_cap%2 == 0
    desired = min(strict_count,request_cap//2)
    assert desired>=len(runs)
    selected_gaps = gaps[:strict_count-desired]
    output = {}
    ranges = []
    for band,pieces in runs.items():
        boundaries = coalesce(pieces, {item[2] for item in selected_gaps if item[1] == band})
        endpoint_check(boundaries,required[band])
        mn = float("inf")
        protected = float("inf")
        nx = models[band].nx
        if include:
            for a,b in boundaries:
                y0,x0 = divmod(a,nx)
                y1,x1 = divmod(b,nx)
                xlimits = [x0,x1] if y0 == y1 else [0,nx-1]
                proof = cap_proof(pixel_edges(models[band].wcs,*xlimits,y0,y1))
                mn = min(mn,proof["parent_margin_arcsec"])
                protected = min(protected,*proof["protection_clearance_arcsec"].values())
            assert mn > 0 and protected > 120
        arr = headers[band]
        extensions = {row["keywords"].get("EXTNAME","PRIMARY"):row for row in arr["hdus"]}
        output[band] = {"runs_per_plane":len(boundaries),"payload_bytes_both_planes":8*sum(b-a+1 for a,b in boundaries)}
        if include:
            output[band] |= {"positive_parent_margin_arcsec":mn,"protected_clearance_arcsec":protected}
            for ext in ("WHT","CON"):
                hd = extensions[ext]
                assert hd["data_bytes"] == 4*models[band].nx*models[band].ny
                key = hd["keywords"]
                assert key["BITPIX"] == (32 if ext=="CON" else -32)
                assert key.get("BZERO",0)==0 and key.get("BSCALE",1)==1
                assert (key["NAXIS1"],key["NAXIS2"],key.get("NAXIS3",1)) == (models[band].nx,models[band].ny,1)
                for j,(a,b) in enumerate(boundaries):
                    start = hd["data_start"]+4*a
                    end = hd["data_start"]+4*(b+1)-1
                    count = end-start+1
                    assert hd["data_start"]<=start<=end<hd["data_start"]+hd["data_bytes"]<arr["file_bytes"]
                    ranges.append({"band":band,"extension":ext,"native_flat_indices_inclusive":[a,b],
                                   "filename":f"{band}-{ext}-{j:03d}.bin",
                                   "url":arr["url"],"if_match":arr["etag"],
                                   "request_range":f"bytes={start}-{end}",
                                   "expected_content_range":f"bytes {start}-{end}/{arr['file_bytes']}",
                                   "expected_content_length":count})
    total_bytes = sum(row["payload_bytes_both_planes"] for row in output.values())
    assert len(ranges)==2*desired if include else not ranges
    if include:
        assert sum(r["expected_content_length"] for r in ranges) == total_bytes
    return {"budgets":{"total_requests":2*desired,"bytes":total_bytes,
                       "strict_kernel_bytes":pixel_bytes,"collateral_bytes":total_bytes-pixel_bytes},
            "bands":output,"ranges":ranges}

cap = int(sys.argv[6]) if len(sys.argv) == 7 else 124
chosen = optimized_option(cap,include=True)
payload_by_request = [r["expected_content_length"] for r in chosen["ranges"]]
request_min_header_bytes = sum(len(f"Range: {r['request_range']}\r\nIf-Match: {r['if_match']}\r\nAccept-Encoding: identity\r\n".encode()) for r in chosen["ranges"])
out = {"state":"exact offline WHT/CON plan only; no archive requests or image arrays accessed",
       "choice_reason":f"minimum payload at cap of {cap} requests, with each band using identical intervals for WHT/CON",
       "strict_request_count":strict_count*2,
       "exact_2d_plan":chosen,
       "payload_extrema_bytes":[min(payload_by_request),max(payload_by_request)],
       "request_header_floor_bytes":request_min_header_bytes,
       "request_overhead_unmeasured":"TLS, request/status headers beyond the stated floor, latency, retries, and transfer timing",
       "byte_count_frontier":[optimized_option(value)["budgets"] for value in (6,24,48,124,248,512,768,1024,strict_count*2)],
       "source_per_band_index_digest":{b:meta[b]["all_registered_indices_sha256"] for b in meta}}
print(json.dumps(out,indent=2))
