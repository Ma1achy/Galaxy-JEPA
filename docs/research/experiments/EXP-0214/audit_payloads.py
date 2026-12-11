"""Validate response metadata and analyse local WHT/CON only; has no archive client."""
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from support import complete_support, names, run, sample_shape, shifts, targets

@dataclass
class RejectedTransfer(ValueError):
    reason: str

def exact_headers(expected, received):
    pairs = {"filename":expected["filename"],"status":206,"url":expected["url"],
             "etag":expected["if_match"],"content_range":expected["expected_content_range"],
             "content_length":expected["expected_content_length"],"content_encoding":"identity"}
    for key,val in pairs.items():
        if received.get(key) != val:
            raise RejectedTransfer(f"Wrong response {key}")
    if received.get("redirected") is not False:
        raise RejectedTransfer("Missing or failed no-redirect check")

def verify_bytes(expected,received,data):
    if len(data) != expected["expected_content_length"]:
        raise RejectedTransfer("Wrong payload length")
    if sha256(data).hexdigest() != received.get("sha256"):
        raise RejectedTransfer("Wrong payload checksum")

def support_report(raw_paths, plan_path, receipt_path):
    plan = json.loads(plan_path.read_text())["exact_2d_plan"]
    receipts = json.loads(receipt_path.read_text())
    response_map = {r["filename"]:r for r in receipts}
    if len(receipts) != len(response_map) or set(response_map) != {r["filename"] for r in plan["ranges"]}:
        raise RejectedTransfer("Extra, duplicate, or missing receipts")
    models, required, _, geometry = run()
    store = {}
    for band,needed in required.items():
        store[band] = {kind:np.empty_like(needed,dtype=dtype) for kind,dtype in (("WHT",np.float32),("CON",np.int32))}
    total = 0
    captured = {(band,ext):np.zeros(len(needed),dtype=bool) for band,needed in required.items() for ext in ("WHT","CON")}
    for expected in plan["ranges"]:
        filename = expected["filename"]
        receipt = response_map[filename]
        exact_headers(expected,receipt)
        path = raw_paths / filename
        if not path.is_file() or path.is_symlink() or path.stat().st_size != expected["expected_content_length"]:
            raise RejectedTransfer("Wrong local payload file or size")
        data = path.read_bytes()
        verify_bytes(expected,receipt,data)
        total += len(data)
        if total > plan["budgets"]["bytes"]:
            raise RejectedTransfer("Exceeded exact byte budget")
        band,ext = expected["band"],expected["extension"]
        if ext not in ("WHT","CON"):
            raise RejectedTransfer("Out-of-scope extension")
        lo,hi = expected["native_flat_indices_inclusive"]
        if 4*(hi-lo+1) != len(data):
            raise RejectedTransfer("Wrong range indexing")
        select = np.searchsorted(required[band],[lo,hi+1])
        where = slice(*select)
        if captured[band,ext][where].any():
            raise RejectedTransfer("Unexpected duplicate native pixels")
        captured[band,ext][where] = True
        positions = required[band][where]-lo
        raw = np.frombuffer(data,dtype=">i4" if ext=="CON" else ">f4")
        store[band][ext][where] = raw[positions]
    if total != plan["budgets"]["bytes"] or any(not mask.all() for mask in captured.values()):
        raise RejectedTransfer("Incomplete transfer or incomplete native support payload")
    mask = np.ones(np.prod(sample_shape),dtype=bool)
    counts = {}
    for band,model in models.items():
        counts[band] = []
        for target in targets:
            for dx,dy in shifts[band]:
                pixels,csr = model.prepare(target,dx,dy)
                where = np.searchsorted(required[band],pixels)
                assert np.array_equal(required[band][where],pixels)
                ok = complete_support(csr,store[band]["WHT"][where],store[band]["CON"][where])
                mask &= ok
                counts[band].append({"target_fwhm_arcsec":target, "shift_xy_arcsec":[dx,dy],
                                     "valid_sites":int(ok.sum()),"sites":len(ok)})
    shape = mask.reshape(sample_shape)
    cuts = shape.all(axis=(-1,-2))
    valid = {name:cuts[index].tolist() for index,name in enumerate(names)}
    return {"state":"coverage only, no SCI or ERR used",
            "request_count":len(receipts),"bytes":total,"site_counts_by_variant":counts,
            "all_variant_common_cut_complete":valid,
            "eligible_continuation_coverage":bool(np.any(cuts.sum(axis=1)>=2)),
            "shared_support_sha256":sha256(shape.tobytes()).hexdigest()}

def self_test():
    data = b"test"
    e = {"filename":"test-support.bin","url":"https://example.invalid/stub",
         "if_match":'\"stub\"',"expected_content_range":"bytes 0-3/876",
         "expected_content_length":4}
    r = {"filename":"test-support.bin","url":e["url"],"etag":e["if_match"],
         "content_range":e["expected_content_range"],"content_length":4,
         "status":206,"content_encoding":"identity","redirected":False,"sha256":sha256(data).hexdigest()}
    exact_headers(e,r)
    verify_bytes(e,r,data)
    failures = {}
    for key,value in (("status",200),("etag","changed"),("content_range","bytes 0-3/877"),
                      ("content_length",3),("content_encoding","gzip"),("redirected",True),("url","http://bad.invalid")):
        try:
            exact_headers(e,{**r,key:value})
        except RejectedTransfer as err:
            failures[key] = err.reason
        else:
            raise AssertionError(key)
    for label,raw in (("truncated",b"tes"),("corrupt",b"best")):
        try:
            verify_bytes(e,r,raw)
        except RejectedTransfer as err:
            failures[label] = err.reason
        else:
            raise AssertionError(label)
    return {"manufactured_contract_failures_rejected":failures}

if __name__ == "__main__":
    result = self_test() if len(sys.argv)==4 else support_report(*map(Path,sys.argv[4:7]))
    print(json.dumps(result,indent=2))
