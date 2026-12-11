"""Emit matching CPU/GPU per-tile digests from the actual raw exchange bytes."""
from hashlib import sha256
import json
from pathlib import Path
import struct

import numpy as np
from oracle import load, walk_pressure

p=Path(__file__).parent/"capture"
manifest=json.loads((p/"manifest.json").read_text())
c,=manifest["captures"]
w,h,active=(c["layout"][k] for k in ("width","height","activeSlots"))
tiles=w*h
descriptors=c["descriptors"]
bounds=load(p,c["bounds"],(active,4))
meta=load(p,c["metadata"],(5*tiles,))
received=load(p,c["records"],(-1,2))
survivors=load(p,c["survivors"],(-1,))
raster=(p/c["raster"]["file"]).read_bytes()
assert sha256(raster).hexdigest()==c["raster"]["sha256"] and len(raster)==12*w*h*16*16
assert len(received)==sum(d["cursor"] for d in descriptors)
counts, eligible=walk_pressure(bounds,meta,w,h,[d["tile"] for d in descriptors])
expected_json={t["tile"]:t["records"] for t in c["tiles"]}
rows=[]
for d in descriptors:
    t=d["tile"]
    lo=d["first"]
    hi=lo+d["cursor"]
    order=lambda seq: sorted(seq,key=lambda r:r[0]&0x7ffff)
    ref=order(eligible[t])
    raw=order(received[lo:hi].tolist())
    assert len({row[0]&0x7ffff for row in raw})==len(raw)==d["cursor"]
    assert raw==ref==expected_json[t]
    assert counts[t]==meta[2*t:2*t+2].tolist()
    d0,dn=map(int,survivors[2*t:2*t+2])
    kept=survivors[d0:d0+dn].tolist()
    assert len(kept)==d["capacity"] and not (set(kept)-{row[0] for row in raw})
    fingerprint=lambda seq: sha256(b"".join(struct.pack("<II",*r) for r in seq)).hexdigest()
    rows.append({"tile":t,"CPU_digest":fingerprint(ref),"native_digest":fingerprint(raw),
                 "raw_class_counts":counts[t],"eligible":len(raw),"retained":len(kept)})
assert c["nativeBefore"]==c["nativeAfter"] and c["exactNoWrite"] and not manifest["errors"]
print(json.dumps({"records":len(received),"tiles":rows,"no_write_sha256":c["nativeBefore"],
    "host_capacity":c["preflightControls"]["capIneligible"]["kind"],
    "host_unsupported":c["preflightControls"]["unsupported"]["kind"]},indent=2))
