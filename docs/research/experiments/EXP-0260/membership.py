"""Compare exact retained native entries and raster in held renderer states."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

SLOT_MASK = (1 << 19)-1

def load(path, sha, dtype):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError(f"Byte hash mismatch in {path}")
    return np.frombuffer(raw, dtype=dtype)

def lists(words, count):
    heads = words[:2*count].reshape(-1,2)
    cursor = 2*count
    result = []
    for start,size in heads:
        start,size = int(start),int(size)
        if start != cursor or size > 4096 or start+size > len(words):
            raise ValueError("Invalid retained entry layout")
        kept = words[start:start+size]
        if np.any(kept[1:] <= kept[:-1]) or len(np.unique(kept & SLOT_MASK)) != size:
            raise ValueError("Invalid retained native order or unique slot identity")
        result.append(kept)
        cursor += size
    if cursor != len(words):
        raise ValueError("Unclaimed retained entry data")
    return result

def compare(a,b,rasterdiff):
    membership = []
    ordering = []
    changed_slots = 0
    for i,(x,y) in enumerate(zip(a,b)):
        sx = x & SLOT_MASK
        sy = y & SLOT_MASK
        delta = len(np.setxor1d(sx,sy,assume_unique=True))
        if delta:
            membership.append(i)
            changed_slots += delta
        if not np.array_equal(x,y):
            ordering.append(i)
    shifts = set(ordering) - set(membership)
    ras = set(map(int, np.flatnonzero(rasterdiff)))
    return {
        "membership_tiles":membership, "packed_tiles":ordering, "packed_only_tiles": sorted(shifts),
        "symmetric_slot_difference_count":changed_slots, "raster_tiles":sorted(ras),
        "raster_tiles_with_membership_change":sorted(ras.intersection(membership)),
        "raster_tiles_without_membership_change":sorted(ras-set(membership)),
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("capture",type=Path)
    args = ap.parse_args()
    raw=json.loads((args.capture/"capture.json").read_text())
    n = raw["size"]
    nt = (n//16)**2
    records = {(r["scene"],r["variant"]):{s["id"]:s for s in r["samples"]}
               for r in raw["captures"]}
    def read(sample):
        held = sample["membership"]
        words = load(args.capture/held["file"],held["sha256"],"<u4")
        assert len(words) == held["words"]
        image = load(args.capture/sample["file"],sample["sha256"],"<f4").reshape(3,n,n)
        assert np.isfinite(image).all() and (image > 0).any()
        return lists(words,nt), image
    rows = []
    for key, arm in records.items():
        scene, variant = key
        for time in (0,10,24):
            anchor = f"endpoint-{time}"
            if anchor not in arm: continue
            a,aa = read(arm[anchor])
            cross = records.get((scene,"candidate"),{}) if variant=="stock" else {}
            other = [(variant,x) for x in [*(f"{anchor}-repeat-{j}" for j in range(1,4)),f"restore-{time}"] if x in arm]
            if anchor in cross: other.append(("candidate",anchor))
            for v,k in other:
                sample = records[scene,v][k]
                b,bb = read(sample)
                image_change = np.any((aa != bb).reshape(3,n//16,16,n//16,16),axis=(0,2,4)).reshape(-1)
                denom = 0.5*(np.abs(aa).sum(axis=(1,2),dtype=float)+np.abs(bb).sum(axis=(1,2),dtype=float))
                numer = np.abs(aa.astype(float)-bb).sum(axis=(1,2))
                rows.append({
                    "scene":scene, "source":[variant,anchor], "comparison":[v,k],
                    "exact_macro":arm[anchor]["macroHash"]==sample["macroHash"],
                    "exact_residuals":arm[anchor]["residualHash"]==sample["residualHash"],
                    "exact_metadata":arm[anchor]["pressure"]["metadataHash"]==sample["pressure"]["metadataHash"],
                    "exact_packed_lists":arm[anchor]["membership"]["sha256"]==sample["membership"]["sha256"],
                    "exact_raster":arm[anchor]["sha256"]==sample["sha256"],
                    "image_l1":(numer/denom).tolist(),
                    **compare(a,b,image_change),
                })
    print(json.dumps({"errors":raw["errors"],"pairs":rows},allow_nan=False,indent=2))

if __name__ == "__main__":
    main()
