"""Independently validate actual census and masked Float32 words in native capture packets."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np


def load(root):
    manifest = json.loads((root / "result.json").read_text())
    n = manifest["size"]
    total = (n // 16)**2
    frames = {}
    for f in manifest["frames"]:
        raw = (root / f["censusFile"]).read_bytes()
        assert sha256(raw).hexdigest() == f["metaHash"] and len(raw) == total * 20
        a = np.frombuffer(raw, "<u4")
        caps = a[2*total:3*total] & 0x1fff
        cursors = a[3*total:4*total]
        actual = np.flatnonzero(cursors > caps).tolist()
        assert actual == f["pressure"], f["tag"]
        arrays = {}
        for key, hash_key, channels in (("file","rasterSha256",3),
                                         ("emissionFile","emissionHash",4),
                                         ("transmissionFile","transmissionHash",4)):
            if key not in f:
                continue
            raw = (root / f[key]).read_bytes()
            assert sha256(raw).hexdigest() == f[hash_key]
            arr = np.frombuffer(raw, "<u4")
            arrays[key] = (arr.reshape(channels,n,n) if channels == 3
                           else arr.reshape(n,n,channels).transpose(2,0,1))
        frames[f["tag"]] = (actual, arrays)
    return n, frames


def compare(n, a, b, extra=()):
    mask = np.ones((n,n), bool)
    for tile in set(a[0]) | set(b[0]) | set(extra):
        row,col = divmod(tile,n//16)
        mask[16*row:16*(row+1),16*col:16*(col+1)] = False
    return {name: int(np.count_nonzero(a[1][name][:,mask] != b[1][name][:,mask]))
            for name in a[1].keys() & b[1].keys()}


def main():
    root = Path(sys.argv[1])
    plans = {
        'EXP-0294': [('off','restore'),('dust-only','dust-only-repeat'),('combined','combined-repeat'),('active-off','active-on')],
        'EXP-0296': [('off','restore'),('dust-only','dust-only-repeat'),('combined','combined-repeat'),('emitters','emitters-repeat')],
    }
    out = {}
    experiments = {e: load(root/e/'capture') for e in plans}
    for name, pairs in plans.items():
        n, frames = experiments[name]
        out[name] = {f"{a}/{b}": compare(n, frames[a], frames[b]) for a,b in pairs}
    n,latest = experiments["EXP-0296"]
    n_old,older = experiments["EXP-0294"]
    assert n == n_old
    union = [41,69,71,713]
    out["cross_experiment"] = {a: compare(n, latest[a], older[a], union) for a in ["off","dust-only","combined"]}
    print(json.dumps(out,indent=2,sort_keys=True))
    assert all(v == 0 for pairs in out.values() for buffers in pairs.values() for v in buffers.values())


if __name__ == '__main__':
    main()
