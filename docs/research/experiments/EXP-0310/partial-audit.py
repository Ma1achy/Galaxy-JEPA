"""Independently verify the one saved native frame without admitting incomplete comparisons."""
import json
from pathlib import Path

import numpy as np

from tools.realism_loop import verify_native_capture as canonical

root=Path("capture")
receipt=json.loads((root/"result.json").read_text())
prior=json.loads(Path("evidence/0305-native-receipt.json").read_text())
fixture=json.loads(Path("fixture.json").read_text())
geometry=json.loads(Path("geometry.json").read_text())
assert receipt["runnerComplete"] is False
assert receipt["fatal"].startswith("AssertionError [ERR_ASSERTION]: weightsHash")
assert receipt["errors"]==[]
assert len(receipt["frames"])==1
frame=receipt["frames"][0]
low=prior["frames"][0]
assert frame["tag"]==low["tag"]=="off"
assert frame["time"]==low["time"]==0
n=fixture["size"]
crop=geometry["crop"]
tile_count=(n//16)**2
assert receipt["browser"]==prior["browser"]
assert receipt["bands"]==prior["bands"]==fixture["bands"]
assert receipt["fixture"]==prior["fixture"]==fixture["scene"]
assert receipt["size"]==n==1344 and prior["size"]==448
assert frame["shape"]==[3,n,n] and frame["crop"]==crop
assert frame["liveFrames"] is False and receipt["adapterCaps"]["supported"] is True
assert frame["detectorUniform"]==[n/2,n/2,geometry["low_to_high_detector"]["high_scale"],n,n]
assert frame["camera"]==fixture["pinned"]["camera"]==dict(low["camera"],width=n,height=n)
assert frame["params"]==low["params"]==fixture["pinned"]["params"]
assert frame["obs"]==low["obs"]==fixture["pinned"]["obs"]
assert frame["obsHash"]!=low["obsHash"]
fixed=("macroHash","baseHash","residualHash","lutHash","macroCount","baseCount","budget",
       "params","obs","time")
assert all(frame[key]==low[key] for key in fixed)
assert frame["activeSlots"]!=low["activeSlots"] and frame["weightsHash"]!=low["weightsHash"]
assert [frame[key] for key in ("macroHash","baseHash","residualHash","macroCount","baseCount","budget")]==[
    fixture["expected"]["off"][key] for key in ("macro","base","residual","macroCount","baseCount","ledger")
]
array_specs={
    "raster":("file","rasterSha256",3*n*n),
    "emission":("emissionFile","emissionHash",4*crop["width"]*crop["height"]),
    "transmission":("transmissionFile","transmissionHash",4*crop["width"]*crop["height"]),
}
verified={}
for kind,(key,hashkey,length) in array_specs.items():
    value=canonical.read_words(root,frame,key,hashkey,length)
    assert np.isfinite(value.view("<f4")).all()
    verified[kind]={"words":value.size,"sha256":frame[hashkey]}
census,pressure=canonical.census(root,frame,n)
raw=census[:2*tile_count].reshape(-1,2).sum(axis=1,dtype=np.uint64)
capacity=census[2*tile_count:3*tile_count]&0x1fff
cursors=census[3*tile_count:4*tile_count]
offsets=census[4*tile_count:].astype(np.uint64)
assert np.all(offsets+capacity<=receipt["adapterCaps"]["nativePairs"])
try:
    canonical.load_capture(root)
except ValueError as exc:
    incomplete_rejected=exc.args[0].startswith("Incomplete, failed, or unsupported capture")
else:
    incomplete_rejected=False
assert incomplete_rejected
print(json.dumps({
    "frames_written":1,"canonical_comparison_rejects_incomplete":True,
    "native_checks_before_first_failed_cross_scale_gate":["archive browser","adapter caps",
        "live RAF gate","shape/crop","raw sideband and census SHA-256","pinned parameters and observer",
        "exact macro/base/residual/ledger","fine detector uniform"],
    "failed_cross_scale_gates":{"weightsHash":[low["weightsHash"],frame["weightsHash"]],
                              "activeSlots":[low["activeSlots"],frame["activeSlots"]]},
    "checks_after_failure_verified_independently":list(fixed)+["fine camera differs only in width and height",
        "packed observation uniforms differ","no reported page error","actual raw raster digest","arena end bound"],
    "verified_native_arrays":verified,
    "partial_off_census":{"words":census.size,"tiles":tile_count,"off_pressure_tiles":pressure,
        "raw_pair_sum":int(raw.sum()),"max_raw_tile":int(raw.max()),"max_cursor_tile":int(cursors.max()),
        "sha256":frame["metaHash"]},
},indent=2))
