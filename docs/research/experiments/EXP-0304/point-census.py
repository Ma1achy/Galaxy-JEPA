"""Archived exact CPU-known point byte census before native tile allocation."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

CAPACITY = 32768
BRIGHTNESS_GATE = .001*.15
EXTENT = 1.85


def points(records):
    words = records.view("<u4")
    flags = (words[:,3]>>14) & 0x3ffff
    archetype = (flags>>6) & 7
    selection = (archetype==4) | ((flags&2)!=0)
    foreground=((flags&2)!=0)
    return selection,foreground,(words[:,3]>>12)&3


def band_flux(rows, lut):
    """Reference double interpolation of archived stellar coefficient grid."""
    score = np.ascontiguousarray(rows[:,13]).view("<f2").reshape(-1,2).astype(float)
    amp = np.where(rows[:,12]<-16, 0., np.logaddexp(rows[:,12].astype(float), 0.))
    def interval(x,g):
        i = np.clip(np.searchsorted(g,x,side="right")-1,0,len(g)-2)
        p = np.clip((x-g[i])/(g[i+1]-g[i]),0,1)
        return i,p
    age, aged = interval(score[:,0],lut[5:27])
    metal, metd = interval(score[:,1],lut[:5])
    table = lut.reshape(-1,4)
    emission = np.zeros((len(rows),3))
    neb = np.clip(rows[:,7],0,1)
    for mz,zm in ((metal,1-metd),(metal+1,metd)):
        for ai,am in ((age,1-aged),(age+1,aged)):
            index = mz*22+ai
            emission += (zm*am)[:,None] * (table[11+index,:3]+neb[:,None]*table[121+index,:3])
    return emission*amp[:,None]


def artifact(path,digest,count):
    raw = path.read_bytes()
    assert sha256(raw).hexdigest()==digest
    return np.frombuffer(raw,dtype="<f4").reshape(count,16)


def inspect(root, frame):
    tag = frame["tag"]
    base = artifact(root/(tag+"-base.f32"),frame["baseHash"],frame["baseCount"])
    macro = artifact(root/(tag+"-macro.f32"),frame["macroHash"],frame["macroCount"])
    assert sha256(bytes(macro.nbytes)).hexdigest()==frame["residualHash"]
    lut = np.array(frame["lut"],dtype="<f4")
    assert sha256(lut.tobytes()).hexdigest()==frame["lutHash"]
    camera = frame["camera"]
    assert frame["provenanceFilter"] == -1 and camera["persp"]==0 and camera["mode"]=="orbit"
    assert camera["width"]==camera["height"]==448
    assert camera["panGal"] == [0,0,0]
    dynamic = frame["activeSlots"]-frame["macroCount"]-CAPACITY-frame["baseCount"]
    assert dynamic==0
    weights = np.concatenate([np.ones(frame["macroCount"]), np.zeros(CAPACITY), np.ones(frame["baseCount"])]).astype("<f4")
    assert sha256(weights.tobytes()).hexdigest()==frame["weightsHash"]
    rot = np.array(frame["rotation"]).reshape(3,3)

    result={"macro_point_like":int(points(macro)[0].sum()),"dynamic_active_slots":dynamic,"child_slots":CAPACITY,
            "child_positive_weights_from_matching_hash":0,"full_lod_weights_digest":frame["weightsHash"],
            "camera_base_hardware_digest":frame["baseHash"]}
    selected,foreground,provenance = points(base)
    result["base_nonpoint_count"]=int((~selected).sum())
    result["base_foreground_flag_count"]=int(foreground.sum())
    result["base_provenance"]=np.bincount(provenance,minlength=4).tolist()
    assert np.all((base[selected].view("<u4")[:,3]>>14)&1 == 0)
    selected = base[selected]
    flux = band_flux(selected,lut.astype(float))
    assert np.all(np.isfinite(flux)) and np.all(flux>=0)
    xy = (selected[:,:3] @ rot.T)[:,:2]
    peak = {}
    support = {}
    edge_margin = {}
    inside = {}
    for dims in (448,1344):
        proj = camera["baseScale256"]*dims/256*camera["zoom"]
        peak[dims] = flux.max(axis=1)*(proj/camera["baseScale256"])**2/(2*np.pi*.20)
        screen = dims*.5 + xy * proj
        edge_margin[dims] = float(np.min(np.abs(np.stack([screen+EXTENT, screen-EXTENT-dims]))))
        support[dims] = (((screen+EXTENT)>=0)&((screen-EXTENT)<dims)).all(axis=1)
        inside[dims] = ((screen>=0)&(screen<dims)).all(axis=1)
    np.testing.assert_allclose(peak[1344],9*peak[448],rtol=2e-15,atol=0)
    passed = {dims:peak[dims]>=BRIGHTNESS_GATE for dims in peak}
    coarse_norm = peak[1344]/9>=BRIGHTNESS_GATE
    assert np.array_equal(coarse_norm,passed[448])
    promoted = passed[1344]&~passed[448]
    on_both = support[448]&support[1344]
    both_centre = inside[448]&inside[1344]
    in_view = promoted&on_both
    results={**result,"base_point_like":len(peak[448]),
             "base_would_pass_448_gate":int(passed[448].sum()),
             "base_would_pass_1344_gate":int(passed[1344].sum()),
             "coarse_normalized_fine_gate_equivalent":True,
             "point_cull_coarse_gate_ratio_min_p01_median_max":np.quantile(peak[448]/BRIGHTNESS_GATE,[0,.01,.5,1]).tolist(),
             "point_cull_nearest_relative_to_coarse_gate":float(np.min(np.abs(peak[448]/BRIGHTNESS_GATE-1))),
             "point_cull_nearest_relative_to_fine_gate":float(np.min(np.abs(peak[1344]/BRIGHTNESS_GATE-1))),
             "both_scales_angular_centres_in_view":int(both_centre.sum()),
             "promoted_by_threshold_at_any_position":int(promoted.sum()),
             "promoted_and_native_supports_hit_view_at_both":int(in_view.sum()),
             "promoted_and_centre_in_both_views":int((promoted&both_centre).sum()),
             "would_pass_point_cull_and_viewport":{dims:int((passed[dims]&support[dims]).sum()) for dims in peak},
             "minimum_screen_border_distance_px":edge_margin,
             "pure_point_gate_input_flux_before_transfer":(flux[in_view].sum(axis=0)*camera["zoom"]**2).tolist(),
             "all_four_arm_band_order":["F814W","F657N","F555W"]}
    return results


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("point_data",type=Path)
    args=p.parse_args()
    manifest=json.loads((args.point_data/"manifest.json").read_text())
    out={frame["tag"]:inspect(args.point_data,frame) for frame in manifest["arms"]}
    print(json.dumps(out,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
