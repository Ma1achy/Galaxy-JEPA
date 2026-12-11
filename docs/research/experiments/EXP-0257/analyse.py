"""CPU-only exact-gate and image-sensitivity analysis for EXP-0257."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent

def read(path, capture, shape):
    raw = (path / capture["file"]).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == capture["sha256"], capture["file"]
    rgb = np.frombuffer(raw, dtype="<f4").reshape(shape)
    assert np.isfinite(rgb).all(), capture["file"]
    assert (rgb > 0).any(), capture["file"]
    return rgb

def compare(a, b):
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    absolute_flux = 0.5 * np.sum(np.abs(a)+np.abs(b), axis=(1,2))
    flux_a = np.sum(a, axis=(1,2))
    flux_b = np.sum(b, axis=(1,2))
    y, x = np.indices(a.shape[1:])
    pa, pb = np.clip(a,0,None), np.clip(b,0,None)
    sat, sbt = pa.sum(axis=(1,2)), pb.sum(axis=(1,2))
    pc, pc2 = pa/sat[:,None,None], pb/sbt[:,None,None]
    centroids = [np.column_stack(((p*x).sum(axis=(1,2)),(p*y).sum(axis=(1,2)))) for p in (pc,pc2)]
    return {
        "flux_a":flux_a.tolist(), "flux_b":flux_b.tolist(),
        "flux_relative_delta":((flux_b-flux_a)/absolute_flux).tolist(),
        "relative_l1":(np.abs(a-b).sum(axis=(1,2))/absolute_flux).tolist(),
        "positive_unit_flux_l1":np.abs(pc-pc2).sum(axis=(1,2)).tolist(),
        "centroid_px_l2":np.linalg.norm(centroids[1]-centroids[0],axis=1).tolist(),
        "peak_absolute_difference":np.abs(a-b).max(axis=(1,2)).tolist(),
        "changed_pixels":(a!=b).sum(axis=(1,2)).tolist(),
    }

def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("capture", type=Path)
    args = cli.parse_args()
    raw = json.loads((args.capture/"capture.json").read_text())
    phys = json.loads((ROOT/"cores.json").read_text())
    n = raw["size"]
    report = {"errors": raw["errors"], "bands": raw["bands"], "fixtures":{}}
    for scene in phys:
        indexes = {rec["variant"]:{s["id"]:s for s in rec["samples"]} for rec in raw["captures"] if rec["scene"]==scene}
        if set(indexes) != {"stock","candidate"}:
            continue
        def pair(v1,k1,v2,k2):
            a,b = indexes[v1][k1], indexes[v2][k2]
            aa,bb = read(args.capture,a,(3,n,n)), read(args.capture,b,(3,n,n))
            pp = phys[scene]
            p1,p2 = pp[v1][k1],pp[v2][k2]
            return {
                **compare(aa,bb), "time_delta":b["time"]-a["time"],
                "same_raster_hash":a["sha256"]==b["sha256"],
                "same_macro_count":a["macroCount"]==b["macroCount"],
                "same_macro_hash":a["macroHash"]==b["macroHash"],
                "same_residual_hash":a["residualHash"]==b["residualHash"],
                "same_tile_pressure":a["pressure"]["pressureHash"]==b["pressure"]["pressureHash"],
                "max_raw_tile_demand":[a["pressure"]["maxDemand"],b["pressure"]["maxDemand"]],
                "definite_tile_pressure":[a["pressure"]["maxDemand"] > 4096,b["pressure"]["maxDemand"] > 4096],
                "changed_16px_tiles":int(np.any((aa != bb).reshape(3,n//16,16,n//16,16),axis=(0,2,4)).sum()),
                "core_pixel_displacements":np.linalg.norm(np.array(p2["pixelXY"])-p1["pixelXY"],axis=1).tolist(),
                "core_model_displacement":float(np.linalg.norm(np.array(p2["modelXYZ"])-p1["modelXYZ"])),
                "shock_delta":p2["shockSfrMultiplier"]-p1["shockSfrMultiplier"],
            }
        samples = [
            *(("endpoint-"+s,"endpoint-"+s) for s in ("0","10","24")),
            ("terminal-0","terminal-0"),("terminal-1","terminal-1"),
        ]
        cross = {k:pair("stock",k,"candidate",k) for k,_ in samples
                 if all(k in index for index in indexes.values())}
        def within(v, requested):
            return {label:pair(v,a,v,b) for label,a,b in requested if a in indexes[v] and b in indexes[v]}
        aa = [(f"restore-{s}", f"endpoint-{s}",f"restore-{s}") for s in ("0","10","24")]
        aa.append(("same-time-adjacent","endpoint-24","aa-24"))
        probes = [(r+"-"+e,r+"-"+e+"-minus",r+"-"+e+"-plus") for e in ("0.0001","0.00001","0.000001")
                  for r in ("left","right")]
        probes.extend([("normal-left","normal-left-minus","normal-left-plus"),
                       ("normal-right","normal-right-minus","normal-right-plus"),
                       ("old-static-window","inside-left","inside-right")])
        report["fixtures"][scene] = {"cross_variant":cross,
            "within_variant_controls":{v:within(v,aa) for v in indexes},
            "within_variant_probes":{v:within(v,probes) for v in indexes}}
    print(json.dumps(report,allow_nan=False,indent=2))

if __name__ == "__main__":
    main()
