"""Verify archived S1–S6 report against the frozen path and unchanged harness gate."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

EXPECTED_CAMERA = "3df7b051fb5649b1b356936fc6136b1da1ec37cd87ebad756ac02f2e18bd6aa2"
MODE = {"surveyPreset":"hst_true_halpha","viewSurveyMode":"mode_a","presentMode":1}


def file_json(path):
    return json.loads(path.read_bytes())


def archived_summary(path, spec):
    report=file_json(path)
    budgets=report["budgetsMs"]
    assert report["ok"] and report["checkpointsSha256"]==EXPECTED_CAMERA
    assert report["resolution"]=={key:spec["benchmark_resolution"][key] for key in ("width","height")}=={"width":1920,"height":1080}
    assert report["preset"] == spec["default_reference_preset"]
    rows={}
    for key in ("S1","S2","S3","S4","S5","S6"):
        checkpoint=report["checkpoints"][key]
        summary=checkpoint["summary"]
        ids=spec["checkpoints"][key]
        if key=="S6":
            assert len(ids["frames"])==summary["numFrames"]==90
        else:
            views=checkpoint["views"]
            assert [v["id"] for v in ids["views"]]==list(views)
            assert sum(v["numFrames"] for v in views.values())==summary["numFrames"]
        frame=(summary["p50FrameMs"]<=budgets["targetFrameP50Ms"] and
               summary["p99FrameMs"]<=budgets["targetFrameP99Ms"] and
               summary["maxFrameMs"]<=budgets["hardMaxFrameMs"] and
               summary["longFramesOver50Ms"]==0 and
               summary["mainThreadLongTasksOver50Ms"]<=budgets["maxMainThreadLongTasksOver50Ms"])
        floor=(summary["p95FrameMs"]<=budgets["hardFloorFrameP99Ms"] and
               summary["p99FrameMs"]<=budgets["hardFloorFrameP99Ms"])
        pop=summary["continuity"]
        continuity=(not pop or (pop["maxPopSpikeRatio"]<=budgets["s6MaxPopSpikeRatio"] and
                                pop["p95PopSpikeRatio"]<=budgets["s6P95PopSpikeRatio"] and
                                pop["p95SecondDiffFluxRatio"]<=budgets["s6P95SecondDiffFluxRatio"]))
        primary=frame and floor and continuity
        assert (frame,floor,primary)==(summary["budget60Met"],summary["hardFloor30Met"],summary["budgetMet"])
        rows[key]={k:summary[k] for k in ("numFrames","p50FrameMs","p95FrameMs","p99FrameMs","maxFrameMs",
            "gpuSpanMs","gpuRasterMs","gpuComposeMs","longFramesOver50Ms","mainThreadLongTasksOver50Ms","budgetMet")}
        rows[key]["stationary_frames_per_view"]=[v["numFrames"] for v in checkpoint.get("views",{}).values()]
        rows[key]["subpass_medians"]={k:summary["subpassesP50"][k] for k in ("rasterTilesMs","composeSkyMs","sortMs")}
    assert all(r["budgetMet"] for r in rows.values())==report["allBudgets60FpsMet"]
    return {
        "digest":sha256(path.read_bytes()).hexdigest(),
        "timestamp":report["timestampUtc"],"mode_from_pinned_harness":MODE,
        "preset":report["preset"], "hardware":report["hardware"],"warnings":report["gpuWarnings"],
        "totals":{"measured_frames":sum(r["numFrames"] for r in rows.values()),
                  "enforced_checkpoints_pass":sum(r["budgetMet"] for r in rows.values())},
        "frozen_budgets":budgets,"rows":rows,"s6_continuity":report["checkpoints"]["S6"]["summary"]["continuity"],
    }


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("spec",type=Path)
    p.add_argument("reports",type=Path,nargs="+")
    a=p.parse_args()
    spec=file_json(a.spec)
    claimed=spec.pop("checkpoints_sha256")
    assert sha256(json.dumps(spec,separators=(",",":"),sort_keys=True).encode()).hexdigest()==claimed==EXPECTED_CAMERA
    assert {key:len(spec["checkpoints"][key]["views"]) for key in ("S1","S2","S3","S4","S5")}=={
        "S1":3,"S2":4,"S3":3,"S4":3,"S5":4}
    result={path.name:archived_summary(path,spec) for path in a.reports}
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
