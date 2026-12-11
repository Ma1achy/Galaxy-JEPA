"""Recompute synthetic continuity windows and accepted-source budget facts."""
from hashlib import sha256
from pathlib import Path
import json
import sys

root=Path(sys.argv[1])
deps=["configs/realism_checkpoints_s1_s6.json",
    "docs/research/experiments/EXP-0018/camera-cell-opacity.json",
    "docs/research/experiments/EXP-0018/replay-paired.json",
    "docs/research/experiments/EXP-0018/stage-controls.json",
    "docs/research/experiments/EXP-0314/canonical-analysis.json",
    "docs/research/experiments/EXP-0318/iter15-clean-s1-s6.json"]
source={k:sha256((root/k).read_bytes()).hexdigest() for k in deps}
spec,ablation,replay,steps,collar,baseline=[json.loads((root/k).read_bytes()) for k in deps]
trace=spec["checkpoints"]["S6"]["frames"]
paired=[]
for i in range(33,39):
    match=89-i
    assert trace[i]["camera"]==trace[match]["camera"]
    assert trace[i]["phase"]=="inbound_S1_to_S5" and trace[match]["phase"]=="outbound_S5_to_S1"
    paired.append(dict(inbound=i,outbound=match,distance_hr=trace[i]["distance_hr"]))

def summary(record):
    f=record["meanFluxSeries"]
    ratios={i:abs(f[i+1]-2*f[i]+f[i-1])/max(f[i],.5*(f[i+1]+f[i-1]),1e-6) for i in range(1,len(f)-1)}
    rank=sorted(ratios,key=ratios.get,reverse=True)
    return {"n_ratios":len(ratios),"p95":sorted(ratios.values())[int(.95*(len(ratios)-1))],
            "count_above_frozen_0p12":sum(x>.12 for x in ratios.values()),
            "top_four":[dict(frame=i,r=ratios[i]) for i in rank[:4]],
            "fixed_window":{i:ratios[i] for i in [34,35,36,37,52,53,54,55]}}
metrics={k:{ki:summary(v) for ki,v in q.items()} for k,q in
         [("first_pair",ablation),("second_pair",replay),("stage_controls",steps)]}
b=baseline
bsummary={k:{x:r["summary"][x] for x in ["numFrames","p50FrameMs","p99FrameMs","maxFrameMs",
    "longFramesOver50Ms","gpuRasterMs","gpuComposeMs","budgetMet","hardFloor30Met"]}
    for k,r in b["checkpoints"].items()}
bsummary["S6"]["continuity"]=b["checkpoints"]["S6"]["summary"]["continuity"]
assert not any(s["budgetMet"] for s in bsummary.values())
assert sum(s["numFrames"] for s in bsummary.values())==634
assert bsummary["S6"]["continuity"]["p95SecondDiffFluxRatio"]==.23417
assert "meanFluxSeries" not in bsummary["S6"]["continuity"]
print(json.dumps({"inputs_sha256":source,"spec_cam_sha":spec["checkpoints_sha256"],
      "historic_match_pairs":paired,"historic_flux_diagnostics":metrics,
      "fresh_clean_accepted":bsummary,"fixed_collar_native_status":collar["status"]},indent=2,allow_nan=False))
