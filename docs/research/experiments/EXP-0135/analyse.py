"""Verify the phase-bracketed attribution and summarize fixed orbit timing."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import median, mean

import numpy as np
from PIL import Image

base = Path(__file__).resolve().parent
output = (base / "sky-components.json").read_bytes()
run = json.loads(output)
assert len(run["runs"]) == 2
captured = run["runs"][0]["cases"]
analysis = {"ablation_sha256":sha256(output).hexdigest(),"fixed_snapshots":{},"replicas":[]}
stock_display = None
for variant in ("stock-a","deep-field-off","stellar-shell-off","ifn-off","all-sky-off"):
    shape = tuple(captured[variant]["frames"]["raster"]["shape"])
    for label in ("raster","scene","display"):
        suffix = "png" if label == "display" else "f32"
        data = (base/"snapshots"/f"{variant}-{label}.{suffix}").read_bytes()
        rec = captured[variant]["frames"][label]
        assert sha256(data).hexdigest() == rec["sha256"]
        if label == "display":
            image = np.array(Image.open(base/"snapshots"/f"{variant}-{label}.png").convert("RGBA"))
            assert sha256(image.tobytes()).hexdigest() == rec["rgbaSha256"]
            if stock_display is None:
                stock_display = image
            analysis["fixed_snapshots"][variant] = {
                "display_rgb_changed":int((image[:,:,:3]!=stock_display[:,:,:3]).any(axis=2).sum()),
                "display_absolute_rgb_8_bit_mean_change":float(np.abs(image[:,:,:3].astype(float)-stock_display[:,:,:3]).mean()),
            }
        else:
            frame=np.frombuffer(data,"<f4").reshape(shape)
            assert np.isfinite(frame).all()
            assert (frame>=0).all()
for replica in run["runs"]:
    cases=replica["cases"]
    stock=cases["stock-a"]["frames"]
    assert cases["stock-b"]["frames"] == cases["stock-restore"]["frames"] == stock
    summaries = {"replica":replica["replica"],"order":replica["order"],"cases":{}}
    for name, record in cases.items():
        assert record["frames"]["raster"] == stock["raster"]
        assert record["frames"] == captured[name]["frames"]
        if not record["timing"]:
            continue
        frames = record["timing"]["frames"]
        assert len(frames) == 24
        summaries["cases"][name] = {
            "gpu_span_ms_p50":median(r["gpu"]["gpuSpanMs"] for r in frames),
            "raster_ms_p50":median(r["gpu"]["rasterMs"] for r in frames),
            "compose_ms_p50":median(r["gpu"]["composeMs"] for r in frames),
            "march_ms_p50":median(r["gpu"]["subpasses"]["godRayMarchMs"] for r in frames),
            "bilateral_ms_p50":median(r["gpu"]["subpasses"]["godRayBilateralMs"] for r in frames),
            "cpu_ms_p50":median(r["cpu"]["totalMs"] for r in frames),
            "paced_ms_mean":mean(r["pacedFrameMs"] for r in frames),
            "paced_ms_p50":median(r["pacedFrameMs"] for r in frames),
        }
    baseline = (summaries["cases"]["stock-a"]["gpu_span_ms_p50"]+summaries["cases"]["stock-restore"]["gpu_span_ms_p50"])/2
    for key in ("deep-field-off","stellar-shell-off","ifn-off","all-sky-off"):
        summaries["cases"][key]["gpu_span_saved_vs_bracket_ms"] = baseline-summaries["cases"][key]["gpu_span_ms_p50"]
    analysis["replicas"].append(summaries)
print(json.dumps(analysis, indent=2))
