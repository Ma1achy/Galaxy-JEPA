from pathlib import Path
import json
import numpy as np
from PIL import Image, ImageDraw
from tools.realism_loop.mode_a_detail_metrics import compute_mode_a_detail_metrics

base = Path(__file__).parent
scenes = sorted(p.stem for p in (base / "control").glob("*.png"))
assert len(scenes) == 3
out = {"resolution": [1920, 1080], "views": {}}
for scene in scenes:
    pair = [(base / stage / (scene + ".png"), base / stage / (scene + ".f32"))
            for stage in ("control", "candidate")]
    images = [Image.open(p).convert("RGB") for p, _ in pair]
    arrays = [np.asarray(im, dtype=np.int16) for im in images]
    raw = [np.fromfile(p, dtype="<f4").astype(np.float64).reshape(3, 1080, 1920) for _, p in pair]
    assert (np.isfinite(raw) & (np.array(raw) >= 0.0)).all()
    assert all(np.count_nonzero(a) > 1_000_000 for a in raw)
    assert all(im.size == (1920, 1080) for im in images)
    diff = np.abs(arrays[0] - arrays[1])
    mean_rgb = np.mean(arrays, axis=(1, 2))
    display = {
        "mean_rgb_8bit": mean_rgb.tolist(),
        "mean_absolute_pixel_delta_8bit": float(np.mean(diff)),
        "fraction_pixel_channel_delta_gt_4_16_32": [float(np.mean(diff.max(axis=2) > x)) for x in (4, 16, 32)],
        "detail": [],
    }
    for path, _ in pair:
        d = compute_mode_a_detail_metrics(path)
        display["detail"].append({k: getattr(d, k) for k in
                                 ("hf_power_ratio_f0125", "gradient_energy", "laplacian_variance", "resolved_features_per_mpix")})
    raw_sum = np.sum(raw, axis=(2, 3))
    raw_diff = raw[1] - raw[0]
    linear = {
        "planar_band_integrated_sum": raw_sum.tolist(),
        "band_signed_delta_fraction": ((raw_sum[1] - raw_sum[0]) / raw_sum[0]).tolist(),
        "band_absolute_l1_over_control": (np.sum(np.abs(raw_diff), axis=(1, 2)) / raw_sum[0]).tolist(),
        "all_rgb_l1_over_control": float(np.sum(np.abs(raw_diff)) / np.sum(raw_sum[0])),
        "fraction_pixel_change_gt_relative_one_percent":
            float(np.mean((np.max(np.abs(raw_diff), axis=0) > .01 * np.maximum(np.max(raw[0], axis=0), 1e-5)))),
    }
    out["views"][scene] = {"display": display, "linear_raster": linear}

    from itertools import product
    delta = diff.max(axis=2)
    regions = sorted(((delta[y:y+180,x:x+320].mean(), x, y)
                      for x, y in product(range(0, 1920, 320), range(0, 1080, 180))), reverse=True)[:3]
    sheet = Image.new("RGB", (960, 930))
    for i, im in enumerate(images):
        sheet.paste(im.resize((480, 270), Image.Resampling.LANCZOS), (i * 480, 20))
        ImageDraw.Draw(sheet).text((10 + i * 480, 2), ("Control" if i == 0 else "Truncated radial sampling"), fill="white")
        for j, (_, x, y) in enumerate(regions):
            yy = 315 + i * 197
            sheet.paste(im.crop((x, y, x + 320, y + 180)), (j * 320, yy))
            ImageDraw.Draw(sheet).text((10 + j * 320, yy - 15),
                                       f"{'Control' if i == 0 else 'Truncated radial sampling'} {x},{y}", fill="white")
    diff_img = Image.fromarray(np.clip(8 * delta, 0, 255).astype("uint8"), "L")
    sheet.paste(diff_img.resize((960, 205), Image.Resampling.LANCZOS), (0, 725))
    ImageDraw.Draw(sheet).text((8, 730), "Max channel absolute delta, amplified 8x", fill="white")
    sheet.save(base / (scene + "_compare.png"))

for scenario in ("control", "candidate"):
    doc = json.loads((base / scenario / "timing.json").read_text())
    assert not doc["errors"]
    for row in doc["timing"]:
        f = row.get("timings")
        if f is None:
            continue
        assert len(f) == 10 and all(x["gpu"] is not None for x in f)
        spans = [float(x["gpu"]["gpuSpanMs"]) for x in f]
        raster = [float(x["gpu"]["subpasses"]["rasterTilesMs"]) for x in f]
        out["views"][row["view"]]["timing_" + scenario] = {
            "frames": len(f), "active_splats": [x["activeSplatCount"] for x in f],
            "static_gpu_median_ms": float(np.median(spans)), "static_raster_median_ms": float(np.median(raster)),
            "gpu_min_max_ms": [min(spans), max(spans)],
        }
(base / "scene_summary.json").write_text(json.dumps(out, indent=2))
