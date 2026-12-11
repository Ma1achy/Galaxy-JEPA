"""Apply only an isolated optical candidate to retained 384px synthetic Mode A frames."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
from tools.realism_loop import forward_model as baseline

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("linear_inputs", type=Path)
parser.add_argument("candidate", type=Path, help="Patched forward_model.py in an isolated source tree")
parser.add_argument("output", type=Path)
args = parser.parse_args()
spec = importlib.util.spec_from_file_location("tools.realism_loop.detector_rebin_forward_model_candidate", args.candidate)
candidate = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = candidate
spec.loader.exec_module(candidate)

cases = {"spirals": "sdss_dr17", "edge_on": "sdss_dr17", "mergers": "sdss_dr17", "multiband_galex_uv": "galex_gr6_7"}
args.output.mkdir(exist_ok=True, parents=True)
rows = []
sheet = Image.new("RGB", (528, 288 * len(cases)), (28, 30, 37))
draw = ImageDraw.Draw(sheet)
for j, (category, survey) in enumerate(cases.items()):
    profile = baseline.SURVEY_PROFILES[survey]
    size = 384
    pixel_scale = profile.pixel_scale_arcsec * profile.cutout_px / size
    for index in range(4):
        name = f"raw_{category}_{index:02d}.bin"
        data = (args.linear_inputs / name).read_bytes()
        mode_a = np.frombuffer(data, "<f4").reshape(3, size, size)
        assert np.isfinite(mode_a).all() and np.max(mode_a) > 0
        mode_a = mode_a[:len(profile.band_ids)]
        seeds = dict(rng=70000 + 16*101 + index)
        before = baseline.apply_mode_b_forward_model(mode_a, pixel_scale, survey, **seeds)
        after = candidate.apply_mode_b_forward_model(mode_a, pixel_scale, survey, **seeds)
        def encode(obs):
            return baseline.survey_cutout_to_rgb_u8(obs, survey, target_size_px=256)

        natural, new = encode(before), encode(after)
        difference = np.abs(natural.astype(np.int16) - new)
        rows.append({
            "case": name,
            "survey": survey,
            "input_sha256": hashlib.sha256(data).hexdigest(),
            "absolute_rgb_mean": float(difference.mean()),
            "maximum_channel_q95": float(np.percentile(difference.max(axis=-1), 95)),
            "pixel_changed_ge_2": float(np.mean(difference.max(axis=-1) >= 2)),
            "finite_flux_change": ((after.sum(axis=(1,2), dtype="f8") - before.sum(axis=(1,2), dtype="f8"))
                                  / np.maximum(np.abs(before.sum(axis=(1,2), dtype="f8")), 1e-12)).tolist(),
        })
        if index == 0:
            for k, image in enumerate((natural, new)):
                x, y = k * 264, j * 288
                draw.text((x+2, y+6), f"{category} {'control' if k==0 else 'exact rebin'}", fill=(244, 245, 247))
                sheet.paste(Image.fromarray(image), (x, y+22))
sheet.save(args.output / "paired-synthetic.png")
(args.output / "paired-results.json").write_text(json.dumps({
    "candidate_sha256":hashlib.sha256(args.candidate.read_bytes()).hexdigest(),
    "rows":rows,
}, indent=2) + "\n")
