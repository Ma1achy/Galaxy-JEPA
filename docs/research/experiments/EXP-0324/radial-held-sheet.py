"""Display the held S6 synthetic scenes with a common tone mapping."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

parser = argparse.ArgumentParser()
parser.add_argument("capture", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
manifest = json.loads((args.capture / "result.json").read_bytes())
assert manifest["runnerComplete"] and not manifest["errors"]
frames = {(frame["lane"], frame["index"]): frame for frame in manifest["frames"]}
width, height = 256, 144


def scene(lane, frame):
    receipt = frames[lane, frame]["payload"]["scene"]
    raw = (args.capture / f"{lane}-{frame}-scene.bin").read_bytes()
    assert sha256(raw).hexdigest() == receipt["sha256"]
    linear = np.frombuffer(raw, dtype="<f4").reshape(3, height, width).transpose(1, 2, 0)
    assert np.isfinite(linear).all()
    return linear


rows = [(n, scene("observer", n), scene("candidate", n)) for n in (35, 36)]
high = float(np.quantile(np.stack([a for _, a, _ in rows]), .997))
delta = float(np.quantile(np.stack([np.abs(b - a) for _, a, b in rows]), .997))
canvas = Image.new("RGB", (3 * width + 40, 2 * height + 94), "#19222a")
draw = ImageDraw.Draw(canvas)
draw.text((10, 8), "S6 held native scene | Shared stretch from stock | Candidate minus stock uses a common scale", fill="#dbe6ec")
for index, label in enumerate(("Stock", "Radial point flux", "Signed radiance difference")):
    draw.text((10 + index * (width + 10), 29), label, fill="#dbe6ec")

def display(img):
    stretched = np.arcsinh(10 * np.maximum(0, img) / high) / np.arcsinh(10)
    return np.uint8(np.clip(stretched, 0, 1) * 255)


for row, (frame, stock, candidate) in enumerate(rows):
    y = 50 + row * (height + 22)
    change = np.clip((candidate - stock).mean(axis=2) / delta, -1, 1)
    difference = np.stack([.5 + .45 * change, .5 + .22 * change, .5 - .45 * change], axis=2)
    panels = [display(stock), display(candidate), np.uint8(difference * 255)]
    for col, values in enumerate(panels):
        canvas.paste(Image.fromarray(values), (10 + col * (width + 10), y))
    draw.text((10, y + height + 3), f"Frame {frame}  |  Blue marks lower candidate radiance", fill="#dbe6ec")

canvas.save(args.output)
