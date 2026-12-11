"""Plot a shared-stretch native crop of the held Antennae radiance."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw


def crop(root, frame):
    receipt = frame["phases"]["before"]["files"]["rgb"]
    payload = (root / receipt["file"]).read_bytes()
    if sha256(payload).hexdigest() != receipt["sha256"]:
        raise ValueError("Native panel checksum mismatch")
    plane = np.frombuffer(payload, dtype="<f4").reshape(3, 1344, 1344)
    return plane[:, 483:867, 480:864].transpose(1, 2, 0)


root = Path(sys.argv[1])
manifest = json.loads((root / "result.json").read_bytes())
views = {frame["arm"]: crop(root, frame) for frame in manifest["frames"] if frame["side"] == 1344}
stock, candidate = (views[key] for key in ("stock", "candidate"))
white = np.quantile(stock, .998)
delta = (candidate - stock).mean(axis=2)
scale = np.quantile(np.abs(delta), .995)
mapped = np.clip(delta / scale, -1, 1)
difference = np.stack([.50 + .45*mapped, .50 + .20*mapped, .50 - .45*mapped], axis=2)
panels = [np.clip(np.arcsinh(10 * np.maximum(0, plane) / white) / np.arcsinh(10), 0, 1)
          for plane in (stock, candidate)]
canvas = Image.new("RGB", (1184, 440), "#19222a")
draw = ImageDraw.Draw(canvas)
draw.text((10, 9), "Antennae native fine-raster crop | Shared stock stretch | Linear F814W / F657N / F555W", fill="#dbe6ec")
for i, (label, values) in enumerate(zip(("Stock", "Intrinsic dust contrast", "Candidate minus stock"), (*panels, difference))):
    x = 10 + i * 394
    draw.text((x, 28), label, fill="#dbe6ec")
    canvas.paste(Image.fromarray(np.uint8(255 * values)), (x, 48))
canvas.save(sys.argv[2])
