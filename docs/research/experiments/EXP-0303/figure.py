"""Summarize replay sensitivity on the common 448-pixel aperture."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


root = Path(__file__).parent
data = json.loads((root / "results.json").read_text())
bands = data["band_order"]
arms = ["off", "dust-only", "emitters", "combined"]
labels = ["Legacy", "Dust relocated", "Emitters relocated", "Both relocated"]
colors = ["#355675", "#aa8b4a", "#a45a46", "#426b56"]

figure, axes = plt.subplots(1, 3, figsize=(12.4, 3.9), layout="constrained")
for arm, label, color in zip(arms, labels, colors):
    delta = np.array(data["matched_aperture"][arm]["signed_flux_change_vs_low"]) * 100
    axes[0].plot(bands, delta, "o-", color=color, label=label)
axes[0].set(title="Integrating 1344² to 448²", ylabel="Flux change over matched aperture (%)")
for axis, key, title in zip(axes[1:], ("midpoint", "outer"), ("37.58 px midpoint", "179.72 px outer ring")):
    for arm, label, color in zip(arms[1:], labels[1:], colors[1:]):
        for render, style in [("low_native", "-"), ("fine_integrated", "--")]:
            rows = data["windows"][key][render]
            delta = np.array(rows[arm]) - rows["off"]
            axis.plot(bands, delta, "o"+style, color=color,
                      label=label if key=="midpoint" and render=="low_native" else None)
    axis.axhline(0, color="#777777", lw=.75)
    axis.set(title=title, ylabel="Log contrast change relative to legacy")
axes[0].legend(frameon=False, fontsize=8)
figure.suptitle("One fixed scene · solid: native 448² · dashed: 1344² integrated to 448²")
figure.savefig(root / "cross-scale-comparison.png", dpi=145)
