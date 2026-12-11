"""Compare exact native lower-component structure with the offline dust proxy."""
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

native = Path(sys.argv[1])
source = json.loads(Path("source.json").read_text())
rings = json.loads(Path("macro-projection.json").read_text())
metrics = json.loads(Path("analysis.json").read_text())
fields = np.fromfile(native / "selected.f32", "<f4").reshape(3, 448, 448)
dust = np.load("proxies.npz")["dust_tau_proxy"][1]
profiles = np.load("profiles.npz")
g = source["gals"][0]
projection = np.array(source["rotation"]).reshape(3, 3)[:2] @ np.array([g["e1"], g["e2"]]).T
phi = np.linspace(0., 2 * np.pi, 1000)
basis = np.stack([np.cos(phi), np.sin(phi)], axis=1) @ projection.T
fig, axes = plt.subplot_mosaic([["native", "dust"], ["profile", "profile"]], figsize=(10, 9), layout="constrained")
native_scale = np.quantile(fields[0][fields[0] > 0], .996)
dust_scale = np.quantile(dust[dust > 0], .996)
for key, field, scale, title in [
    ("native", fields[0], native_scale, "Native F814W"),
    ("dust", dust, dust_scale, "Projected macro dust column proxy"),
]:
    ax = axes[key]
    ax.imshow(np.arcsinh(12 * np.maximum(field, 0) / scale) / np.arcsinh(12), cmap="gray", vmin=0, vmax=1)
    for r in rings["radii_eq_px"][1:9]:
        line = np.array(rings["screen_core"]) + r * basis
        ax.plot(line[:, 0], line[:, 1], color="#fbb557", lw=.55, alpha=.65)
    ax.set(xlim=(5, 443), ylim=(447, 164), title=title)
    ax.set_xticks([])
    ax.set_yticks([])
ax = axes["profile"]
ax.set(xlabel="Deprojected radius (equivalent image px)", ylabel="Detrended ln(native signal)", xlim=(16,224))
for r in rings["radii_eq_px"][1:9]:
    ax.axvline(r, color="#e6a854", lw=.7, alpha=.6)
for band, color in zip(("F814W","F657N","F555W"), ("#007cba","#cb3c27","#287145")):
    ax.plot(profiles["radius"], profiles["selected_" + band], label=band, color=color, lw=1.2)
ax.legend(loc="lower right", frameon=False, ncols=3)
ax2 = ax.twinx()
ax2.plot(profiles["radius"], profiles["dust_tau_proxy"], color="#481968", linestyle="dotted", label="Dust column proxy", lw=1.2)
ax2.set_ylabel("Detrended ln(dust column proxy)", color="#481968")
ax2.legend(loc="upper right", frameon=False)
fig.suptitle("EXP-0291 · Fixed timeline-0 annular structure", fontsize=15)
fig.savefig("arc-diagnostic.png", dpi=145)
