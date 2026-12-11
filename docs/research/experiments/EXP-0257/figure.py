"""Common-stretch native F814W playback endpoints of interval probes."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from analyse import read

cli = argparse.ArgumentParser()
cli.add_argument("capture", type=Path)
cli.add_argument("output", type=Path)
args = cli.parse_args()
manifest = json.loads((args.capture / "capture.json").read_text())
side = manifest["size"]
table = {(record["scene"],record["variant"]):{s["id"]:s for s in record["samples"]}
         for record in manifest["captures"]}
fig, panels = plt.subplots(2,6,figsize=(14,4.9),layout="constrained")
for row, (scene, label) in enumerate([("antennae_merger","Antennae analogue"),
                                      ("rosse_merger_minor","Minor merger analogue")]):
    keys = ("right-0.000001-minus", "right-0.000001-plus")
    arrs = [[read(args.capture,table[scene,arm][key],(3,side,side))[0] for key in keys]
            for arm in ("stock","candidate")]
    hi = np.quantile(arrs[0][0][arrs[0][0]>0],.995)
    scale = max(hi,np.finfo("f4").tiny)
    stretch = lambda a: np.arcsinh(10*np.clip(a,0,None)/scale)/np.arcsinh(10)
    common = max(np.max(np.abs(arrs[0][1]-arrs[0][0])),np.finfo("f4").tiny)
    for arm, (lo,high) in enumerate(arrs):
        for j, pix in enumerate([lo,high]):
            panels[row,3*arm+j].imshow(stretch(pix),origin="upper",cmap="gray",vmin=0,vmax=1)
        diff = np.arcsinh(20*(high-lo)/common)/np.arcsinh(20)
        panels[row,3*arm+2].imshow(diff,origin="upper",cmap="RdBu_r",vmin=-1,vmax=1)
    panels[row,0].set_ylabel(label)
    for panel in panels[row]:
        panel.set_xticks([]); panel.set_yticks([])
for ax, title in zip(panels[0],["Stock before","Stock after","Stock signed residual",
                               "Stored-step before","Stored-step after","Stored-step signed residual"]):
    ax.set_title(title, fontsize=9)
fig.suptitle("Native F814W · crossing t = 10.001 with ε = 10⁻⁶\nIdentical image and residual stretches within each row")
fig.savefig(args.output,dpi=130)
