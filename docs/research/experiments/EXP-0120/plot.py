"""Plot selected-ray measurements and whole-frame nominal F657N changes."""
from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np

base = Path(__file__).resolve().parent
report = json.loads((base / 'floor-attribution.json').read_text())
fig, axes = plt.subplots(2, 2, figsize=(9.6, 6.5), layout='constrained')
for row, (zoom, case) in enumerate(report['cases'].items()):
    series = [(case['baseline']['family-off'], 'Stock', '0.18', 'o'),
              (case['floor']['family-off'], 'Negative-only floor', '#267A73', 's'),
              (case['convex']['family-off'], 'Convex blend', '#B04D34', '^')]
    ax = axes[row, 0]
    for record, label, color, marker in series:
        ax.plot(np.arange(1, len(record['raw']) + 1),
                [point['emission'][1] for point in record['raw']], marker=marker,
                color=color, label=label, linewidth=0.75, markersize=4)
    ax.axhline(0, color='0.6', linewidth=0.6)
    ax.set(yscale='symlog', ylabel=f'{zoom}× raw F657N\n(buffer units)', xticks=range(1, 13))
    if row == 0:
        ax.legend(frameon=False, fontsize=8, loc='upper left')
        ax.set_title('Selected rays with donor family omitted')
    if row == 1:
        ax.set_xlabel('Ray index within the targeted set')

    ax = axes[row, 1]
    for y, (name, color, variant) in enumerate(
            [('Floor', '#267A73', 'floor'), ('Convex', '#B04D34', 'convex')]):
        measures = case[variant]['nominal']['changes'][1]
        inc, dec = [100 * measures[k] / (1280 * 1280) for k in ('increased', 'decreased')]
        ax.barh(y, inc, color=color, label=None, height=0.5)
        ax.barh(y, dec, left=inc, edgecolor=color, facecolor='none', hatch='///', height=0.5)
    ax.set(xlim=(0, 101), yticks=[0, 1], yticklabels=['Floor', 'Convex'])
    if row == 0:
        ax.set_title('Changed pixels in the nominal frame')
    if row == 1:
        ax.set_xlabel('Share of F657N pixels (%)\nSolid increases, hatched decreases')
fig.suptitle('EXP-0120 H II emission diagnostics at two zoom levels', fontsize=14)
fig.savefig(base / 'hii-readback-and-change.jpg', dpi=140)
