"""Plot the M51 along-track contrast sensitivity envelope."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('report', type=Path)
p.add_argument('plot', type=Path)
a = p.parse_args()
r = json.loads(a.report.read_text())
fig, axes = plt.subplots(2, 1, figsize=(10, 6), layout='constrained', sharex=True, sharey=True)
for ax, (label, arm) in zip(axes, r['arms'].items(), strict=True):
    for offset, recipe in arm['cases'].items():
        rows = recipe['cells']
        at = np.array([np.mean(row['radius_arcsec_range']) for row in rows])
        lines = np.asarray([row['contrast_by_sensitivity'] for row in rows])[:, :, 1]
        flags = np.asarray([row['consistently_nonpositive_line'] for row in rows])
        median = np.median(lines, axis=1)
        yerr = np.stack([median - lines.min(axis=1), lines.max(axis=1) - median])
        style = dict(color='#275584', alpha=.76) if offset == '0' else dict(color='#a55732', alpha=.62)
        ax.errorbar(at, median, yerr=yerr, fmt='o', markersize=2.5, linewidth=.8,
                    label=f'{offset} pc grid shift', **style)
        ax.scatter(at[flags], median[flags], facecolors='none', edgecolors='#222222', s=54,
                   linewidths=.8, zorder=4)
    ax.axhline(0., color='#686868', lw=.8, ls=':')
    ax.set_title(f'Continuum-defined arm {label}', loc='left', fontsize=11)
    ax.set_xlim(64, 153)
    ax.grid(axis='y', alpha=.14)
axes[0].legend(loc='upper right', frameon=False, ncol=2)
axes[-1].set_xlabel('Deprojected radius at bin midpoint (arcsec)')
fig.supylabel('Hα+[N II] relative core − flank contrast (DN/pixel/s)')
fig.suptitle('M51 line-contrast trough screen on fixed I-band tracks', fontsize=14)
fig.savefig(a.plot, dpi=140)
