"""Plot the parent and source-linked resolved luminosity in the nominal ledger."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('report', type=Path)
parser.add_argument('figure', type=Path)
args = parser.parse_args()
source = json.loads(args.report.read_text())
fig, axis = plt.subplots(figsize=(7, 4), layout='constrained')
for target in source['targets']:
    samples = target['rows']
    zooms = [row['zoom'] for row in samples]
    total = [100*row['nominal_parent_plus_weighted_child_fraction'] for row in samples]
    parent = [100*row['kept_parent_fraction'] for row in samples]
    line, = axis.plot(zooms, total, marker='o', label=f'Root {target["slot"]}')
    axis.plot(zooms, parent, color=line.get_color(), linestyle='--', alpha=.5)
axis.set_xscale('log', base=2)
axis.set_xticks(zooms, [str(z) for z in zooms])
axis.set(xlabel='Orthographic camera zoom', ylabel='Nominal share of parent r-band light (%)',
         ylim=(0, 110))
axis.set_title('Parent fade and scheduled descendant light')
axis.axhline(100, alpha=.25, color='black', linewidth=1)
axis.legend(title='Dashed lines show parent only', frameon=False, loc='upper right')
axis.grid(alpha=.15, axis='y')
fig.savefig(args.figure, dpi=145)
