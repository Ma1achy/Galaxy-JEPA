"""Show centered native-scale r-band kernels with signed differences."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm
import numpy as np

root = Path(__file__).parent
stock = np.load(root/'stock-kernels.npz')
centered = np.load(root/'centered-kernels.npz')
rows = [r for r in json.loads((root/'report.json').read_text())['outcomes'] if r['band']=='r']
titles = ('SDSS signed model', 'Rosse stock', 'Centred integration', 'Centred + local FWHM')
figure, axes = plt.subplots(len(rows), len(titles), figsize=(9, 5), layout='constrained')
for row, record in enumerate(rows):
    oid = record['dev_object']
    field = record['field']['run']
    key = f'{oid}_r_'
    values = (stock[key+'empirical'],stock[key+'registry'],
              centered[key+'registry'],centered[key+'sampled_geometric_fwhm'])
    for col, (data, title) in enumerate(zip(values,titles)):
        ax = axes[row,col]
        ax.imshow(data[19:32,19:32], origin='lower', cmap='RdBu_r',
                  norm=SymLogNorm(linthresh=.002, vmin=-.14, vmax=.14),
                  extent=(-6.5,6.5,-6.5,6.5))
        if row==0:
            ax.set_title(title)
        if col==0:
            ax.set_ylabel(f'Run {field}\nDetector row offset')
        ax.set_xticks([-4,0,4])
        ax.set_yticks([-4,0,4])
figure.suptitle('Native SDSS r-band point-spread kernels')
figure.supxlabel('Detector column offset in pixels. Same signed scale in every panel.')
figure.savefig(root/'native-r-kernels.jpg',dpi=145,pil_kwargs={'quality':88})
