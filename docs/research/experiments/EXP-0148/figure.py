"""Show paired F814W and F657N signed H II contributions in selected native crops."""
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm
import numpy as np

p = Path(__file__).parent
other = Path(sys.argv[1])
side = 1280
fig, axes = plt.subplots(3, 2, figsize=(7.5, 9), layout='constrained')
fig.suptitle('Signed direct H II contribution in the same native pixels')
for row, seed in enumerate((7, 628, 941)):
    full = []
    for directory in (other, p):
        a = np.fromfile(directory/'hii'/f'{seed}.f32', dtype='<f4').reshape(3, side, side)
        full.append(a[1])
    y, x = np.unravel_index(np.argmin(full[1]), full[1].shape)
    ylo, yhi = max(0, y-38), min(side, y+39)
    xlo, xhi = max(0, x-38), min(side, x+39)
    for col, (band, image) in enumerate(zip(('F814W', 'F657N'), full)):
        ax = axes[row, col]
        patch = image[ylo:yhi, xlo:xhi]
        high = np.max(np.abs(patch))
        ax.imshow(patch, origin='lower', cmap='RdBu_r',
                  norm=SymLogNorm(linthresh=.01*high, vmin=-high, vmax=high))
        ax.scatter(x-xlo, y-ylo, marker='+', color='black', s=17)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f'Seed {seed} · {band}')
fig.supxlabel('Crops centre on the strongest negative F657N pixel.\nBlue indicates negative values. Scales vary by panel.', fontsize=10)
fig.savefig(p/'signed-pair.jpg', dpi=135, pil_kwargs={'quality':88})
