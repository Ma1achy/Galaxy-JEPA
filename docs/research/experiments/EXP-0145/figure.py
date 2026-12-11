"""Render identical F814W crops with one recorded stretch per seed."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).parent
WIDTH = 1280
CROP = slice(110, 1170)
seeds = (7, 628, 941)
fig, axes = plt.subplots(3, 3, figsize=(9, 9), layout='constrained')
for row, seed in enumerate(seeds):
    path = ROOT/'probe'/f'{seed}.f32'
    values = np.fromfile(path, dtype='<f4').reshape(3, WIDTH, WIDTH)[:, CROP, CROP]
    hi = np.quantile(values[0], .995)
    for col, raw in enumerate(values):
        view = np.arcsinh(np.maximum(raw, 0) / (.025 * hi)) / np.arcsinh(40)
        ax = axes[row, col]
        ax.imshow(view, origin='lower', cmap='gray', vmin=0, vmax=1)
        ax.set_axis_off()
        if row == 0:
            ax.set_title(('Total', 'Diffuse stellar archetype', 'Other emitted and scattered light')[col])
        if col == 0:
            ax.text(.03, .94, f'Seed {seed}', color='white', transform=ax.transAxes)
fig.suptitle('Matched native F814W contribution maps')
fig.savefig(ROOT/'f814w-component-sheet.jpg', dpi=142, pil_kwargs={'quality': 88})
