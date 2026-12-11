"""Plot native F814W diagnostics with fixed per-seed display mapping."""
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter

root = Path(sys.argv[1])
seeds = ('628', '7', '941')
labels = ('Native control', 'Omit base points', 'Spread base, equal flux', 'Base-point signal')
figure, axes = plt.subplots(3, 4, figsize=(11, 8), layout='constrained')
for row, seed in enumerate(seeds):
    images = {variant: np.fromfile(root/f'{variant}-{seed}.f32', dtype='<f4')
              .reshape(3, 1280, 1280)[2].astype(float) for variant in ('control', 'without', 'only')}
    sigma = 6. / (0.305*np.sqrt(8*np.log(2)))
    blurred = images['control'] - images['only'] + gaussian_filter(images['only'], sigma, mode='reflect')
    maximum = np.percentile(images['control'], 99.)
    for col, raw in enumerate((images['control'], images['without'], blurred, images['only'])):
        ax = axes[row, col]
        ax.imshow(np.arcsinh(raw/(.025*maximum)), cmap='gray', vmin=0, vmax=np.arcsinh(40), origin='lower')
        ax.set(xticks=[], yticks=[], xlim=(170, 1110), ylim=(170, 1110))
        if row == 0:
            ax.set_title(labels[col], fontsize=10)
        if col == 0:
            ax.set_ylabel(f'Seed {seed}')
figure.suptitle('EXP-0098 · Native linear F814W point-source diagnostic · fixed display mapping by seed')
figure.savefig(root/'native-f814w-contact.png', dpi=120)
