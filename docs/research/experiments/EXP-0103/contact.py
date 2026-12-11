"""Fixed stretch across each seed, and derived paired source margin panels."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('capture',type=Path)
args = parser.parse_args()
labels = {'without-base':'Omit base points','without-base-young':'Omit base and young clusters',
          'without-base-hii':'Omit base and H II','without-base-young-hii':'Omit all three'}
fig,axes = plt.subplots(3,4,figsize=(11,8),layout='constrained')
margins,margin_axes = plt.subplots(3,2,figsize=(6,8),layout='constrained')
for row,seed in enumerate(('628','7','941')):
    planes = {variant:np.fromfile(args.capture/f'{variant}-{seed}.f32',dtype='<f4')
              .reshape(3,1280,1280)[2].astype(float) for variant in labels}
    nominal = planes['without-base']
    scale = np.percentile(nominal,99.)
    for col,(variant,name) in enumerate(labels.items()):
        ax = axes[row,col]
        ax.imshow(np.arcsinh(planes[variant]/(.025*scale)),cmap='gray',origin='lower',
                  vmin=0,vmax=np.arcsinh(40))
        ax.set(xticks=[],yticks=[],xlim=(170,1110),ylim=(170,1110))
        if row == 0:
            ax.set_title(name,fontsize=9)
        if col == 0:
            ax.set_ylabel(f'Seed {seed}')
    # The two paired-margin panels share a per-seed stretch based on clusters.
    young = nominal - planes['without-base-young']
    hii = nominal - planes['without-base-hii']
    margin_scale = np.percentile(young,99.5)
    for col,(name,delta) in enumerate((('Young-cluster margin',young),('H II margin',hii))):
        ax = margin_axes[row,col]
        ax.imshow(np.arcsinh(delta/(.04*margin_scale)),cmap='gray',origin='lower',
                  vmin=0,vmax=np.arcsinh(25))
        ax.set(xticks=[],yticks=[],xlim=(170,1110),ylim=(170,1110))
        if row == 0:
            ax.set_title(name,fontsize=9)
        if col == 0:
            ax.set_ylabel(f'Seed {seed}')
fig.suptitle('EXP-0103 · Native F814W late direct-emission masks')
margins.suptitle('EXP-0103 · F814W paired source margins')
fig.savefig(args.capture/'native-mask-contact.jpg',dpi=120)
margins.savefig(args.capture/'native-margin-contact.jpg',dpi=120)
