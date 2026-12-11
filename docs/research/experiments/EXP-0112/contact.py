"""Compare paired native families using a fixed per-pose linear stretch."""
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

root=Path(sys.argv[1])
figure,axes=plt.subplots(4,3,figsize=(9,11),layout='constrained')
poses=('3364-z4','3364-z36','3892-z4','3892-z36')
for row,pose in enumerate(poses):
    def read(name):
        return np.fromfile(root/f'{pose}-{name}.f32',dtype='<f4').reshape(3,1280,1280)[2].astype(float)
    all_off,nominal,parent,balanced,unfaded=map(
        read,('all-off','nominal','stock-parent-only','balanced','unfaded-parent-only'))
    parent_margin=unfaded-all_off
    reference=np.percentile(parent_margin[parent_margin>0],99.5)
    shapes=(nominal-all_off,balanced-all_off,nominal-parent)
    keep=shapes[1]>shapes[1].max()*1e-5
    yy,xx=np.nonzero(keep)
    extra=3
    crop=(slice(max(0,yy.min()-extra),yy.max()+extra+1),slice(max(0,xx.min()-extra),xx.max()+extra+1))
    for col,(title,image) in enumerate(zip(
       ('Stock parent and children','Balanced donor and children','Stock children only, own scale'),shapes,strict=True)):
        ax=axes[row,col]
        scale=reference if col<2 else max(image.max(),1e-10)
        display=np.arcsinh(image[crop]/(.12*scale))
        ax.imshow(display,cmap='gray',origin='lower',vmin=0,vmax=np.arcsinh(1/.12),interpolation='nearest')
        if col==2 and image.max()>0.:
            cy,cx=np.nonzero(image[crop]>.04*image.max())
            ax.scatter(cx,cy,marker='o',s=15,facecolors='none',edgecolors='0.68',linewidths=.5)
        ax.set(xticks=[],yticks=[])
        if row==0:
            ax.set_title(title,fontsize=9)
        if col==0:
            ax.set_ylabel(pose)
        if col==2 and image.max()==0.:
            ax.set_ylabel('No owned light')
figure.suptitle('EXP-0112 · Selected-source native F814W margins')
figure.savefig(root/'debit-contact.jpg',dpi=120)
