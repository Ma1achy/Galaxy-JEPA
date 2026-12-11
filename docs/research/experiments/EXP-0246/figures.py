"""Render recorded held assay decisions and one fixed optics witness."""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from assay import OUT, CASE_NAMES, FLUXES, stamp, sky_subtract, PIX


def main():
    data=json.loads((OUT/'report.json').read_text())
    fig, axes=plt.subplots(2,4,figsize=(13.2,7.8),layout='constrained')
    legend = None
    for col, panel in enumerate(data['held_results']):
        for row,score in enumerate(('multibeam joint','with pair marks')):
            ax=axes[row,col]
            table=panel['scorers'][score]['cases']
            fields=('unique_and_correct','unique_and_wrong','compatible_multiple','detected_empty','not_detected')
            color=('#2b8b72','#c84650','#879aac','#cac6ce','#e9eded')
            left=np.zeros(len(CASE_NAMES))
            for f,c in zip(fields,color,strict=True):
                values=np.array([table[case]['counts'][f]/table[case]['n'] for case in CASE_NAMES])
                ax.barh(np.arange(len(CASE_NAMES)),values,left=left,label=f.replace('_',' '), color=c)
                left+=values
            ax.set(yticks=np.arange(len(CASE_NAMES)), yticklabels=[x.replace('_',' ') for x in CASE_NAMES] if not col else [],xlim=(0,1))
            ax.invert_yaxis()
            if row==0:
                ax.set_title(f"{panel['nominal_flux']:.0f} counts, {'crowded' if panel['crowded'] else 'clean'}")
            if row==1: ax.set_xlabel('held trials')
            if col==0: ax.set_ylabel(score)
            if legend is None: legend = ax.get_legend_handles_labels()
    fig.legend(*legend, loc='outside lower center', ncols=5, fontsize=8)
    fig.suptitle('EXP-0246 · Manufactured held classifications and abstentions')
    fig.savefig(OUT/'held-decisions.png',dpi=140)
    plt.close(fig)

    chosen = np.random.SeedSequence(24603).spawn(4)[2].spawn(64)[0].generate_state(4)
    fig,axes=plt.subplots(2,len(CASE_NAMES)-1,figsize=(15,4.4),layout='constrained')
    for col,case in enumerate(CASE_NAMES[:-1]):
        fine,coarse,_,_,phase=stamp(np.random.default_rng(chosen),case,FLUXES[1],False)
        for row,image in enumerate((fine,coarse)):
            values,_=sky_subtract(image,phase)
            axis=axes[row,col]
            axis.imshow(values[26:55,26:55],cmap='gray',origin='lower',vmin=-2,vmax=65,
                        extent=(-14.5*PIX,14.5*PIX,-14.5*PIX,14.5*PIX))
            axis.set(xticks=[],yticks=[])
            if row==0: axis.set_title(case.replace('_','\n'),fontsize=9)
            if col==0: axis.set_ylabel(('52 pc' if row==0 else '104 pc')+' FWHM')
    fig.suptitle('One fixed held 1,600-count seed · same linear intensity scale across images')
    fig.savefig(OUT/'optics-control.png',dpi=140)
    plt.close(fig)

if __name__=='__main__':
    main()
