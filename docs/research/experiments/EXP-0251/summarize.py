"""Extract minimum resolved test brackets; render direct uncertainty witnesses."""
import json
from itertools import product
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from bound import BEAMS,PITCHES,COUNTS,MODES,COMPARISONS

OUT=Path(__file__).resolve().parent

def qualification(row):
    return all(v['correct']/v['count']>=.70 and v['wrong']/v['count']<=.10 for v in row['held_decisions'].values())


def main():
    report=json.loads((OUT/'report.json').read_text())
    cells=report.pop('cells')
    summary=[]
    for beam,pix,count,mode in product(BEAMS,PITCHES,COUNTS,MODES):
        cases=[r for r in cells if (r['beam_pc'],r['pitch_pc'],r['target_counts'],r['psf_condition'])==(beam,pix,count,mode)]
        cases.sort(key=lambda r:r['separation_pc'])
        for comparison in COMPARISONS:
            qualified=[qualification(row['comparisons'][comparison]) for row in cases]
            idx=next((i for i in range(len(cases)) if all(qualified[i:])),None)
            summary.append({'beam_pc':beam,'pitch_pc':pix,'target_counts':count,'psf_condition':mode,'comparison':comparison,
                'minimum_stable_tested_sep_pc':None if idx is None else cases[idx]['separation_pc'],
                'qualification_at_tested_sep':{str(row['separation_pc']):val for row,val in zip(cases,qualified)},
                'held_details_at_minimum':None if idx is None else cases[idx]['comparisons'][comparison]})
    report['scopes']=summary
    (OUT/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    fig,axs=plt.subplots(2,3,figsize=(12,6.9),layout='constrained')
    for row,comparison in enumerate(COMPARISONS):
        for col,beam in enumerate(BEAMS):
            a=axs[row,col]
            for count,mode in product(COUNTS,MODES):
                samples=[v for v in cells if v['beam_pc']==beam and v['pitch_pc']==6.345 and v['target_counts']==count and v['psf_condition']==mode]
                details=[v['comparisons'][comparison]['held_decisions'] for v in samples]
                r=np.array([min(c['correct']/c['count'] for c in d.values()) for d in details])
                lo=np.array([min(c['correct_wilson95'][0] for c in d.values()) for d in details]);hi=np.array([min(c['correct_wilson95'][1] for c in d.values()) for d in details])
                labels=f'{count:g} counts, {mode}'
                x=np.array([v['separation_pc'] for v in samples])
                color='#348ab3' if count==160 else '#c54342'
                a.plot(x,r,color=color,ls='--' if mode=='uncertain' else '-',lw=1.2,label=labels,marker='o',ms=3)
                if mode=='uncertain':a.fill_between(x,lo,hi,color=color,alpha=.13)
            a.axhline(.70,color='#898989',ls=':',lw=.9)
            a.set(ylim=(-.025,1.02),xticks=[6.5,13,26,39,52,78])
            if row==1:a.set_xlabel('True component separation (pc)')
            if col==0:a.set_ylabel(comparison.replace('_',' ')+'\nLower correct-call rate')
            if row==0:a.set_title(f'{beam:g} pc PSF core')
    h,l=axs[0,0].get_legend_handles_labels()
    fig.legend(h,l,loc='outside lower center',ncols=4,fontsize=8)
    fig.suptitle('Held pair-resolution scores under oracle geometry · 6.345 pc sampling')
    fig.savefig(OUT/'resolution.png',dpi=140)
    plt.close(fig)

if __name__=='__main__':
    main()
