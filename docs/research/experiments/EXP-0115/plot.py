"""Plot CPU scheduling and pre-transfer continuum ledger comparisons."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('capture',type=Path)
args=parser.parse_args()
report=json.loads((args.capture/'report.json').read_text())
fig,axes=plt.subplots(3,3,figsize=(10,8),layout='constrained')
for row,target in enumerate(report['targets']):
    rows=[step for step in target['rows'] if step['trend']=='up']
    labels=[step['zoom'] for step in rows]
    a,b,c=axes[row]
    a.plot(labels,[step['nominalLRFraction'] for step in rows],'.-',label='Stock')
    a.plot(labels,[step['nativeParent']+step['nativeChild']*step['C']/target['B'] for step in rows],
           '--',label='Bounded debit')
    a.set(xscale='log',ylim=(0,1.06),ylabel=str(target['slot'])+'\nParent budget fraction')
    if row==0:a.legend(frameon=False)
    b.step(labels,[step['retainedPositiveOwnerChildCount'] for step in rows],where='mid')
    b.set(xscale='log',ylabel='Positive owned records')
    cap=[step for step in target['naturalCaps'][:-2] if step['cap']>=1280]
    c.plot([step['cap'] for step in cap],[step['n'] for step in cap],'.-',label='All dynamic')
    cc=c.twinx()
    cc.step([step['cap'] for step in cap],[step['retainedPositiveOwnerChildCount'] for step in cap],
            color='tab:orange',where='mid',label='Owned')
    c.set(ylabel='All retained records')
    cc.set(ylabel='Owned retained records')
    if row==2:
        a.set_xlabel('Camera zoom')
        b.set_xlabel('Camera zoom')
        c.set_xlabel('Dynamic slot limit at 36×')
axes[0,0].set_title('Pre-transfer continuum ledger')
axes[0,1].set_title('Owner child scheduling')
axes[0,2].set_title('Natural capacity pressure')
fig.suptitle('EXP-0115 · CPU association handoff on clean d631bc2')
fig.savefig(args.capture/'scheduling-ledger.jpg',dpi=120)
