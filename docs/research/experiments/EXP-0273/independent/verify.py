import json, sys
from pathlib import Path
import importlib.util
import numpy as np

p=Path(sys.argv[1])
def read(q): return json.loads(q.read_text())
spec=importlib.util.spec_from_file_location('root-eval',p/'evaluate.py')
module=importlib.util.module_from_spec(spec)
sys.dont_write_bytecode=True
spec.loader.exec_module(module)
states=read(p/'states.json')
report=read(p/'report.json')['rows']
js=read(Path('accelerations-review.json'))
measures=read(Path('js-measures.json'))
theta=np.array([[.36,-.8,.48],[.48,.60,.64],[-.80,0,.60]])
stats={}
for s,actual,j in zip(states,report,js):
    x=np.asarray(s['positions']).reshape(-1,3); core=np.asarray(s['cores']).reshape(2,3)
    gid=np.asarray(s['galaxyIDs']); rd=np.asarray(s['rds']); m=np.where(gid==0,1.0,s['q'])
    mRun=[q for q in measures if (q['scene'],q['phase'])==(s['name'],s['mTime'])]
    assert len(mRun)==3
    a,xbase=module.inherited(x,m,core,rd,gid)
    ar,xrot=module.inherited(x@theta,m,core@theta,rd,gid)
    for kind,y,outer,native in zip(('legacy','rotated_legacy'),(a,ar),(xbase,xrot),mRun[:2]):
        d=np.asarray(j[kind]['accel'])
        dif=float(np.max(np.abs(d-y)))
        assert dif<1e-12
        assert j[kind]['outer']==int(outer.sum())==actual['legacy_outer_tracers']
        assert native['accelerated_tracers']==actual[kind]['accelerated_tracers']
        stats['maxAccelAbs']=max(stats.get('maxAccelAbs',0),dif)
        for k in ('force_sum_fraction','torque_sum_fraction','net_com_accel'):
            d=abs(native[k]-actual[kind][k])
            assert d<1e-12
            stats['max_'+k]=max(stats.get('max_'+k,0),d)
    shifted=np.asarray(j['rotated_requantized']['accel'])
    baseline=np.asarray(j['rotated_legacy']['accel'])
    stats['maxRotatedRequantizeAccelAbs']=max(stats.get('maxRotatedRequantizeAccelAbs',0),float(np.max(np.abs(shifted-baseline))))
    d=np.max(np.abs(shifted-baseline))
    du=abs(mRun[2]['force_sum_fraction']-mRun[1]['force_sum_fraction'])
    dv=abs(mRun[2]['torque_sum_fraction']-mRun[1]['torque_sum_fraction'])
    stats['maxRotatedRequantizeForceRatio']=max(stats.get('maxRotatedRequantizeForceRatio',0),du)
    stats['maxRotatedRequantizeTorqueRatio']=max(stats.get('maxRotatedRequantizeTorqueRatio',0),dv)
print(json.dumps(stats,indent=2))
