from collections import defaultdict
import importlib.util
import json
import math
from pathlib import Path
import sys
import numpy as np

p=Path(sys.argv[1])
sp=importlib.util.spec_from_file_location('target',p/'evaluate.py')
a=importlib.util.module_from_spec(sp)
sys.dont_write_bytecode=True
sp.loader.exec_module(a)
old=json.loads((p/'report.json').read_text())
replay=json.loads(Path('replay.json').read_text())
rot=np.array([[.36,-.8,.48],[.48,.60,.64],[-.8,0.,.60]])
assert abs(float(np.linalg.det(rot))-1)<1.e-14
R_CAP=1.30
D0=.85
def oracle(x,m):
    p=np.zeros_like(x)
    count=0
    for i in range(len(m)):
        for j in range(i+1,len(m)):
            z=x[j]-x[i]
            rsq=float(z@z)
            if rsq>=R_CAP*R_CAP:continue
            count+=1
            radius=math.sqrt(rsq)
            u=max(0.,(R_CAP-radius)/(R_CAP-D0)) if radius>D0 else 1.
            # Complementary symmetric smoothstep. Accumulate physical forces
            # before dividing each mass, independently of the screened paths.
            f=(.0042*u*u*(3.-2.*u)/(rsq+.025)**1.5*m[i]*m[j])*z
            p[i]+=f
            p[j]-=f
    return p,count
critical=('force_l2','particle_p95','force_residual','torque_residual','kernel_reduction')
nums=defaultdict(float)
integer_fields=('cells','direct','aggregates','replaced')
variants=[]
for primary,rerun in zip(old['geometries'],replay['geometries']):
    name=primary['geometry']; x,m=a.scene(name,primary['seed']); origf,_=oracle(x,m)
    poses={'base':x,'translated':x+[.181,-.221,.27],'rotated':x@rot}
    rhs={name:oracle(xx,m) for name,xx in poses.items()}
    for archived,new in zip(primary['outputs'],rerun['outputs']):
        for k in integer_fields:assert archived[k]==new[k],(k,name)
        for k in critical:nums[k]=max(nums[k],abs(archived[k]-new[k]))
        pose=poses[archived['pose']]
        f,count=rhs[archived['pose']]
        torch_origin=m@pose/m.sum()
        accel=f/m[:,None]
        delta_ref=np.max(np.abs(a.reference(pose,m)-accel))
        assert delta_ref<1e-13
        fallback,d,g,r,c=a.candidate(pose,m,archived['grid_origin'],0.)
        assert (d,g,r)==(count,0,0)
        delta_fallback=np.max(np.abs(fallback-accel))
        assert delta_fallback<1e-13
        result,dc,agg,r,_=a.candidate(pose,m,archived['grid_origin'],archived['theta'])
        assert (dc,agg,r)==(archived['direct'],archived['aggregates'],archived['replaced'])
        diff=result-accel; df=diff*m[:,None]
        true_l2=float(np.linalg.norm(df)/np.linalg.norm(f))
        off=1-(dc+agg)/count
        rel=float(np.linalg.norm(diff)/np.linalg.norm(accel))
        p95=float(np.quantile(np.linalg.norm(diff,axis=1)/np.maximum(np.linalg.norm(accel,axis=1),.1*np.linalg.norm(accel)/np.sqrt(len(accel))),.95))
        force=result*m[:,None]
        torque=np.cross(pose-torch_origin,force)
        fs=np.array([math.fsum(force[:,i]) for i in range(3)])
        ts=np.array([math.fsum(torque[:,i]) for i in range(3)])
        fres=float(np.linalg.norm(fs)/np.linalg.norm(force,axis=1).sum())
        tres=float(np.linalg.norm(ts)/np.linalg.norm(torque,axis=1).sum())
        assert fres<1e-12 and tres<1e-12
        variants.append(dict(geometry=name,theta=archived['theta'],pose=archived['pose'],offset=archived['grid_origin'],
          checkDirectOracleAbs=delta_ref,checkFallbackOracleAbs=delta_fallback,accelerationL2=rel,forceL2=true_l2,
          particleP95=p95,kernelReduction=off,forceResidual=fres,torqueResidual=tres))
summary={}
for label in set(x['geometry'] for x in variants):
    group={}
    for theta in (.18,.30):
        u=[s for s in variants if s['geometry']==label and s['theta']==theta]
        group[str(theta)]=dict(maxTrueForceL2=max(z['forceL2'] for z in u), maxAccelerationL2=max(z['accelerationL2'] for z in u),
             jointAccelPass=sum(z['accelerationL2']<=.02 and z['particleP95']<=.06 and z['kernelReduction']>=.20 for z in u),
             jointForcePass=sum(z['forceL2']<=.02 and z['particleP95']<=.06 and z['kernelReduction']>=.20 for z in u))
    summary[label]=group
print(json.dumps(dict(summary=summary,worstReplayAbsoluteDifferences=nums,
    maxima={k:max(z[k] for z in variants) for k in ('checkDirectOracleAbs','checkFallbackOracleAbs','forceResidual','torqueResidual')},
    variants=variants),indent=2))
