import importlib.util
import json
from pathlib import Path
import sys
import numpy as np

source=Path(sys.argv[1])
sys.path.insert(0,str(source))
sys.dont_write_bytecode=True
spec=importlib.util.spec_from_file_location('screen',source/'evaluate.py')
ev=importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)
before=json.loads((source/'report.json').read_text())
after=ev.run()
assert len(before['rows'])==len(after['rows'])==96
keys=['force_l2','particle_p95','net','torque','force_kernel_reduction']
maxima={k:max(abs(a[k]-b[k]) for a,b in zip(before['rows'],after['rows'])) for k in keys}
for a,b in zip(before['rows'],after['rows']):
    for k in set(a)-set(keys):
        assert a[k]==b[k],k
rot=np.array([[.36,-.8,.48],[.48,.60,.64],[-.80,0.,.60]])
assert np.linalg.norm(rot.T@rot-np.eye(3))<1e-15
cases={}
for r in before['rows']:
    idx=r['geometry'],r['pose']
    if idx not in cases:
        name,pose=idx
        x,m=ev.make_scene(name,r['seed'])
        if pose=='rotated':x=x@rot
        upper=np.triu_indices(len(m),k=1)
        z=x[upper[1]]-x[upper[0]]
        cases[idx]=(x,m,int(np.count_nonzero(np.linalg.norm(z,axis=1)<1.30)))
    x,m,count=cases[idx]
    a,d,g,rpl,updates=ev.approximate(x,m,r['origin'],r['theta'],r['variant']=='quadratic')
    assert count==d+rpl
    assert 1-(d+g)/count==r['force_kernel_reduction']
    assert updates==r['additional_particle_updates']

def moments(values, weights):
    center=np.sum(values*weights[:,None],axis=0)/sum(weights)
    delta=values-center
    return center,np.einsum("i,ij,ik->jk",weights,delta,delta)/sum(weights)

def scalar_potential(x, m, split):
    ca,va=moments(x[:split],m[:split])
    cb,vb=moments(x[split:],m[split:])
    d=cb-ca
    s=.025+np.dot(d,d)
    cov=va+vb
    pair=1/np.sqrt(s)+1.5*np.dot(d,cov@d)/s**2.5-.5*np.trace(cov)/s**1.5
    return -.0042*m[:split].sum()*m[split:].sum()*pair

rng=np.random.default_rng(277001)
worst={'absGradient':0.,'maxGroupRotationForce':0.,'maxTranslationForce':0.}
fixtures=[]
for j in range(32):
    split=int(rng.integers(2,9))
    last=int(rng.integers(2,12))
    offset=rng.normal(size=3)
    offset*=.60/np.linalg.norm(offset)
    x=np.r_[rng.normal(0,.013,(split,3)),rng.normal(0,.015,(last,3))+offset]
    m=rng.uniform(.13,1.6,split+last)
    groups=lambda r: (ev.statistics(r[:split],m[:split]),ev.statistics(r[split:],m[split:]))
    aa,bb=groups(x)
    sep=np.linalg.norm(bb[1]-aa[1]); span=aa[-1]+bb[-1]
    assert span/sep<.30 and sep+span<.85
    native=np.concatenate(ev.grouped_force(aa,bb,True))*m[:,None]
    actual=np.zeros_like(x)
    for i in range(x.size):
        varied=x.astype(complex)
        varied.flat[i]+=1e-28j
        actual.flat[i]=-scalar_potential(varied,m,split).imag/1e-28
    err=float(np.max(np.abs(native-actual)))
    assert err<6e-15
    worst['absGradient']=max(worst['absGradient'],err)
    moved=np.concatenate(ev.grouped_force(*groups(x+[-.3,.2,.65]),True))*m[:,None]
    turned=np.concatenate(ev.grouped_force(*groups(x@rot),True))*m[:,None]
    worst['maxTranslationForce']=max(worst['maxTranslationForce'],float(np.max(np.abs(moved-native))))
    worst['maxGroupRotationForce']=max(worst['maxGroupRotationForce'],float(np.max(np.abs(turned-native@rot))))
    torque=np.cross(x,native).sum(axis=0)
    assert np.linalg.norm(torque)<2e-15
    assert np.linalg.norm(native.sum(axis=0))<2e-15
summary={}
for variant in ['monopole','quadratic']:
    summary[variant]={}
    for name in dict.fromkeys(r['geometry'] for r in before['rows']):
        summary[variant][name]={
          str(t):{ 'joint_pass':sum(s['joint_pass'] for s in selected),
                 'max_mass_weighted_force_l2':max(s['force_l2'] for s in selected),
                 'max_particle_p95':max(s['particle_p95'] for s in selected),
                 'kernel_reduction_range':[min(s['force_kernel_reduction'] for s in selected),
                                           max(s['force_kernel_reduction'] for s in selected)]}
          for t in (.18,.30)
          if (selected:=[r for r in before['rows'] if r['geometry']==name and r['variant']==variant and r['theta']==t])}
print(json.dumps(dict(replayed_absolute_drift=maxima,independent_compact_kernel_count=len(cases),
                      complex_step_fixtures=32,complex_step=worst,summary=summary,
                      local_torque=after['analytic_check']['external_internal_z_torque']),indent=2))
