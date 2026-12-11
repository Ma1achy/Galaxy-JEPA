from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import scipy
from scipy.special import ndtri
from scipy.stats import qmc,t

base=Path(sys.argv[1])
native=base/'native-texture.rgba8'
native_report=json.loads((base/'native-report.json').read_text())
raw=native.read_bytes()
assert sha256(raw).hexdigest()==native_report['nativeTextureSha']=='23c35b70e82687172a0e62d4c248900fdbb4609b9b3a90171b17b60595bd54dc'
tex=np.frombuffer(raw,dtype='u1').reshape(128,128,128,4).transpose(2,1,0,3)
src=base/'exp0212-cpu-replay-observed.py'
spec=importlib.util.spec_from_file_location('exp0216_replay',src)
ref=importlib.util.module_from_spec(spec)
spec.loader.exec_module(ref)
assert '2.59*v+.77*w' in src.read_text()
owners=native_report['plan']['owners']
fit=(80117,294131,622987,1910933,5161807,9237901,11844251,18190471)
check=(30244019,48200687,65121941,82845103)
powers=(10,12,14,16)
powers_check=(17,)
scale=np.array([.34,.38,.40])
def phase(seed):
    f=[]
    for salt in (0x9e3779b9,0x85ebca6b,0xc2b2ae35):
        seed=((seed^salt)*1664525+1013904223)&0xffffffff
        seed^=seed>>16
        f.append((seed>>8)*(6.28318530718/16777216.)-3.14159265)
    return np.array(f)
arms=[]
for o in owners:
    s=o['log2_diameter']
    queries=[('nominal',s),('historical_cap_5.4',min(s,5.4)),('hypothetical_cap_4.8',min(s,4.8))]
    seen=set()
    for name,size in queries:
        if size in seen:
            continue
        seen.add(size)
        arms.append(dict(key=f"{o['slot']}/{name}",slot=o['slot'],arm=name,size=size,
                         detail=o['dust_detail'],aspect_yz=o['aspect_yz'],phase_seed=o['phase_seed'],
                         weight=o['lod_weight'],tau_v_weighted=o['tau_v_weighted']))
def estimates(seeds,levels):
    runs=[]
    for seed in seeds:
        u=qmc.Sobol(d=3,scramble=True,seed=seed).random_base2(max(levels))
        assert np.all((u>0)&(u<1))
        points=ndtri(u)
        series={}
        for arm in arms:
            chart=points*scale*[1,*arm['aspect_yz']]+phase(arm['phase_seed'])*.318309886
            value,unclamped,z=ref.multiplier(tex,chart,arm['detail'],arm['size'])
            if not np.all(np.isfinite(value)) or not np.all((value>=.02)&(value<=6)):
                raise ValueError('Invalid material coefficient')
            sums=np.cumsum(value,dtype=np.float64)
            series[arm['key']]={str(p):float(sums[2**p-1]/2**p) for p in levels}
        runs.append(dict(scramble=seed,estimates=series))
    return runs
assert len(arms)==21
fit_res=estimates(fit,powers)
check_res=estimates(check,powers_check)
def stats(v):
    v=np.asarray(v)
    sd=np.std(v,ddof=1)
    return dict(mean=float(v.mean()),sd=float(sd),min=float(v.min()),max=float(v.max()),
        standard_error=float(sd/np.sqrt(len(v))),
        t95_half_width=float(t.ppf(.975,df=len(v)-1)*sd/np.sqrt(len(v))))
summ={}
for a in arms:
    key=a['key']
    ss={str(p):stats([r['estimates'][key][str(p)] for r in fit_res]) for p in powers}
    hold=stats([r['estimates'][key]['17'] for r in check_res])
    delta=abs(hold['mean']-ss['16']['mean'])
    drift=abs(ss['16']['mean']-ss['14']['mean'])
    summ[key]={'arm':a,'discovery':ss,'independent_check':hold,
               'abs_final_check_error':delta,'abs_final_prefix_drift':drift,
               'combined_sampling_se':float(np.hypot(ss['16']['standard_error'],hold['standard_error'])),
               'numerical_gate':max(delta,drift,ss['16']['t95_half_width'],hold['t95_half_width'])<=.005}
paired={}
for a in arms:
    if a['arm']=='nominal': continue
    key=a['key'];nominal=f"{a['slot']}/nominal"
    paired[key]=dict(discovery=stats([r['estimates'][key]['16']-r['estimates'][nominal]['16'] for r in fit_res]),
                     independent_check=stats([r['estimates'][key]['17']-r['estimates'][nominal]['17'] for r in check_res]))
report=dict(experiment='EXP-0221',versions=dict(numpy=np.__version__,scipy=scipy.__version__),
            input_source_sha=sha256(src.read_bytes()).hexdigest(),native_texture_sha=sha256(raw).hexdigest(),
            native_profile_sha=sha256((base/'native-report.json').read_bytes()).hexdigest(),
            discovery_scrambles=fit_res,independent_check_scrambles=check_res,
            statistics=summ,paired_cap_deltas=paired)
print(json.dumps(report,indent=2,allow_nan=False))
