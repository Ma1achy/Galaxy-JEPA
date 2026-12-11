from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

base=Path(sys.argv[1]); old=Path(sys.argv[2]); here=Path(sys.argv[3])
native=json.loads((base/'native-report.json').read_text())
locked=(here/'report.json').read_bytes()
report=json.loads(locked)
capture=json.loads((old/'analysis.json').read_text())
obs=(old/'obs-1.bin').read_bytes()
assert sha256(obs).hexdigest()==capture['witnesses']['parts']['obs']['sha']
obs=np.frombuffer(obs,'<f4')
eye=obs[[15,19,23]].astype(float)
k_ext=obs[36:39].astype(float)
raw=(base/'native-texture.rgba8').read_bytes()
assert sha256(raw).hexdigest()==report['texture_sha']
tex=np.frombuffer(raw,'u1').reshape(128,128,128,4).transpose(2,1,0,3)
src=base/'exp0212-cpu-replay-observed.py'
spec=importlib.util.spec_from_file_location('native_material',src)
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
z=np.linspace(-6,6,65537); zc=z[::4]
shape=np.exp(-.5*z*z)
def cumulative(t,v):
    return np.r_[0,np.cumsum(.5*(v[1:]+v[:-1])*np.diff(t))]
def reference_phase(seed):
    out=[]
    for k in (0x9e3779b9,0x85ebca6b,0xc2b2ae35):
        seed=((seed^k)*1664525+1013904223)&0xffffffff
        seed^=seed>>16
        out.append((seed>>8)*(6.28318530718/16777216)-3.14159265)
    return np.array(out)
def ckey(row):
    return (row['direction'],row['sign'],row['impact_index'])
recheck=[]
refined_summary={}
allr=[]
for own in report['owners']:
    slot=own['slot']
    b=next(x for x in capture['owners'] if x['slot']==slot)
    a=next(x for x in native['plan']['owners'] if x['slot']==slot)
    axes=np.array(b['axes'])
    B=Rotation.from_quat(b['quaternion']).as_matrix()*axes
    centre=np.array(b['position'])
    nominal=np.linalg.solve(B,centre-eye);nominal/=np.linalg.norm(nominal)
    ortho=np.cross(nominal,np.eye(3)[np.argmin(abs(nominal))]);ortho/=np.linalg.norm(ortho)
    dirs={'native_aligned':nominal,'orthogonal':ortho,
          'oblique':np.cos(np.radians(35))*nominal+np.sin(np.radians(35))*ortho}
    scale=np.array([.34,.38,.40])*[1,*a['aspect_yz']]
    phase=reference_phase(a['phase_seed'])*.318309886
    norm=b['tau_v_weighted']/(np.sqrt(2*np.pi)*min(axes))
    qset={ckey(r) for r in own['rows'] if r['errors']['unfiltered_refinement']['tau']>5e-5 or r['impact_index']==0}
    tab={}
    for row in own['rows']:
        k=ckey(row)
        original=row['raw']; value=original
        if k in qset:
            if k not in tab:
                d=dirs[k[0]]
                along=k[1]*d
                a1=np.cross(d,np.eye(3)[np.argmin(abs(d))]);a1/=np.linalg.norm(a1)
                a2=np.cross(d,a1)
                az=((k[2]-1)%4)*np.pi/2+.152 if k[2]>0 else 0
                offset=row['impact']*(np.cos(az)*a1+np.sin(az)*a2)
                xx=offset+z[:,None]*along
                val=module.multiplier(tex,xx*scale+phase,a['dust_detail'],a['log2_diameter'])[0]*shape
                factor=norm*np.linalg.norm(B@along)*np.exp(-.5*row['impact']**2)
                tab[k]=(cumulative(z,val)*factor,cumulative(zc,val[::4])*factor)
            hi,lo=tab[k]
            e=row['endpoint']
            value=float(np.interp(e,z,hi))
            delta=abs(value-np.interp(e,zc,lo))
            recheck.append(dict(slot=slot,axis=k[0],sign=k[1],impact=k[2],end=e,
                                 original_8192=original,refined_65536=value,
                                 diff_16384_65536=delta,original_exceeded=row['errors']['unfiltered_refinement']['tau']>5e-5))
        allr.append(dict(held=own['validation'],endpoint=row['endpoint'],
                         original_loss=float(abs(original-row['filtered_oracle'])),
                         loss=float(abs(value-row['filtered_oracle'])),
                         rgb_loss=np.abs(np.exp(-value*k_ext)-np.exp(-row['filtered_oracle']*k_ext)).tolist()))
for group in ('development','validation'):
    for scope in ('all','full','embedded_foreground'):
        vals=[r for r in allr if r['held']==(group=='validation') and (scope=='all' or (r['endpoint']==6)==(scope=='full'))]
        refined_summary[group+'/'+scope]=dict(p95_original=float(np.quantile([r['original_loss'] for r in vals],.95)),
            p95_refined=float(np.quantile([r['loss'] for r in vals],.95)),
            max_refined=max(r['loss'] for r in vals),rgb_p95=np.quantile([r['rgb_loss'] for r in vals],.95,axis=0).tolist())
checks=dict(checked=len(recheck),original_exceeded=sum(r['original_exceeded'] for r in recheck),
            max_recheck_disagreement=max(r['diff_16384_65536'] for r in recheck),
            all_refined_rows_converged=all(r['diff_16384_65536']<=5e-5 for r in recheck))
print(json.dumps(dict(original_report_sha=sha256(locked).hexdigest(),checks=checks,
                      updated_loss_summary=refined_summary,rechecked=recheck),indent=2,allow_nan=False))
