from hashlib import sha256
import json
from pathlib import Path
import sys

prior=Path(sys.argv[1])
scope={}
old=sys.argv
sys.argv=[str(prior/'analyse.py'),str(prior)]
try:
    p=prior/'analyse.py'
    exec(compile(p.read_text().split('outputs={}')[0],str(p),'exec'),scope)
finally:
    sys.argv=old

def owner(idx,matrix,shape):
    return dict(slot=int(idx),centre=scope['position'][idx].tolist(),
                matrix=matrix.tolist(),axes=shape.tolist())
rows=[owner(idx,matrix,shape) for idx,matrix,shape in zip(scope['geom'],scope['orientation'],scope['axes'],strict=True)]
wide=[owner(idx,matrix,shape) for idx,matrix,shape,good in zip(
    scope['ini'],scope['rot'],scope['raw_axes'],scope['route'],strict=True) if good]
obs=scope['obs']
W=scope['W']
print(json.dumps(dict(owners=rows,stress_full_fine_centres=wide,
    eye=scope['eye'].tolist(),camera_rows=[obs[:3].tolist(),obs[4:7].tolist(),obs[8:11].tolist()],
    viewport=[int(obs[24]),int(obs[25])],focal=obs[49],
    centres=[obs[3],obs[7]],slots=W['slots'],macro=W['macro'],pool=W['pool'],
    base_star=W['baseStarCount'],old_report_sha=sha256((prior/'analysis.json').read_bytes()).hexdigest(),
    provenance={k:x['sha'] for k,x in W['parts'].items()},
    expected_opacity_macro_local_slots=[int(i) for i in scope['geom']],
    zero_residuals=not bool(scope['r'].view('<u4').any())),indent=2))
