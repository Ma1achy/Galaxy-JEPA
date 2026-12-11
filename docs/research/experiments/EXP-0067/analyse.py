"""Use the EXP-0065 profile estimator on the synthetic raster witnesses."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

base=Path(__file__).parent
parser=argparse.ArgumentParser(__doc__)
parser.add_argument('measure',type=Path,help='Archived EXP-0065 measure.py')
args=parser.parse_args()
source=args.measure.read_text()
manifest=json.loads((base/'manifest.json').read_text())
side=manifest['side']
inc=np.radians(manifest['camera']['inclDeg'])
assert manifest['camera']['azDeg']==manifest['camera']['paDeg']==0
assert not manifest['camera']['autoPersp'] and manifest['camera']['persp']==0

start=source.index("parser=argparse.ArgumentParser(__doc__)")
end=source.index("rad=np.arange",start)
source=source[:start]+f"""
out=Path(__file__).parent
p=out/'planes.npz'
source_hash=sha256(p.read_bytes()).hexdigest()
with np.load(p) as f:
    continuum=f['continuum'].astype(float)
    eligible=f['eligible']
scale={manifest['scenePixelArcsec']}
D=8.58e6
xc=yc=({side}-1)/2
pa,inc=0.,{inc}
"""+source[end:]
start=source.index("    east=x*np.sin(pa)")
end=source.index("\ndef sample(",start)
source=source[:start]+"""    return xc+x/scale,yc+y*np.cos(inc)/scale

"""+source[end:]
source=source.replace("with fits.open(p) as hdus:\n    line=hdus['HA_SUB'].data.astype(float)",
                      "with np.load(p) as f:\n    line=f['line'].astype(float)")
source=source.replace("sky_medians[key]=float(np.median(pixels[offsky]))","sky_medians[key]=0.0")
source=source.replace("fwhm_out**2-fwhm_in**2","fwhm_out**2")
source=source.replace("((2.05,1.6),(2.5,1.6),(3.0,1.6),(2.5,1.4),(2.5,2.0))","((2.05,1.6),(2.5,1.6),(3.0,1.6))")
source=source.replace("'m51_profiles.png'","'synthetic_profiles.png'")
source=source.replace("Continuum-subtracted Hα + [N II], native","F657N nebular model component, native")
x=(np.arange(side)-(side-1)/2)*manifest['scenePixelArcsec']
r=np.hypot(x[None,:],x[:,None]/np.cos(inc))
eligible=(r>=35)&(r<=160)
summary={}
for seed in manifest['captures']['control']:
    row={}
    planes={}
    for variant in ('control','probe'):
        raw=(base/variant/f'{seed}.f32').read_bytes()
        assert sha256(raw).hexdigest()==manifest['captures'][variant][seed]
        maps=np.frombuffer(raw,dtype='<f4').reshape(3,side,side)
        assert np.all(np.isfinite(maps) & (maps>=0))
        planes[variant]=maps
        row[variant]={'integrated_linear':np.sum(maps,axis=(1,2),dtype=np.float64).tolist()}
    a,b=planes['control'],planes['probe']
    row['untouched_channel_bitwise']=[bool(np.array_equal(a[i],b[i])) for i in (0,2)]
    row['untouched_channel_relative_l1']=[float(np.abs(a[i]-b[i]).sum(dtype=np.float64)/a[i].sum(dtype=np.float64)) for i in (0,2)]
    row['control_f657_duplicate_relative_l1']=float(np.abs(a[0]-a[1]).sum(dtype=np.float64)/a[0].sum(dtype=np.float64))
    row['probe_nebular_fraction']=float(b[1].sum(dtype=np.float64)/b[0].sum(dtype=np.float64))
    if max(row['untouched_channel_relative_l1'])>1e-5 or row['control_f657_duplicate_relative_l1']>1e-5:
        row['rejected_reason']='The spectral probe changed another channel or its duplicate control.'
    else:
        target=base/f'analysis-{seed}'
        target.mkdir(exist_ok=True)
        np.savez_compressed(target/'planes.npz',continuum=b[2],line=b[1],eligible=eligible)
        (target/'measure.py').write_text(source)
        execution=subprocess.run([sys.executable,str(target/'measure.py')],capture_output=True,text=True)
        (target/'measure.stdout').write_text(execution.stdout+execution.stderr)
        if execution.returncode==0:
            measures=json.loads((target/'measurements.json').read_text())
            row['measurement_primary']=measures['strata']['common_2.5_line_in_1.6']
        else:
            row['rejected_reason']='Profile estimator failed; see measure.stdout.'
    summary[seed]=row
(base/'summary.json').write_text(json.dumps({'exactness_tolerance_l1':1e-5,'scenes':summary},indent=2)+'\n')
