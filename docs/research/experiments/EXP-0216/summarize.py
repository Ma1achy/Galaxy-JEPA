from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

p=Path(sys.argv[1])
native_path=p/'native-report.json'
d=json.loads(native_path.read_text())
report={"native_report_sha":sha256(native_path.read_bytes()).hexdigest(),
        "texture_sha":d['nativeTextureSha'],"identical_native_texels":d['textureBytes']//4,
        "readback_bytes":d['readbackBytes'],"primary_chart":{},"cloud_order_sensitivity":{}}
for r in d['replies'][:2]:
    per_size=defaultdict(list)
    per_cloud=defaultdict(dict)
    for c,m in zip(d['plan']['cases'],r['moments'],strict=True):
        mean=m[1]/m[0]
        if c['kind']=='unit_primary_texture_chart' and c['n']==48 and c['detail']>0:
            per_size[c['size']].append(mean)
        if c['kind']=='phase_weighted_gaussian_volume':
            per_cloud[(c['slot'],c['branch'])][c['n']]=mean
    report['primary_chart'][r['revision']]={
        size:dict(mean=float(np.mean(v)),range=[min(v),max(v)]) for size,v in per_size.items()}
    df=[abs(v[20]-v[28]) for v in per_cloud.values()]
    by_mode=[(k,v) for k,v in per_cloud.items() if k[1]=='nominal']
    values=[v[28] for k,v in by_mode]
    report['cloud_order_sensitivity'][r['revision']]=dict(
        nominal_order28_range=[min(values),max(values)],nominal_order28_median=float(np.median(values)),
        nominal_order28_mean=float(np.mean(values)),max_absolute_20_to_28=max(df),
        median_absolute_20_to_28=float(np.median(df)),
        cases=[dict(slot=k[0],branch=k[1],orders=v) for k,v in per_cloud.items()])
print(json.dumps(report,indent=2))
