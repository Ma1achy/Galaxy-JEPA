"""Paired native performance comparison and exact render verification."""
import argparse
import json
from pathlib import Path

import numpy as np


def timing(block,key):
    if key=='raster':
        return np.asarray([x['gpu']['subpasses']['rasterTilesMs'] for x in block['frames']])
    return np.asarray([x['gpu']['gpuSpanMs'] for x in block['frames']])


def metrics(view,key):
    records=[(block['variant'],timing(block,key)) for block in view['blocks']]
    out={}
    for variant in ('control','candidate'):
        samples=np.concatenate([v for label,v in records if label==variant])
        out[variant]={'p50_ms':float(np.quantile(samples,.5)),
                      'p95_ms':float(np.quantile(samples,.95)),
                      'min_ms':float(np.min(samples)),
                      'max_ms':float(np.max(samples))}
    actual_delta=(out['candidate']['p50_ms']-out['control']['p50_ms'])
    out['candidate_delta_ms']=actual_delta
    out['candidate_delta_pct']=100*actual_delta/out['control']['p50_ms']
    out['adjacent_block_deltas_ms']=[]
    for j in (0,2):
        pair={label:float(np.median(v)) for label,v in records[j:j+2]}
        out['adjacent_block_deltas_ms'].append(pair['candidate']-pair['control'])
    return out


def summarize(input_path):
    d=json.loads(input_path.read_text())
    assert not d['errors']
    assert len(d['views'])==6
    assert d['orthographic']['nativeExact']
    views=[]
    for view in d['views']:
        assert len(view['blocks'])==4
        params_obs = [dict(params=block['params'],obs=block['obs']) for block in view['blocks']]
        assert len({json.dumps(p,sort_keys=True) for p in params_obs})==1
        active={frame['activeSplatCount'] for block in view['blocks'] for frame in block['frames']}
        views.append({'id':view['id'],'order':view['order'],'native_pixel_parity':view['nativeExact'],
                      'within_variant_pixel_parity':{variant: hashes[0]==hashes[1] for variant,hashes in view['pixelHashes'].items()},
                      'active_splat_counts':sorted(active),
                      'raster':metrics(view,'raster'),'gpu_span':metrics(view,'span')})
    return {**{key:d[key] for key in ('host','browser','seed','resolution','samplesPerBlock','warmupPerBlock')},'views':views,'orthographic_parity':d['orthographic']['nativeExact'],'compiler_probe':d['compilerProbe']}


if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('raw',type=Path)
    args=p.parse_args()
    print(json.dumps(summarize(args.raw),indent=2))
