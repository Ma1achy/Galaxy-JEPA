"""Report frozen motion timing, linearly measured continuity, and exact keyframes."""
import argparse
import json
from pathlib import Path

import numpy as np


def time_stats(values):
    a=np.asarray(values,dtype=np.float64)
    return dict(zip(('p50_ms','p95_ms','p99_ms','max_ms'),map(float,(*np.quantile(a,[.5,.95,.99]),np.max(a)))))


def per_frame(row,key):
    if key=='gpu_span':
        return np.asarray([f['gpu']['gpuSpanMs'] for f in row['frames']])
    if key=='raster':
        return np.asarray([f['gpu']['subpasses']['rasterTilesMs'] for f in row['frames']])
    return np.asarray([f['pacedFrameMs'] for f in row['frames']])


def compare(source):
    assert not source['errors']
    trials=source['hardwareTrials']
    assert len(trials)==4 and [v['variant'] for v in trials]==['control','candidate','candidate','control']
    variants=['control','candidate']
    poses=source['s6Order']
    assert [x['index'] for x in poses]==list(range(90))
    near=np.array([x['distance']<4 for x in poses])
    include={
        'all_90':np.full(90,True),
        'within_4_scale_radii':near,
        'inbound':np.array([x['phase'].startswith('inbound') for x in poses]),
        'outbound':np.array([x['phase'].startswith('outbound') for x in poses]),
    }
    timing={}
    for col in ['gpu_span','raster','paced']:
        cases={}
        vals=[per_frame(trial,col) for trial in trials]
        for label,mask in include.items():
            cases[label]={
                variant:time_stats(np.concatenate([a[mask] for trial,a in zip(trials,vals) if trial['variant']==variant]))
                for variant in variants
            }
            # Compare both nearby repeated intervals by identical camera index.
            pair=[(vals[1]-vals[0])[mask],(vals[2]-vals[3])[mask]]
            cases[label]['paired_block_median_delta_ms']=[float(np.median(a)) for a in pair]
            cases[label]['paired_block_p95_delta_ms']=[float(np.quantile(a,.95)) for a in pair]
            cases[label]['frames_per_block_in_window']=int(mask.sum())
        timing[col]=cases
    canonical={}
    for variant in variants:
        one=source['canonical'][variant]
        c=one['continuity']
        raf=[frame['rafDeltaMs'] for frame in one['frames']]
        timing_raf=time_stats(raf)
        long_frames=sum(x>50 for x in raf)
        long_tasks=one['snapshot']['mainThreadLongTasksOver50_0']
        canonical[variant]={
            'raf':timing_raf,
            'long_frames_over_50':long_frames,
            'long_tasks_over_50':long_tasks,
            'frozen_60_fps_timing_limits_met':timing_raf['p50_ms']<=16.67 and timing_raf['p99_ms']<=25.0 and timing_raf['max_ms']<=50.0 and long_frames==0 and long_tasks==0,
            'frozen_30_fps_floor_met':timing_raf['p95_ms']<=33.33 and timing_raf['p99_ms']<=33.33,
            'frozen_no_popping_limits_met':c['maxPopSpikeRatio']<=2.75 and c['p95PopSpikeRatio']<=1.85 and c['p95SecondDiffFluxRatio']<=0.12,
            'continuity':{k:v for k,v in c.items() if not isinstance(v,list)},
        }
    a,b=[source['canonical'][v]['continuity'] for v in variants]
    scalar_continuity_exact=all(a[k]==b[k] for k in a if not isinstance(a[k],list))
    continuity_max_diff={k:float(abs(np.asarray(a[k])-np.asarray(b[k])).max()) for k in a if isinstance(a[k],list)}
    control=source['pixelParity']['control']
    candidate=source['pixelParity']['candidate']
    equal_keys=[a['index'] for a,b in zip(control['motion'],candidate['motion']) if a==b]
    unequal_keys=[a['index'] for a,b in zip(control['motion'],candidate['motion']) if a!=b]
    return {
        'checkpoint_sha256':source['checkpointFileSha256'], 'host':source['host'], 'browser':source['browser'],
        'seed':source['seed'],'resolution':source['resolution'],'timing':timing,'scripted_raf_and_continuity':canonical,
        'continuity_scalars_exact':scalar_continuity_exact,
        'max_absolute_continuity_series_difference':continuity_max_diff,
        'exact_motion_sample_indices':equal_keys,'different_motion_sample_indices':unequal_keys,
        'exact_active_splat_counts_all_90':source['activeSplatMotionParity'],
        'weak_perspective':[
            {'case':r['id'],'orbit_and_present_mode_checked_by_uniform':r['a']['uniform'],
             'exact':r['exactRepeat'] and source['weakPixelParity']} for r in control['weak']
        ]
    }


if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('raw',type=Path)
    args=p.parse_args()
    source=json.loads(args.raw.read_text())
    print(json.dumps(compare(source),indent=2))
