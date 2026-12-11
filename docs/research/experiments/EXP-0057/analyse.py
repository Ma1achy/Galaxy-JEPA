"""Summarize diagnostic counters only after exact native pixel agreement."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

COUNTERS = [
    'live_known_slots', 'lane_pair_visits', 'point_path_visits', 'point_in_support',
    'nonpoint_aabb_pass', 'nonpoint_gaussian_support', 'nonpoint_near_plane_pass',
    'simple_diffuse_enter', 'simple_diffuse_emit', 'resolved_enter', 'resolved_survives_energy_floor',
    'resolved_fractal_dust', 'resolved_hii', 'resolved_agn', 'scattering_light_calls',
    'fallback_accepted', 'fallback_superellipsoid', 'resolved_tau_step',
    'opaque_breaks', 'staged_entries',
]


def load(parent, item, dtype):
    data=(parent/item['file']).read_bytes()
    assert len(data)==item['bytes'] and hashlib.sha256(data).hexdigest()==item['sha256']
    return np.frombuffer(data,dtype=dtype)


def summarize(row,parent,w,h):
    assert row['prefixExact'] and row['stageRepeat'] and row['sceneExact']
    n=(w+15)//16*((h+15)//16)
    tx=(w+15)//16
    ty=(h+15)//16
    pixels=np.outer(np.minimum(h-np.arange(ty)*16,16),np.minimum(w-np.arange(tx)*16,16)).reshape(-1)
    samples=[]
    for probe in row['builds']['probe']['samples']:
        source=load(parent,probe['stageCounters'],'<f4').reshape(n,len(COUNTERS))
        assert np.isfinite(source).all() and (source>=0).all() and np.equal(source,np.floor(source)).all()
        d=dict(zip(COUNTERS,source.astype(np.int64).T))
        entries=load(parent,probe['countsAndCaps'],'<u4')
        over=load(parent,probe['tileOverdraw'],'<u4').astype(np.int64)
        retained=(entries[2*n:]>>13).astype(np.int64)
        upper=retained*pixels
        assert (entries[:2*n].reshape(n,2).astype(np.int64).sum(axis=1)==retained).all()
        def at_least(a,b):
            assert np.all(a>=b)
        at_least(retained,d['staged_entries'])
        at_least(d['staged_entries']*pixels,d['live_known_slots'])
        at_least(d['live_known_slots'],d['lane_pair_visits'])
        at_least(d['lane_pair_visits'],d['nonpoint_aabb_pass']+d['point_path_visits'])
        at_least(d['point_path_visits'],d['point_in_support'])
        at_least(d['nonpoint_aabb_pass'],d['nonpoint_gaussian_support'])
        at_least(d['nonpoint_gaussian_support'],d['nonpoint_near_plane_pass'])
        np.testing.assert_array_equal(d['nonpoint_near_plane_pass'],
                                      d['simple_diffuse_enter']+d['resolved_enter']+d['fallback_accepted'])
        at_least(d['simple_diffuse_enter'],d['simple_diffuse_emit'])
        at_least(d['resolved_enter'],d['resolved_survives_energy_floor'])
        np.testing.assert_array_equal(d['resolved_survives_energy_floor'],
                                      d['resolved_fractal_dust']+d['resolved_hii']+d['resolved_agn'])
        at_least(d['resolved_survives_energy_floor'],d['resolved_tau_step'])
        at_least(2*d['resolved_tau_step'],d['scattering_light_calls'])
        at_least(d['fallback_accepted'],d['fallback_superellipsoid'])
        np.testing.assert_array_equal(over,d['point_in_support']+d['simple_diffuse_emit']+
                                         d['resolved_survives_energy_floor']+d['fallback_accepted'])

        rejections={
            'workgroup_untouched_entries_times_valid_lanes':upper-d['staged_entries']*pixels,
            'dead_lanes_at_batch_begin':d['staged_entries']*pixels-d['live_known_slots'],
            'active_lanes_stopped_mid_batch':d['live_known_slots']-d['lane_pair_visits'],
            'point_outside_pixel_support':d['point_path_visits']-d['point_in_support'],
            'nonpoint_aabb_miss':d['lane_pair_visits']-d['point_path_visits']-d['nonpoint_aabb_pass'],
            'nonpoint_true_gaussian_miss':d['nonpoint_aabb_pass']-d['nonpoint_gaussian_support'],
            'nonpoint_behind_near_plane':d['nonpoint_gaussian_support']-d['nonpoint_near_plane_pass'],
            'simple_diffuse_below_energy_floor':d['simple_diffuse_enter']-d['simple_diffuse_emit'],
            'resolved_below_energy_floor':d['resolved_enter']-d['resolved_survives_energy_floor'],
        }
        np.testing.assert_array_equal(sum(rejections.values()),upper-over)
        recoverable=upper-over
        hot_idx=np.argsort(-over,kind='stable')[:5]
        samples.append({
            'totals':{'upper_bound':int(upper.sum()),'accepted_overdraw':int(over.sum()),
                      **{k:int(a.sum()) for k,a in d.items()}},
            'rejects':{k:int(a.sum()) for k,a in rejections.items()},
            'rejects_fraction_of_gap':{k:float(a.sum()/recoverable.sum()) for k,a in rejections.items()},
            'accepted_fractions':{k:float(d[k].sum()/over.sum()) for k in (
                'point_in_support','simple_diffuse_emit','resolved_fractal_dust','resolved_hii','resolved_agn',
                'fallback_accepted','fallback_superellipsoid','resolved_tau_step','scattering_light_calls',
            )},
            'hot_tiles':[
                {'tile_xy':[int(i%tx),int(i//tx)],'retained':int(retained[i]),'overdraw':int(over[i]),
                 'counters':{k:int(a[i]) for k,a in d.items()}} for i in hot_idx
            ],
        })
    assert samples[0]==samples[1]
    return {'id':row['id'],'result':samples[0], 'passes_prefix_byte_equality':row['prefixExact'],
            'repeatable':row['stageRepeat']}


if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('raw',type=Path)
    args=p.parse_args()
    root=json.loads(args.raw.read_text())
    assert root['validated'] and root['errors']==[]
    w,h=root['resolution']
    print(json.dumps({'host':root['host'],'resolution':[w,h],'seed':root['seed'],'views':[
        summarize(row,args.raw.parent,w,h) for row in root['views']
    ]},indent=2))
