"""Summarize native tile admission and completed shading from isolated readbacks."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

CAP_BITS = 13
CAP_MASK = (1 << CAP_BITS) - 1
LOCAL_MAX = 4096
SINGLE_MAX = 1024


def verify_and_read(parent, row):
    data = (parent / row['filename']).read_bytes()
    assert hashlib.sha256(data).hexdigest() == row['sha256']
    return np.frombuffer(data,dtype='<u4').astype(np.int64)


def stats(v):
    qq = np.quantile(v,[.5,.95,.99])
    return dict(zip(('p50','p95','p99','max'),map(float,[*qq,np.max(v)])))


def effective_budgets(cap,multi,single):
    reserve=np.minimum(single,np.minimum(SINGLE_MAX,cap>>1))
    keep_multi=np.minimum(multi,cap-reserve)
    keep_single=np.minimum(single,np.minimum(cap-keep_multi,SINGLE_MAX))
    return keep_multi,keep_single


def analyze(view, where):
    tx, ty = view['tx'],view['ty']
    n = tx*ty
    w,h = view['camera']['width'],view['camera']['height']
    valid_h=np.minimum(h-np.arange(ty)*16,16)
    valid_w=np.minimum(w-np.arange(tx)*16,16)
    pixels=np.outer(valid_h,valid_w).reshape(-1)
    assert pixels.sum()==w*h
    timings=view['timing']
    by_stage={key:stats([t['gpu']['subpasses'][key] for t in timings]) for key in timings[0]['gpu']['subpasses']}
    by_stage['gpuSpanMs']=stats([t['gpu']['gpuSpanMs'] for t in timings])
    sizes=[r['activeSplatCount'] for r in timings]
    row={
        'id':view['id'],'tile_resolution':[tx,ty],'timing':by_stage,
        'active_splats_in_timed_frames':sizes,'global_max_pairs':view['maxTilePairs'],
        'samples':[],
    }
    for raw in view['samples']:
        counts=verify_and_read(where,raw['countsAndCaps'])
        over=verify_and_read(where,raw['overdrawTileSums'])
        assert counts.size==3*n and over.size==n
        m,s=counts[:2*n].reshape(n,2).T
        cap=counts[2*n:]&CAP_MASK
        retain=counts[2*n:]>>CAP_BITS
        demand=m+s
        pm,ps=effective_budgets(LOCAL_MAX,m,s)
        am,az=effective_budgets(cap,m,s)
        pre_cap=pm+ps
        supported=am+az
        max_tests=retain*pixels
        assert (retain<=cap).all() and (retain <= demand).all()
        assert (cap<=LOCAL_MAX).all() and (over<=max_tests).all()
        assert cap.sum()<=view['maxTilePairs']
        assert (cap <= pre_cap).all()
        assert (retain[demand==supported]==demand[demand==supported]).all(), 'Unsuppressed tile lost admitted candidates'
        top=np.argsort(-over,kind='stable')[:5]
        row['samples'].append({
            'active_splats':raw['activeSplatCount'],
            'demand_multi_total':int(m.sum()),'demand_single_total':int(s.sum()),
            'requested_after_local_pool_limits':int(pre_cap.sum()),'allocated':int(cap.sum()),'retained':int(retain.sum()),
            'nonempty_tiles':int(np.count_nonzero(retain)),
            'tiles_pressure_local_pool_policy':int(np.count_nonzero(demand>pre_cap)),
            'tiles_pressure_global_pairs':int(np.count_nonzero(cap<pre_cap)),
            'tiles_pressure_either_pool':int(np.count_nonzero(demand>supported)),
            'tiles_retained_lt_nominal_pool_budgets':int(np.count_nonzero(retain<supported)),
            'tiles_retained_full_4096':int(np.count_nonzero(retain==LOCAL_MAX)),
            'raw_demand_per_tile':stats(demand),
            'allocated_per_tile':stats(cap),
            'retained_per_tile':stats(retain),
            'overdraw_total':int(over.sum()),
            'max_pixel_overdraw':raw['maxPixelOverdraw'],
            'retained_times_valid_pixels_upper_bound':int(max_tests.sum()),
            'overdraw_fraction_of_upper_bound':float(over.sum()/max_tests.sum()),
            'mean_accepted_overdraw_by_tile':stats(over/pixels),
            'fraction_accepted_overdraw_in_busiest_10pct_tiles':float(np.sort(over)[-(n//10):].sum()/over.sum()),
            'tile_overdraw_retain_pearson':float(np.corrcoef(over/pixels,retain)[0,1]),
            'top_overdraw_tiles':[
                {'tile':[int(i%tx),int(i//tx)],'demand':int(demand[i]),'retain':int(retain[i]),
                 'mean_accepted':float(over[i]/pixels[i])} for i in top
            ],
            'counts_and_caps_sha256':raw['countsAndCaps']['sha256'],
            'overdraw_sha256':raw['overdrawTileSums']['sha256'],
        })
    row['repeat_stats']={
        'counts_caps_bit_identical':len({p['counts_and_caps_sha256'] for p in row['samples']})==1,
        'overdraw_tile_sums_bit_identical':len({p['overdraw_sha256'] for p in row['samples']})==1,
    }
    return row


if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('raw',type=Path)
    args=p.parse_args()
    raw=json.loads(args.raw.read_text())
    assert not raw['errors']
    print(json.dumps({'resolution':raw['resolution'],'seed':raw['seed'],'views':[
        analyze(view,args.raw.parent) for view in raw['tests']
    ]},indent=2))
