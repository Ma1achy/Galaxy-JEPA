"""Verify exact stock cursor capture and distinguish overflow from rank underfill."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

M=(1<<13)-1
CAP_LIMIT=4096
SLOT_MASK=(1<<19)-1


def verified_file(root,item,gz=False):
    raw=(root/item['file']).read_bytes()
    assert len(raw)==item['bytes']
    decoded=gzip.decompress(raw) if gz else raw
    assert len(decoded)==item['decodedBytes'] and hashlib.sha256(decoded).hexdigest()==item['sha256']
    return decoded


def per_frame(frame,root,nt,frame_info):
    decoded=verified_file(root,frame['cursorArrays'])
    data=np.frombuffer(decoded,dtype='<u4').astype(np.int64)
    assert data.size==5*nt
    demand=data[:2*nt].reshape(-1,2)
    packed,offsets,cursor=data[2*nt:3*nt],data[3*nt:4*nt],data[4*nt:]
    cap=packed&M
    retain=packed>>13
    requested=demand.sum(axis=1)
    assert np.all(cursor<=requested)
    assert np.array_equal(retain,np.minimum(cap,cursor))
    assert np.all(cap<=CAP_LIMIT) and np.all(cap<=requested)
    assert np.all(cursor[cap==0]==0)
    assert np.all((requested-cursor)+(cursor-retain)==requested-retain)
    if nt>1 and np.any(cap):
        span_end=offsets+cap
        inside=cap>0
        assert np.all(span_end[inside][:-1]<=offsets[inside][1:])

    overflowing=(cap>0)&(cursor>cap)
    underfilled=(cap>0)&(cursor<cap)
    exact=((cap>0)&(cursor==cap))
    assert np.array_equal(overflowing|underfilled|exact,cap>0)
    dropped=cursor-retain
    before_cursor=requested-cursor
    raw_tiles=requested>retain
    row={
      'frame':frame['index'],'phase':frame_info['phase'],'distance':frame_info['distance'],
      'submitted_slots':frame['submittedSlots'],'active_splats':frame['activeSplatCount'],
      'positive_cap_tiles':int(np.count_nonzero(cap)),
      'raw_lossy_tiles':int(np.count_nonzero(raw_tiles)),
      'true_overflow_tiles':int(np.count_nonzero(overflowing)),
      'rank_underfilled_tiles':int(np.count_nonzero(underfilled)),
      'exact_cap_tiles':int(np.count_nonzero(exact)),
      'zero_cap_tiles_with_demand':int(np.count_nonzero((cap==0)&(requested>0))),
      'raw_multi':int(demand[:,0].sum()),'raw_single_pool':int(demand[:,1].sum()),
      'eligible_cursor_total':int(cursor.sum()),'allocated_total':int(cap.sum()),'retained_total':int(retain.sum()),
      'rank_excluded_at_positive_cap':int(before_cursor[cap>0].sum()),
      'uncounted_at_zero_cap':int(before_cursor[cap==0].sum()),
      'overflow_discard_entries':int(dropped.sum()),
      'rank_underfilled_capacity':int((cap[underfilled]-retain[underfilled]).sum()),
      'max_demand':int(requested.max()),'max_cursor':int(cursor.max()),'max_overflow_depth':int(dropped.max()),
      'sparse_slot_predicates_per_full_sweep':int(np.count_nonzero(overflowing))*frame['submittedSlots'],
      'active_overflow_tiles':[
          {'id':int(i),'raw_multi':int(demand[i,0]),'raw_single_pool':int(demand[i,1]),'cursor':int(cursor[i]),
           'allocated':int(cap[i]),'retained':int(retain[i]),'atomic_discard':int(dropped[i])}
          for i in np.flatnonzero(overflowing)
      ],
    }
    if 'sorted' in frame:
        exact=np.frombuffer(verified_file(root,frame['sorted']['artifact']),dtype='<u4')
        assert exact.size==retain.sum()==frame['sorted']['total']
        prefix=np.cumsum(retain)
        for i in np.flatnonzero(retain):
            slice_start=prefix[i-1] if i>0 else 0
            items=exact[slice_start:prefix[i]]
            assert np.all((items&SLOT_MASK)<frame['submittedSlots'])
            assert np.all((items>>19)<=8190)
            assert np.all(items[:-1]<items[1:])
        native=verified_file(root,frame['nativeBytes'],gz=True)
        assert hashlib.sha256(native).hexdigest()==frame['nativeSha256']==frame['nativeAfterCursorCopySha256']
        row['complete_native_bytes']=len(native)
        row['native_hash_exact_across_same_frame_copy']=True
    return row


def stats(values):
    a=np.asarray(values,dtype=np.float64)
    return {k:float(v) for k,v in zip(('min','p50','p95','p99','max'),
        [a.min(),*np.quantile(a,[.5,.95,.99]),a.max()])}


def main(path):
    doc=json.loads(path.read_text())
    assert doc['errors']==[]
    variants=doc['variants']
    assert list(variants)==['stock-A1','cursor','stock-A2']
    captures=variants['cursor']
    assert all(v['tiles']==captures['tiles'] for v in variants.values())
    nt=int(np.prod(captures['tiles']))
    samples=[per_frame(f,path.parent,nt,info) for f,info in zip(captures['results'],doc['cameras'])]
    assert len(samples)==90
    assert [f['frame'] for f in samples]==list(range(90))
    parity={}
    same_frame_outputs=0
    for i in doc['keep']:
        baseline,candidate,repeat=(variants[k]['results'][i] for k in ('stock-A1','cursor','stock-A2'))
        for result in (baseline,repeat):
            verified_file(path.parent,result['sorted']['artifact'])
        keys=('fgEmissionSha256','fgTransmissionSha256','nativeSha256')
        group={'A1-vs-A2':(baseline,repeat),'A1-vs-cursor':(baseline,candidate),'A2-vs-cursor':(repeat,candidate)}
        result={}
        for name,(a,b) in group.items():
            identical_sorted=a['sorted']['artifact']['sha256']==b['sorted']['artifact']['sha256']
            identical_output=all(a[key]==b[key] for key in keys)
            same_meta=a['sharedTileMetadataSha256']==b['sharedTileMetadataSha256']
            result[name]={'same_sorted_membership_and_order':identical_sorted,'same_native_and_foreground_bytes':identical_output,
                          'same_raw_counts_caps_offsets':same_meta,'same_active_slots':a['submittedSlots']==b['submittedSlots']}
        same_frame_outputs+=int(samples[i]['native_hash_exact_across_same_frame_copy'])
        parity[str(i)]=result

    fields=('positive_cap_tiles','raw_lossy_tiles','true_overflow_tiles','rank_underfilled_tiles',
            'exact_cap_tiles','zero_cap_tiles_with_demand','overflow_discard_entries','rank_underfilled_capacity',
            'rank_excluded_at_positive_cap','max_cursor','max_overflow_depth','submitted_slots',
            'sparse_slot_predicates_per_full_sweep')
    out={
        'host':doc['host'],'resolution':[doc['width'],doc['height']],'seed':doc['seed'],
        'num_frames':90,'tiles_per_frame':nt,
        'frames_with_true_overflow':sum(r['true_overflow_tiles']>0 for r in samples),
        'frames_with_rank_underfill':sum(r['rank_underfilled_tiles']>0 for r in samples),
        'number_of_tile_frame_overflows':sum(r['true_overflow_tiles'] for r in samples),
        'number_of_rank_underfilled_tile_frames':sum(r['rank_underfilled_tiles'] for r in samples),
        'total_atomic_discard':sum(r['overflow_discard_entries'] for r in samples),
        'total_rank_underfilled_capacity':sum(r['rank_underfilled_capacity'] for r in samples),
        'total_rank_excluded_at_positive_cap':sum(r['rank_excluded_at_positive_cap'] for r in samples),
        'frames_overflow':[r['frame'] for r in samples if r['true_overflow_tiles']],
        'frame_statistics':{k:stats([r[k] for r in samples]) for k in fields},
        'same_frame_native_checks':same_frame_outputs,'paired_outputs':parity,
        'preserved_active_counts_all_90': all(
            v['results'][i]['activeSplatCount']==captures['results'][i]['activeSplatCount']
            for v in variants.values() for i in range(90)
        ),
        'frames':samples,
    }
    print(json.dumps(out,indent=2))
    assert all(not (row['same_sorted_membership_and_order'] and row['same_raw_counts_caps_offsets']
                    and not row['same_native_and_foreground_bytes'])
               for frame in parity.values() for row in frame.values()), 'Exact output mismatch with equal input tile lists'


if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('raw',type=Path)
    main(p.parse_args().raw)
