from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

bench=Path(sys.argv[1]); native=Path(sys.argv[2]); full=Path(sys.argv[3]); scratch=Path(sys.argv[4])
def sha(b): return sha256(b).hexdigest()
def obj(f): return json.loads(f.read_text())
arch=obj(bench/'results/raw.json')
full_perf=obj(full)
assert arch['resolution']==[1920,1080]
assert len(arch['tests'])==6
def sum_stage(cnt,cap,small_limit):
    active=cnt>1
    n=np.where(active,2**np.ceil(np.log2(np.maximum(cnt,2))).astype(int),0)
    log=np.log2(np.maximum(1,n)).astype(int)
    stages=log*(log+1)//2
    allowed=cap<=small_limit
    lanes=np.where(allowed,64,256) if small_limit>=0 else np.full_like(n,256)
    pair_count=n//2
    cmp=stages*pair_count
    cmp_lanes=stages*((pair_count+lanes-1)//lanes)*lanes
    load_lanes=((n+lanes-1)//lanes)*lanes
    store_lanes=((np.where(active,cnt,0)+lanes-1)//lanes)*lanes
    return dict(total=int(len(cnt)),cohort_small=int(allowed.sum()),actual_retained_short=int((cnt<=128).sum()),
        zero=int(np.count_nonzero(cnt==0)),one=int(np.count_nonzero(cnt==1)),
        scalar_compare_pairs=int(cmp.sum()),predicate_compare_lane_slots=int(cmp_lanes.sum()),
        idle_compare_lane_slots=int((cmp_lanes-cmp).sum()),sum_compare_barriers=int(stages.sum()),
        padded_load_lane_slots=int(load_lanes.sum()),padded_store_lane_slots=int(store_lanes.sum()),
        executed_group_lanes=int(lanes.sum()),
        load_rounds=int(((n+lanes-1)//lanes).sum()),store_rounds=int(((np.where(active,cnt,0)+lanes-1)//lanes).sum()),
        actual_entry_readwrite_bytes=int(np.where(active,cnt,0).sum()*8),
        power_of_two_hist={str(k):int(v) for k,v in zip(*np.unique(n,return_counts=True))})

def timing(t):
    samples=[x['gpu'] for x in t['timing']]
    keys=('prefixMs','scatterMs','sortMs','rasterTilesMs')
    out={k:float(np.median([x['subpasses'][k] for x in samples])) for k in keys}
    out['gpuSpanMs']=float(np.median([x['gpuSpanMs'] for x in samples]))
    return out
views=[]
for t in arch['tests']:
    rows=[]
    n=t['tx']*t['ty']
    for x in t['samples']:
        p=x['countsAndCaps']
        content=(bench/'results'/p['filename']).read_bytes()
        assert sha(content)==p['sha256']
        v=np.frombuffer(content,'<u4')
        assert len(v)==3*n
        packed=v[2*n:].astype(np.int64)
        cap=packed&8191; cnt=packed>>13
        assert np.all((cnt<=cap)&(cap<=4096))
        row=dict(archive=p,stock=sum_stage(cnt,cap,-1),candidate=sum_stage(cnt,cap,128),
                 stock_cap_underfill=dict(tiles=int(np.count_nonzero(cap>cnt)),lost_short_opportunities=int(np.count_nonzero((cap>128)&(cnt<=128)))))
        assert row['stock']['scalar_compare_pairs']==row['candidate']['scalar_compare_pairs']
        assert row['stock']['sum_compare_barriers']==row['candidate']['sum_compare_barriers']
        rows.append(row)
    views.append(dict(view=t['id'],timing_ms=timing(t),repeats=rows,extra_word_list_bytes_with_32_byte_header=n*4+32))
for name,t in full_perf['checkpoints'].items():
    assert t['resolution']=='1920x1080'
# CPU integer witness is independent of any presumed sorted input or pressure budget.
metadata=obj(native/'manifest.json'); target=obj(native/'plan.json')['target']
assert metadata['exact']
stock=[]
for side,desc in metadata['cases'].items():
    p=desc['stockLists']; payload=(native/p['path']).read_bytes()
    assert sha(payload)==p['sha256']
    z=np.frombuffer(payload,'<u4').reshape(-1,2).astype(np.uint64)
    assert (z[:,0]<=8190).all() and (z[:,1]<2**19).all()
    values=((z[:,0]<<19)|z[:,1]).astype('<u4')
    start=0
    for item in target:
        n=item['retained']
        assert n<=item['cap']<=4096
        v=values[start:start+n].copy(); start+=n
        stock.append(dict(source=side,native=True,tile=item['id'],cap=item['cap'],cursor=item['cursor'],words=v))
    assert start==len(values)
def network(values,lanes,scratch_words):
    n=len(values)
    if n<=1:return values.copy()
    count=1<<(n-1).bit_length()
    assert count<=scratch_words
    sh=np.full(count,0xffffffff,dtype=np.uint32)
    for start in range(0,count,lanes):
        end=min(start+lanes,n)
        if end>start:sh[start:end]=values[start:end]
    k=2
    while k<=count:
        j=k//2
        while j>0:
            pivot=j-1
            for start in range(0,count//2,lanes):
                p=np.arange(start,min(start+lanes,count//2))
                i=((p&~pivot)<<1)|(p&pivot)
                ij=i+j
                a=sh[i]; b=sh[ij]
                asc=(i&k)==0
                switch=(a>b)==asc
                sh[i]=np.where(switch,b,a)
                sh[ij]=np.where(switch,a,b)
            j//=2
        k*=2
    return sh[:n].copy()
rng=np.random.default_rng(244001)
variants=[]
for k,case in enumerate(stock):
    values=case['words']
    assert (np.sort(values)==values).all()
    variants.append({**case,'words': values[::-1].copy() if k%2 else rng.permutation(values)})
live=stock[0]['words']
test_sizes=sorted(set(range(0,130))|{191,255,256,257,1023,4095,4096})
for count in test_sizes:
    for extra in (0,1,8,125):
        cap=min(4096,count+extra)
        src=rng.choice(live,count,replace=(len(live)<count))
        if count>=2 and count%3==0:src[1]=src[0]
        if count>=3 and count%4==0:src[2]=np.uint32((8190<<19)|524287)
        variants.append(dict(source='reordered_native_synthetic_subset',native=False,tile=-1,
                             cap=cap,cursor=count,words=src))
        if 0<count<cap:
            variants.append(dict(source='manufactured_overflow',native=False,tile=-2,
                                 cap=cap,cursor=cap+7,words=np.resize(src,cap).copy()))
exact=Counter()
for row in variants:
    vals=row['words']
    cap=row['cap']; cnt=min(cap,row['cursor'])
    assert len(vals)==cnt
    newcap=cap | (cnt<<13)
    assert newcap&8191==cap and newcap>>13==cnt
    stock=network(vals,256,4096)
    alt=network(vals,64,128) if cap<=128 else network(vals,256,4096)
    np.testing.assert_array_equal(stock,alt)
    np.testing.assert_array_equal(alt,np.sort(vals,kind='stable'))
    prefix=np.full(5,57,dtype=np.uint32); remainder=np.full(cap-cnt+5,73,dtype=np.uint32)
    frame=np.r_[prefix,vals,remainder]
    frame[len(prefix):len(prefix)+cnt]=alt
    np.testing.assert_array_equal(frame[:len(prefix)],prefix)
    np.testing.assert_array_equal(frame[len(prefix)+cnt:],remainder)
    exact[(row['source'],row['native'],cap<=128)]+=1
# A compact two-cohort worklist fills the allocation from both ends. Verify a
# live-like mixed sequence with exact cap metadata and twenty-four
# independent arrival and tile execution orders. No scan-order dependence.
fixture=variants[:6]+variants[66:222]
nc=len(fixture)
lengths=np.array([r['cap']+3 for r in fixture],dtype=int)
offsets=np.r_[0,np.cumsum(lengths)]
input_words=np.full(offsets[-1],0xfff0000,dtype=np.uint32)
expected_words=input_words.copy()
expected_caps=np.zeros(nc,dtype=np.uint32)
for i,r in enumerate(fixture):
    n=len(r['words'])
    input_words[offsets[i]:offsets[i]+n]=r['words']
    expected_words[offsets[i]:offsets[i]+n]=np.sort(r['words'])
    expected_caps[i]=r['cap'] | (n<<13)
for _ in range(24):
    ids=np.full(nc,-1,dtype=int)
    low=0
    high=nc-1
    for i in rng.permutation(nc):
        if fixture[i]['cap']<=128:
            ids[low]=i; low+=1
        else:
            ids[high]=i; high-=1
    assert low==high+1 and sorted(ids.tolist())==list(range(nc))
    wordlist=input_words.copy()
    metadata=np.full(nc,0xffffffff,dtype=np.uint32)
    for group in (ids[:low],ids[low:][::-1]):
        for i in rng.permutation(group):
            r=fixture[i]
            n=min(r['cap'],r['cursor'])
            order=np.sort(wordlist[offsets[i]:offsets[i]+n])
            wordlist[offsets[i]:offsets[i]+n]=order
            metadata[i]=r['cap']|(n<<13)
    np.testing.assert_array_equal(wordlist,expected_words)
    np.testing.assert_array_equal(metadata,expected_caps)
output=dict(experiment='EXP-0244',mixed_partition_orders=24,mixed_partition_tiles=nc,locked_prereg_sha=sha((scratch/'PREREGISTRATION.md').read_bytes()),
    evidence=dict(exp0052_sha=sha((bench/'results/raw.json').read_bytes()),older_full_suite_sha=sha(full.read_bytes()),
                  exp0209_manifest_sha=sha((native/'manifest.json').read_bytes())),
    timings_older_FULL={k:{**v['summary']['subpassesP50'],'frame_p50_ms':v['summary']['p50FrameMs']}
                       for k,v in full_perf['checkpoints'].items()},
    census=views,exact_cpu_tests=[dict(source=a,native=b,small=c,count=d) for (a,b,c),d in sorted(exact.items())])
print(json.dumps(output,indent=2,allow_nan=False))
