"""Manufactured explicit-eligible fixtures and independent lexicographic oracle."""
from itertools import count
import json
from pathlib import Path
import random

import numpy as np

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "EXP-0074"))
from reference import budgets, eligible, rank16

MASK=(1<<19)-1
MAX_CAP=4096
MARK=0xffffffff
root=Path(__file__).parent


def record(slot,rank=None,sample=None,pool=0,depth=None):
    return [int(rank16([slot])[0]) if rank is None else rank,
            slot if sample is None else sample,slot,pool,
            (200+slot)%8191 if depth is None else depth]


def word(r):
    return (min(r[4],8190)<<19)|(r[2]&MASK)


def case(name,capacity,raw,expected_status=1,demand=None,cursor=None,bad_start=False,reason=0,already=False):
    if demand is None:
        demand=[sum(r[3]==pool for r in raw) for pool in range(2)]
    if already:
        atomics=list(raw)
    else:
        per_pool=budgets(capacity,*demand)
        atomics=[r for r in raw if capacity and eligible(r[0],demand[r[3]],per_pool[r[3]])]
    return dict(name=name,capacity=capacity,eligible=atomics,demand=demand,
                cursor=len(atomics) if cursor is None else cursor,
                status=expected_status,bad_start=bad_start,minimum_reason=reason)


def explicit_shape(entry, offset=0):
    cap=entry['allocated']
    cursor=entry['cursor']
    raw=[entry['raw_multi'],entry['raw_single_pool']]
    nominal=budgets(cap,*raw)
    em=max(0,cursor-raw[1],min(raw[0],nominal[0]+offset))
    es=cursor-em
    assert 0<=em<=raw[0] and 0<=es<=raw[1]
    rand=random.Random(30413+cap+11*offset)
    used=set()
    rows=[]
    for pool,n in enumerate((em,es)):
        threshold=65535
        if raw[pool]>nominal[pool]:
            reduced=min(raw[pool],65535)
            threshold=(min(nominal[pool],reduced)*65536-1)//reduced
        assert n==0 or threshold>=0
        for j in range(n):
            slot=rand.randrange(MASK+1)
            while slot in used:
                slot=rand.randrange(MASK+1)
            used.add(slot)
            # Bias a subset towards an eligible low rank to exercise radix
            # collisions without pretending these match real pool membership.
            pick=rand.randrange(threshold+1) if j%3 else (threshold//3)
            row=record(slot,pick,rand.randrange(2**32),pool,rand.randrange(8192))
            assert eligible(row[0],raw[pool],nominal[pool])
            rows.append(row)
    return rows,raw,[em,es]


def manufacture():
    cases=[
        case('EXP0016 cap-one full Q16 rank',1,[record(i) for i in range(5)]),
        case('Rank-underfilled full capacity',4096,
             [record(i,rank=0,pool=i>=3072) for i in range(4093)],0,already=True,demand=[4000,1600]),
        case('Full eligible cursor exactly at cap',4096,
             [record(i,rank=0,pool=i>=3072) for i in range(4096)],0,already=True,demand=[4000,1600]),
    ]

    metrics=json.loads((root.parent/'EXP-0077'/'summary.json').read_text())
    known=[dict(frame=frame['frame'],**t) for frame in metrics['frames'] for t in frame['active_overflow_tiles']]
    observations=[
        ('Recorded smallest cap',min(known,key=lambda row:row['allocated'])),
        ('Recorded maximum cap',max(known,key=lambda row:row['allocated'])),
        ('Recorded deepest overflow',max(known,key=lambda row:row['atomic_discard'])),
        ('Recorded marginal overflow',min(known,key=lambda row:row['atomic_discard'])),
        ('Recorded maximum single demand',max(known,key=lambda row:row['raw_single_pool'])),
    ]
    for j,(label,obs) in enumerate(observations):
        rows,raw,pool_count=explicit_shape(obs,offset=[0,-5,16,0,-12][j])
        made=case(label,obs['allocated'],rows,1,already=True,demand=raw)
        made['shape']={'recorded_source':obs,'modeled_eligible_pool_counts':pool_count}
        cases.append(made)
    rows,raw,pool_count=explicit_shape(
        dict(allocated=4096,cursor=4160,raw_multi=4500,raw_single_pool=1800),offset=28,
    )
    synthetic=case('4,096 mixed pools across full 19-bit physical slot range',4096,rows,1,already=True,demand=raw)
    synthetic['shape']={'recorded_source':None,'modeled_eligible_pool_counts':pool_count}
    cases.append(synthetic)
    high=[record(MASK-i,rank=0,sample=21,depth=8191-(i%2)) for i in range(4160)]
    cases.append(case('4,096 all-tie stable sample and highest slot boundary',4096,high,1))
    low=[record(i,rank=0,sample=i,depth=8182) for i in range(4160)]
    low[1]=record(0,rank=0,sample=7,depth=42)
    cases.append(case('4,096 staged slot duplicate with differing sort word rolls back',4096,low,2,reason=16))
    cases.append(case('Unsupported beyond stock renderer maximum',4097,
                      [record(i,rank=0) for i in range(4100)],3))
    cases.append(case('Descriptor cursor disagreement leaves stock intact',4096,
                      [record(i,rank=0) for i in range(4105)],2,cursor=4108,reason=1))
    cases.append(case('Identical unresolved boundary tie',1,
                      [record(0,rank=0),record(0,rank=0,depth=51)],2,reason=4))
    return cases


def plan(eligible_rows,capacity,demand):
    p=[[],[]]
    for r in eligible_rows:
        p[r[3]].append(r)
    _,wants=budgets(capacity,*demand)
    expected_single=min(len(p[1]),min(capacity,max(wants,capacity-len(p[0]))))
    expected_multi=capacity-expected_single
    kept=sorted(p[0],key=lambda r:(r[0],r[1],r[2]))[:expected_multi]+sorted(p[1],key=lambda r:(r[0],r[1],r[2]))[:expected_single]
    assert len(kept)==capacity and len({r[2] for r in kept})==capacity
    return sorted(map(word,kept)),[expected_multi,expected_single]


def schedules(fixtures):
    variants=[]
    for seed in [0,1,38413]:
        records=[]; descriptors=[]; stock=[]; manifest=[]
        for tile in fixtures:
            r=list(tile['eligible'])
            if seed==1:
                r.reverse()
            elif seed>1:
                random.Random(seed+len(descriptors)).shuffle(r)
            cap=tile['capacity']
            cursor=tile['cursor']
            n=len(r)
            if cap:
                initial=[word(v) for v in r[:cap]]+[MARK]*(cap-min(cap,n))
            else:
                initial=[]
            expected=sorted(initial)
            pools=None
            if tile['status']==1:
                assert cursor>cap
                expected,pools=plan(r,cap,tile['demand'])
            start=len(records)//5
            write_start=len(stock)
            records.extend(val for row in r for val in row)
            stock.extend(initial)
            stock.extend([0x76543210,0x12345678])
            descriptors.extend([(0xffffffff if tile['bad_start'] else start),n,cursor,cap,*tile['demand'],write_start,0])
            manifest.append(
                dict(name=tile['name'],n=n,cursor=cursor,capacity=cap,offset=write_start,status=tile['status'],
                     initial=initial,expected_sorted=expected,expected_pool_counts=pools,
                     minimum_reason=tile['minimum_reason'],shape=tile.get('shape'))
            )
        variants.append(dict(seed=seed,records=records,descriptors=descriptors,stock=stock,cases=manifest))
    return variants


if __name__=='__main__':
    result=schedules(manufacture())
    (root/'fixtures.json').write_text(json.dumps(result,separators=(',',':'))+'\n')
    print(f'{len(result)} schedules by {len(result[0]["cases"])} manufactured tiles')
