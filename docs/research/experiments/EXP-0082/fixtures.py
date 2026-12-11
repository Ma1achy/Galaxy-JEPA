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
TEST_CAP=128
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


def manufacture():
    cases=[
        case('EXP0016 cap-one exact all 16-bit rank',1,[record(i) for i in range(5)]),
        case('Shared-rank/shared-sample 120 requests exact 32',32,
              [record(i,rank=0,sample=9,depth=8191) for i in range(120)]),
        case('Stock rank underfill preserves existing order and tail',32,
             [record(i,rank=0 if i<26 else 65535) for i in range(120)],0),
        case('Cursor equal to cap preserves actual stock arrival order',8,
             [record(i,rank=0 if i<8 else 65535) for i in range(14)],0),
        case('Mixed pools exact stock priority counts',9,
             [record(i,pool=i>=8,rank=0) for i in range(18)]),
        case('Multi shortfall borrowing from single pool',6,
             [record(i,rank=(0 if i==0 or i>=6 else 65535),pool=i>=6) for i in range(12)]),
        case('Single shortfall borrowing from multi pool',6,
             [record(i,rank=(0 if i==0 or i>=6 else 65535),pool=i<6) for i in range(12)]),
        case('Rank tie across nontrivial sample IDs',11,
             [record(i,rank=8,sample=0xffffffff-i*73837) for i in range(90)]),
        case('Highest physical slot and max stock depth',3,
             [record(i,rank=0,sample=3,depth=8191) for i in range(MASK-61,MASK+1)]),
        case('Malformed cursor leaves stock intact',2,[record(i,rank=0) for i in range(9)],
             2,cursor=10,reason=1),
        case('Malformed bounds leave stock intact',2,[record(i,rank=0) for i in range(9)],
             2,bad_start=True,reason=1),
        case('Bad rank leaves stock intact',2,[record(i,rank=70000 if i==3 else 0) for i in range(9)],
             2,already=True,reason=2),
        case('Bad pool leaves stock intact',2,[record(i,rank=0,pool=2 if i==5 else 0) for i in range(9)],
             2,already=True,reason=2),
        case('Same physical slot with different early keys leaves stock intact',4,
             [record(0,rank=0),record(0,rank=1,depth=31),*[record(i,rank=3) for i in range(1,8)]],
             2,reason=16),
        case('Identical unresolved boundary key leaves stock intact',1,
             [record(0,rank=0),record(0,rank=0,depth=51)],2,reason=4),
        case('Outside witness cap limit leaves stock intact',129,
             [record(i,rank=0) for i in range(140)],3),
        case('Zero cap skips all writes',0,[record(i) for i in range(8)],0),
    ]
    # EXP-0077 found 7 simultaneous overflowing tiles and at most 64
    # over-cap candidates in one tile. This is a scaled synthetic echo,
    # not a replay of the actual projected candidates or capacities.
    for t in range(7):
        cap=96+t*4
        extra=64-t*7
        cases.append(case(f'EXP0077-shaped pressure tile {t}',cap,
                          [record(i,pool=int(i%5==0),rank=0,sample=0xffff0000+i) for i in range(cap+extra)]))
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
    for seed in [0,1,38413,20993]:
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
                     minimum_reason=tile['minimum_reason'])
            )
        variants.append(dict(seed=seed,records=records,descriptors=descriptors,stock=stock,cases=manifest))
    return variants


if __name__=='__main__':
    result=schedules(manufacture())
    (root/'fixtures.json').write_text(json.dumps(result,separators=(',',':'))+'\n')
    print(f'{len(result)} schedules by {len(result[0]["cases"])} manufactured tiles')
