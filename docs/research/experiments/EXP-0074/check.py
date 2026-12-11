"""Permutation, exact quota, overflow gating and archive workload checks."""
import hashlib
import json
from pathlib import Path

import numpy as np

from reference import (
    Primitive, check_replay, packed, rank16, simulate_tile_records, SLOT_MASK, eligible, budgets,
)

root=Path(__file__).parent
rng=np.random.default_rng(22774)


def linear(size,pool=0,rows=None):
    i=np.arange(size,dtype=np.uint32)
    selected=i if rows is None else np.asarray(rows,dtype=np.uint32)
    return np.column_stack([i,selected,rank16(selected),200+i%7991,np.full(size,pool,dtype=np.uint32)])


def fingerprints(a):
    return hashlib.sha256(np.asarray(a,dtype='<u4').tobytes()).hexdigest()


def exercise(name,records,cap,rounds=12):
    ids=np.arange(len(records))
    schedules=[ids,ids[::-1],*(rng.permutation(ids) for _ in range(rounds-2))]
    trials=[simulate_tile_records(records,cap,p) for p in schedules]
    assert len({t['cursor'] for t in trials})==1
    cursor=trials[0]['cursor']
    if cursor<=cap:
        assert all(np.array_equal(t['packed'],t['stock']) for t in trials)
        assert len({fingerprints(np.sort(t['packed'])) for t in trials})==1
    else:
        assert len({fingerprints(t['packed']) for t in trials})==1
        assert len(trials[0]['packed'])==cap
    return trials,{
        'name':name,'demand':int(len(records)),'cap':cap,'eligible_cursor':cursor,'repair':cursor>cap,
        'retained':int(len(trials[0]['packed'])),'stock_ordered_set_variants':len({fingerprints(np.sort(t['stock'])) for t in trials}),
        'permutations':rounds,'stock_budget':trials[0]['budget'],'repaired_targets':trials[0]['quota'],
        'max_histogram_prefix_bytes':max(trials[0]['hist_depths']),
        'exact_retained_sha256':fingerprints(np.sort(trials[0]['packed'])),
    }


fixtures=[]
t,info=exercise('EXP-0016 cap-one real stock ranks',linear(5),1)
assert list(t[0]['stock']&SLOT_MASK)==[0] and list(t[1]['stock']&SLOT_MASK)==[4]
assert list(t[0]['winner_slots'])==[4]
fixtures.append(info)

r=np.concatenate([linear(4),linear(3,1)])
r[:,0]=np.arange(7)
t,info=exercise('Unsaturated mixed raw order preserved',r,9)
assert len(t[0]['packed'])==7 and not info['repair']
fixtures.append(info)

r=linear(120)
r[:,2]=65535
r[:26,2]=0
t,info=exercise('Underfill due to stock rank gate',r,32)
assert len(t[0]['packed'])==26 and not info['repair']
fixtures.append(info)

r=linear(12)
r[:8,2]=0
r[8:,2]=65535
t,info=exercise('Rank-thinned cursor exactly at cap uses stock bytes',r,8)
assert info['eligible_cursor']==8 and not info['repair']
fixtures.append(info)

r=linear(120,rows=np.full(120,4))
t,info=exercise('Full equal-rank and sample-ID collision',r,32)
assert list(t[0]['winner_slots'])==list(range(32)) and info['eligible_cursor']==120
fixtures.append(info)

r=np.concatenate([linear(4000),linear(2000,1)])
r[:,0]=np.arange(len(r))
r[:,1]=r[:,0]
r[:,2]=rank16(r[:,1])
t,info=exercise('Mixed pools at full renderer cap',r,4096)
if info['repair']:
    assert sum(info['repaired_targets'])==4096
fixtures.append(info)

r=linear(12)
r[:,4]=np.arange(12)>=6
r[:,2]=0
r[1:6,2]=65535
t,info=exercise('One pool short and exact overflow refill from single pool',r,6)
assert info['stock_budget']==(3,3) and info['repaired_targets']==(1,5)
fixtures.append(info)
r[:,4]=1-r[:,4]
t,info=exercise('One pool short and exact overflow refill from multi pool',r,6)
assert info['repaired_targets']==(5,1)
fixtures.append(info)

r=np.concatenate([linear(4000),linear(2000,1)])
r[:,0]=np.arange(len(r))
r[:,2]=65535
r[:3000,2]=0
r[4000:5120,2]=0
t,info=exercise('Feasible exact limit borrows unused multi quota above single target',r,4096)
assert info['eligible_cursor']==4120 and info['stock_budget']==(3072,1024) and info['repaired_targets']==(3000,1096)
fixtures.append(info)

r=linear(120)
r[:,1]=np.arange(120)[::-1]+3000
r[:,2]=0
t,info=exercise('Rank collision and stable sample ordering across physical slot repack',r,32)
reverse=r.copy()
reverse[:,0]=119-r[:,0]
t2,_=exercise('Repacked physical slots',reverse,32)
expected_samples=r[np.isin(r[:,0],t[0]['winner_slots']),1]
repacked_samples=reverse[np.isin(reverse[:,0],t2[0]['winner_slots']),1]
assert set(expected_samples)==set(repacked_samples)
fixtures.append(info)

r=linear(524288)
r[:,3]=8191
t,info=exercise('Maximum indexed extreme using stock 65,535 clamp',r,4096,rounds=6)
assert info['eligible_cursor']==32919 and max(t[0]['packed'])<0xffffffff
assert (packed(8191,SLOT_MASK)==0xfff7ffff)
fixtures.append(info)

r=linear(8)
t,info=exercise('Zero capacity leaves stock unchanged',r,0)
assert info['eligible_cursor']==0
fixtures.append(info)

# Crossing outcome is initially exact under one-pool rank policy when the
# sets match; a pressured and an unpressured neighbor may select differently.
p=[
    Primitive(0,0,0,100,2,(0,0,1,0)),  # protected crossing point, not strict single
    Primitive(1,1,0,110,2,(0,0,0,0)),
    Primitive(2,2,0,120,2,(0,0,0,0)),
    Primitive(3,3,0,130,2,(1,0,1,0)),
    Primitive(4,4,0,140,2,(1,0,1,0)),
]
geom=check_replay(p,2,1)
assert not p[0].is_single_tile and all(v.is_single_tile for v in p[1:])
exact=[]
for tile,ids in geom.items():
    array=np.asarray([[v.slot,v.sample,v.rank,v.depth,1] for v in (p[i] for i in ids)],dtype=np.uint32)
    tt,_=exercise('neighbor-'+str(tile),array,1 if tile==0 else 4)
    exact.append(list(map(int,tt[0]["winner_slots"])))
assert exact[0]==[0] and exact[1]==[0,3,4]
p[0]=Primitive(0,0,500,100,2,(0,0,1,0))
for tile,ids in geom.items():
    array=np.asarray([[v.slot,v.sample,v.rank,v.depth,1] for v in (p[i] for i in ids)],dtype=np.uint32)
    tt,_=exercise('pressure-footprint-'+str(tile),array,1 if tile==0 else 4)
    exact[tile]=list(map(int,tt[0]["winner_slots"]))
assert exact[0]==[1] and exact[1]==[0,3,4], 'An unpressured neighboring list must not be changed'

extra=[]
for i in range(130):
    x=int(rng.integers(-9,12));y=int(rng.integers(-6,8))
    ex=int(rng.integers(0,17));ey=int(rng.integers(0,14))
    extra.append(Primitive(i,i,(int(rank16([i])[0])),100+i,
                           [1,2,3,0][i%4],(x,y,x+ex,y+ey),
                           None if i%3==1 else int(rng.integers(16,4080))))
conic=check_replay(extra,15,9)
assert sum(map(len,conic.values()))>1_000

# Stock tile-pressure observations provide bounds, not post-scatter cursor
# readings. A 32,768 child-pool reservation plus 8951 generated macros,
# 26,000 L0 sky stars and a 4,600 dynamic allocation give this native envelope.
observed=json.loads((root/'motion-diagnose.json').read_text())
n_slots=8951+32768+26000+4600
native=[
    {'frame':row['frame'],'lossy_tile_upper_bound':max(p['lossy_tiles'] for p in row['demand_cap_pressure'].values()),
     'slot_predicate_upper_bound_per_sparse_scan':n_slots*max(p['lossy_tiles'] for p in row['demand_cap_pressure'].values())}
    for row in observed['cases']
]
out={
    'fixtures':fixtures,'crossing_point_split_remains_possible':exact,
    'conic_forward_inverse_replayed_pairs':sum(map(len,conic.values())),
    'motion_observations':native,'assumed_native_slot_envelope':n_slots,
    'max_index_slots':1<<19,'sparse_external_overflow_id_bytes':{'1080p':8160*4,'4K':32400*4},
    'per_tile_workgroup_histogram_bytes':2*256*4,
    'dense_scan_worst_4K_predicates_per_scan':32400*(1<<19),
}
print(json.dumps(out,indent=2))
