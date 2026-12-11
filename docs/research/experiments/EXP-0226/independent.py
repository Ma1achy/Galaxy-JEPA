"""Independent u32 serializer, stock rank checker and mixed-quota review."""
import collections
from hashlib import sha256
import importlib.util
import itertools
import json
from pathlib import Path
import random
import struct
import sys

import numpy as np

test=Path(sys.argv[1])
archive=Path(sys.argv[2])
budget_path=Path(sys.argv[3])
ref=importlib.util.spec_from_file_location("pack_under_review",test/"pack.py")
module=importlib.util.module_from_spec(ref)
ref.loader.exec_module(module)
plan=json.loads((archive/"plan.json").read_text())
manifest=json.loads((archive/"manifest.json").read_text())
budget=json.loads(budget_path.read_text())
MASK32=(1<<32)-1
SLOT_MASK=(1<<19)-1
rng=random.Random(2262026)


def pcg(slot):
    state=(slot*747796405+2891336453)&MASK32
    shuffled=(((state>>((state>>28)+4))^state)*277803737)&MASK32
    return (shuffled^(shuffled>>22))&65535


def words(row):
    depth,slot,rank,pool=row
    return (depth*524288+slot,rank+65536*pool)


def select_pairs(rows,multi,single):
    retained=[]
    for pool,n in enumerate((multi,single)):
        ranked=sorted([r for r in rows if r[3]==pool],key=lambda r:(r[2],r[1]))
        assert 0<=n<=len(ranked)
        retained.extend((d,s) for d,s,_,_ in ranked[:n])
    return sorted(retained)


def test_packed(rows,m,s,random_trials):
    expected=[d*524288+idx for d,idx in select_pairs(rows,m,s)]
    src=np.array([words(r) for r in rows],dtype='<u4')
    for _ in range(random_trials):
        order=list(range(len(rows)))
        rng.shuffle(order)
        assert module.select_packed(src[order],m+s,s).tolist()==expected
    return sha256(struct.pack('<'+'I'*len(expected),*expected)).hexdigest()


def qstock(cap,rm,rs,eligible_m,eligible_s,max_single=640,div=4):
    assert 0<=eligible_m<=rm and 0<=eligible_s<=rs
    if eligible_m+eligible_s<cap:
        raise ValueError("eligible total smaller than capacity")
    reserve=min(rs,max_single,cap//div)
    regular=min(rm,cap-reserve)
    preferred_s=min(rs,cap-regular,max_single)
    s=max(cap-min(cap,eligible_m),min(preferred_s,cap,eligible_s))
    return cap-s,s


def read_blob(mode,kind,fmt):
    p=archive/'output'/f'{mode}-{kind}.bin'
    raw=p.read_bytes()
    return raw,list(struct.iter_unpack(fmt,raw))


pressure=[]
records=collections.Counter()
maxima=[0]*4
underfill=[]
for label in ('a','b'):
    raw,rows=read_blob(label,'eligible','<IIII')
    answer,expected=read_blob(label,'repairedLists','<II')
    begin=offset=0
    for tile,record in zip(plan['target'],manifest['cases'][label]['tiles'],strict=True):
        vals=rows[begin:begin+tile['cursor']]
        saved=expected[offset:offset+tile['retained']]
        slots={v[1] for v in vals}
        assert len(slots)==len(vals)
        assert all(d<=8190 and s<=SLOT_MASK and r==pcg(s) and p in (0,1) for d,s,r,p in vals)
        maxima=[max(x,max(row[j] for row in vals)) for j,x in enumerate(maxima)]
        plan_tiles=collections.Counter(v[3] for v in vals)
        records.update(plan_tiles)
        if tile['pressure']:
            assert plan_tiles[1]==0
            ranked=sorted(vals,key=lambda r:(r[2],r[1]))
            expected_pairs=select_pairs(vals,tile['cap'],0)
            assert expected_pairs==saved
            original_wire=struct.pack('<'+'II'*len(vals),*(x for row in vals for x in words(row)))
            code=module.pack(np.array([(*row,row[1]) for row in vals],dtype='<u4'))
            assert bytes(code.astype('<u4'))==original_wire
            cut_rank=ranked[tile['cap']-1][2]
            pressure.append({
                'capture':label,'tile':tile['id'],'record_count':len(vals),'selected':len(expected_pairs),
                'tied_at_boundary_rank':sum(x[2]==cut_rank for x in vals),
                'rank_tie_at_selection_boundary':cut_rank==ranked[tile['cap']][2],
            })
        else:
            assert sorted((d,s) for d,s,_,_ in vals)==saved
            assert record['selectorTelemetry']==[0,0,0,0]
            underfill.append({'capture':label,'tile':tile['id'],'cursor':tile['cursor'],'allocated':tile['cap']})
        begin+=tile['cursor']
        offset+=tile['retained']
    assert begin==len(rows) and offset==len(expected)

# Exhaust all arrivals for a small mixed-pool tie/cap fixture. Numeric rank ties
# include slot-order/depth-order disagreement and the maximum legal key.
ties=[(5,17,23,0),(5,13,23,0),(8,6,23,0),(5,22,0,1),(5,8,0,1),(8190,SLOT_MASK,65535,1)]
expected_ties=[d*524288+idx for d,idx in select_pairs(ties,2,2)]
for order in itertools.permutations(range(len(ties))):
    arr=np.array([words(ties[i]) for i in order],dtype='<u4')
    assert module.select_packed(arr,4,2).tolist()==expected_ties

quota_cases=[]
synthetic_caps={'both-oversubscribed':4096,'effective-cap-uses-quarter':1800,
    'sparse-single-donates-unused-allowance':4096,'sparse-multi-donates-unused-allowance':4096}
for name,val in budget['quotaFixtures'].items():
    cap=synthetic_caps[name]
    rm,rs=val['raw']
    em,es=val['eligible']
    target=qstock(cap,rm,rs,em,es)
    inherited=qstock(cap,rm,rs,em,es,max_single=1024,div=2)
    assert list(target)==val['retained']
    samples=[(rng.randrange(8191),i,pcg(i),int(i>=em)) for i in range(em+es)]
    digest=test_packed(samples,*target,12)
    quota_cases.append({'case':name,'clean_quota':target,'inherited_quota':inherited,
                        'orders_checked':12,'retained_hash':digest})

# Exercise the maximum legal packed key in the sorted result as well as in the encoding.
max_selected_sha=test_packed(ties,3,3,12)

# Force rank collisions at the cutoff in both pools, shuffled non-monotone slots,
# plus pool-zero and pool-exhaustion cases.
large_ties=[((i*899)%8191,(i*16381)&SLOT_MASK,i%17,int(i%3==0)) for i in range(519)]
for m,s in [(0,0),(350-4,0),(0,173),(128,90),(346,173)]:
    test_packed(large_ties,m,s,8)

u32=np.array([words(r) for r in ties],dtype=np.uint32)
i64=u32.astype(np.int64)
bad=[]
for label,testarg in [('negative_target',(-1,0)),('negative_singles',(4,-1)),('singles_above_target',(1,2)),
                       ('valid_demand_underfilled',(5,5))]:
    try:
        result=module.select_packed(u32,*testarg)
    except (TypeError,ValueError) as e:
        bad.append({'test':label,'rejected':type(e).__name__,'message':str(e)})
    else:
        bad.append({'test':label,'accepted_result_words':[int(x) for x in result]})
for lane,key in ((0,'negative_first_word'),(1,'negative_second_word')):
    corrupt=i64.copy()
    corrupt[0,lane]=-1
    try:
        result=module.unpack(corrupt)
    except (TypeError,ValueError) as e:
        bad.append({'test':key,'rejected':type(e).__name__,'message':str(e)})
    else:
        bad.append({'test':key,'unpack_row':list(map(int,result[0]))})
for c in (0,1,2,3):
    corrupt=np.array([(*r,r[1]) for r in ties],dtype=np.int64)
    corrupt[0,c]=-1
    if c==1:
        corrupt[0,4]=-1
    try:
        result=module.pack(corrupt)
    except (TypeError,ValueError) as e:
        bad.append({'test':f'negative_pack_{c}','rejected':type(e).__name__,'message':str(e)})
    else:
        bad.append({'test':f'negative_pack_{c}','pack_row':list(map(int,result[0]))})
signed32=np.array([(*r,r[1]) for r in ties],dtype=np.int32)
try:
    result=module.pack(signed32)
except (TypeError,ValueError) as e:
    bad.append({'test':'signed_i32_max_key','rejected':type(e).__name__,'message':str(e)})
else:
    bad.append({'test':'signed_i32_max_key','packed_as_python_integer':int(result[-1,0]),
                'unsigned_wire_expected':int(words(ties[-1])[0])})
oversized=np.array([words((5,i,pcg(i),0)) for i in range(4097)],dtype='<u4')
length_at_excess=len(module.select_packed(oversized,4097,0))

estimates=[]
for row in budget['workload']:
    by_components=8*row['eligibleRecords']+4*row['reservedWords']+row['descriptorCountersArgsTelemetryBytes']
    assert by_components==row['sparseScratchBytes']-12*row['eligibleRecords']
    estimates.append({'case':row['case'],'stage':row['stage'],'compact_scratch_bytes':by_components})

out={
    'pressure_cases':pressure,'unique_pressure_tile_ids':len({x['tile'] for x in pressure}),
    'pool_records total':records,'maximum_raw_field_values':maxima,
    'underfill_controls':underfill,
    'exhaustive_tie_permutations':720,'all_selected_max_key_sha':max_selected_sha,
    'mixed_clean_quota_cases':quota_cases,
    'checked_input_contract_cases':bad, 'packed_selector_count_for_unsupported_clean_cap_4097':length_at_excess,'scratch_estimates':estimates,
}
print(json.dumps(out,indent=2,allow_nan=False))
