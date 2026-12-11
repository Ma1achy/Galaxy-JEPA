"""Independent planner boundary model and existing recorded trace census."""
from hashlib import sha256
import json
from pathlib import Path
from struct import iter_unpack
import sys

p28,stock=map(Path,sys.argv[1:3])
TILES=256; RECORDS=1<<20; STAGED=1<<20; SCREEN=65536; MAXSLOT=1<<19
CAP=4096; NATIVE=80_000_000


def verify_planner(rows,active,native=NATIVE,limits=(TILES,RECORDS,STAGED),map_count=SCREEN):
    shape=tuple(v+1 for v in limits)
    accum=[0,0,0]
    bad=False
    staged=[]
    if len(rows)>SCREEN:
        return {'host_encode':False}
    for i,(cap,cursor,begin) in enumerate(rows):
        if cursor <= cap: continue
        end=min(native,rows[i+1][2]) if i+1<len(rows) else native
        bad |= ((not 1<=cap<=CAP) or cursor>active or begin>end or cap>end-min(begin,end))
        for j,v in enumerate((1,cursor,cap)):
            accum[j]+=min(v,shape[j]-accum[j])
        staged.append((begin,begin+cap))
    fail=(bad or any(total>=s for total,s in zip(accum,shape)) or len(rows)>map_count or (accum[0]>0 and active>MAXSLOT))
    total=[sum(1 for cap,cursor,_ in rows if cursor>cap),
           sum(cursor for cap,cursor,_ in rows if cursor>cap),
           sum(cap for cap,cursor,_ in rows if cursor>cap)]
    assert accum==[min(s,n) for s,n in zip(shape,total)]
    return {'host_encode':True,'bounded_demand':accum,'exact_demand':total,'fallback':int(fail),
            'collector_groups':(active+63)//64 if not fail and accum[0]>0 else 0,
            'select_groups':accum[0] if not fail else 0,'initial_commit_groups':0,
            'raw_interval_overlap': any(a[1]>b[0] for a,b in zip(sorted(staged),sorted(staged)[1:]))}


def seq(n,cap,cursor):
    return [(cap,cursor,cap*j) for j in range(n)]


probes={
    'tile_count_exact':verify_planner(seq(256,1,2),2),
    'tile_count_plus_one':verify_planner(seq(257,1,2),2),
    'record_count_exact':verify_planner(seq(256,4095,4096),4096),
    'record_count_plus_one':verify_planner(seq(255,4095,4096)+[(4095,4097,4095*255)],4097),
    'staged_exact_independent_small_capacity':verify_planner(seq(1,8,9),9,limits=(256,1<<20,8)),
    'staged_plus_one_independent_small_capacity':verify_planner(seq(1,9,10),10,limits=(256,1<<20,8)),
    'per_tile_capacity_exact':verify_planner(seq(1,4096,4097),4097),
    'per_tile_capacity_plus_one':verify_planner(seq(1,4097,4098),4098),
    'active_slots_exact':verify_planner(seq(1,1,2),524288),
    'active_slots_plus_one':verify_planner(seq(1,1,2),524289),
    'screen_count_exact':verify_planner(seq(65536,1,1),1),
    'screen_count_plus_one':verify_planner(seq(65537,1,1),1),
    'native_end_inclusive':verify_planner([(4,5,6)],5,native=10),
    'native_end_overrun':verify_planner([(4,5,7)],5,native=10),
    'nonmonotone_offsets_outside_prefix_invariant':verify_planner(
        [(3,4,0),(0,0,10),(3,4,1),(0,0,10)],4,native=10),
}
assert all(v.get('fallback')==0 for k,v in probes.items() if 'exact' in k or 'inclusive' in k)
assert all((not v['host_encode']) or bool(v['fallback']) for k,v in probes.items()
           if 'plus_one' in k or 'overrun' in k)
assert probes['nonmonotone_offsets_outside_prefix_invariant']['fallback']==0
assert probes['nonmonotone_offsets_outside_prefix_invariant']['raw_interval_overlap']

def commit_gate(statuses,plan_allows=True):
    # Pre-pass leaves commit disabled; all selected status lanes must reach 5.
    return len(statuses) if plan_allows and len(statuses)<=TILES and all(s==5 for s in statuses) else 0

assert commit_gate([5]*256)==256 and commit_gate([5]*257)==0
assert commit_gate([5]*255+[2])==0 and commit_gate([5]*255+[4])==0
assert commit_gate([5]*256,False)==0

recorded=json.loads((p28/'frame-parity-manifest.json').read_text())
base_plan=json.loads((p28/'native-plan.json').read_text())
census={}
for label in ('none-packed-valid','normal-packed-valid','settled-packed-valid','normal-packed-malformed','normal-packed-short-capacity'):
    row=recorded['cases'][label]
    stage=row['header']
    req=stage[13:16]
    census[label]={'legacy_frame_frame_header':stage,'pressure_tiles':req[0],'eligible_records':req[1],
        'staged_words':req[2],'would_fit_candidate_pool_counters':all(n<=c for n,c in zip(req,(TILES,RECORDS,STAGED))),
        'tiles_remaining':TILES-req[0],'records_remaining':RECORDS-req[1],'words_remaining':STAGED-req[2],
        'stock_restored_exactly':row['stockHashes']==row['restored'],
        'accepted_distinct_from_stock':row['accepted']!=row['stockHashes'],
        'prior_fixture_commit_groups':stage[8]}
assert census['normal-packed-malformed']['prior_fixture_commit_groups']==census['normal-packed-short-capacity']['prior_fixture_commit_groups']==0
assert census['normal-packed-valid']['prior_fixture_commit_groups']==31
assert census['settled-packed-valid']['prior_fixture_commit_groups']==210
assert base_plan['camera']['width']==base_plan['camera']['height']==640
old_plan=json.loads((stock/'plan.json').read_text())
raw=(stock/'output/a-eligible.bin').read_bytes()
latest=json.loads((stock/'manifest.json').read_text())
assert sha256(raw).hexdigest()==latest['cases']['a']['eligible']['sha256']
entries=list(iter_unpack('<IIII',raw))
assert len(entries)==sum(t['cursor'] for t in old_plan['target'])
assert all(depth<=8190 and slot<MAXSLOT and rank<=65535 and pool==0 for depth,slot,rank,pool in entries)
maxfield=[max(t[i] for t in entries) for i in range(4)]
payload=[8192,1024,64,262144,8388608,1024,4096,4194304,1024,16]
print(json.dumps({'boundary_synthetic_checks':probes,'recorded_EXP0228_not_integrated_coverage':census,
    'archived_clean_rows_checked':len(entries),'max_archived_record_fields':maxfield,
    'candidate_full_fixed_scratch_bytes':sum(payload),
    'nominal_budget_words_together_unattainable':STAGED-(RECORDS-TILES),
    'notes':'Source prefix produced offsets are monotone; only synthetic malformed distant nonmonotonicity violates the local guard.'},indent=2))
