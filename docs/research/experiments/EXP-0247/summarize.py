import json
from pathlib import Path
from statistics import median

p=Path('.')
fixtures=json.loads((p/'fixtures.json').read_text())
native=json.loads((p/'native.json').read_text())
assert native['exact'] and set(fixtures)==set(native['parity'])
out={}
for case,r in native['parity'].items():
    expected=fixtures[case]
    hashes=[expected['afterEntriesSha'],expected['afterCapsSha']]
    for d in r['captures'].values():
        assert d['counts']==hashes
    assert r['captures']['merged']['route']['small']==expected['short']
    t=native['timing'].get(case)
    if not t: continue
    assert all(d['counts']==hashes for d in t['captures'].values())
    rows=t['times']
    def stat(vals):
        vals=[x/1e6 for x in vals]
        return dict(median=median(vals),minimum=min(vals),maximum=max(vals))
    assert [x['merged'] for x in rows]==[False,True,True,False]*5
    sides={opt:[x['total'] for x in rows if x['merged']==opt] for opt in (True,False)}
    pairdiff=[b-a for a,b in zip(sides[False],sides[True])]
    pairs_by_cycle=[]
    for i in range(0,len(rows),4):
        a0,b0,b1,a1=[r['total'] for r in rows[i:i+4]]
        pairs_by_cycle.extend([(b0-a0),(b1-a1)])
    out[case]=dict(jobs=expected['n'],short=expected['short'],
        stock_ms=stat(sides[False]),routed_total_ms=stat(sides[True]),
        routed_minus_stock_AB_BA_ms=stat(pairs_by_cycle),
        percent=100*(median(sides[True])/median(sides[False])-1),
        components={key:stat(vals) for key in ('router','short','large')
          if (vals:=[r[key] for r in rows if r[key] is not None])})
print(json.dumps(out,indent=2))
