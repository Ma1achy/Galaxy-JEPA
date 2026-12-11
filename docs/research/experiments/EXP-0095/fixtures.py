"""Actual EXP-0092 records and independent lexical expected selections."""
from pathlib import Path
import hashlib
import json
import struct

base=Path(__file__).parent
inputs=base/'input'
raw=json.loads((inputs/'exp0092-raw.json').read_text())
assert raw['validation'] is True
SLOT_MASK=0x7ffff


def payload(name):
    b=(inputs/name).read_bytes()
    return struct.unpack(f'<{len(b)//4}I',b),hashlib.sha256(b).hexdigest()


def stock_quota(tile,pool_counts):
    c,m,s=tile['allocated'],tile['rawMulti'],tile['rawSingle']
    multi_nom=min(m,c-min(s,1024,c//2))
    single_nom=min(s,c-multi_nom,1024)
    es=min(min(c,pool_counts[1]),max(single_nom,c-pool_counts[0],0))
    return [c-es,es]


def load_case(row,tile):
    src,digest=payload(row['name'])
    assert digest==row['sha256'] and len(src)==4*tile['cursor']
    records=[list(src[i:i+4]) for i in range(0,len(src),4)]
    assert len({word&SLOT_MASK for word,_,_,_ in records})==len(records)
    groups=[[r for r in records if r[3]==i] for i in range(2)]
    pool_counts=[len(p) for p in groups]
    quota=stock_quota(tile,pool_counts)
    pulled=[]
    for p,n in zip(groups,quota):
        best=sorted(p,key=lambda r:(r[1],r[2],r[0]&SLOT_MASK))[:n]
        pulled.extend(r[0] for r in best)
    packed=sorted(pulled)
    assert len(packed)==tile['allocated'] and len(set(packed))==len(packed)
    trimmed=[]
    for word,rank,sample,pool in records:
        trimmed.extend([rank,sample,word&SLOT_MASK,pool,word>>19])
    return records,trimmed,packed,quota


stock={row['id']:list(payload(row['name'])[0]) for row in raw['originalStock']}
names=['current-stock','archived-stock','modeled-inverse-forward','modeled-inverse-reverse']
fixtures=[]
for scen,c in zip(names,raw['collections']):
    out={'name':scen,'entry':c['entry'],'reverse':c['reverse'],'tiles':[]}
    for row,tile in zip(c['rows'],raw['nativeBefore']['targets']):
        assert row['id']==tile['id']
        records,fields,expected,quota=load_case(row,tile)
        cap=tile['allocated']
        if scen=='current-stock':
            initial=None
        elif scen=='archived-stock':
            initial=stock[tile['id']]
        else:
            initial=sorted(r[0] for r in records[:cap])
        if initial is not None:
            assert len(set(initial))==cap
            assert set(initial).issubset({r[0] for r in records})
        out['tiles'].append({
            'id':tile['id'],'cap':cap,'cursor':tile['cursor'],'rawMulti':tile['rawMulti'],
            'rawSingle':tile['rawSingle'],'initial':initial,'records':fields,'expected':expected,
            'quota':quota,'fullRecordSha256':row['canonicalSha'],'packedEligibleSha256':row['packedSha'],
        })
    fixtures.append(out)
print(json.dumps(fixtures,separators=(',',':')))
