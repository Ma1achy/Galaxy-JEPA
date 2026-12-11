from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

p=Path(__file__).resolve().parent
bench=Path(sys.argv[1]); native=Path(sys.argv[2])
data=json.loads((bench/'results/raw.json').read_text())
capture=json.loads((native/'manifest.json').read_text())
assert capture['exact']
config=json.loads((native/'plan.json').read_text())
fixture_meta={}
def digest(a):
    return sha256(a if isinstance(a,bytes) else a.astype('<u4',copy=False).tobytes()).hexdigest()

def make(label, caps, cursors, keys, historical):
    n=len(caps)
    assert n==len(cursors) and n==len(keys)
    end=0
    entries=[]
    merged=[]
    offsets=[]
    asc=[]
    for key,cap,cursor in zip(keys,caps,cursors):
        count=min(cap,cursor)
        assert len(key)==count and 0<=count<=cap<=4096
        offsets.append(end)
        guard=np.column_stack((np.full(cap-count+3,0x87654321,dtype='<u4'),
                               np.arange(cap-count+3,dtype='<u4')+end))
        # Two legal native u32 words. Maximum legal depth/slot remain in range.
        pairs=lambda arr:np.column_stack(((arr>>19),(arr&0x7ffff))).astype('<u4')
        entries.extend([pairs(key),guard])
        merged.extend([pairs(np.sort(key)),guard])
        asc.append(count)
        end+=cap+3
    raw=np.concatenate(entries)
    expected=np.concatenate(merged)
    indexes=np.asarray([np.asarray(offsets),cursors,caps],dtype='<u4')
    paths={}
    for kind,a in [('entries',raw),('arrays',indexes)]:
        name=f'{label}-{kind}.bin'
        a.tofile(p/name)
        paths[kind]={'path':name,'sha256':digest(a)}
    fixture_meta[label]=dict(n=n, allocated=int(np.sum(caps)), entries=len(raw),
        short=int(sum(c<=128 for c in caps)), retained=int(sum(asc)),
        zero=int(sum(c==0 for c in asc)), one=int(sum(c==1 for c in asc)),
        underfilled=int(sum(c>d for c,d in zip(caps,asc))),
        overflow=int(sum(c>d for c,d in zip(cursors,caps))),
        afterEntriesSha=digest(expected),afterCapsSha=digest(np.asarray(asc,dtype='<u4')),
        paths=paths,historical=historical)

rng=np.random.default_rng(247001)
witness_rows={}
case=capture['cases']['a']['stockLists']
b=(native/case['path']).read_bytes()
assert digest(b)==case['sha256']
z=np.frombuffer(b,'<u4').reshape(-1,2)
start=0
for t in config['target']:
    k=t['retained']
    v=z[start:start+k];start+=k
    assert np.all(v[:,0]<=8190) and np.all(v[:,1]<2**19)
    witness_rows[t['id']]=(t['cap'],t['cursor'],rng.permutation((v[:,0]<<19)|v[:,1]))
assert start==len(z)
rates={0,1,2,63,64,65,127,128,129,130,191,255,256,257,1023,4095,4096}
bounds=[]
for n in sorted(rates):
    for c in sorted({n,min(4096,n+1),min(4096,n+7),min(4096,n+131)}):
        for cur in {n,c+53}:
            size=min(c,cur)
            key=rng.integers(0,8191,size,dtype='<u4')<<19
            key|=rng.integers(0,1<<19,size,dtype='<u4')
            if size>1:
                key[:2]=np.uint32((8190<<19)|524287)
            bounds.append((c,cur,key))
bounds.extend(witness_rows.values())
rng.shuffle(bounds)
make('bounds',*map(list,zip(*bounds)),historical={'archivedTileCount':len(witness_rows),'archivedStockInputSha':case['sha256']})
focus={
    's4_hii_starforming_complex':'s4-hii',
    's4_concave_dust_filament':'s4-dust',
    's5_out_of_galactic_plane_pole':'s5-pole',
    's5_inside_arm_nebula_pillars':'s5-pillars',
}
for row in data['tests']:
    if row['id'] not in focus:
        continue
    arch=row['samples'][0]['countsAndCaps']
    source=(bench/'results'/arch['filename']).read_bytes()
    assert digest(source)==arch['sha256']
    n=row['tx']*row['ty']
    carrier=np.frombuffer(source,'<u4')[2*n:]
    caps=(carrier&8191).tolist(); kept=(carrier>>13).tolist()
    assert all(c==k for c,k in zip(caps,kept))
    # Exact archived lengths, manufactured legal native key payloads. Preserve
    # native fixed tile origin and hypothetical padding around every list.
    keys=[]
    for count in kept:
        slot=rng.integers(0,1<<19,count,dtype='<u4')
        depth=rng.integers(0,8191,count,dtype='<u4')
        keys.append((depth<<19)|slot)
    make(focus[row['id']],caps,kept,keys,historical={'id':row['id'],'archiveCapSha':arch['sha256'],
        'archiveCaps':arch['filename'],'keys':'manufactured fixed legal keys'})
print(json.dumps(fixture_meta,indent=2))
