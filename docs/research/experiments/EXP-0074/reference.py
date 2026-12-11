"""Pressure-only exact tile selection, including stock ranks and class budgets."""
from dataclasses import dataclass

import numpy as np

SLOT_MASK=(1<<19)-1
RANK_MASK=65535
SINGLE_MAX=1024
PAIR_SENTINEL=0xffffffff


@dataclass(frozen=True)
class Primitive:
    slot:int
    sample:int
    rank:int
    depth:int
    # The stock tag 2 can be a point crossing multiple tiles, so the
    # physical single-tile compensation bit is recorded independently.
    tag:int
    bounds:tuple[int,int,int,int]
    rho_q:int|None=None

    @property
    def is_single_tile(self):
        x0,y0,x1,y1=self.bounds
        return x0==x1 and y0==y1


def rank16(ids):
    h=(np.asarray(ids,dtype=np.uint64)*747796405+2891336453)&0xffffffff
    h=((h>>((h>>28)+4))^h)*277803737&0xffffffff
    return ((h^(h>>22))&RANK_MASK).astype(np.uint32)


def budgets(cap,multi,single):
    reserve=min(single,SINGLE_MAX,cap>>1)
    m=min(multi,cap-reserve)
    return m,min(single,cap-m,SINGLE_MAX)


def row_span(p,ty,tiles_x):
    """CPU shape of conic_row_tile_span_i32 for the renderer's float32 helpers."""
    left,top,right,bottom=p.bounds
    lo,hi=max(left,0),min(right,tiles_x-1)
    if lo>hi or p.rho_q is None or right-left<4 or bottom-top<4:
        return lo,hi
    f=np.float32
    rho=f(np.clip((f(p.rho_q)-f(2048))/f(2048),f(-.992),f(.992)))
    cy=f(.5)*f(top+bottom+1)
    ey=max(f(.5)*f(bottom-top+1),f(.5))
    cx=f(.5)*f(left+right+1)
    ex=max(f(.5)*f(right-left+1),f(.5))
    ylo=f(np.clip((f(ty)-f(.42)-cy)/ey,f(-1),f(1)))
    yhi=f(np.clip((f(ty+1)+f(.42)-cy)/ey,f(-1),f(1)))
    om=max(f(1)-rho*rho,f(0))
    y_on_left=f(np.clip(-rho,ylo,yhi))
    y_on_right=f(np.clip(rho,ylo,yhi))
    xlo=rho*y_on_left-np.sqrt(max(om*(f(1)-y_on_left*y_on_left),f(0)))
    xhi=rho*y_on_right+np.sqrt(max(om*(f(1)-y_on_right*y_on_right),f(0)))
    a=int(np.floor(cx+xlo*ex-f(.85)))
    b=int(np.floor(cx+xhi*ex+f(.85)))
    return max(a,lo),min(max(b,a),hi)


def recorded_reach(p,tiles_x,tiles_y):
    """Forward scatter's tile traversal, in stored bounds order."""
    if p.tag==0:
        return
    _,top,_,bottom=p.bounds
    for y in range(max(top,0),min(bottom,tiles_y-1)+1):
        lo,hi=row_span(p,y,tiles_x)
        for x in range(lo,hi+1):
            yield y*tiles_x+x


def replay_contains(p,target,tiles_x,tiles_y):
    """Inverse candidate test in a pressure workgroup."""
    y,x=divmod(target,tiles_x)
    _,top,_,bottom=p.bounds
    if p.tag==0 or not (0<=y<tiles_y and top<=y<=bottom):
        return False
    lo,hi=row_span(p,y,tiles_x)
    return lo<=x<=hi


def eligible(ranks,counts,keeps):
    ranks=np.asarray(ranks,dtype=np.uint64)
    total=np.asarray(counts,dtype=np.uint64)
    keep=np.asarray(keeps,dtype=np.uint64)
    safe_count=np.minimum(total,np.uint64(RANK_MASK))
    safe_keep=np.minimum(keep,safe_count)
    return (total<=keep)|((safe_keep>0)&(ranks*safe_count<safe_keep*65536))


def packed(depth,slot):
    return (np.minimum(np.asarray(depth,dtype=np.uint32),8190)<<19)|np.asarray(slot,dtype=np.uint32)


def quota(cap,wants,eligible_counts):
    """Stay at the stock single quota unless exact filling takes a transfer."""
    m,s=map(int,eligible_counts)
    assert m+s>=cap
    low,high=max(0,cap-m),min(cap,s)
    ks=min(max(int(wants[1]),low),high)
    return cap-ks,ks


def primary(pool):
    """Columns: slot, sample id, rank16, depth13, original pool index."""
    return np.lexsort((pool[:,0],pool[:,1],pool[:,2]))


def key_bytes(pool):
    slot,sample,rank=pool[:,:3].T
    order=[
        (rank,8),(rank,0),(sample,24),(sample,16),(sample,8),(sample,0),
        (slot,16),(slot,8),(slot,0),
    ]
    return np.column_stack([(field>>shift)&255 for field,shift in order]).astype(np.uint8)


def stable_radix(pool,quota_count):
    """Most-significant-byte exact prefix with early whole-bucket closure."""
    if quota_count==0 or quota_count==len(pool):
        return pool[:quota_count],0
    keys=key_bytes(pool)
    width=keys.shape[1]
    remaining=np.ones(len(pool),dtype=bool)
    prefix=[]
    assert 0<quota_count<len(pool)
    original=quota_count
    for digit in range(width):
        values=keys[:,digit]
        histogram=np.bincount(values[remaining],minlength=256)
        cumulative=np.cumsum(histogram)
        found=int(np.searchsorted(cumulative,quota_count,side='left'))
        prior=int(cumulative[found-1]) if found else 0
        quota_count-=prior
        prefix.append(found)
        assert 0<quota_count<=histogram[found]
        if quota_count==histogram[found]:
            cutoff=prefix+[255]*(width-digit-1)
            break
        remaining &= values==found
    else:
        raise AssertionError('Final tie contains duplicate physical slot')

    accepted=np.zeros(len(pool),dtype=bool)
    equal=np.ones(len(pool),dtype=bool)
    for digit,threshold in enumerate(cutoff):
        accepted|=equal&(keys[:,digit]<threshold)
        equal&=keys[:,digit]==threshold
    selected=pool[accepted|equal]
    assert len(selected)==original
    return selected,len(prefix)


def simulate_tile_records(pool,cap,permutation):
    """One recorded tile in stock order, followed by overflow-only repair."""
    pool=np.asarray(pool,dtype=np.uint32).reshape(-1,5)
    assert len(permutation)==len(pool)
    counts=np.bincount(pool[:,4],minlength=2)
    limits=budgets(cap,*map(int,counts))
    allowed=eligible(pool[:,2],counts[pool[:,4]],np.asarray(limits)[pool[:,4]]) if cap else np.zeros(len(pool),dtype=bool)
    ordered=pool[permutation]
    stock_rows=ordered[allowed[permutation]][:cap]
    stock_words=packed(stock_rows[:,3],stock_rows[:,0])
    cursor=int(allowed.sum())
    if cursor<=cap:
        # Preserve bytes and arrival order, including unused slots and intentional underfill.
        return {'packed':stock_words,'stock':stock_words,'cursor':cursor,'cap':cap,
                'winner_slots':stock_rows[:,0],'quota':None,'hist_depths':(0,0),'budget':limits}
    eligible_rows=pool[allowed]
    groups=[eligible_rows[eligible_rows[:,4]==i] for i in range(2)]
    fit=quota(cap,limits,[len(p) for p in groups])
    choices=[]; depth=[]
    for subset,n in zip(groups,fit):
        actual,digits=stable_radix(subset,n)
        expected=subset[primary(subset)[:n]]
        assert set(actual[:,0].tolist())==set(expected[:,0].tolist())
        choices.append(actual)
        depth.append(digits)
    repaired=np.concatenate(choices)
    out=np.sort(packed(repaired[:,3],repaired[:,0]))
    assert len(out)==cap and len(np.unique(out))==cap
    assert not (out==PAIR_SENTINEL).any()
    return {'packed':out,'stock':stock_words,'cursor':cursor,'cap':cap,
            'winner_slots':np.sort(repaired[:,0]),'quota':fit,'hist_depths':depth,'budget':limits}


def check_replay(primitives,width,height):
    """Forward and inverse geometry equivalence on stock packed bounds."""
    expected={i:[] for i in range(width*height)}
    for p in primitives:
        for i in recorded_reach(p,width,height):
            expected[i].append(p.slot)
    for tile,idem in expected.items():
        got=[p.slot for p in primitives if replay_contains(p,tile,width,height)]
        assert got==idem
    return expected
