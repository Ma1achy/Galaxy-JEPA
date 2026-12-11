"""Independent scalar arithmetic for pinned RGBA8 texel probes."""
import itertools
import math

MASK=0xffffffff


def noise(q,period,salt):
    ip=tuple(math.floor(z) for z in q)
    s=[(x-i)**2*(3-2*(x-i)) for x,i in zip(q,ip)]
    total=0.
    for dx,dy,dz in itertools.product((0,1),repeat=3):
        ids=[(j+k)%period for j,k in zip(ip,(dx,dy,dz))]
        h=(sum(v*m for v,m in zip(ids,(374761393,668265263,2246822519)))+salt*3266489917)&MASK
        for bit,scale in ((15,2246822519),(13,3266489917)):
            h=((h^(h>>bit))*scale)&MASK
        h=(h^(h>>16))>>8
        weight=math.prod(w if i else 1-w for i,w in zip((dx,dy,dz),s))
        total+=weight*h/(1<<24)
    return total


def curl(p,period,key):
    salts=[key^s for s in (0x9e3779b9,0x85ebca6b,0xc2b2ae35)]
    centre=[v*period for v in p]
    def d(i,j):
        at=centre[:]; low=centre[:]
        at[j]+=.2; low[j]-=.2
        return (noise(at,period,salts[i])-noise(low,period,salts[i]))/.4
    return tuple(d(a,b)-d(c,e) for a,b,c,e in ((2,1,1,2),(0,2,2,0),(1,0,0,1)))


def density_texel(u):
    p=tuple((i+0.5)/128 for i in u)
    cm=tuple(.42*x for x in curl(p,4,0x13579bdf))
    cf=tuple(.34*x for x in curl(p,8,0x2468ace0))
    def warp(m,c,s,k):
        return noise(tuple(a*m+b*s for a,b in zip(p,c)),m,k)
    def ridge(v):
        return 1-abs(2*v-1)
    def rgb(start,wiggle,stretches,salts):
        inputs=[warp(start<<j,wiggle,s,k) for j,(s,k) in enumerate(zip(stretches,salts))]
        layers=[(ridge(x)-.768)*6.85 for x in inputs]
        return .5+.16*(layers[0]+.56*layers[1]+.31*layers[2])*.84
    r=rgb(4,cm,(1,1.75,2.60),(0x9e3779b9,0x517cc1b7,0x27d4eb2d))
    g=rgb(8,cf,(1,1.70,2.40),(0x85ebca6b,0xc2b2ae35,0x165667b1))
    bm=(.54*ridge(warp(4,cm,.65,0x3c6ef372))+.30*ridge(warp(8,cf,.85,0xa54ff53a))
        +.16*ridge(warp(16,cf,1.35,0x5be0cd19)))
    a=.5+1.45*sum(w*(noise(tuple(v*period for v in p),period,k)-.5)
                for w,period,k in zip((.58,.28,.14),(4,8,16),(0x6a09e667,0xbb67ae85,0x1f83d9ab)))
    return [round(255*min(1.,max(0.,v))) for v in (r,g,(bm-.38)*1.75,a)]
