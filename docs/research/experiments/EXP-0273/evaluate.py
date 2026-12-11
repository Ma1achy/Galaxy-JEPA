"""Instantaneous legacy coarse tail force and exact reciprocal comparator."""
import itertools
import json
from pathlib import Path

import numpy as np


def inherited(x, m, hosts, rd, gid):
    base = hosts.mean(axis=0)
    cells = np.floor((x - base + 9.0) * (28 / 18)).astype(int)
    mm = np.zeros((28, 28, 28), dtype=np.float32)
    xm = np.zeros((*mm.shape, 3), dtype=np.float32)
    for i, (ix, iy, iz) in enumerate(cells):
        if min(ix, iy, iz) >= 0 and max(ix, iy, iz) < 28:
            mm[ix, iy, iz] += m[i]
            xm[ix, iy, iz] += m[i] * x[i]
    outer = np.linalg.norm(x - hosts[gid], axis=1) > 1.35 * rd[gid]
    a = np.zeros_like(x)
    delta = list(itertools.product((-1, 0, 1), repeat=3))
    for i in np.flatnonzero(outer):
        ijk = cells[i]
        if ijk.min() < 1 or ijk.max() > 26:
            continue
        for dz,dy,dx in delta:
            idx=tuple(ijk + [dx,dy,dz])
            mass = float(mm[idx])
            if mass > 2.5 * m[i]:
                dr = xm[idx].astype(float) / mass - x[i]
                r2 = dr @ dr + 0.025
                a[i] += (0.0042 * mass / (r2 * np.sqrt(r2))) * dr
    return a, outer


def reciprocal(x, m):
    dr = x[None,:,:] - x[:,None,:]
    r2 = np.sum(dr * dr, axis=-1)
    u = np.clip((np.sqrt(r2) - 0.85)/0.45,0,1)
    taper = 1-u*u*(3-2*u)
    coeff = 0.0042 * taper / (r2 + 0.025)**1.5
    return np.einsum("ij,j,ijx->ix",coeff,m,dr)


def fraction(v):
    denom = np.linalg.norm(v, axis=1).sum()
    return float(np.linalg.norm(v.sum(axis=0))/denom) if denom else 0.0


def measure(x,m,a):
    f=a*m[:,None]
    cen=m@x/m.sum()
    return {"force_sum_fraction": fraction(f), "torque_sum_fraction": fraction(np.cross(x-cen,f)),
            "net_com_accel":float(np.linalg.norm(f.sum(axis=0))/m.sum()),
            "accelerated_tracers":int(np.count_nonzero(np.linalg.norm(a,axis=1)))}


if __name__=="__main__":
    d=json.loads(Path(__file__).with_name("states.json").read_text())
    rt=np.array([[.36,-.8,.48],[.48,.60,.64],[-.80,0,.60]])
    assert np.max(np.abs(rt@rt.T-np.eye(3)))<1e-14
    for s in d:
        hosts=np.asarray(s.pop("cores")).reshape(2,3)
        x=np.asarray(s.pop("positions")).reshape(-1,3)
        gids=np.asarray(s.pop("galaxyIDs"))
        rd=np.asarray(s.pop("rds"))
        m=np.where(gids==0,1.0,s["q"])
        a,outer = inherited(x,m,hosts,rd,gids)
        ar,outer_r = inherited(x@rt,m,hosts@rt,rd,gids)
        b=reciprocal(x,m)
        br=reciprocal(x@rt,m)
        assert np.array_equal(outer,outer_r)
        s["tracers"]=len(x)
        s["legacy_outer_tracers"]=int(outer.sum())
        s["legacy"] = measure(x,m,a)
        s["rotated_legacy"] = measure(x@rt,m,ar)
        s["reciprocal"] = measure(x,m,b)
        delta=float(np.max(np.abs(br-b@rt)))
        assert delta<1e-12
        assert s["reciprocal"]["force_sum_fraction"]<1e-12
        assert s["reciprocal"]["torque_sum_fraction"]<1e-12
        s["rotation_reciprocal_max_abs"]=delta
    print(json.dumps({"experiment":"EXP-0273","rows":d},indent=2))
