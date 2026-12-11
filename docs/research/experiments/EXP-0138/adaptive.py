"""Conservative block coarsening of the EXP-0132 finite-volume field."""
from hashlib import sha256
import argparse
import json
from pathlib import Path

import numpy as np

from finite_volume import (DIRECTIONS, RAD, SCENES, bake_brick, line_metrics, map_metrics,
                           map_project, trace, volume_reference, verify_trace)
from quadrature import source_witnesses
from ray_reference import evaluate_gl, gauss_setup, ray_origins

ROOT=Path(__file__).resolve().parent
WIDTHS=(8,4,2)
ARMS=(("zero_only",0.0,0.0),("budget_001_local_08",0.001,0.08),
      ("budget_005_local_15",0.005,0.15),("budget_020_local_25",0.02,0.25),
      ("budget_050_local_30",0.05,0.30))


def grouped(d,w):
    n=len(d)//w
    return d.reshape(n,w,n,w,n,w,*d.shape[3:])


def expand(bits,w):
    return np.repeat(np.repeat(np.repeat(bits,w,axis=0),w,axis=1),w,axis=2)


def build_coarse_tables(grid,gain):
    dv=(2*RAD/len(grid))**3
    norm=grid.astype(np.float64)*gain
    norms={}
    for w in WIDTHS:
        g=grouped(norm,w)
        average=g.mean(axis=(1,3,5))
        mass=average*(w**3*dv)
        exact_error=np.abs(g-average[:,None,:,None,:,None,:]).sum(axis=(1,3,5))*dv
        q=np.divide(exact_error,mass,out=np.zeros_like(exact_error),where=mass>0)
        stored=(average/gain).astype(np.float16)
        quantized=stored.astype(np.float64)*gain
        direct=np.abs(g-quantized[:,None,:,None,:,None,:]).sum(axis=(1,3,5))*dv
        renorm_bound=np.abs(quantized-average)*(w**3*dv)
        norms[w]=(mass,direct+renorm_bound,q,stored)
    return norms


def adaptive_bake(grid,gain,tables,budget,local):
    n=len(grid)
    width=np.ones((n,n,n),dtype=np.uint8)
    output=grid.copy()
    charged=np.zeros(2)
    chosen={}
    for w in WIDTHS:
        mass,error,relative,mean=tables[w]
        available=(grouped(width,w).max(axis=(1,3,5))==1)
        eligible=available&(relative.max(axis=-1)<=local)
        select=np.zeros(eligible.shape,dtype=bool)
        candidates=np.flatnonzero(eligible)
        values=error.reshape(-1,2)[candidates]
        priority=np.argsort(values.max(axis=1),kind="stable")
        candidates=candidates[priority]
        values=values[priority]
        cumulative=values.cumsum(axis=0)+charged
        if len(candidates):
            take=np.all(cumulative<=budget+1e-15,axis=1)
            if take.any():
                select.ravel()[candidates[take]]=True
                charged=cumulative[take][-1]
        cells=expand(select,w)
        width[cells]=w
        output[cells]=expand(mean,w)[cells]
        chosen[str(w)]={"selected":int(select.sum()),
                        "selected_nonempty":int((select&(mass>0).any(axis=-1)).sum())}
    dv=(2*RAD/n)**3
    gain_after=1/(output.sum(axis=(0,1,2),dtype=np.float64)*dv)
    actual=np.empty(2)
    for b in range(2):
        actual[b]=np.abs(output[...,b].astype(float)*gain_after[b]-grid[...,b].astype(float)*gain[b]).sum()*dv
    closure=(output.sum(axis=(0,1,2),dtype=np.float64)*dv)*gain_after
    np.testing.assert_allclose(closure,1,atol=3e-16,rtol=0)
    assert np.all(actual<=charged+2e-14)
    assert np.all(actual<=budget+2e-14)
    return output,width,gain_after,{"allocated_error_budget":budget,"local_relative_l1_cap":local,
                                    "charged_band_integral_l1_upper_bound_including_f16_and_renorm":charged.tolist(),
                                    "actual_band_integral_l1_after_f16":actual.tolist(),
                                    "intrinsic_closure":closure.tolist(),"merges":chosen}


def measured_layout(grid,width):
    """Size a top-pointer table, 12-byte mixed nodes, and RG16F positive leaves."""
    fine=np.any(grid>0,axis=-1)
    leaf={}
    inner={}
    n=len(grid)
    for w in (*WIDTHS,1):
        codes=width[::w,::w,::w]
        nonempty=grouped(fine,w).any(axis=(1,3,5))
        leaf[str(w)]=int(((codes==w)&nonempty).sum())
        if w>1:
            inner[str(w)]=int(((codes<w)&nonempty).sum())
    pointer_bytes=(n//max(WIDTHS))**3*4
    estimate=pointer_bytes+sum(leaf.values())*4+sum(inner.values())*12
    return {"top_pointer_bytes":pointer_bytes,"nonzero_leaves":leaf,"nonempty_internal_nodes":inner,
            "encoded_bytes":estimate,"leaf_two_channel_bytes":4,"internal_node_bytes":12}


def trace_leaves(grid,width,gain,origins,direction):
    """Traverse actual hierarchical leaf bounds. Query coarse cells once per ray."""
    n=len(grid)
    cell=2*RAD/n
    d=np.asarray(direction)
    nonzero=np.abs(d)>1e-14
    direction_pos=(d>0).astype(int)
    u=origins[:,nonzero]
    t_left=(-RAD-u)/d[None,nonzero]
    t_right=(RAD-u)/d[None,nonzero]
    t=np.minimum(t_left,t_right).max(axis=1)
    end=np.maximum(t_left,t_right).min(axis=1)
    valid=(np.abs(origins[:,~nonzero])<=RAD).all(axis=1)
    active=np.flatnonzero(valid&(end>t))
    out=np.zeros((len(origins),2))
    crosses=np.zeros(len(origins),dtype=np.int32)
    loads=np.zeros(len(origins),dtype=np.int32)
    while len(active):
        now=t[active]
        inside=now+128*np.finfo(float).eps*np.maximum(1,np.abs(now))
        p=origins[active]+inside[:,None]*d
        ix=np.clip(np.floor((p+RAD)/cell).astype(int),0,n-1)
        xyz=tuple(ix.T)
        span=width[xyz][:,None]
        face=(ix//span+direction_pos)*span*cell-RAD
        upper=((face[:,nonzero]-origins[active][:,nonzero])/d[nonzero]).min(axis=1)
        next_t=np.minimum(end[active],upper)
        length=next_t-now
        assert np.all(length>0),(float(length.min()),float(length.max()))
        val=grid[xyz].astype(np.float64)
        out[active]+=length[:,None]*val
        crosses[active]+=1
        loads[active]+=np.any(val>0,axis=1)
        t[active]=next_t
        active=active[next_t<end[active]]
    assert np.max(crosses,initial=0)<=3*n+3
    return out*gain,crosses,loads


def validate_traversal(grid,width,gain,origins,direction):
    adaptive,n,loads=trace_leaves(grid,width,gain,origins,direction)
    fine,dense,_=trace(grid,gain,origins,direction)
    np.testing.assert_allclose(adaptive,fine,atol=3e-13,rtol=0)
    assert np.all(n<=dense)
    return adaptive,n,loads,float(np.max(np.abs(adaptive-fine)))


def run(table,quick):
    verify_trace()
    prior=json.loads((ROOT/"exp0132-reference.json").read_text())
    case_rows=[]
    plots={}
    views=DIRECTIONS[:2] if quick else DIRECTIONS
    nodes=1024 if quick else 8192
    setup=gauss_setup(nodes,True)
    for seed,scale in SCENES[:1] if quick else SCENES:
        origin=next(x for x in source_witnesses() if x["galaxy_seed"]==seed)
        phase=origin["phase_xyz"]
        truth_mass,maps,split_error=volume_reference(table,phase,scale,17 if quick else 21,32)
        ref_case=next(x for x in prior["cases"] if x["source_seed"]==seed)["formats"]["128_s8"]
        rez=32 if quick else 128
        grid,gain,volmeta=bake_brick(table,phase,scale,rez,2)
        layer=build_coarse_tables(grid,gain)
        control=[]
        pencils=[]
        for j,d in enumerate(views):
            origins,zmax,local_d=ray_origins(5 if quick else 6,d)
            r,*_=evaluate_gl(table,phase,scale,origins,local_d,zmax,nodes,prepared=setup)
            ref_r=r/truth_mass
            measured,n,_,_=validate_traversal(grid,np.ones(grid.shape[:3],dtype=np.uint8),gain,origins,local_d)
            baseline_map=map_project(grid,gain,d,32,2 if quick else 8)
            a,b=map_metrics(baseline_map,maps[j]),line_metrics(measured,ref_r)
            if not quick:
                for metric in a:
                    np.testing.assert_allclose(a[metric],ref_case["views"][j]["candidate_map"][metric],atol=1e-12,rtol=0)
                for metric in b:
                    np.testing.assert_allclose(b[metric],ref_case["views"][j]["candidate_ray"][metric],atol=1e-12,rtol=0)
            control.append({"map":a,"ray":b,"mean_fine_cells_crossed":float(n.mean())})
            pencils.append((origins,local_d,ref_r,measured,baseline_map))
            if seed==628 and j==0:
                plots['reference']=maps[j]
                plots['fine']=baseline_map
        experiments={}
        for name,budget,local in ARMS:
            baked,width,gain2,detail=adaptive_bake(grid,gain,layer,budget,local)
            layout=measured_layout(baked,width)
            results=[]
            for j,d in enumerate(views):
                o,local_d,r,base,base_map=pencils[j]
                got,n,loads,delta=validate_traversal(baked,width,gain2,o,local_d)
                if budget==0.0:
                    np.testing.assert_array_equal(baked,grid)
                    np.testing.assert_allclose(got,base,rtol=0,atol=3e-13)
                    observed=base_map
                    convergence=None
                else:
                    coarse=map_project(baked,gain2,d,32,2 if quick else 4)
                    observed=map_project(baked,gain2,d,32,2 if quick else 8)
                    convergence=map_metrics(coarse,observed)
                results.append({"direction":d,"map":map_metrics(observed,maps[j]),"ray":line_metrics(got,r),
                                "map_vs_finest":map_metrics(observed,base_map),"ray_vs_finest":line_metrics(got,base),
                                "subpixel":convergence,"trace_dense_expansion_max_error":delta,
                                "mean_actual_leaf_visits":float(n.mean()),"p95_actual_leaf_visits":float(np.percentile(n,95)),
                                "mean_nonzero_payload_loads":float(loads.mean())})
                if seed==628 and j==0:
                    plots[name]=observed
            experiments[name]={"coarsening":detail,"layout":layout,"views":results}
        case_rows.append({"seed":seed,"slot":origin["slot"],"fixed_profile_scale":scale,
                          "original_0132_sparse_layout":volmeta,"original_0132_exact_replay":not quick,
                          "reference_map_split":split_error,"finest":control,"adaptive":experiments})
    np.savez_compressed(ROOT/("quick-maps.npz" if quick else "maps.npz"),**plots)
    return {"source_head":(ROOT/"source-head.txt").read_text().strip(),"cpu_texture_sha256":sha256(table.tobytes()).hexdigest(),
            "quick":quick,"cases":case_rows}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick",action="store_true")
    args=parser.parse_args()
    table=np.load(ROOT/"turbulence.npy",mmap_mode='r')
    print(json.dumps(run(table,args.quick),indent=2,allow_nan=False))


if __name__=="__main__":
    main()
