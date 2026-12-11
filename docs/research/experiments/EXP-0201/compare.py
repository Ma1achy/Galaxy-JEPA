from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

source = Path(sys.argv[1])
root = Path(sys.argv[2])
protocol=json.loads((root/'protocol.json').read_text())
prior_scope={}
# Reuse the original decoder, exact clipped Gaussian math and native ray layout.
original=source/'analyse.py'
original_args=sys.argv
sys.argv=[str(original),str(source)]
try:
    exec(compile(original.read_text().split('outputs={}')[0],str(original),'exec'),prior_scope)
finally:
    sys.argv=original_args

obs=prior_scope['obs']; eye=prior_scope['eye']; v=prior_scope['v']
centres=prior_scope['centres']; to_local=prior_scope['to_local']; owners=prior_scope['owners']
orientation=prior_scope['orientation']; axes=prior_scope['axes']; native_slots=prior_scope['geom']
half=6*prior_scope['radius']+1.e-12
shape=prior_scope['shape']; abox=prior_scope['abox']; stats=prior_scope['stats']
pixel_dir=prior_scope['ray_pixel']; point_dir=prior_scope['point_dir']
pixel_start=prior_scope['pixel_near']; point_start=np.zeros(len(point_dir))
pixel_count=len(pixel_dir); point_count=len(point_dir)
assert len(centres)==41 and all(x['slot']==i for x,i in zip(owners,native_slots,strict=True))
def inverse(ray):
    return np.divide(1,ray,out=np.full_like(ray,np.inf),where=ray!=0)
extent=1/v[[15,15,20]]
_,pixel_end=abox(inverse(pixel_dir),pixel_dir,v[12:15]-extent,v[12:15]+extent)
point_end=prior_scope['point_dist']
width,height=int(obs[24]),int(obs[25])
py,px=np.mgrid[:height,:width]
# Use exact reconstructed native world endpoints for binning cull-offered source centres.
xy_pixel=np.c_[px.ravel()+.5,py.ravel()+.5]
xy_point=prior_scope['px']
assert np.max(np.abs(xy_point-prior_scope['proj'][prior_scope['ix'],:2]))<.02
forward=-obs[8:11]
orient=[
    ('world_aabb',lambda n: np.abs(n) @ half.T),
    ('covariance',lambda n: 6*np.linalg.norm(np.einsum('td,odk->tok',n,orientation)*axes,axis=2)+1.e-12)
]
rays={
    'points':(point_dir,point_start,point_end,xy_point),
    'diffuse_full':(pixel_dir,pixel_start,pixel_end,xy_pixel),
}
nowner=len(centres)
ids=np.arange(nowner)
bits=np.uint64(1)<<ids.astype(np.uint64)
packed={}
def bit_stats(x):
    return stats(np.unpackbits(x.view(np.uint8).reshape(-1,8),axis=1).sum(axis=1))

def all_scan(ray,lo,hi):
    flags=np.zeros(len(ray),dtype=np.uint64)
    tau=np.zeros(len(ray))
    for j in ids:
        passed,volume=shape(j,ray,lo,hi,6)
        flags[passed]|=bits[j]
        tau+=volume
    return flags,tau

reference={}
arch=np.load(source/'per-ray-q6.npz')
for name,(ray,lo,hi,xy) in rays.items():
    expected_f,expected_tau=all_scan(ray,lo,hi)
    published='point' if name=='points' else 'pixel_full_coarse_exit'
    np.testing.assert_allclose(expected_tau,arch[published+'_positive_finite_tau'],atol=2e-13,rtol=1e-14)
    expected_hits=np.unpackbits(expected_f.view(np.uint8).reshape(-1,8),axis=1).sum(axis=1)
    np.testing.assert_array_equal(expected_hits,arch[published+'_exact_ellipsoid_hits'])
    reference[name]=(expected_f,expected_tau)
    packed[name+'_q6_expected_owner_mask']=expected_f
    packed[name+'_q6_expected_tau_v']=expected_tau
    packed[name+'_ray_dir_lo']=np.c_[ray,lo].astype('<f4')
    packed[name+'_ray_end_xy0']=np.c_[hi,xy,np.zeros(len(ray))].astype('<f4')

prefix_union={}
for prefix in (.25,.5,1,2):
    f,t=all_scan(pixel_dir,pixel_start,np.minimum(pixel_end,prefix))
    assert np.all((f & ~reference['diffuse_full'][0])==0)
    prefix_union[str(prefix)]=bit_stats(f)

def btree(max_leaf):
    flat=[]; order=[]
    def append(group):
        bmin=(centres[group]-half[group]).min(axis=0)
        bmax=(centres[group]+half[group]).max(axis=0)
        index=len(flat)
        flat.append(None)
        if len(group)<=max_leaf:
            first=len(order)
            order.extend(group.tolist())
            flat[index]=(bmin,bmax,first,len(group),True)
            return index
        dim=np.argmax(np.ptp(centres[group],axis=0))
        sorted_group=group[np.argsort(centres[group,dim],kind='stable')]
        k=len(sorted_group)//2
        a=append(sorted_group[:k]); b=append(sorted_group[k:])
        flat[index]=(bmin,bmax,a,b,False)
        return index
    append(ids)
    return flat,np.asarray(order,dtype='<u4')

def bvh_cost(name,width):
    ray,lo,hi,_=rays[name]
    inv=inverse(ray)
    n=len(ray)
    nodes=np.zeros(n,dtype=np.int16)
    leaves=np.zeros(n,dtype=np.int16)
    tests=np.zeros(n,dtype=np.int16)
    candidates=np.zeros(n,dtype=np.int16)
    mask=np.zeros(n,dtype=np.uint64)
    result=np.zeros(n)
    tree,idxs=btree(width)
    def pass_box(i,a,b):
        l,h=abox(inv[i],ray[i],a,b)
        return i[np.maximum(l,lo[i])<=np.minimum(h,hi[i])]
    def visit(j,i):
        if not len(i):
            return
        low,up,p0,p1,leaf=tree[j]
        nodes[i]+=1
        i=pass_box(i,low,up)
        if not leaf:
            visit(p0,i);visit(p1,i)
            return
        leaves[i]+=1
        for item in idxs[p0:p0+p1]:
            tests[i]+=1
            k=pass_box(i,centres[item]-half[item],centres[item]+half[item])
            candidates[k]+=1
            m,t=shape(item,ray[k],lo[k],hi[k],6)
            mask[k[m]]|=bits[item]
            result[k]+=t
    visit(0,np.arange(n))
    exp, tau=reference[name]
    np.testing.assert_array_equal(mask,exp)
    np.testing.assert_allclose(result,tau,atol=2e-13,rtol=1e-14)
    packed[f'bvh{width}_node_lo']=np.nextafter(np.array([np.r_[l,np.float32(0)] for l,_,_,_,_ in tree],dtype='<f4'),np.float32(-np.inf))
    packed[f'bvh{width}_node_hi']=np.nextafter(np.array([np.r_[h,np.float32(0)] for _,h,_,_,_ in tree],dtype='<f4'),np.float32(np.inf))
    packed[f'bvh{width}_node_meta']=np.array([[p0,p1,int(leaf),0] for _,_,p0,p1,leaf in tree],dtype='<u4')
    packed[f'bvh{width}_owner_ids']=idxs
    work=dict(node_tests=nodes,leaf_visits=leaves,owner_box_tests=tests,ellipsoid_tests=candidates)
    return {'nodes':len(tree),'leaves':sum(n[-1] for n in tree),
            'bytes_padded_48_byte_nodes_4_byte_owner_ids':len(tree)*48+4*len(idxs),
            'work':{k:stats(z) for k,z in work.items()}},work

result_bvh={}
node_cost={}
for n in protocol['bvh_leaf_sizes']:
    report,work={},{}
    for name in rays:
        report[name],work[name]=bvh_cost(name,n)
    result_bvh[str(n)]=report
    node_cost[n]=work

def tiles(n,extent_fn):
    nx=(width+n-1)//n
    ny=(height+n-1)//n
    ty,tx=np.mgrid[:ny,:nx]
    f=obs[49]
    x0=(tx.ravel()*n-obs[3])/f
    x1=(np.minimum(width,tx.ravel()*n+n)-obs[3])/f
    y0=(ty.ravel()*n-obs[7])/f
    y1=(np.minimum(height,ty.ravel()*n+n)-obs[7])/f
    normals=(
        obs[0:3]-x0[:,None]*forward, -obs[0:3]+x1[:,None]*forward,
        obs[4:7]-y0[:,None]*forward, -obs[4:7]+y1[:,None]*forward,
        np.broadcast_to(forward,(len(x0),3)),
    )
    keep=np.ones((nx*ny,len(ids)),dtype=bool)
    for normal in normals:
        hi=normal @ (centres-eye).T+extent_fn(normal)
        keep &= hi>=-1.e-9
    return keep,nx,ny

def tile_query(keep,n,nx,keys,name,variant):
    ray,lo,hi,xy=rays[name]
    inv=inverse(ray)
    valid=((xy>=0)&(xy<[width,height])).all(axis=1)
    cand_idx=np.full(len(ray),-1,dtype=int)
    cand_idx[valid]=((xy[valid,0]//n).astype(int)+nx*(xy[valid,1]//n).astype(int))
    rows=keep[np.maximum(cand_idx,0)].copy()
    rows[~valid]=False
    m_expected,t_expected=reference[name]
    m=np.zeros(len(ray),dtype=np.uint64); t=np.zeros(len(ray))
    candidate_tests=rows.sum(axis=1)
    box_hit=np.zeros(len(ray),dtype=np.int16)
    for j in ids:
        ii=np.flatnonzero(rows[:,j])
        left,right=abox(inv[ii],ray[ii],centres[j]-half[j],centres[j]+half[j])
        ii=ii[np.maximum(left,lo[ii])<=np.minimum(right,hi[ii])]
        box_hit[ii]+=1
        passed,amt=shape(j,ray[ii],lo[ii],hi[ii],6)
        m[ii[passed]]|=bits[j]
        t[ii]+=amt
    # Off-view point offer centres route to the reference/checked BVH path.
    np.testing.assert_array_equal(m[valid],m_expected[valid])
    np.testing.assert_allclose(t[valid],t_expected[valid],atol=2e-13,rtol=1e-14)
    fallback=node_cost[4][name]
    effective_owner_tests=candidate_tests+np.where(valid,0,fallback['owner_box_tests'])
    effective_ellipsoid_tests=box_hit+np.where(valid,0,fallback['ellipsoid_tests'])
    packed[f'{name}_tile{n}_ids']=np.where(valid,cand_idx,0xffffffff).astype('<u4')
    capacities={}
    for lanes in protocol['fixed_lane_widths']:
        in_tensor=valid&(candidate_tests<=lanes)
        overflow=valid&~in_tensor
        # All candidates fit in a padded tile or are available via the complete CSR fallback.
        # Compare identity masks including the off-viewport BVH policy.
        mixed_m=np.where(in_tensor|overflow,m,m_expected)
        np.testing.assert_array_equal(mixed_m,m_expected)
        capacities[str(lanes)]=dict(
            fixed_in_view_rays=int(in_tensor.sum()),
            overflow_csr_rays=int(overflow.sum()),
            full_inactive_lane_slots=int((lanes-candidate_tests[in_tensor]).sum()),
            fixed_lane_tests_with_csr_overflow=int(in_tensor.sum()*lanes+candidate_tests[overflow].sum()),
            bvh_overflow_node_tests=int(fallback['node_tests'][~in_tensor].sum()),
            bvh_overflow_owner_box_tests=int(fallback['owner_box_tests'][~in_tensor].sum()),
            owner_box_tests_with_bvh_overflow=int(candidate_tests[in_tensor].sum()+fallback['owner_box_tests'][~in_tensor].sum()),
        )
    return dict(in_view_rays=int(valid.sum()),off_view_bvh_rays=int((~valid).sum()),
                owner_box_tests=stats(effective_owner_tests),
                ellipsoid_tests=stats(effective_ellipsoid_tests),
                off_view_bvh_node_tests=int(fallback['node_tests'][~valid].sum()),
                tested_fixed_lanes=capacities)

rows={}
for n in protocol['tile_pixels']:
    rows[str(n)]={}
    for kind,extent_fn in orient:
        selection,nx,ny=tiles(n,extent_fn)
        counts=selection.sum(axis=1)
        list_ids=np.where(selection)[1].astype('<u4')
        offsets=np.r_[0,np.cumsum(counts)].astype('<u4')
        key=f'{kind}_tile{n}'
        packed[key+'_offsets']=offsets
        packed[key+'_owner_ids']=list_ids
        caps={}
        for lanes in protocol['fixed_lane_widths']:
            L=np.full((len(counts),lanes),0xffffffff,dtype='<u4')
            overflow=counts>lanes
            for i in np.flatnonzero(~overflow):
                logical=list_ids[offsets[i]:offsets[i+1]]
                L[i,:len(logical)]=logical
            # Decode the actual tensor layout with the CSR overflow marker.
            for i in range(len(counts)):
                loaded=(list_ids[offsets[i]:offsets[i+1]] if overflow[i]
                        else L[i,L[i]!=0xffffffff])
                np.testing.assert_array_equal(loaded,np.flatnonzero(selection[i]))
            packed[key+f'_fixed{lanes}']=L
            caps[str(lanes)]=dict(overfull_tiles=int(overflow.sum()),
                                  padded_tables_bytes=L.nbytes+4*len(counts),
                                  csr_overflow_incremental_bytes=offsets.nbytes+
                                      int(counts[overflow].sum())*4)
        packed[key+'_counts_for_overflow']=counts.astype('<u4')
        result={name:tile_query(selection,n,nx,key,name,kind) for name in rays}
        rows[str(n)][kind]=dict(tile_grid=[nx,ny],count=stats(counts),
                                csr_bytes_u32=offsets.nbytes+list_ids.nbytes,
                                fixed_sizes=caps,ray_work=result)

packed['owner_center_tau']=np.c_[centres,prior_scope['tau']].astype('<f4')
packed['owner_aabb_min']=np.c_[np.nextafter((centres-half).astype('<f4'),np.float32(-np.inf)),np.zeros(nowner,dtype='<f4')]
packed['owner_aabb_max']=np.c_[np.nextafter((centres+half).astype('<f4'),np.float32(np.inf)),np.zeros(nowner,dtype='<f4')]
packed['owner_native_slot']=native_slots.astype('<u4')
packed['owner_eye_local_peak']=np.c_[prior_scope['o_local'],prior_scope['peak']].astype('<f4')
for d in range(3):
    packed[f'owner_world_to_local_row{d}']=np.c_[to_local[:,d,:],np.zeros(nowner)].astype('<f4')
np.savez_compressed(root/'timing-inputs.npz',**packed)
report={
    'experiment':'EXP-0201',
    'parent_0195_exact_data_hash':sha256((source/'analysis.json').read_bytes()).hexdigest(),
    'native_owner_count':nowner,
    'owner_index_mapping':owners,
    'ray_counts':{k:len(v[0]) for k,v in rays.items()},
    'exact_q6_hit_counts':{k:bit_stats(f) for k,(f,t) in reference.items()},
    'full_diffuse_owner_union_accepts_prefixes':prefix_union,
    'tile_results':rows,
    'bvh_results':result_bvh,
    'raw_fixture_layout':{k:{'dtype':str(v.dtype),'shape':v.shape} for k,v in packed.items()},
}
print(json.dumps(report,indent=2,allow_nan=False))
