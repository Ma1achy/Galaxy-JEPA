from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

root=Path(sys.argv[1])
npz=np.load(root/'timing-inputs.npz')
selected=[
    'owner_center_tau','owner_aabb_min','owner_aabb_max','owner_native_slot','owner_eye_local_peak',
    *[f'owner_world_to_local_row{d}' for d in range(3)],
    *[f'bvh4_{tail}' for tail in ('node_lo','node_hi','node_meta','owner_ids')],
    *[f'covariance_tile16_{tail}' for tail in ('offsets','owner_ids','counts_for_overflow','fixed16','fixed24','fixed32')],
]
for name in ('points','diffuse_full'):
    selected.extend(f'{name}_{k}' for k in (
        'q6_expected_owner_mask','q6_expected_tau_v','ray_dir_lo','ray_end_xy0','tile16_ids'))
manifest={}
file=root/'timing-inputs.bin'
with file.open('wb') as stream:
    for name in selected:
        v=npz[name]
        offset=stream.tell()
        padding=(-offset)%256
        stream.write(bytes(padding))
        raw=np.ascontiguousarray(v).tobytes()
        where=stream.tell()
        stream.write(raw)
        manifest[name]=dict(offset=where,bytes=len(raw),shape=v.shape,dtype=v.dtype.str,
                            sha256=sha256(raw).hexdigest())
    total=stream.tell()
with file.open('rb') as f:
    for value in manifest.values():
        f.seek(value['offset'])
        assert sha256(f.read(value['bytes'])).hexdigest()==value['sha256']
# Explicit f32-native dot order and input conversion sensitivity. This is not a GPU round-off prediction.
check={}
for name in ('points','diffuse_full'):
    low=npz[name+'_ray_dir_lo']
    upper=npz[name+'_ray_end_xy0'][:,0]
    expected=npz[name+'_q6_expected_owner_mask']
    gpu_candidate=np.zeros(len(low),dtype=np.uint64)
    closest=np.full(len(low),np.inf,dtype=np.float32)
    mat=np.stack([npz[f'owner_world_to_local_row{j}'][:,:3] for j in range(3)],axis=1)
    origin=npz['owner_eye_local_peak'][:,:3]
    for i in range(len(mat)):
        d=low[:,:3]@mat[i]
        sq=np.sum(d*d,axis=1,dtype=np.float32)
        t=np.clip(-np.sum(d*origin[i],axis=1,dtype=np.float32)/sq,low[:,3],upper)
        near=(origin[i]+d*t[:,None])**2
        q2=np.sum(near,axis=1,dtype=np.float32)
        gpu_candidate[q2<=np.float32(36)]|=np.uint64(1)<<np.uint64(i)
        closest=np.minimum(closest,np.abs(q2-np.float32(36)))
    check[name]=dict(f32_reconstructed_owner_mask_disagreement_rays=int((expected!=gpu_candidate).sum()),
                     min_ellipsoid_boundary_margin_q2=float(closest.min()))
    np.testing.assert_array_equal(gpu_candidate,expected)
report=dict(bytes=total,sha256=sha256(file.read_bytes()).hexdigest(), format='little-endian 256-byte aligned arrays',
            expected_mask_note='u64 masks decode on WebGPU as low and high little-endian u32 words',
            f32_input_owner_mask_check=check,parts=manifest)
(root/'timing-layout.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:v for k,v in report.items() if k!='parts'}))
