"""Count accesses for conservatively indexing occupied atlas ray intervals."""
from contextlib import redirect_stdout
from hashlib import sha256
import json

import numpy as np

from cell_integral import core, breaks, reference_path, reference

original = core.evaluate
rows = []
GROUPS=(4,8)

def cell_mask(volume):
    active = np.zeros(tuple(np.array(volume.shape)-1), dtype=bool)
    for offset in np.ndindex(2,2,2):
        slices = tuple(slice(j,j+n) for j,n in zip(offset,active.shape,strict=True))
        active |= volume[slices] > 0
    return active

def block_mask(cells,width):
    sizes = np.array(cells.shape)
    padded = np.pad(cells,[(0,int((-v)%width)) for v in sizes])
    x,y,z = (np.array(padded.shape)//width)
    return padded.reshape(x,width,y,width,z,width).any(axis=(1,3,5))

def transitions(values):
    ok=np.r_[True,np.any(np.diff(values,axis=0)!=0,axis=1)]
    return int(ok.sum()),ok

def assess(volume,cells,blocks,eye,ray,centre,extent,lo,hi,fine):
    left,right=breaks(eye,ray,centre,extent,lo,hi,fine)
    xyz=eye+((left+right)/2)[:,None]*ray
    direct=core.sample_cascade(volume,xyz,centre,extent,fine)>0
    local=(xyz-centre)/extent
    u=np.clip(.5*local+.5,0,1)
    texel=np.column_stack((np.clip(u[:,:2],.0053,.9947)*96-.5,u[:,2]*29))
    ids=np.clip(np.floor(texel).astype(int),0,np.array(cells.shape)-1)
    # Constant cell occupancy is cached across the taper splits of that cell.
    _,cell_changes=transitions(ids)
    cell_on=cells[tuple(ids.T)]
    inverse_sign=np.max(np.abs(local),axis=1)
    taper=(1-core.smooth(.76,.96,inverse_sign)>1e-3 if fine else inverse_sign<1)
    assert np.array_equal(cell_on&taper,direct)
    values={}
    for k,group in blocks.items():
        block_index=ids//k
        n_blocks,enter_block = transitions(block_index)
        on=group[tuple(block_index.T)]
        assert np.all(~cell_on|on)
        occupied_blocks=int(np.count_nonzero(enter_block&on))
        words_per_block=(k**3+31)//32
        values[str(k)]={'coarse_block_lookups':n_blocks,
                           'occupied_blocks_on_ray':occupied_blocks,
                           'packed_occupancy_words_read':n_blocks+occupied_blocks*words_per_block,
                           'packed_occupancy_bytes_dense':4*(group.size*words_per_block+(group.size+31)//32),'cell_lookups_with_block_skip':int(np.sum(cell_changes&on)),
                           'total_occupancy_lookups':n_blocks+int(np.sum(cell_changes&on)),
                           'positive_segment_count':int(direct.sum()),
                           'storage_bytes_for_blocks':int(4*((group.size+31)//32))}
    return {'geometric_segments':len(left),'standalone_cell_lookups':int(cell_changes.sum()),
            'cell_mask_bytes':int(4*((cells.size+31)//32)),'blocks':values}

def scope(clouds,eye,direction,anchor,centre,extent,k_ext,phase,fraction,section):
    original_rows=original(clouds,eye,direction,anchor,centre,extent,k_ext,phase,fraction,section)
    layouts=[]
    for center,size,fine in ((np.zeros(3),core.COARSE_EXTENT,False),(centre,extent,True)):
        field,_=core.make_cascade(clouds,center,size,centre,extent,fine)
        cells=cell_mask(field)
        blocks={w:block_mask(cells,w) for w in GROUPS}
        layouts.append((field,cells,blocks,center,size,fine))
    for entry in original_rows:
        lo,hi=entry['ray_bounds_hr']
        row={'section':section,'grid_phase':phase,'eye_translation':fraction,'depth':entry['point_depth_ray_sigma'],
             'cascades':[assess(field,cells,blocks,eye,direction,center,size,lo,hi,fine)
                         for field,cells,blocks,center,size,fine in layouts]}
        rows.append(row)
    return original_rows

core.evaluate=scope
with open('/dev/null','w') as sink, redirect_stdout(sink):
    core.main()
assert len(rows)==len(reference['rows'])+len(reference['zero_controls'])
for a,b in zip(rows,reference['rows']+reference['zero_controls'],strict=True):
    assert a['section']==b['section'] and a['depth']==b['point_depth_ray_sigma']
    a['scene']=b.get('scene','zero')
data={'reference_sha256':sha256(reference_path.read_bytes()).hexdigest(),'all_occupancy_masks_verified_against_sampler':True,
      'block_sizes':GROUPS,'cases':rows}
print(json.dumps(data,indent=2,allow_nan=False))
