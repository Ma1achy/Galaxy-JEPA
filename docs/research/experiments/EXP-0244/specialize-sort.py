"""Produce scratch variants of the worker-width-only exact integer sort."""
from pathlib import Path
import sys
source=Path(sys.argv[1])
out=Path(sys.argv[2])
out.mkdir(exist_ok=True)
stock=source.read_text()
assert stock.count("@compute @workgroup_size(256)")==1
for tag,lanes,maxn in (('short',64,128),('remaining',256,4096)):
    def change(text,old,new,count=1):
        assert text.count(old)==count,(old,text.count(old))
        return text.replace(old,new)
    s=change(stock,'var<workgroup> sh_packed:',
        '@group(0) @binding(5) var<storage, read> jobs: array<u32>;\n\nvar<workgroup> sh_packed:')
    job='jobs[8u + wid.x]' if tag=='short' else 'jobs[8u + num_tiles - 1u - wid.x]'
    s=change(s,'  let tile_id = wid.x;\n  let num_tiles = u32(obs.tile_cfg.z);',
        f'  let num_tiles = u32(obs.tile_cfg.z);\n  let tile_id = {job};')
    if lanes!=256:
        s=change(s,'array<u32, 4096>;',f'array<u32, {maxn}>;')
        s=change(s,'@workgroup_size(256)',f'@workgroup_size({lanes})')
        s=change(s,'base + 256u',f'base + {lanes}u',2)
        s=change(s,'pass_p * 256u',f'pass_p * {lanes}u')
        s=change(s,'(half_n + 255u) >> 8u',f'(half_n + {lanes-1}u) / {lanes}u')
    (out/f'{tag}.wgsl').write_text(s)
