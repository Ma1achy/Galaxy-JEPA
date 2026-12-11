"""Prepare a fixed-seed, spawn-only shell occupancy test in a scratch renderer."""
from pathlib import Path
import hashlib
import json

from probe import pinned_spawn_masks, seed_list

base = Path(__file__).parent
web = base/'candidate/web'
shader = web/'src/shaders/photometric/sky-and-lensing.wgsl'
renderer = web/'src/photometric/renderer.ts'
asset = web/'src/photometric/diagnostic-shell-mask.bin'
seed = seed_list[0]
# The common browser poses include an explicit fallback test outside this seed.
parts = list(pinned_spawn_masks(seed))
asset.write_bytes(b''.join(payload for _, _, _, _, payload in parts))
cases = []
for salt, bound, side, start, _ in parts:
    cases += [f'    case 0x{salt:08x}u: {{ return vec3<u32>({bound}u, {side}u, {start}u); }}']
body = '\n'.join(cases)
helper = f"""@group(0) @binding(16) var<storage, read> diag_shell_mask: array<u32>;

fn diag_shell_mask_layout(salt: u32) -> vec3<u32> {{
  switch salt {{
{body}
    default: {{ return vec3<u32>(0u); }}
  }}
}}

"""
s = shader.read_text()
anchor = 'struct VsOut {'
assert s.count(anchor)==1
s = s.replace(anchor,helper+anchor)
anchor = '  let spawn_upper = spawn_prob * 1.000001;'
assert s.count(anchor)==1
s = s.replace(anchor,anchor+f"""
  let mask_layout = diag_shell_mask_layout(seed_salt);
  let mask_enabled = obs.counts_pad.y == {seed}u && mask_layout.y != 0u;""")
anchor='        let h = pcg3d_voxel(cx, cy, cz, seed_salt);'
assert s.count(anchor)==1
s = s.replace(anchor,'''        if (mask_enabled) {
          let offset = vec3<i32>(cx, cy, cz) + i32(mask_layout.x);
          let side = mask_layout.y;
          if (all(offset >= vec3<i32>(0)) && all(offset < vec3<i32>(i32(side)))) {
            let cell = vec3<u32>(offset);
            let index = (cell.x * side + cell.y) * side + cell.z;
            let packed = diag_shell_mask[mask_layout.z + (index >> 5u)];
            if ((packed & (1u << (index & 31u))) == 0u) {
              continue;
            }
          }
        }
'''+anchor)
shader.write_text(s)

s = "import shellMaskUrl from './diagnostic-shell-mask.bin?url';\n" + renderer.read_text()
anchor='  private skyShaderMod: GPUShaderModule | null = null;'
assert s.count(anchor)==1
s=s.replace(anchor,anchor+'\n  private diagnosticShellMask: GPUBuffer | null = null;')
anchor='    const skyMod = device.createShaderModule({ code: resolveShaderImports(skyAndLensingWgsl) });'
assert s.count(anchor)==1
s=s.replace(anchor,f"""    const shellMaskResponse = await fetch(shellMaskUrl);
    if (!shellMaskResponse.ok) throw new Error('Could not load diagnostic shell mask');
    const shellMask = await shellMaskResponse.arrayBuffer();
    if (shellMask.byteLength !== {asset.stat().st_size}) throw new Error('Invalid diagnostic mask size');
    this.diagnosticShellMask = device.createBuffer({{
      size: shellMask.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    }});
    device.queue.writeBuffer(this.diagnosticShellMask, 0, shellMask);
"""+anchor)
anchor='      { binding: 15, resource: { buffer: this.camOpticsUniformBuf! } },'
assert s.count(anchor)==1
s=s.replace(anchor,anchor+'\n      { binding: 16, resource: { buffer: this.diagnosticShellMask! } },')
renderer.write_text(s)
(base/'mask.json').write_text(json.dumps({'seed':seed,'bytes':asset.stat().st_size,
    'mask_sha256':hashlib.sha256(asset.read_bytes()).hexdigest(),
    'layouts':[dict(salt=hex(salt),bound=bound,side=side,start_word=start) for salt,bound,side,start,_ in parts]},indent=2)+'\n')
