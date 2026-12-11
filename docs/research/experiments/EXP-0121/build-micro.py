"""Extract the canonical WGSL and produce one minimal test interface."""
from pathlib import Path

p=Path(__file__).resolve().parent
out=p/'probe/web'
source=(p/'splat-types.wgsl').read_text()
start=source.index('fn phase_from_seed_u32(')
end=source.index('// 3DGRT galaxy-locked')
core=source[start:end]
h=source.index('fn eval_hii_shell_3d(')
t=source.index('// Fast hardware-trilinear Tenorio')
body=source[h:t]
assert body.count('return mix(1.0, shell * froth, clamp(detail, 0.0, 1.35));')==1
append="""
struct Fixture {
  coords:vec4<f32>,
  phase_input:vec4<u32>,
}
@group(0) @binding(0) var<storage,read> inputs:array<Fixture>;
@group(0) @binding(1) var<storage,read_write> outputs:array<vec4<f32>>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid:vec3<u32>){
  if(gid.x>=arrayLength(&inputs)){return;}
  let sample=inputs[gid.x];
  let d=unpack2x16float(pack2x16float(vec2<f32>(0,sample.coords.w))).y;
  let u=sample.coords.xyz;
  let q=dot(u,u);
  let span=eval_hii_shell_3d(u,q,phase_from_seed_u32(sample.phase_input.x),d);
  outputs[gid.x]=vec4<f32>(span,span*exp(-0.5*q),d,q);
}
"""
stock=core+body+append
fixed=stock.replace('return mix(1.0, shell * froth, clamp(detail, 0.0, 1.35));',
                    'return max(mix(1.0, shell * froth, clamp(detail, 0.0, 1.35)), 0.0);')
(out/'stock.wgsl').write_text(stock)
(out/'candidate.wgsl').write_text(fixed)
(out/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Private H II shell fixture</title>')
