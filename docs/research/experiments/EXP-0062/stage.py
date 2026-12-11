"""Cache the exact per-primitive peak RGB flux in an already padded slot."""
from pathlib import Path
import json
import re

root=Path(__file__).parent
shader='web/src/shaders/photometric/tile-radiative-raster.wgsl'
control=(root/'control'/shader).read_text()
changes=[
('var<workgroup> sh_ux: array<vec3<f32>, 64>;', 'var<workgroup> sh_ux: array<vec4<f32>, 64>;'),
('      let pl = proj_prims[prim_idx];',
 '      let pl = proj_prims[prim_idx];\n      let max_prim_flux = max(pl.flux_arch.x, max(pl.flux_arch.y, pl.flux_arch.z));'),
('          sh_ux[tid] = ax - dot(ax, dhat) * dhat;',
 '          sh_ux[tid] = vec4<f32>(ax - dot(ax, dhat) * dhat, max_prim_flux);'),
('          sh_ux[tid] = vec3<f32>(pl.a_row0.x, pl.a_row1.x, pl.a_row2.x) * step_persp;',
 '          sh_ux[tid] = vec4<f32>(vec3<f32>(pl.a_row0.x, pl.a_row1.x, pl.a_row2.x) * step_persp, max_prim_flux);'),
('sh_dhat_chord[tid].xyz, sh_ux[tid], sh_uy[tid]',
 'sh_dhat_chord[tid].xyz, sh_ux[tid].xyz, sh_uy[tid]'),
('        sh_u00[tid] = pl.mu_qmax.xyz;',
 '        sh_u00[tid] = pl.mu_qmax.xyz;\n        sh_ux[tid].w = max_prim_flux;'),
('fx_loc * sh_ux[k] + fy_loc * sh_uy[k]', 'fx_loc * sh_ux[k].xyz + fy_loc * sh_uy[k]'),
('          let max_flux_k = max(flux_k.x, max(flux_k.y, flux_k.z));',
 '          let max_flux_k = sh_ux[k].w;'),
]
candidate=control
for old,new in changes:
    expected=2 if old.startswith('fx_loc *') else 1
    assert candidate.count(old)==expected, old
    candidate=candidate.replace(old,new)
restored=candidate
for old,new in reversed(changes):
    restored=restored.replace(new,old)
assert restored==control
assert 'sh_flux_qmax[tid] = vec4<f32>(pl.flux_arch.xyz, pl.mu_qmax.w);' in control
assert 'let flux_k = fq_k.xyz;' in control
assert 'let fq_k = sh_flux_qmax[k];' in control
original_calc=re.search(r'let max_flux_k = (.+);',control)[1]
candidate_calc=re.search(r'let max_prim_flux = (.+);',candidate)[1]
assert original_calc.replace('flux_k','pl.flux_arch')==candidate_calc
# WGSL vector alignment: both vec3<f32> and vec4<f32> align to 16.
# The natural array stride is roundUp(alignment, element-size).
align=16
stride=lambda components: (components*4+align-1)//align*align
assert stride(3)==stride(4)==16
assert control.count('var<workgroup>')==candidate.count('var<workgroup>')
assert len(re.findall(r'sh_ux\[tid\](?:\.w)? =',candidate))==3
for old,new in zip(
    re.findall(r'^var<workgroup>.+$',control,re.M),re.findall(r'^var<workgroup>.+$',candidate,re.M),
):
    assert old==new or (old,new)==changes[0]
(root/'candidate'/shader).write_text(candidate)
(root/'static-diagnostics.json').write_text(json.dumps({
    'control_vec3_size_align_stride':[12,16,stride(3)],
    'candidate_vec4_size_align_stride':[16,16,stride(4)],
    'unchanged_shared_array_bytes':64*stride(4),
    'lane_writer_paths':['orthographic','perspective','screen-space or degenerate'],
    'max_expression_original':original_calc,'max_expression_staged':candidate_calc,
    'no_other_source_changes':restored==control,
},indent=2)+'\n')
