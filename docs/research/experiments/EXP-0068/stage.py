"""Stage candidate and side-effect-free native audit from the same predicate."""
from pathlib import Path
import hashlib
import json
import re

base=Path(__file__).parent
relative=Path('web/src/shaders/photometric/tile-radiative-raster.wgsl')
source=(base/'control'/relative).read_text()
fn=(base/'diffuse-support.wgsl').read_text() + '\n'


def replace(s, old, new):
    assert s.count(old)==1, old
    return s.replace(old,new)


body=replace(source,'// Zero-matrix register-lean Draine',fn+'// Zero-matrix register-lean Draine')
slot='''          let arch = arch_u & 7u;
          if (is_full_scene && (arch == ARCHETYPE_FRACTAL_DUST'''
gate="""          let arch = arch_u & 7u;
          if (is_full_scene && arch == ARCHETYPE_DIFFUSE_STELLAR) {
            let misses = misses_guarded_diffuse_tile(
              sh_u00[tid], sh_dhat_chord[tid].xyz, sh_ux[tid], sh_uy[tid], pl.mu_qmax.w,
            );
AUDIT_OR_SKIP
          }
          if (is_full_scene && (arch == ARCHETYPE_FRACTAL_DUST"""
candidate=replace(body,slot,gate.replace('AUDIT_OR_SKIP','''            if (misses) {
              sh_aabb_arch[tid] = vec2<u32>(0u);
            }'''))
(base/'candidate'/relative).write_text(candidate)
restored=replace(candidate,gate.replace('AUDIT_OR_SKIP','''            if (misses) {
              sh_aabb_arch[tid] = vec2<u32>(0u);
            }'''),slot)
assert restored.replace(fn,'')==source

audit=replace(body,slot,gate.replace('AUDIT_OR_SKIP','''            support_counts_0.x += 1u;
            if (misses) {
              support_counts_0.y += 1u;
              sh_dhat_chord[tid].w = 1.0;
            }'''))
audit=replace(audit,'var<workgroup> sh_alive_flag: u32;','''var<workgroup> sh_alive_flag: u32;
var<workgroup> support_totals: array<atomic<u32>, 8>;''')
audit=replace(audit,'  var overdraw: f32 = 0.0;','''  var overdraw: f32 = 0.0;
  var support_counts_0 = vec4<u32>(0u);
  var support_counts_1 = vec4<u32>(0u);''')
audit=replace(audit,'''      } else {
        sh_u00[tid] = pl.mu_qmax.xyz;
      }''','''      } else {
        sh_u00[tid] = pl.mu_qmax.xyz;
        if (!is_ortho) {
          sh_dhat_chord[tid].w = 0.0;
        }
      }''')
audit=replace(audit,'        let meta_k = sh_aabb_arch[k];','        support_counts_1.y += 1u;\n        let meta_k = sh_aabb_arch[k];')
audit=replace(audit,'        // Fast 3-instruction sub-tile 2D pixel AABB reject','''        let is_audited_diffuse = !is_ortho && is_full_scene && arch == ARCHETYPE_DIFFUSE_STELLAR;
        let would_reject = is_audited_diffuse && sh_dhat_chord[k].w == 1.0;
        if (would_reject) {
          support_counts_1.x += 1u;
        }

        // Fast 3-instruction sub-tile 2D pixel AABB reject''')
audit=replace(audit,'        var u_loc = vec3<f32>(0.0);','''        support_counts_1.w += 1u;
        if (is_audited_diffuse) {
          support_counts_1.z += 1u;
        }
        if (would_reject) {
          support_counts_0.z += 1u;
        }
        var u_loc = vec3<f32>(0.0);''')
audit=replace(audit,'        if (q_perp <= q_max_k) {','''        if (q_perp <= q_max_k) {
          if (would_reject) {
            support_counts_0.w += 1u;
          }''')
tail='''  // Isolated audit sidecar, after all stock output work.
'''
for j in range(8):
    ref=f'support_counts_{j//4}.{"xyzw"[j%4]}'
    tail+=f'  if ({ref} > 0u) {{ atomicAdd(&support_totals[{j}u], {ref}); }}\n'
tail+='''  workgroupBarrier();
  if (tid == 0u) {
    let offset = w_u * h_u + tile_id * 2u;
    for (var part = 0u; part < 2u; part += 1u) {
      let i = 4u * part;
      fg_trans[offset + part] = vec4<f32>(
        f32(atomicLoad(&support_totals[i])),
        f32(atomicLoad(&support_totals[i + 1u])),
        f32(atomicLoad(&support_totals[i + 2u])),
        f32(atomicLoad(&support_totals[i + 3u])),
      );
    }
  }
'''
assert audit.rstrip().endswith('}')
(base/'probe'/relative).write_text(audit.rstrip()[:-1]+tail+'}\n')
renderer=base/'probe/web/src/photometric/renderer.ts'
r=renderer.read_text()
renderer.write_text(replace(r,'''        this.fgTransBuf = this.device.createBuffer({
          size: capPix * 16,''','''        this.fgTransBuf = this.device.createBuffer({
          // EXP-0068 untimed support audit at a fixed native viewport.
          size: capPix * 16 + numTiles * 2 * 16,'''))

fixed=['1048576.0','8e-6','2e-12','3.0','1e-4','2.5e-5','1.00001']
assert all(x in fn for x in fixed)
assert len(re.findall('misses_guarded_diffuse_tile\\(',candidate))==2
(base/'static.json').write_text(json.dumps({
    'guarded_helper_sha256':hashlib.sha256(fn.encode()).hexdigest(),
    'criterion_constants':fixed,
    'candidate_source_reversible':True,
    'candidate_introduces_no_storage_binding_or_shared_memory':True,
    'audit_counts':[
        'diffuse_stage_tests','certified_stage_rejects','would_skip_stock_q_evaluations',
        'would_reject_stock_q_hits','tagged_stock_loop_visits_in_valid_lanes',
        'stock_pair_visits','stock_diffuse_aabb_pass','stock_all_nonpoint_aabb_pass',
    ],
},indent=2)+'\n')
