"""Classify individual direct emitters at the six signed stock accumulation sites."""
import argparse
import hashlib
import json
from pathlib import Path

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('reference',type=Path)
args=p.parse_args()
root=Path(__file__).resolve().parent
frag=Path('src/shaders/photometric/sky-and-lensing.wgsl')
wave=Path('src/shaders/photometric/tile-radiative-raster.wgsl')
source=(args.reference/'control/web'/wave).read_text()
init='  let present_mode = obs.counts_pad.z;'
assert source.count(init)==1
assert source.count("accum_rgb = accum_rgb + ")==6
sky=(args.reference/'control/web'/frag).read_text()
assert sky.count("return vec4<f32>(em.xyz * px_area_scale, tau_v);")==1
summary={}
for arm,kind in {
        'point':'ARCHETYPE_POINT_STAR',
        'cluster':'ARCHETYPE_STAR_CLUSTER',
        'hii':'ARCHETYPE_HII_NEBULA',
    }.items():
    d=root/arm/'web'
    assert (d/wave).read_text()==source and (d/frag).read_text()==sky
    out=source.replace(init,init+'\n  let isolate_f814w = present_mode == 2u;')
    expressions={
      'trans_rgb * (fq_s.xyz * (env_s * s_mult))': 'true' if arm=='point' else 'false',
      'trans_rgb * (flux_k * (chord_emit * g_s))': 'false',
      'trans_rgb * (cloud_emit_rgb * phi + inscatter_rgb)': 'false',
      'trans_rgb * cloud_emit_rgb': f'arch == {kind}' if arm=='hii' else 'false',
      'trans_rgb * emit_rgb * phi': f'arch == {kind}',
      'trans_rgb * emit_rgb': f'arch == {kind}',
    }
    for value,selected in expressions.items():
        old=f'accum_rgb = accum_rgb + {value};'
        if arm=='hii' and value=='trans_rgb * (cloud_emit_rgb * phi + inscatter_rgb)':
            # Keep X as the original combined direct+scattered evaluation.
            # Put only directly emitted H II into Y, and retain scatter in Z.
            new=('let diagnostics_combined = trans_rgb * (cloud_emit_rgb * phi + inscatter_rgb);\n'
                 '              let diagnostics_selected = isolate_f814w && arch == ARCHETYPE_HII_NEBULA;\n'
                 '              let diagnostics_direct = trans_rgb * (cloud_emit_rgb * phi);\n'
                 '              let diagnostics_scattered = trans_rgb * inscatter_rgb;\n'
                 '              accum_rgb = accum_rgb + select(diagnostics_combined, vec3<f32>(diagnostics_combined.x, diagnostics_direct.y, diagnostics_scattered.z), diagnostics_selected);')
            new=new.replace('select(diagnostics_combined, vec3<f32>(diagnostics_combined.x, diagnostics_direct.y, diagnostics_scattered.z), diagnostics_selected)',
                            'select(diagnostics_combined, vec3<f32>(diagnostics_combined.x, select(0.0, diagnostics_direct.y, diagnostics_selected), select(diagnostics_combined.z, diagnostics_scattered.z, diagnostics_selected)), isolate_f814w)')
        else:
            new=(f'accum_rgb = accum_rgb + ({value}) * select(vec3<f32>(1.0), '
                 f'vec3<f32>(1.0, select(0.0, 1.0, {selected}), select(1.0, 0.0, {selected})), isolate_f814w);')
        assert out.count(old)==1,(arm,old)
        out=out.replace(old,new)
    assert out.count("accum_rgb = accum_rgb + ")==6
    assert (d/frag).read_text()==sky
    (d/wave).write_text(out)
    summary[arm]={"raster_sha256":hashlib.sha256(out.encode()).hexdigest(),
                  "fragment_sha256":hashlib.sha256(sky.encode()).hexdigest()}
summary['control']={"raster_sha256":hashlib.sha256(source.encode()).hexdigest(),
                    "fragment_sha256":hashlib.sha256(sky.encode()).hexdigest()}
print(json.dumps(summary,indent=2))
