"""Tag F814W contribution channels in isolated EXP-0080 Mode 2 only."""
from pathlib import Path

root = Path(__file__).resolve().parent
shader = root / 'probe/web/src/shaders/photometric/tile-radiative-raster.wgsl'
source = shader.read_text()
before = '  let present_mode = obs.counts_pad.z;'
after = before + '''
  let isolate_f814w = present_mode == 2u;'''
assert source.count(before) == 1
source = source.replace(before, after)
replacements = {
    'trans_rgb * (fq_s.xyz * (env_s * s_mult))': False,
    'trans_rgb * (flux_k * (chord_emit * g_s))': True,
    'trans_rgb * (cloud_emit_rgb * phi + inscatter_rgb)': False,
    'trans_rgb * cloud_emit_rgb': False,
    'trans_rgb * emit_rgb * phi': 'arch == ARCHETYPE_DIFFUSE_STELLAR',
    'trans_rgb * emit_rgb': 'arch == ARCHETYPE_DIFFUSE_STELLAR',
}
for expression, classification in replacements.items():
    diffuse = str(classification).lower() if isinstance(classification, bool) else classification
    old = f'accum_rgb = accum_rgb + {expression};'
    new = f'accum_rgb = accum_rgb + ({expression}) * select(vec3<f32>(1.0), vec3<f32>(1.0, select(0.0, 1.0, {diffuse}), select(1.0, 0.0, {diffuse})), isolate_f814w);'
    assert source.count(old) == 1, old
    source = source.replace(old, new)
shader.write_text(source)
