"""Expose the signed raster contribution in the diagnostic readback."""
from pathlib import Path

root = Path(__file__).resolve().parent
for variant in ('control', 'probe'):
    path = root / variant / 'web/src/shaders/photometric/sky-and-lensing.wgsl'
    source = path.read_text()
    before = '    return vec4<f32>(i_fg * px_area_scale, tau_v);'
    after = '    return vec4<f32>(em.xyz * px_area_scale, tau_v);'
    assert source.count(before) == 1
    path.write_text(source.replace(before, after))
