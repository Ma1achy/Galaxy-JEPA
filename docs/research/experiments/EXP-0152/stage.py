"""Evaluate only the selected bright-tail expression in the isolated shader."""
from pathlib import Path

shader = Path(__file__).resolve().parent / "candidate/web/src/shaders/photometric/sky-and-lensing.wgsl"
old = """        let bright_tail = select(
          0.0,
          42.0 * pow((u_bright - 0.72) / 0.28, 2.35),
          is_spiky_cand,
        );"""
new = """        var bright_tail = 0.0;
        if (is_spiky_cand) {
          bright_tail = 42.0 * pow((u_bright - 0.72) / 0.28, 2.35);
        }"""
source = shader.read_text()
assert source.count(old) == 1
shader.write_text(source.replace(old, new))
