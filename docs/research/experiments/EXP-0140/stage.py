"""Skip the deep-field H II spectral evaluation when its emitted coefficient is zero."""
from pathlib import Path

root = Path(__file__).resolve().parent
shader = root / 'candidate/web/src/shaders/photometric/sky-and-lensing.wgsl'
stock = shader.read_text()
before = '''        let col_hii = k_corrected_3band_rgb(z_gal, 2u);
        let scale_f = flux_scale * flux_persp * lum_draw * tolman * outer_taper;
        let gal_rgb =
          (col_bulge * bulge_i * 0.58 + col_disc * disc_i * 0.88 + col_hii * hii_i * 0.38) * scale_f;'''
after = '''        var hii_rgb = vec3<f32>(0.0);
        if (hii_i != 0.0) {
          hii_rgb = k_corrected_3band_rgb(z_gal, 2u) * hii_i * 0.38;
        }
        let scale_f = flux_scale * flux_persp * lum_draw * tolman * outer_taper;
        let gal_rgb =
          (col_bulge * bulge_i * 0.58 + col_disc * disc_i * 0.88 + hii_rgb) * scale_f;'''
assert stock.count(before) == 1
shader.write_text(stock.replace(before, after))
