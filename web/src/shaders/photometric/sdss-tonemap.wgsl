// #import ./splat-types.wgsl

// Divides out exposure pre-scale S_exp in f32, applies calibrated Lupton/SDSS asinh(4 F_c)
// tone-mapping (matching configs/pretrain_v2.yaml), and optional Tier-3 telescope diffraction spikes.

@group(0) @binding(0) var<uniform> obs: ObsUniform;
@group(0) @binding(1) var hdr_tex: texture_2d<f32>;
@group(0) @binding(2) var hdr_sampler: sampler;

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
  // Full-screen triangle (3 vertices)
  let x = select(-1.0, 3.0, vid == 1u);
  let y = select(-1.0, 3.0, vid == 2u);
  var out: VsOut;
  out.pos = vec4<f32>(x, y, 0.0, 1.0);
  out.uv = vec2<f32>(x * 0.5 + 0.5, 0.5 - y * 0.5);
  return out;
}

fn asinh_f32(x: f32) -> f32 {
  return log(x + sqrt(x * x + 1.0));
}

fn lupton_tonemap(flux_rgb: vec3<f32>) -> vec3<f32> {
  // Lupton et al. (2004) colour-preserving asinh stretch (Q = 4.0)
  let q = 4.0;
  let gain = 1.6;
  let f = max(flux_rgb, vec3<f32>(0.0)) * gain;
  let lum = max((f.r + f.g + f.b) / 3.0, 1e-6);
  let stretched_lum = asinh_f32(q * lum) / asinh_f32(q * 18.0);
  let rgb = f * (stretched_lum / lum);
  // Subtle filmic shoulder + sRGB gamma so bright nuclei stay creamy without clipping harshly
  let shoulder = rgb / (vec3<f32>(1.0) + 0.12 * rgb);
  return pow(clamp(shoulder, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0 / 2.2));
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  let s_exp = max(obs.flux_cfg.x, 1e-12);
  let hdr = textureSampleLevel(hdr_tex, hdr_sampler, in.uv, 0.0).rgb;
  var flux = max(hdr / s_exp, vec3<f32>(0.0));

  // Optional Tier-3 screen-space diffraction spikes around bright galactic nucleus
  // spike_mode: 0 = off, 1 = HST 4-spike, 2 = JWST 6-spike
  let spike_mode = obs.counts_pad.w;
  if (spike_mode > 0u) {
    let centre_flux = max(textureSampleLevel(hdr_tex, hdr_sampler, vec2<f32>(0.5, 0.5), 0.0).rgb / s_exp, vec3<f32>(0.0));
    let peak_c = max(centre_flux.r, max(centre_flux.g, centre_flux.b));
    if (peak_c > 0.25) {
      let d = in.uv - vec2<f32>(0.5, 0.5);
      let r = length(d) + 1e-4;
      let ang = atan2(d.y, d.x);
      let n_spikes = select(4.0, 6.0, spike_mode == 2u);
      let spike_pat = pow(abs(cos(0.5 * n_spikes * ang)), 80.0);
      let falloff = exp(-r * 10.0) * 0.08 * min(peak_c, 5.0);
      flux += centre_flux * (spike_pat * falloff / max(peak_c, 1e-4));
    }
  }

  let srgb = lupton_tonemap(flux);
  return vec4<f32>(srgb, 1.0);
}
