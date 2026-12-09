// #import ./splat-types.wgsl

// Single-pass instanced 4-attachment rgba16float MRT splat rasteriser (4 x 8 B = 32 B/sample,
// within Core WebGPU's baseline maxColorAttachmentBytesPerSample = 32 limit).
// Galaxy splats distribute line-of-sight Gaussian weights across slab0..slab3 (.rgb);
// foreground Milky Way stars (q_signed < 0) accumulate unattenuated into (slab0.a, slab1.a, slab2.a).

@group(0) @binding(0) var<uniform> obs: ObsUniform;
@group(0) @binding(1) var<storage, read> projected: array<ProjectedSplat2D>;

struct VsOut {
  @builtin(position) clip_pos: vec4<f32>,
  @location(0) delta_px: vec2<f32>,
  @location(1) inv_cov_norm: vec4<f32>,
  @location(2) flux_qmax: vec4<f32>,
  @location(3) slab_weights: vec4<f32>,
}

struct FragOut {
  @location(0) slab0: vec4<f32>,
  @location(1) slab1: vec4<f32>,
  @location(2) slab2: vec4<f32>,
  @location(3) slab3: vec4<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> VsOut {
  let p = projected[iid];
  let cx = select(-1.0, 1.0, (vid & 1u) != 0u);
  let cy = select(-1.0, 1.0, (vid & 2u) != 0u);
  let delta = vec2<f32>(cx * p.centre_extent.z, cy * p.centre_extent.w);
  let screen = p.centre_extent.xy + delta;

  let w = obs.screen_cfg.x;
  let h = obs.screen_cfg.y;
  let ndc_x = (screen.x / w) * 2.0 - 1.0;
  let ndc_y = 1.0 - (screen.y / h) * 2.0;

  var out: VsOut;
  if (p.centre_extent.z <= 0.0 || abs(p.flux_qmax.w) <= 0.0) {
    out.clip_pos = vec4<f32>(2.0, 2.0, 0.0, 1.0);
  } else {
    out.clip_pos = vec4<f32>(ndc_x, ndc_y, 0.0, 1.0);
  }
  out.delta_px = delta;
  out.inv_cov_norm = p.inv_cov_norm;
  out.flux_qmax = p.flux_qmax;
  out.slab_weights = p.slab_weights;
  return out;
}

@fragment
fn fs_main(in: VsOut) -> FragOut {
  let d = in.delta_px;
  let ic = in.inv_cov_norm;
  let q = d.x * d.x * ic.x + 2.0 * d.x * d.y * ic.y + d.y * d.y * ic.z;
  let q_abs = abs(in.flux_qmax.w);
  if (q > q_abs) {
    discard;
  }
  let g = exp(-0.5 * q) * ic.w;
  let f = in.flux_qmax.xyz * g;
  let is_fg = in.flux_qmax.w < 0.0;
  let sw = in.slab_weights;

  var out: FragOut;
  if (is_fg) {
    out.slab0 = vec4<f32>(0.0, 0.0, 0.0, f.x);
    out.slab1 = vec4<f32>(0.0, 0.0, 0.0, f.y);
    out.slab2 = vec4<f32>(0.0, 0.0, 0.0, f.z);
    out.slab3 = vec4<f32>(0.0);
  } else {
    out.slab0 = vec4<f32>(f * sw.x, 0.0);
    out.slab1 = vec4<f32>(f * sw.y, 0.0);
    out.slab2 = vec4<f32>(f * sw.z, 0.0);
    out.slab3 = vec4<f32>(f * sw.w, 0.0);
  }
  return out;
}
