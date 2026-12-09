// #import ./splat-types.wgsl

// Instanced hardware-rasterised analytic 2D Gaussian splat pass.
// Uses additive blending (one / one) into rgba16float HDR target with S_exp exposure pre-scale.

@group(0) @binding(0) var<uniform> obs: ObsUniform;
@group(0) @binding(1) var<storage, read> projected: array<ProjectedSplat2D>;

struct VsOut {
  @builtin(position) clip_pos: vec4<f32>,
  @location(0) delta_px: vec2<f32>,
  @location(1) inv_cov_norm: vec4<f32>,
  @location(2) flux_qmax: vec4<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> VsOut {
  let p = projected[iid];
  // 4-vertex triangle strip covering [-extent, +extent]
  let cx = select(-1.0, 1.0, (vid & 1u) != 0u);
  let cy = select(-1.0, 1.0, (vid & 2u) != 0u);
  let delta = vec2<f32>(cx * p.centre_extent.z, cy * p.centre_extent.w);
  let screen = p.centre_extent.xy + delta;

  let w = obs.screen_cfg.x;
  let h = obs.screen_cfg.y;
  let ndc_x = (screen.x / w) * 2.0 - 1.0;
  let ndc_y = 1.0 - (screen.y / h) * 2.0;

  var out: VsOut;
  // Cull zero-extent / filtered splats cleanly outside clip space
  if (p.centre_extent.z <= 0.0 || p.flux_qmax.w <= 0.0) {
    out.clip_pos = vec4<f32>(2.0, 2.0, 0.0, 1.0);
  } else {
    out.clip_pos = vec4<f32>(ndc_x, ndc_y, 0.0, 1.0);
  }
  out.delta_px = delta;
  out.inv_cov_norm = p.inv_cov_norm;
  out.flux_qmax = p.flux_qmax;
  return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  let d = in.delta_px;
  let ic = in.inv_cov_norm;
  let q = d.x * d.x * ic.x + 2.0 * d.x * d.y * ic.y + d.y * d.y * ic.z;
  if (q > in.flux_qmax.w) {
    discard;
  }
  let g = exp(-0.5 * q) * ic.w;
  return vec4<f32>(in.flux_qmax.xyz * g, 1.0);
}
