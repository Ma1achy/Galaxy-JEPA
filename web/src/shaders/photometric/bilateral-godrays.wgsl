// Pass 5d: Half-Resolution 3x3 Optical-Depth-Guided Spatial Bilateral Denoiser (~0.09 ms).
// Erases 16-step spatial IGN stipple across crepuscular god-rays while keeping sharp dust lane edges crisp!

@group(0) @binding(0) var godray_in: texture_2d<f32>;
@group(0) @binding(1) var godray_blur_out: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let dims = textureDimensions(godray_blur_out);
  if (gid.x >= dims.x || gid.y >= dims.y) {
    return;
  }
  let max_c = vec2<i32>(i32(dims.x) - 1, i32(dims.y) - 1);
  let p_c = vec2<i32>(i32(gid.x), i32(gid.y));
  let center = textureLoad(godray_in, p_c, 0);
  let tau_c = center.w;

  var sum_rgb = vec3<f32>(0.0);
  var sum_w = 0.0;
  for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
    for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
      let q = clamp(p_c + vec2<i32>(dx, dy), vec2<i32>(0), max_c);
      let s = textureLoad(godray_in, q, 0);
      let dist2 = f32(dx * dx + dy * dy);
      let w_sp = select(select(0.25, 0.5, dist2 < 1.5), 1.0, dist2 < 0.5);
      let w_tau = exp(-abs(s.w - tau_c) * 2.1);
      let w = w_sp * w_tau;
      sum_rgb = sum_rgb + s.xyz * w;
      sum_w = sum_w + w;
    }
  }
  let out_rgb = sum_rgb / max(sum_w, 1e-5);
  textureStore(godray_blur_out, p_c, vec4<f32>(out_rgb, tau_c));
}
