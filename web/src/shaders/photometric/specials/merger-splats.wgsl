// #import ../splat-types.wgsl

// S0.6 3D Merger Adapter: emits RadiativeSplat3D directly from Rosse's 3D N-body particle
// buffer `stars_current` (`vec4<f32>` xyz + galaxy_flag/gas_flag), bypassing 2D tide-apply.wgsl.

struct MergerUniform {
  count: u32,
  base_log_amp: f32,
  star_scale: f32,
  gas_boost: f32,
}

@group(0) @binding(0) var<uniform> u_m: MergerUniform;
@group(0) @binding(1) var<storage, read> stars_current: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> out_splats: array<RadiativeSplat3D>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= u_m.count) { return; }
  let p = stars_current[i];
  let is_gas = p.w > 0.5;
  let comp = select(4u, 9u, is_gas); // DISC or TIDAL starburst
  let cls = select(0u, 1u, is_gas);
  let pop = cls | (comp << 8u);
  let u0 = select(-0.25, 0.85, is_gas);
  let u_packed = vec2<f32>(
    bitcast<f32>(pack2x16float(vec2<f32>(u0, select(0.1, -0.45, is_gas)))),
    bitcast<f32>(pack2x16float(vec2<f32>(0.0, 0.0))),
  );
  let amp = select(u_m.base_log_amp, u_m.base_log_amp + u_m.gas_boost, is_gas);
  out_splats[i] = RadiativeSplat3D(
    vec4<f32>(p.xyz, bitcast<f32>(pop)),
    vec4<f32>(u_m.star_scale, u_m.star_scale, 0.5 * u_m.star_scale, select(0.0, 0.25, is_gas)),
    vec4<f32>(0.0, 0.0, 0.0, 1.0),
    vec4<f32>(amp, u_packed.x, u_packed.y, bitcast<f32>(i)),
  );
}
