// #import ../splat-types.wgsl

// S0.6 Shells Adapter (~30 lines): converts Rosse 3D shell particle positions (`xs: vec4<f32>`)
// directly into photometric RadiativeSplat3D primitives.

struct ShellUniform {
  count: u32,
  base_log_amp: f32,
  shell_scale: f32,
  pad: u32,
}

@group(0) @binding(0) var<uniform> u_sh: ShellUniform;
@group(0) @binding(1) var<storage, read> shell_xs: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> out_splats: array<RadiativeSplat3D>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= u_sh.count) { return; }
  let p = shell_xs[i];
  // component = 8 (SHELL), cls = 0 (CLS_OLD), provenance = 0
  let pop = (8u << 8u);
  let u_packed = vec2<f32>(
    bitcast<f32>(pack2x16float(vec2<f32>(-0.5, 0.15))),
    bitcast<f32>(pack2x16float(vec2<f32>(0.0, 0.0))),
  );
  out_splats[i] = RadiativeSplat3D(
    vec4<f32>(p.xyz, bitcast<f32>(pop)),
    vec4<f32>(u_sh.shell_scale, u_sh.shell_scale, u_sh.shell_scale, 0.0),
    vec4<f32>(0.0, 0.0, 0.0, 1.0),
    vec4<f32>(u_sh.base_log_amp, u_packed.x, u_packed.y, bitcast<f32>(i)),
  );
}
