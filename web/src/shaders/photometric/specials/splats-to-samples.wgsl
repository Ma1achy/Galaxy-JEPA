// #import ../splat-types.wgsl
// #import ../../../rosse-core/rng.wgsl

// Bidirectional Port-Back Adapter (~40 lines): maps any upgraded procedural or ML-lifted
// RadiativeSplat3D + SplatResidual straight into Ma1achy/Rosse's unmodified 32-byte Sample
// buffer so Rosse's hand-drawn Paper & Chalkboard ink shaders render the exact same 3D galaxy!

struct RosseSample {
  pos: vec3<f32>,
  cls: u32,
  tile: u32,
  size: f32,
  rot: f32,
  u_tau: f32,
}

struct PortUniform {
  count: u32,
  seed: u32,
  dot_base: f32,
  pad: u32,
}

@group(0) @binding(0) var<uniform> u_port: PortUniform;
@group(0) @binding(1) var<storage, read> base_splats: array<RadiativeSplat3D>;
@group(0) @binding(2) var<storage, read> residuals: array<SplatResidual>;
@group(0) @binding(3) var<storage, read_write> rosse_samples: array<RosseSample>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= u_port.count) { return; }

  let sp = base_splats[i];
  let res = residuals[i];
  let pos = sp.pos_pop.xyz + res.dpos_da.xyz;
  let pop = bitcast<u32>(sp.pos_pop.w);
  let cls = pop & 0xFFu;

  // Quantise spectral age coordinate u0 into Rosse's 1..15 colour plate tint ramp (bits 13..16)
  let u_vec = unpack_u_scores(sp.spec_parent.yz) + unpack_u_scores(res.du_flags.xy);
  let tint = clamp(u32(round((u_vec.x + 1.0) * 7.0)) + 1u, 1u, 15u);
  let packed_cls = cls | (tint << 13u);

  let u0 = rand_f32(u_port.seed, 2u, i, 0u);
  let u1 = rand_f32(u_port.seed, 2u, i, 1u);
  let u2 = rand_f32(u_port.seed, 2u, i, 2u);
  let sz = u_port.dot_base * clamp(length(sp.scale_dust.xyz) * 4.5, 0.45, 2.8);

  rosse_samples[i] = RosseSample(
    pos,
    packed_cls,
    u32(u0 * 16.0),
    sz,
    u1 * 6.2831853,
    u2,
  );
}
