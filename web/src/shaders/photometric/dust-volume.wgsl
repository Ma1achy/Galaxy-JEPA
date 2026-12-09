// #import ../../rosse-core/noise.wgsl

// Core-WebGPU 1 MiB 3D Dust Volume Builder (128 x 128 x 8 rgba16float storage_3d).
// Packs 4 consecutive Z slices into RGBA channels of each voxel (zero optional extensions).

struct DustBuildUniform {
  // x = tau_face_on, y = h_r_dust, z = h_z_dust, w = arm_strength
  p0: vec4<f32>,
  // x = arms (f32), y = pitch_deg, z = bar, w = bar_len
  p1: vec4<f32>,
  // x = bar_angle_rad, y = clumpiness, z = scaffold_only (0|1), w = seed (f32 u32)
  p2: vec4<f32>,
  // x = bounds_xy, y = bounds_z, z = nx, w = nz (32 -> 8 rgba slices)
  dims: vec4<f32>,
  // x = ring, y = ring_r, zw = unused
  p3: vec4<f32>,
}

@group(0) @binding(0) var<uniform> u_dust: DustBuildUniform;
@group(0) @binding(1) var dust_tex: texture_storage_3d<rgba16float, write>;

fn eval_dust_density(pos: vec3<f32>) -> f32 {
  let tau_face = u_dust.p0.x;
  if (tau_face <= 0.0) {
    return 0.0;
  }
  let hr = max(u_dust.p0.y, 0.25);
  let hz = max(u_dust.p0.z, 0.018);
  let arm_str = u_dust.p0.w;
  let arms = u_dust.p1.x;
  let pitch_rad = radians(clamp(u_dust.p1.y, 4.0, 65.0));
  let bar = u_dust.p1.z;
  let bar_len = u_dust.p1.w;
  let bar_ang = u_dust.p2.x;
  let clump = u_dust.p2.y;
  let scaffold_only = u_dust.p2.z > 0.5;
  let seed = u32(max(u_dust.p2.w, 0.0));
  let ring = u_dust.p3.x;
  let ring_r = u_dust.p3.y;

  let r = sqrt(pos.x * pos.x + pos.y * pos.y + 1e-6);
  let theta = atan2(pos.y, pos.x);
  let rho0 = tau_face / (2.0 * hz);

  let outer_taper = 1.0 / (1.0 + exp(-(3.8 - r) * 3.0));
  var rho = rho0 * exp(-r / hr) * exp(-abs(pos.z) / hz) * outer_taper;

  // Asymmetric concave-side spiral dust shock lanes
  if (arms > 0.5 && arm_str > 0.0) {
    let cot_p = 1.0 / tan(pitch_rad);
    let r_safe = max(r, 0.25);
    let r0_arm = select(0.25, max(0.85 * bar_len, 0.25), bar > 0.15);
    let phase = arms * (theta - cot_p * log(r_safe / r0_arm) + 0.14);
    let wave = 0.5 * (1.0 + cos(phase));
    let ridge = pow(wave, 6.0);
    let r_in = select(0.30, max(0.75 * bar_len, 0.30), bar > 0.15);
    let rg = (1.0 / (1.0 + exp(-(r - r_in) * 6.0))) * (1.0 / (1.0 + exp(-(3.5 - r) * 2.5)));
    let lz = exp(-abs(pos.z) / (0.60 * hz));
    rho += (1.65 * arm_str * rho0) * ridge * rg * lz * exp(-r / (1.15 * hr));
  }

  // Quartic hooked leading-edge bar shock lanes
  if (bar > 0.15 && bar_len > 0.2) {
    let cb = cos(bar_ang);
    let sb = sin(bar_ang);
    let xb = pos.x * cb + pos.y * sb;
    let yb = -pos.x * sb + pos.y * cb;
    let u_bar = abs(xb) / max(bar_len, 1e-3);
    let along = (1.0 / (1.0 + exp(-(0.96 - u_bar) * 14.0))) * (1.0 / (1.0 + exp(-(u_bar - 0.10) * 16.0)));
    let sgn = select(-1.0, 1.0, xb >= 0.0);
    let uh = max(u_bar - 0.70, 0.0) / 0.30;
    let uh2 = uh * uh;
    let y_off = sgn * bar_len * (0.08 + 0.06 * u_bar * u_bar + 0.28 * uh2 * uh2);
    let w_lane = max(0.045 * bar_len, 0.025);
    let across = exp(-0.5 * pow((yb - y_off) / w_lane, 2.0));
    let bz = exp(-abs(pos.z) / (0.55 * hz));
    rho += (1.25 * bar * rho0) * along * across * bz;
  }

  // Resonance ring dust concentration
  if (ring > 0.1 && ring_r > 0.2) {
    let w_r = max(0.09 * ring_r, 0.04);
    let r_prof = exp(-0.5 * pow((r - ring_r) / w_r, 2.0));
    let rz = exp(-abs(pos.z) / (0.60 * hz));
    rho += (0.95 * ring * rho0) * r_prof * rz;
  }

  // 3-octave float32 pcg4d 3D FBM filamentary clumping (disabled in scaffold_only mode)
  if (!scaffold_only && clump > 0.0) {
    let n3 = fbm3d(vec3<f32>(pos.x * 2.4, pos.y * 2.4, pos.z * 8.0), seed, 16u);
    let m = (n3 - 0.48) * 2.4;
    rho *= clamp(1.0 + clump * m, 0.20, 2.60);
  }

  return max(rho, 0.0);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let nx = u32(u_dust.dims.z);
  let nz = u32(u_dust.dims.w);
  let nz_packed = nz / 4u;
  if (gid.x >= nx || gid.y >= nx || gid.z >= nz_packed) {
    return;
  }

  let bxy = u_dust.dims.x;
  let bz = u_dust.dims.y;
  let fx = -bxy + (2.0 * bxy) * (f32(gid.x) / max(f32(nx - 1u), 1.0));
  let fy = -bxy + (2.0 * bxy) * (f32(gid.y) / max(f32(nx - 1u), 1.0));

  var packed = vec4<f32>(0.0);
  let base_z = gid.z * 4u;
  for (var c: u32 = 0u; c < 4u; c = c + 1u) {
    let zi = base_z + c;
    let fz = -bz + (2.0 * bz) * (f32(zi) / max(f32(nz - 1u), 1.0));
    packed[c] = eval_dust_density(vec3<f32>(fx, fy, fz));
  }

  textureStore(dust_tex, vec3<i32>(gid), packed);
}
