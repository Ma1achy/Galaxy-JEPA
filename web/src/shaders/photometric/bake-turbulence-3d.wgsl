// 1-shot GPU startup compute baker: generates a 100% seamless periodic 128x128x128 rgba8unorm 3D
// astrophysical turbulence volume (2.0 MiB, fits in Apple Silicon System-Level Cache):
//   .r : Solenoidal curl-warped zero-mean ridged MHD molecular dust filaments (macro 3-octave, centered at 0.5)
//   .g : High-frequency curl-warped zero-mean ridged dust micro-fibrils (micro 3-octave, centered at 0.5)
//   .b : Billowy cellular-ridge Stromgren H II / Carina nebula froth in [0, 1]
//   .a : Smooth periodic 3D fBm value noise in [0, 1] (star clusters, SBF grain, IFN cirrus, cosmic web)

@group(0) @binding(0) var out_tex: texture_storage_3d<rgba8unorm, write>;

const TEX_RES: u32 = 128u;

fn wrap_mod(v: i32, period: i32) -> u32 {
  let m = v % period;
  return u32(select(m, m + period, m < 0));
}

fn hash3_periodic(ix: i32, iy: i32, iz: i32, period: i32, salt: u32) -> f32 {
  let x = wrap_mod(ix, period);
  let y = wrap_mod(iy, period);
  let z = wrap_mod(iz, period);
  var h = x * 374761393u + y * 668265263u + z * 2246822519u + salt * 3266489917u;
  h = (h ^ (h >> 15u)) * 2246822519u;
  h = (h ^ (h >> 13u)) * 3266489917u;
  h = h ^ (h >> 16u);
  return f32(h >> 8u) * (1.0 / 16777216.0);
}

// Smooth C1 periodic 3D value noise on [0, period)^3: shifting q by any integer multiple of `period` is bit-identical!
fn vnoise3_periodic(q: vec3<f32>, period: i32, salt: u32) -> f32 {
  let ip = floor(q);
  let f = q - ip;
  let w = f * f * (vec3<f32>(3.0) - 2.0 * f);
  let ix = i32(ip.x);
  let iy = i32(ip.y);
  let iz = i32(ip.z);

  let c000 = hash3_periodic(ix,     iy,     iz,     period, salt);
  let c100 = hash3_periodic(ix + 1, iy,     iz,     period, salt);
  let c010 = hash3_periodic(ix,     iy + 1, iz,     period, salt);
  let c110 = hash3_periodic(ix + 1, iy + 1, iz,     period, salt);
  let c001 = hash3_periodic(ix,     iy,     iz + 1, period, salt);
  let c101 = hash3_periodic(ix + 1, iy,     iz + 1, period, salt);
  let c011 = hash3_periodic(ix,     iy + 1, iz + 1, period, salt);
  let c111 = hash3_periodic(ix + 1, iy + 1, iz + 1, period, salt);

  let cx00 = mix(c000, c100, w.x);
  let cx10 = mix(c010, c110, w.x);
  let cx01 = mix(c001, c101, w.x);
  let cx11 = mix(c011, c111, w.x);
  let cy0 = mix(cx00, cx10, w.y);
  let cy1 = mix(cx01, cx11, w.y);
  return mix(cy0, cy1, w.z);
}

// True divergence-free 3D curl of a periodic vector potential psi = (psi_x, psi_y, psi_z)
// Uses IDENTICAL salt for +/- finite differences of each potential component (zero artificial 1D shear!)
fn curl_periodic(uvw: vec3<f32>, period: i32, base_salt: u32) -> vec3<f32> {
  let p = uvw * f32(period);
  let e = 0.20;
  let sx = base_salt ^ 0x9e3779b9u;
  let sy = base_salt ^ 0x85ebca6bu;
  let sz = base_salt ^ 0xc2b2ae35u;

  let dpsi_z_dy = vnoise3_periodic(p + vec3<f32>(0.0, e, 0.0), period, sz) -
                  vnoise3_periodic(p - vec3<f32>(0.0, e, 0.0), period, sz);
  let dpsi_y_dz = vnoise3_periodic(p + vec3<f32>(0.0, 0.0, e), period, sy) -
                  vnoise3_periodic(p - vec3<f32>(0.0, 0.0, e), period, sy);

  let dpsi_x_dz = vnoise3_periodic(p + vec3<f32>(0.0, 0.0, e), period, sx) -
                  vnoise3_periodic(p - vec3<f32>(0.0, 0.0, e), period, sx);
  let dpsi_z_dx = vnoise3_periodic(p + vec3<f32>(e, 0.0, 0.0), period, sz) -
                  vnoise3_periodic(p - vec3<f32>(e, 0.0, 0.0), period, sz);

  let dpsi_y_dx = vnoise3_periodic(p + vec3<f32>(e, 0.0, 0.0), period, sy) -
                  vnoise3_periodic(p - vec3<f32>(e, 0.0, 0.0), period, sy);
  let dpsi_x_dy = vnoise3_periodic(p + vec3<f32>(0.0, e, 0.0), period, sx) -
                  vnoise3_periodic(p - vec3<f32>(0.0, e, 0.0), period, sx);

  return vec3<f32>(dpsi_z_dy - dpsi_y_dz, dpsi_x_dz - dpsi_z_dx, dpsi_y_dx - dpsi_x_dy) / (2.0 * e);
}

// Empirical mean of `1 - |2 * vnoise3 - 1|` for trilinear value noise is ~0.768, std ~0.146
fn ridge_zero_mean(n: f32) -> f32 {
  return ((1.0 - abs(2.0 * n - 1.0)) - 0.768) * 6.85;
}

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= TEX_RES || gid.y >= TEX_RES || gid.z >= TEX_RES) {
    return;
  }
  let uvw = (vec3<f32>(gid) + vec3<f32>(0.5)) / f32(TEX_RES);

  // 1. Channel R: Macro solenoidal curl-warped ridged MHD dust filaments (periods 4, 8, 16)
  let c_macro = curl_periodic(uvw, 4, 0x13579bdfu) * 0.42;
  let r0 = ridge_zero_mean(vnoise3_periodic(uvw * 4.0  + c_macro,        4,  0x9e3779b9u));
  let r1 = ridge_zero_mean(vnoise3_periodic(uvw * 8.0  + c_macro * 1.75, 8,  0x517cc1b7u));
  let r2 = ridge_zero_mean(vnoise3_periodic(uvw * 16.0 + c_macro * 2.60, 16, 0x27d4eb2du));
  let f_macro = (1.0 * r0 + 0.56 * r1 + 0.31 * r2) * 0.84;
  let ch_r = clamp(0.5 + 0.16 * f_macro, 0.0, 1.0);

  // 2. Channel G: High-frequency curl-warped ridged micro-fibrils (periods 8, 16, 32)
  let c_micro = curl_periodic(uvw, 8, 0x2468ace0u) * 0.34;
  let m0 = ridge_zero_mean(vnoise3_periodic(uvw * 8.0  + c_micro,        8,  0x85ebca6bu));
  let m1 = ridge_zero_mean(vnoise3_periodic(uvw * 16.0 + c_micro * 1.70, 16, 0xc2b2ae35u));
  let m2 = ridge_zero_mean(vnoise3_periodic(uvw * 32.0 + c_micro * 2.40, 32, 0x165667b1u));
  let f_micro = (1.0 * m0 + 0.56 * m1 + 0.31 * m2) * 0.84;
  let ch_g = clamp(0.5 + 0.16 * f_micro, 0.0, 1.0);

  // 3. Channel B: Billowy cellular-ridge Stromgren H II / Carina nebula froth in [0, 1]
  let b0 = 1.0 - abs(2.0 * vnoise3_periodic(uvw * 4.0  + c_macro * 0.65, 4,  0x3c6ef372u) - 1.0);
  let b1 = 1.0 - abs(2.0 * vnoise3_periodic(uvw * 8.0  + c_micro * 0.85, 8,  0xa54ff53au) - 1.0);
  let b2 = 1.0 - abs(2.0 * vnoise3_periodic(uvw * 16.0 + c_micro * 1.35, 16, 0x5be0cd19u) - 1.0);
  let billow_raw = (0.54 * b0 + 0.30 * b1 + 0.16 * b2);
  let ch_b = clamp((billow_raw - 0.38) * 1.75, 0.0, 1.0);

  // 4. Channel A: Smooth multi-octave periodic fBm value noise in [0, 1] (mean 0.5)
  let s0 = vnoise3_periodic(uvw * 4.0,  4,  0x6a09e667u) - 0.5;
  let s1 = vnoise3_periodic(uvw * 8.0,  8,  0xbb67ae85u) - 0.5;
  let s2 = vnoise3_periodic(uvw * 16.0, 16, 0x1f83d9abu) - 0.5;
  let ch_a = clamp(0.5 + (0.58 * s0 + 0.28 * s1 + 0.14 * s2) * 1.45, 0.0, 1.0);

  textureStore(out_tex, vec3<i32>(gid), vec4<f32>(ch_r, ch_g, ch_b, ch_a));
}
