// #import ../splat-types.wgsl

// S0.6 Gravitational Lensing Adapter: maps each lensed image Jacobian J = d(beta)/d(theta)
// directly onto ProjectedSplat2D via Sigma_lensed = J^-1 * Sigma_src * J^-T with flux scaled by |mu|
// (surface brightness conserved, zero stochastic dot duplication!).

struct LensImage {
  pos_mu: vec4<f32>, // xy = image screen pos (px), z = magnification |mu|, w = src_splat_idx (bitcast u32)
  jac: vec4<f32>,    // (j00, j01, j10, j11) = inverse Jacobian J^-1 mapping source -> image plane
}

struct LensUniform {
  count: u32,
  max_mu: f32,
  pad0: u32,
  pad1: u32,
}

@group(0) @binding(0) var<uniform> u_lens: LensUniform;
@group(0) @binding(1) var<storage, read> src_projected: array<ProjectedSplat2D>;
@group(0) @binding(2) var<storage, read> lens_images: array<LensImage>;
@group(0) @binding(3) var<storage, read_write> lensed_out: array<ProjectedSplat2D>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= u_lens.count) { return; }

  let img = lens_images[i];
  let src_idx = bitcast<u32>(img.pos_mu.w);
  let sp = src_projected[src_idx];
  let mu = min(abs(img.pos_mu.z), u_lens.max_mu);

  // Reconstruct source 2x2 covariance Sigma_src from stored inv_cov
  let ic = sp.inv_cov_norm;
  let inv_det = max(ic.x * ic.z - ic.y * ic.y, 1e-10);
  let s00 = ic.z / inv_det;
  let s01 = -ic.y / inv_det;
  let s11 = ic.x / inv_det;

  // Apply tangential/radial shear: Sigma_lensed = A * Sigma_src * A^T where A = J^-1
  let a00 = img.jac.x; let a01 = img.jac.y;
  let a10 = img.jac.z; let a11 = img.jac.w;
  let t00 = a00 * s00 + a01 * s01;
  let t01 = a00 * s01 + a01 * s11;
  let t10 = a10 * s00 + a11 * s01;
  let t11 = a10 * s01 + a11 * s11;

  let l00 = max(t00 * a00 + t01 * a01, 0.25);
  let l01 = t00 * a10 + t01 * a11;
  let l11 = max(t10 * a10 + t11 * a11, 0.25);
  let det = max(l00 * l11 - l01 * l01, 1e-6);

  let q_max = sp.flux_qmax.w;
  let sq = sqrt(max(q_max, 9.0));
  let ext = vec2<f32>(max(sq * sqrt(l00), 1.0), max(sq * sqrt(l11), 1.0));
  let norm_new = 1.0 / (6.28318530718 * sqrt(det));

  lensed_out[i] = ProjectedSplat2D(
    vec4<f32>(img.pos_mu.x, img.pos_mu.y, ext.x, ext.y),
    vec4<f32>(l11 / det, -l01 / det, l00 / det, norm_new),
    vec4<f32>(sp.flux_qmax.xyz * mu, q_max),
  );
}
