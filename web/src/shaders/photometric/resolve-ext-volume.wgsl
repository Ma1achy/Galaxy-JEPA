// #import ./splat-types.wgsl

// Pass 1d: Resolves fixed-point atomic `ext_accum` (96x96x64) into `ext3d_out` (`rgba16float` 3D texture),
// computes a 7-tap 3D cross cone-smoothed kappa_V in `.g` for soft bulge area-light penumbrae
// (respecting Cascade 0 [1..30] and Cascade 1 [33..62] guard planes z in {0, 31, 32, 63}),
// and clears `ext_accum` back to 0u in-place for the next frame!

@group(0) @binding(0) var<storage, read_write> ext_accum: array<u32>;
@group(0) @binding(1) var ext3d_out: texture_storage_3d<rgba16float, write>;

var<workgroup> sh_vox: array<f32, 216>; // 6x6x6 shared tile with 1-voxel halo

fn vox_index(x: u32, y: u32, z: u32) -> u32 {
  return (z * EXT_VOL_NY + y) * EXT_VOL_NX + x;
}

fn is_guard_slice(z: i32) -> bool {
  return z <= 0 || z == 31 || z == 32 || z >= 63;
}

fn read_kappa_clamped(ix: i32, iy: i32, iz: i32, z_is_casc1: bool) -> f32 {
  if (is_guard_slice(iz)) {
    return 0.0;
  }
  let z_lo = select(1, 33, z_is_casc1);
  let z_hi = select(30, 62, z_is_casc1);
  if (iz < z_lo || iz > z_hi || ix < 0 || ix >= i32(EXT_VOL_NX) || iy < 0 || iy >= i32(EXT_VOL_NY)) {
    return 0.0;
  }
  return f32(ext_accum[vox_index(u32(ix), u32(iy), u32(iz))]) * (1.0 / 4096.0);
}

@compute @workgroup_size(4, 4, 4)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(local_invocation_index) tid: u32,
) {
  let base_x = i32(wid.x * 4u);
  let base_y = i32(wid.y * 4u);
  let base_z = i32(wid.z * 4u);
  let z_is_casc1 = base_z >= 32;

  // Cooperatively populate 6x6x6 shared halo (216 entries across 64 threads = 3..4 loads/thread)
  for (var idx: u32 = tid; idx < 216u; idx = idx + 64u) {
    let hx = i32(idx % 6u) - 1;
    let hy = i32((idx / 6u) % 6u) - 1;
    let hz = i32(idx / 36u) - 1;
    sh_vox[idx] = read_kappa_clamped(base_x + hx, base_y + hy, base_z + hz, z_is_casc1);
  }
  workgroupBarrier();

  let gx = base_x + i32(lid.x);
  let gy = base_y + i32(lid.y);
  let gz = base_z + i32(lid.z);
  if (gx >= i32(EXT_VOL_NX) || gy >= i32(EXT_VOL_NY) || gz >= i32(EXT_VOL_NZ)) {
    return;
  }

  let sx = lid.x + 1u;
  let sy = lid.y + 1u;
  let sz = lid.z + 1u;
  let c_idx = (sz * 6u + sy) * 6u + sx;

  var k_fine = 0.0;
  var k_cone = 0.0;
  if (!is_guard_slice(gz)) {
    k_fine = min(sh_vox[c_idx], 48.0);
    let nb =
      sh_vox[c_idx - 1u] + sh_vox[c_idx + 1u] +
      sh_vox[c_idx - 6u] + sh_vox[c_idx + 6u] +
      sh_vox[c_idx - 36u] + sh_vox[c_idx + 36u];
    k_cone = min(0.40 * k_fine + 0.10 * nb, 48.0);
  }

  textureStore(ext3d_out, vec3<i32>(gx, gy, gz), vec4<f32>(k_fine, k_cone, 0.0, 0.0));
  // Clear atomic accumulator in-place AFTER barrier so all 6x6x6 neighbor reads have completed!
  ext_accum[vox_index(u32(gx), u32(gy), u32(gz))] = 0u;
}
