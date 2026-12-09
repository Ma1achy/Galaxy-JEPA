// #import ./rng.wgsl

const STREAM_PHOTO_NOISE: u32 = 69u;

fn corner_3d(ix: i32, iy: i32, iz: i32, seed: u32, salt: u32) -> f32 {
  let d = ((seed & 0xffffu) << 16u) | ((salt & 0xffu) << 8u) | STREAM_PHOTO_NOISE;
  let h = pcg4d(vec4<u32>(bitcast<u32>(ix), bitcast<u32>(iy), bitcast<u32>(iz), d));
  return f32(h.x >> 8u) * (1.0 / 16777216.0);
}

fn vnoise3d(p: vec3<f32>, seed: u32, salt: u32) -> f32 {
  let fl = floor(p);
  let fr = p - fl;
  let u = fr * fr * (vec3<f32>(3.0) - 2.0 * fr);
  let ix = i32(fl.x);
  let iy = i32(fl.y);
  let iz = i32(fl.z);

  let c000 = corner_3d(ix, iy, iz, seed, salt);
  let c100 = corner_3d(ix + 1, iy, iz, seed, salt);
  let c010 = corner_3d(ix, iy + 1, iz, seed, salt);
  let c110 = corner_3d(ix + 1, iy + 1, iz, seed, salt);
  let c001 = corner_3d(ix, iy, iz + 1, seed, salt);
  let c101 = corner_3d(ix + 1, iy, iz + 1, seed, salt);
  let c011 = corner_3d(ix, iy + 1, iz + 1, seed, salt);
  let c111 = corner_3d(ix + 1, iy + 1, iz + 1, seed, salt);

  let x00 = mix(c000, c100, u.x);
  let x10 = mix(c010, c110, u.x);
  let x01 = mix(c001, c101, u.x);
  let x11 = mix(c011, c111, u.x);
  let y0 = mix(x00, x10, u.y);
  let y1 = mix(x01, x11, u.y);
  return mix(y0, y1, u.z);
}

fn fbm3d(p: vec3<f32>, seed: u32, salt: u32) -> f32 {
  var acc = 0.0;
  var amp = 0.5714286;
  var freq = 1.0;
  var norm = 0.0;
  for (var o: u32 = 0u; o < 3u; o = o + 1u) {
    acc = acc + amp * vnoise3d(p * freq, seed, salt + o);
    norm = norm + amp;
    amp = amp * 0.5;
    freq = freq * 2.03;
  }
  return acc / max(norm, 1e-6);
}
