// Upstream provenance: Ma1achy/Rosse main @ b06d21d6f0b946285b2f0af657aa45530b617ca8
// Bit-exact counter-based pcg4d RNG (Jarzynski & Olano, JCGT 2020).

fn pcg4d(key: vec4<u32>) -> vec4<u32> {
  var v = key * 1664525u + 1013904223u;
  v.x += v.y * v.w;
  v.y += v.z * v.x;
  v.z += v.x * v.y;
  v.w += v.y * v.z;
  v ^= v >> vec4<u32>(16u);
  v.x += v.y * v.w;
  v.y += v.z * v.x;
  v.z += v.x * v.y;
  v.w += v.y * v.z;
  return v;
}

fn rand_u32(seed: u32, stream: u32, index: u32, draw: u32) -> u32 {
  return pcg4d(vec4<u32>(seed, stream, index, draw)).x;
}

fn u32_to_unit(u: u32) -> f32 {
  return f32(u >> 8u) * (1.0 / 16777216.0);
}

fn rand_f32(seed: u32, stream: u32, index: u32, draw: u32) -> f32 {
  return u32_to_unit(rand_u32(seed, stream, index, draw));
}
