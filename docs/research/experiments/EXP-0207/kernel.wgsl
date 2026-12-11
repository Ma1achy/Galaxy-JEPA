struct Settings {
  words: array<vec4<u32>, 8>,
  eye: vec4<f32>,
}

struct Result {
  mask_low: u32,
  mask_high: u32,
  tau: f32,
  route: u32,
}

@group(0) @binding(0) var<storage, read> data: array<u32>;
@group(0) @binding(1) var<uniform> settings: Settings;
@group(0) @binding(2) var<storage, read_write> output: array<Result>;
override MODE: u32 = 0u;

fn cfg(i: u32) -> u32 {
  return settings.words[i / 4u][i % 4u];
}

fn v3_at(i: u32) -> vec3<f32> {
  return bitcast<vec3<f32>>(vec3<u32>(data[i], data[i + 1u], data[i + 2u]));
}

fn v4_at(i: u32) -> vec4<f32> {
  return bitcast<vec4<f32>>(vec4<u32>(data[i], data[i + 1u], data[i + 2u], data[i + 3u]));
}

fn box_hit(ray: vec3<f32>, lo: f32, hi: f32, a: vec3<f32>, b: vec3<f32>) -> bool {
  var start = lo;
  var end = hi;
  for (var dim = 0u; dim < 3u; dim++) {
    let d = ray[dim];
    let e = settings.eye[dim];
    if (abs(d) <= 1e-20) {
      if (e < a[dim] || e > b[dim]) { return false; }
    } else {
      let inv = 1.0 / d;
      let l = (a[dim] - e) * inv;
      let r = (b[dim] - e) * inv;
      start = max(start, min(l, r));
      end = min(end, max(l, r));
    }
  }
  return start <= end;
}

// The A&S approximation used by the renderer is evaluated as a direct
// complementary tail to avoid losing small positive finite intervals.
fn erfc_positive(x: f32) -> f32 {
  let t = 1.0 / (1.0 + 0.3275911 * x);
  let poly = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t -
    0.284496736) * t + 0.254829592) * t;
  return poly * exp(-min(x * x, 80.0));
}

fn normal_delta(a: f32, b: f32) -> f32 {
  let aa = a * 0.7071067811865475;
  let bb = b * 0.7071067811865475;
  if (aa >= 0.0) {
    return 0.5 * (erfc_positive(aa) - erfc_positive(bb));
  }
  if (bb <= 0.0) {
    return 0.5 * (erfc_positive(-bb) - erfc_positive(-aa));
  }
  return 1.0 - 0.5 * (erfc_positive(-aa) + erfc_positive(bb));
}

fn intersect(i: u32, ray: vec3<f32>, lo: f32, hi: f32, sum: ptr<function, Result>) {
  let f = i * 4u;
  let v = ray.x * v3_at(cfg(9u) + f) + ray.y * v3_at(cfg(10u) + f) + ray.z * v3_at(cfg(11u) + f);
  let origin_peak = v4_at(cfg(8u) + f);
  let o = origin_peak.xyz;
  let aa = dot(v, v);
  let peak_t = -dot(v, o) / aa;
  let p = o + v * clamp(peak_t, lo, hi);
  if (dot(p, p) > 36.0) { return; }
  if (i < 32u) {
    (*sum).mask_low |= 1u << i;
  } else {
    (*sum).mask_high |= 1u << (i - 32u);
  }
  let minimum = o + v * peak_t;
  let perpendicular_q2 = dot(minimum, minimum);
  let radius = sqrt(max(36.0 - perpendicular_q2, 0.0));
  let root_aa = sqrt(aa);
  let a = max((lo - peak_t) * root_aa, -radius);
  let b = min((hi - peak_t) * root_aa, radius);
  if (b > a) {
    let finite = origin_peak.w * (2.5066282746310002 / root_aa) * exp(-0.5 * perpendicular_q2);
    (*sum).tau += finite * max(normal_delta(a, b), 0.0);
  }
}

fn test_owner(i: u32, ray: vec3<f32>, lo: f32, hi: f32, sum: ptr<function, Result>) {
  let f = i * 4u;
  if (box_hit(ray, lo, hi, v3_at(cfg(6u) + f), v3_at(cfg(7u) + f))) {
    intersect(i, ray, lo, hi, sum);
  }
}

fn visit_bvh(ray: vec3<f32>, lo: f32, hi: f32, sum: ptr<function, Result>) {
  var todo: array<u32, 16>;
  todo[0] = 0u;
  var count = 1u;
  loop {
    if (count == 0u) { break; }
    count--;
    let j = todo[count] * 4u;
    if (!box_hit(ray, lo, hi, v3_at(cfg(12u) + j), v3_at(cfg(13u) + j))) { continue; }
    let m = cfg(14u) + j;
    if (data[m + 2u] != 0u) {
      let start = data[m];
      let leaf_count = data[m + 1u];
      for (var k = 0u; k < leaf_count; k++) {
        test_owner(data[cfg(15u) + start + k], ray, lo, hi, sum);
      }
    } else {
      // The bound is strict for the fixed verified EXP-0201 tree.
      // A violation is a failed benchmark, never a truncated accepted result.
      if (count + 2u > 16u) {
        (*sum).route = 3u;
        return;
      }
      todo[count] = data[m + 1u];
      todo[count + 1u] = data[m];
      count += 2u;
    }
  }
}

fn visit_csr(tile: u32, ray: vec3<f32>, lo: f32, hi: f32, sum: ptr<function, Result>) {
  let start = data[cfg(16u) + tile];
  let end = data[cfg(16u) + tile + 1u];
  for (var k = start; k < end; k++) {
    test_owner(data[cfg(17u) + k], ray, lo, hi, sum);
  }
}

@compute @workgroup_size(64)
fn run(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = id.x;
  if (i >= cfg(0u)) { return; }
  let data_ray = v4_at(cfg(2u) + i * 4u);
  let hi = bitcast<f32>(data[cfg(3u) + i * 4u]);
  let ray = data_ray.xyz;
  let lo = data_ray.w;
  let tile = data[cfg(4u) + i];
  var sum = Result(0u, 0u, 0.0, 0u);
  if (MODE == 0u) {
    for (var q = 0u; q < cfg(1u); q++) {
      intersect(q, ray, lo, hi, &sum);
    }
  } else if (MODE == 1u || tile == 0xffffffffu) {
    if (MODE != 1u) { sum.route = 1u; }
    visit_bvh(ray, lo, hi, &sum);
  } else if (MODE == 2u) {
    visit_csr(tile, ray, lo, hi, &sum);
  } else {
    let capacity = select(select(24u, 32u, MODE == 5u), 16u, MODE == 3u);
    let offset = select(select(cfg(20u), cfg(21u), MODE == 5u), cfg(19u), MODE == 3u);
    if (data[cfg(18u) + tile] > capacity || MODE == 6u) {
      sum.route = 2u;
      visit_csr(tile, ray, lo, hi, &sum);
    } else {
      for (var k = 0u; k < capacity; k++) {
        let owner = data[offset + tile * capacity + k];
        if (owner != 0xffffffffu) { test_owner(owner, ray, lo, hi, &sum); }
      }
    }
  }
  output[i] = sum;
}
