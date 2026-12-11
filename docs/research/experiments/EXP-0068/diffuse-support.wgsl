// Conservative finite-f32 perspective support gate for diffuse 3D entries.
fn misses_guarded_diffuse_tile(o: vec3<f32>, d0: vec3<f32>, dx: vec3<f32>, dy: vec3<f32>, q: f32) -> bool {
  let ao = abs(o);
  let adxdy = abs(dx) + abs(dy);
  let peak_o = max(ao.x, max(ao.y, ao.z));
  let direction_limit = max(abs(d0), max(abs(dx), abs(dy)));
  if (!(peak_o <= 1048576.0 && all(direction_limit <= vec3<f32>(1048576.0)) && q >= 0.0 && q <= 64.0)) {
    return false;
  }

  let scale = abs(d0) + 15.0 * adxdy;
  let center = d0 + 7.5 * (dx + dy);
  let radius = 7.5 * adxdy + 8e-6 * (vec3<f32>(1.0) + scale);
  let d_max = abs(center) + radius;
  let d_min = max(abs(center) - radius, vec3<f32>(0.0));
  let hi = dot(d_max, d_max);
  let lo = dot(d_min, d_min);
  if (!(lo >= 2e-12 && hi <= 3.0 * lo)) {
    return false;
  }

  let c_center = cross(o, center);
  let c_radius = 7.5 * (abs(cross(o, dx)) + abs(cross(o, dy)));
  let scale_peak = max(scale.x, max(scale.y, scale.z));
  let c_pad = 1e-4 * (1.0 + peak_o * scale_peak);
  let c_lower = max(abs(c_center) - c_radius - vec3<f32>(c_pad), vec3<f32>(0.0));
  let q_radius = sqrt(q) + 2.5e-5 * (1.0 + sqrt(dot(o, o)));
  let threshold = 1.00001 * q_radius * q_radius * hi;
  return dot(c_lower, c_lower) > threshold;
}
