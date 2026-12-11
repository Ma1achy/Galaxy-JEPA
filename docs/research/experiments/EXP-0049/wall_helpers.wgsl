fn normal_survival_wall(z: f32) -> f32 {
  let a = abs(z) * 0.7071067811865476;
  let t = 1.0 / (1.0 + 0.3275911 * a);
  let poly = (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t
    - 0.284496736) * t + 0.254829592) * t);
  let tail = 0.5 * poly * exp(-min(a * a, 80.0));
  return select(select(tail, 1.0 - tail, z < 0.0), 0.5, z == 0.0);
}

fn normal_span_wall(lo: f32, hi: f32) -> f32 {
  if (lo > 0.0) {
    return normal_survival_wall(lo) - normal_survival_wall(hi);
  }
  return normal_survival_wall(-hi) - normal_survival_wall(-lo);
}

fn hii_wall_ray_mean(s0: f32, gate_shift: f32, mu: f32, cut: f32, front: f32) -> f32 {
  let v2 = mu * mu;
  let width2 = 0.21 * 0.21;
  let inv_var = 1.0 / (width2 + v2);
  let sigma = 0.21 * sqrt(inv_var);
  let centre = mu * (0.50 - s0) * inv_var;
  let cut_z = (cut - centre) / sigma;
  let s_centre = (width2 * s0 + v2 * 0.50) * inv_var;
  let offset = (s_centre + gate_shift + 0.20) / 0.72;
  let slope = mu * sigma / 0.72;
  let posterior_mass = normal_survival_wall(cut_z);

  var gated_mass = 0.0;
  if (abs(slope) <= 1e-5) {
    gated_mass = posterior_mass * smoothstep(0.0, 1.0, offset);
  } else {
    let zero = -offset / slope;
    let one = (1.0 - offset) / slope;
    let lo = clamp(max(cut_z, min(zero, one)), -7.0, 7.0);
    let hi = clamp(max(zero, one), -7.0, 7.0);
    if (lo < hi) {
      let fa = 0.3989422804014327 * exp(-0.5 * lo * lo);
      let fb = 0.3989422804014327 * exp(-0.5 * hi * hi);
      let m0 = normal_span_wall(lo, hi);
      let m1 = fa - fb;
      let m2 = m0 + lo * fa - hi * fb;
      let m3 = (lo * lo + 2.0) * fa - (hi * hi + 2.0) * fb;
      let offset2 = offset * offset;
      let slope2 = slope * slope;
      gated_mass = (3.0 * offset2 - 2.0 * offset2 * offset) * m0
        + 6.0 * offset * slope * (1.0 - offset) * m1
        + 3.0 * slope2 * (1.0 - 2.0 * offset) * m2
        - 2.0 * slope2 * slope * m3;
    }
    if (slope > 0.0) {
      gated_mass += normal_survival_wall(max(cut_z, one));
    } else if (cut_z < one) {
      gated_mass += normal_span_wall(cut_z, one);
    }
  }

  let delta = s0 - 0.50;
  let wall = sigma * exp(-0.5 * delta * delta * inv_var)
    * clamp(gated_mass, 0.0, posterior_mass);
  return clamp(wall / front, 0.0, 1.0);
}
