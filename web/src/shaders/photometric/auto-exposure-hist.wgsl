// #import ./splat-types.wgsl

// GPU Reduced-Resolution Log2-Luminance Histogram & Smooth Eye-Adaptation Auto-Exposure
//   - clear_lum_histogram: 1 workgroup (64 threads) clears the 64-bin histogram (<0.005 ms)
//   - build_lum_histogram: 16x16 workgroups sample 4x4-strided HDR linear radiance with
//     whole-frame, centre-weighted, or spot-on-galaxy metering (<0.04 ms at 1920x1080)
//   - adapt_auto_exposure: 1 workgroup (64 threads) computes percentile-clipped [P_low, P_high]
//     log-mean luminance and updates persistent GPU exposure state with asymmetric temporal
//     eye-adaptation (<0.01 ms, zero CPU readback stall!)

const HIST_BINS: u32 = 64u;
const HIST_MIN_LOG2: f32 = -14.0;
const HIST_MAX_LOG2: f32 = 8.0;

struct AutoExposureUniform {
  // x = enabled (0/1), y = metering_mode (0=whole, 1=centre, 2=spot_galaxy), z = low_pct, w = high_pct
  cfg0: vec4<f32>,
  // x = dt_sec, y = tau_brighten_sec, z = tau_darken_sec, w = target_key_lum
  cfg1: vec4<f32>,
  // x = min_mult, y = max_mult, z = manual_mult, w = base_display_gain
  cfg2: vec4<f32>,
  // x = spot_cx_px, y = spot_cy_px, z = spot_radius_px, w = reset_snap (1 = immediate)
  cfg3: vec4<f32>,
}

@group(0) @binding(0) var<uniform> obs: ObsUniform;
@group(0) @binding(1) var<uniform> u_ae: AutoExposureUniform;
@group(0) @binding(2) var<storage, read> fg_emission_ro: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> hist_bins: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> auto_exp_state: array<f32>;

var<workgroup> sh_bins: array<atomic<u32>, 64>;
var<workgroup> sh_counts: array<u32, 64>;

@compute @workgroup_size(64)
fn clear_lum_histogram(@builtin(local_invocation_index) tid: u32) {
  if (tid < HIST_BINS) {
    atomicStore(&hist_bins[tid], 0u);
  }
}

@compute @workgroup_size(16, 16)
fn build_lum_histogram(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_index) tid: u32,
) {
  if (tid < HIST_BINS) {
    atomicStore(&sh_bins[tid], 0u);
  }
  workgroupBarrier();

  if (u_ae.cfg0.x > 0.5) {
    let w_u = max(u32(obs.screen_cfg.x), 1u);
    let h_u = max(u32(obs.screen_cfg.y), 1u);
    let px = gid.x * 4u + 1u;
    let py = gid.y * 4u + 1u;

    if (px < w_u && py < h_u) {
      let em = max(fg_emission_ro[py * w_u + px].xyz, vec3<f32>(0.0));
      let c_w = em * obs.display_weights.xyz;
      let lum = 0.28 * c_w.x + 0.44 * c_w.y + 0.28 * c_w.z;

      let p_f = vec2<f32>(f32(px), f32(py));
      let scr = vec2<f32>(f32(w_u), f32(h_u));
      let mode = u32(round(u_ae.cfg0.y));
      var meter_w = 4u;

      if (mode == 1u) {
        // Centre-weighted Gaussian metering
        let uv_c = (p_f - 0.5 * scr) / max(0.5 * min(scr.x, scr.y), 1.0);
        let g = exp(-0.85 * dot(uv_c, uv_c));
        meter_w = u32(clamp(round(1.0 + 11.0 * g), 1.0, 12.0));
      } else if (mode == 2u) {
        // Spot metering centred on the projected target galaxy core
        let d_spot = (p_f - u_ae.cfg3.xy) / max(u_ae.cfg3.z, 24.0);
        let r2_s = dot(d_spot, d_spot);
        meter_w = select(0u, u32(clamp(round(12.0 * exp(-0.9 * r2_s)), 1.0, 12.0)), r2_s < 2.25);
      }

      if (meter_w > 0u) {
        var bin_idx = 0u;
        if (lum > exp2(HIST_MIN_LOG2)) {
          let t = clamp((log2(lum) - HIST_MIN_LOG2) / (HIST_MAX_LOG2 - HIST_MIN_LOG2), 0.0, 0.9999);
          bin_idx = 1u + u32(floor(t * f32(HIST_BINS - 1u)));
        }
        atomicAdd(&sh_bins[bin_idx], meter_w);
      }
    }
  }
  workgroupBarrier();

  if (tid < HIST_BINS) {
    let local_c = atomicLoad(&sh_bins[tid]);
    if (local_c > 0u) {
      atomicAdd(&hist_bins[tid], local_c);
    }
  }
}

@compute @workgroup_size(64)
fn adapt_auto_exposure(@builtin(local_invocation_index) tid: u32) {
  if (tid < HIST_BINS) {
    sh_counts[tid] = atomicLoad(&hist_bins[tid]);
  }
  workgroupBarrier();

  if (tid != 0u) {
    return;
  }

  let manual_mult = max(u_ae.cfg2.z, 1e-3);
  if (u_ae.cfg0.x < 0.5) {
    auto_exp_state[0] = manual_mult;
    auto_exp_state[1] = manual_mult;
    auto_exp_state[3] = 1.0;
    return;
  }

  var active_w: u32 = 0u;
  for (var b: u32 = 1u; b < HIST_BINS; b = b + 1u) {
    active_w = active_w + sh_counts[b];
  }

  let min_mult = max(u_ae.cfg2.x, 0.02);
  let max_mult = max(u_ae.cfg2.y, min_mult);
  var next_target = clamp(1.0, min_mult, max_mult);
  var metered_lum = 0.24;

  if (active_w >= 16u) {
    let w_f = f32(active_w);
    let lo_t = w_f * clamp(u_ae.cfg0.z, 0.05, 0.90);
    let hi_t = w_f * clamp(u_ae.cfg0.w, clamp(u_ae.cfg0.z, 0.05, 0.90) + 0.05, 0.999);
    let span_log2 = HIST_MAX_LOG2 - HIST_MIN_LOG2;

    var cum = 0.0;
    var sum_log2 = 0.0;
    var sum_w = 0.0;
    var p_hi_log2 = HIST_MIN_LOG2;

    for (var b: u32 = 1u; b < HIST_BINS; b = b + 1u) {
      let c = f32(sh_counts[b]);
      if (c <= 0.0) {
        continue;
      }
      let prev = cum;
      cum = cum + c;
      let t_bin = (f32(b) - 0.5) / f32(HIST_BINS - 1u);
      let b_log2 = HIST_MIN_LOG2 + t_bin * span_log2;
      if (prev < hi_t && cum >= hi_t) {
        p_hi_log2 = b_log2;
      }
      let seg_lo = max(prev, lo_t);
      let seg_hi = min(cum, hi_t);
      if (seg_hi > seg_lo) {
        let dw = seg_hi - seg_lo;
        sum_log2 = sum_log2 + dw * b_log2;
        sum_w = sum_w + dw;
      }
    }

    let mean_log2 = select(-3.0, sum_log2 / sum_w, sum_w > 0.0);
    metered_lum = exp2(0.72 * mean_log2 + 0.28 * (p_hi_log2 - 1.8));
    let base_gain = max(u_ae.cfg2.w, 1e-4);
    let raw_mult = max(u_ae.cfg1.w, 0.02) / max(metered_lum * base_gain, 1e-6);
    next_target = clamp(raw_mult, min_mult, max_mult);
  }

  let was_init = auto_exp_state[3] > 0.5 && u_ae.cfg3.w < 0.5;
  var cur_mult = select(next_target, max(auto_exp_state[0], 1e-4), was_init);
  var tgt_mult = select(next_target, max(auto_exp_state[1], 1e-4), was_init);

  if (!was_init) {
    auto_exp_state[0] = next_target;
    auto_exp_state[1] = next_target;
    auto_exp_state[2] = metered_lum;
    auto_exp_state[3] = 1.0;
    return;
  }

  // 0.8% log deadband eliminates micro-flicker from single stars crossing screen borders
  if (abs(log(next_target / tgt_mult)) > 0.008) {
    tgt_mult = next_target;
  }

  let dt = clamp(u_ae.cfg1.x, 0.0, 0.5);
  // Asymmetric adaptation: faster stopping-down into bright cores, smooth eye dark-adaptation into space
  let tau = select(max(u_ae.cfg1.y, 0.05), max(u_ae.cfg1.z, 0.05), tgt_mult > cur_mult);
  let alpha = 1.0 - exp(-dt / tau);
  let new_mult = clamp(exp(log(cur_mult) + (log(tgt_mult) - log(cur_mult)) * alpha), min_mult, max_mult);

  auto_exp_state[0] = new_mult;
  auto_exp_state[1] = tgt_mult;
  auto_exp_state[2] = metered_lum;
  auto_exp_state[3] = 1.0;
}
