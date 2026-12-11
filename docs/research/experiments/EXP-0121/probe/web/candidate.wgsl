fn phase_from_seed_u32(seed_u: u32) -> vec3<f32> {
  var h1 = (seed_u ^ 0x9e3779b9u) * 1664525u + 1013904223u;
  h1 = h1 ^ (h1 >> 16u);
  var h2 = (h1 ^ 0x85ebca6bu) * 1664525u + 1013904223u;
  h2 = h2 ^ (h2 >> 16u);
  var h3 = (h2 ^ 0xc2b2ae35u) * 1664525u + 1013904223u;
  h3 = h3 ^ (h3 >> 16u);
  let k = 6.28318530718 / 16777216.0;
  return vec3<f32>(
    f32(h1 >> 8u) * k - 3.14159265,
    f32(h2 >> 8u) * k - 3.14159265,
    f32(h3 >> 8u) * k - 3.14159265,
  );
}

// Aperiodic 32-bit integer lattice hash in [0, 1) (bit-identical to Python renderer.py)
fn hash3_u01(x: u32, y: u32, z: u32, salt: u32) -> f32 {
  var h = x * 374761393u + y * 668265263u + z * 2246822519u + salt * 3266489917u;
  h = (h ^ (h >> 15u)) * 2246822519u;
  h = (h ^ (h >> 13u)) * 3266489917u;
  h = h ^ (h >> 16u);
  return f32(h >> 8u) * (1.0 / 16777216.0);
}

// Aperiodic 3D trilinear smooth value noise in [0, 1) (zero periodic sine/corduroy moire; shared with Python)
fn vnoise3_f32(p: vec3<f32>, salt: u32) -> f32 {
  let ps = max(p + vec3<f32>(128.0), vec3<f32>(0.0));
  let ip = floor(ps);
  let f = ps - ip;
  let w = f * f * (vec3<f32>(3.0) - 2.0 * f);
  let ix = u32(ip.x);
  let iy = u32(ip.y);
  let iz = u32(ip.z);

  let c000 = hash3_u01(ix,      iy,      iz,      salt);
  let c100 = hash3_u01(ix + 1u, iy,      iz,      salt);
  let c010 = hash3_u01(ix,      iy + 1u, iz,      salt);
  let c110 = hash3_u01(ix + 1u, iy + 1u, iz,      salt);
  let c001 = hash3_u01(ix,      iy,      iz + 1u, salt);
  let c101 = hash3_u01(ix + 1u, iy,      iz + 1u, salt);
  let c011 = hash3_u01(ix,      iy + 1u, iz + 1u, salt);
  let c111 = hash3_u01(ix + 1u, iy + 1u, iz + 1u, salt);

  let cx00 = mix(c000, c100, w.x);
  let cx10 = mix(c010, c110, w.x);
  let cx01 = mix(c001, c101, w.x);
  let cx11 = mix(c011, c111, w.x);
  let cy0 = mix(cx00, cx10, w.y);
  let cy1 = mix(cx01, cx11, w.y);
  return mix(cy0, cy1, w.z);
}

fn eval_hii_shell_3d(u_loc: vec3<f32>, q_3d: f32, phase: vec3<f32>, detail: f32) -> f32 {
  if (detail <= 1e-4) {
    return 1.0;
  }
  let r_u = sqrt(max(q_3d, 0.0));
  let shell = 0.48 + 1.08 * smoothstep(0.08, 0.90, r_u);
  let p1 = u_loc * 2.15 + phase * 5.87;
  let n1 = vnoise3_f32(p1, 0xc2b2ae35u);
  let n2 = vnoise3_f32(p1 * 2.25 + vec3<f32>(n1 * 1.1, -n1 * 0.9, 3.7), 0x27d4eb2du);
  let b1 = 1.0 - abs(2.0 * n1 - 1.0);
  let b2 = 1.0 - abs(2.0 * n2 - 1.0);
  let froth = clamp((0.64 * b1 + 0.36 * b2) * 1.52, 0.22, 2.45);
  return max(mix(1.0, shell * froth, clamp(detail, 0.0, 1.35)), 0.0);
}


struct Fixture {
  coords:vec4<f32>,
  phase_input:vec4<u32>,
}
@group(0) @binding(0) var<storage,read> inputs:array<Fixture>;
@group(0) @binding(1) var<storage,read_write> outputs:array<vec4<f32>>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid:vec3<u32>){
  if(gid.x>=arrayLength(&inputs)){return;}
  let sample=inputs[gid.x];
  let d=unpack2x16float(pack2x16float(vec2<f32>(0,sample.coords.w))).y;
  let u=sample.coords.xyz;
  let q=dot(u,u);
  let span=eval_hii_shell_3d(u,q,phase_from_seed_u32(sample.phase_input.x),d);
  outputs[gid.x]=vec4<f32>(span,span*exp(-0.5*q),d,q);
}
