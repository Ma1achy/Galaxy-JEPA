
@group(0) @binding(0) var<uniform> config: vec4<u32>;
@group(0) @binding(1) var<storage,read_write> totals: array<f32>;

@compute @workgroup_size(256,1,1)
fn main(@builtin(global_invocation_id) invocation: vec3<u32>,
        @builtin(local_invocation_index) lane: u32,
        @builtin(workgroup_id) group: vec3<u32>) {
  var key=invocation.x+1u;
  var result=0.0;
  let keep = config.x == 3u || (config.x == 1u && group.x % 2u == 0u) ||
      (config.x == 2u && lane % 2u == 0u);
  let q_max_k=select(-1.0, 1e8, keep);
  for(var j=0u;j<80u;j+=1u) {
    key=key*1664525u+1013904223u;
    let x=f32(key&255u)*0.0078125-1.0;
    let y=f32((key>>12u)&255u)*0.0078125-1.0;
    let o_tilde=vec3<f32>(x,y,0.125*x);
    let d_tilde=vec3<f32>(1.0+x,0.5*y,1.125-0.25*x);
    let sqrt_d_v_norm2=sqrt(dot(vec3<f32>(x,y,1),vec3<f32>(x,y,1)));
    let dt_norm2=max(dot(d_tilde,d_tilde),1e-12);
    let inv_dt_norm=inverseSqrt(dt_norm2);
    let t_star=-dot(o_tilde,d_tilde)/dt_norm2;
    let u_loc=o_tilde+t_star*d_tilde;
    let chord_len=sqrt_d_v_norm2*inv_dt_norm;
    let q_perp=dot(u_loc,u_loc);
    if (q_perp<=q_max_k) {

      result+=chord_len/(1.0+q_perp);
    }
  }
  totals[invocation.x]=result;
}
