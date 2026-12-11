"""Independent CPU witness for the live shader and the survey noise model."""
import argparse
from hashlib import sha256
import json
from math import erf, exp, floor, hypot, pi, sqrt
from pathlib import Path
import re
import sys

import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('worktree', type=Path)
args = parser.parse_args()
root = args.worktree.resolve()
sys.path.insert(0, str(root))
from tools.realism_loop.forward_model import SURVEY_PROFILES, generate_correlated_sky_noise

files = {
    'shader':'web/src/shaders/photometric/sky-and-lensing.wgsl',
    'renderer':'web/src/photometric/renderer.ts',
    'lensing':'web/src/photometric/lensing.ts',
    'forward_model':'tools/realism_loop/forward_model.py',
}
contents = {key:(root/path).read_bytes() for key,path in files.items()}
shader, renderer, lensing = (contents[key].decode() for key in ('shader','renderer','lensing'))
assert all(value in shader for value in (
    'let q_cell = floor(p_px / block_px);', 'let qxm_u = u32(max(q_cell.x - 1.0, 0.0));',
    'let qym_u = u32(max(q_cell.y - 1.0, 0.0));',
    'let g0 = (u0 - vec3<f32>(0.5)) * 3.4641016;',
    'let g_nb = ((u1 + u2) * 0.5 - vec3<f32>(0.5)) * 4.8989795;',
    'let sbf_str = max(u_sky.sky_fx_cfg.x, 0.55);',
    'obs.counts_pad.z == 1u && sbf_str > 0.01',
    'i_total = max(i_total + g_corr * total_sig, vec3<f32>(0.0));',
))
assert 'params.sbfStrength ?? 0.55 * wEll' in lensing
assert "obs.enableDetectorNoise ?? (obs.viewSurveyMode === 'mode_a' || !obs.viewSurveyMode ? false" in renderer
assert shader.index('Canonical full-scene Mode A linear flux readback') < shader.index('Optional Live Mode B Survey Post-Process')
settings = {int(idx):(float(block), float(mix)) for idx,block,mix in re.findall(
    r'mode_b_id == (\d+)u\) \{\s*//[^\n]+\n\s*block_px = (\d+\.\d+);[^}]+corr_mix = (\d+\.\d+);',shader)}
assert len(settings) == 7

def pcg3d_sky(x, y, seed):
    """PCG arithmetic is uint32 and update order follows WGSL."""
    def scramble(v):
        return v * np.uint32(1664525) + np.uint32(1013904223)
    x, y, z = (scramble(v) for v in (x, y, np.full_like(x, seed)))
    for stage in range(2):
        x = x + y*z
        y = y + z*x
        z = z + x*y
        if stage == 0:
            x, y, z = (v ^ (v >> np.uint32(16)) for v in (x,y,z))
    return np.stack([(v >> np.uint32(8)).astype(np.float32) / np.float32(16777216) for v in (x,y,z)])

def coefficients(mix):
    return (1.-mix)/hypot(1.-mix,mix), mix/hypot(1.-mix,mix)

def preview(side, block, mix, seed):
    a,b = coefficients(mix)
    coord = np.floor((np.arange(side,dtype=float)+.5) / block).astype(np.uint32)
    iy,ix = np.meshgrid(coord,coord,indexing='ij')
    ly,lx = np.meshgrid(np.maximum(coord.astype(int)-1,0).astype(np.uint32),
                        np.maximum(coord.astype(int)-1,0).astype(np.uint32),indexing='ij')
    seed ^= 0x4d4f4442
    u0 = pcg3d_sky(ix,iy,seed)
    ul = pcg3d_sky(lx,iy,seed)
    uu = pcg3d_sky(ix,ly,seed)
    value = a*(u0-.5)*np.float32(3.4641016) + b*((ul+uu)*.5-.5)*np.float32(4.8989795)
    return value

def corr(a,b):
    return float(np.corrcoef(a.ravel(),b.ravel())[0,1])

def summarize(value):
    x = value[...,8:-8,8:-8]
    return np.array([
        np.mean(x ** 2),
        corr(x[...,:,:-1],x[..., :,1:]),
        corr(x[...,1:,:-1],x[...,:-1,1:]),
        corr(x[...,:-1,:-1],x[...,1:,1:]),
        np.mean(x[...,:,:-1]==x[...,:,1:]),
        np.mean(value[...,:1,8:-8]**2),
        np.mean((value[...,0,0])**2),
        np.mean(np.maximum(x,0.)),
        np.mean(np.abs(x)>2.0),
    ])

cols = ['interior_second_moment','lag1_x_r','lag1_diagonal_minus_r','lag1_diagonal_plus_r',
        'horizontal_lag1_identical_fraction','first_row_second_moment','origin_second_moment',
        'zero_signal_clamp_mean_in_input_sigma','absolute_tail_gt2_fraction']

def clamp_standardized(z):
    a = sqrt(3.)
    uniform_mean = (z+a)**2 / (4*a) if z<a else z
    uniform_second = (z+a)**3 / (6*a) if z<a else z*z+1.
    cdf = .5 * (1.+erf(z/sqrt(2.)))
    pdf = exp(-.5*z*z) / sqrt(2.*pi)
    normal_mean = z*cdf + pdf
    normal_second = (z*z+1.)*cdf + z*pdf
    return {'signal_in_input_sigma':z,
            'uniform_bias_sigma':uniform_mean-z, 'uniform_clamp_probability':max((a-z)/(2*a),0.),
            'uniform_output_std_sigma':sqrt(uniform_second-uniform_mean**2),
            'normal_bias_sigma':normal_mean-z, 'normal_clamp_probability':1.-cdf,
            'normal_output_std_sigma':sqrt(normal_second-normal_mean**2)}

mappings = {1:'sdss_dr17', 2:'decals_dr10', 3:'hst_archival', 4:'jwst_phangs',
            5:'euclid_q1_ero', 6:'roman_wfi', 7:'galex_gr6_7'}
seeds = [1,7,101,628,714,941,56209,2231001]
side = 576
out = {'scope':'isolated noise algebra and CPU ports, with no GPU, scenes, or observational inputs',
       'source_sha256':{path:sha256(contents[key]).hexdigest() for key,path in files.items()},
       'preview_size':side, 'noise_seeds':seeds, 'numpy_version':np.__version__,
    'bright_edge_example_equal_sky_and_kernel':{
        'sky_variance_both_pixels':1., 'shot_variance_dark_pixel':0., 'shot_variance_bright_pixel':9.,
        'shared_noise_covariance_multiplier_of_kernel_r':sqrt(10.),
        'independent_sky_and_shot_covariance_multiplier_of_kernel_r':1.,
    },
       'mode_a_uniform_vs_gaussian_clamping':[clamp_standardized(z) for z in (0.,.5,1.,sqrt(3.),2.,3.)],
       'mode_a_uniform_unclamped_std':1., 'mode_a_uniform_unclamped_excess_kurtosis':-1.2,
       'mode_a_uniform_absolute_gt2_probability':0.,
       'normal_absolute_gt2_probability':1.-erf(sqrt(2.)), 'preview_sbf_strength_effective_at_requested_zero':.55,
       'mode_b':{}}
for mode, (block,mix) in settings.items():
    a,b = coefficients(mix)
    q = np.floor((np.arange(720)+.5)/block)
    same = np.mean(np.diff(q)==0)
    # Interior cell kernel coefficients: a at the centre; b/sqrt(2) left and above.
    boundary = 1. + sqrt(2.)*a*b
    origin = (a+sqrt(2.)*b)**2
    theory_r = same + (1.-same)*a*b/sqrt(2.)
    compiled = np.array([summarize(preview(side,block,mix,s)) for s in seeds])
    origin_pcg = np.array([pcg3d_sky(np.zeros((1,),np.uint32), np.zeros((1,),np.uint32),
                                   s ^ 0x4d4f4442) for s in range(2048)])
    origin_sample = (origin_pcg-.5)*(a*np.float32(3.4641016)+b*np.float32(4.8989795))
    sample = dict(zip(cols,compiled.mean(axis=0).tolist()))
    sample['origin_second_moment'] = float(np.mean(origin_sample**2))
    name = mappings[mode]
    profile = SURVEY_PROFILES[name]
    sky = generate_correlated_sky_noise(np.random.default_rng(628), (side,side), 1., profile.target_lag1_r)
    python = summarize(sky)
    out['mode_b'][name]={
        'preview_block_pixels':block, 'preview_corr_mix':mix,
        'preview_interior_cell_axial_lag1_r_theory':a*b/sqrt(2.),
        'preview_interior_cell_minus_diagonal_lag1_r_theory':b*b/2.,
        'preview_interior_cell_plus_diagonal_lag1_r_theory':0.,
        'preview_output_axial_lag1_r_theory':theory_r,
        'preview_first_row_variance_theory':boundary,
        'preview_upper_left_origin_variance_theory':origin,
        'preview_sample_mean_by_measure': sample,
        'preview_origin_samples':origin_sample.size,
        'python_target_axial_lag1_r':profile.target_lag1_r,
        'python_sky_sample':dict(zip(cols,python.tolist())),
    }
print(json.dumps(out, indent=2, allow_nan=False))
