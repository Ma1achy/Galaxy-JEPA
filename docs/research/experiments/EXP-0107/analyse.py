"""Compare six paired native F814W source margins with the isolated shader basis."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('capture',type=Path)
parser.add_argument('--figure',type=Path)
args = parser.parse_args()
base = args.capture
manifest_raw = (base/'output-manifest.json').read_bytes()
manifest = json.loads(manifest_raw)
profile = json.loads((base/'selection.json').read_bytes())
registered = manifest['captures']['628']
archive = json.loads((base/'exp0103-reference.json').read_bytes())['captures']['628']
old = json.loads((base/'reference-manifest.json').read_bytes())['captures']['control']['628']
scale = manifest['camera']['baseScale256'] * manifest['camera']['zoom'] * manifest['side']/256
arcsec_px = manifest['scenePixelArcsec']
n = manifest['side']
centre_canvas = (n-1)*.5
px_area = (256./n)**2
band = 2

def read_plane(name):
    data = (base/f'{name}-628.f32').read_bytes()
    assert sha256(data).hexdigest() == registered[name]['sha256']
    return np.frombuffer(data,dtype='<f4').reshape(3,n,n)[band].astype(float)

def smoothstep(lo,hi,x):
    t = np.clip((x-lo)/(hi-lo),0.,1.)
    return t*t*(3.-2.*t)

def moments(image, grid, nominal_centre, metric, area_sigma):
    total = image.sum()
    mean = (image[...,None]*grid).sum(axis=(0,1))/total
    delta = grid - mean
    covariance = np.einsum('ij,ija,ijb->ab',image,delta,delta)/total
    d0 = grid - nominal_centre
    radial = np.sqrt(np.maximum(np.einsum('...i,ij,...j->...',d0,metric,d0),0))*area_sigma
    order = np.argsort(radial.ravel(),kind='stable')
    p = image.ravel()[order]
    weights = (np.cumsum(p)-.5*p)/total
    selected = p>0
    part = np.interp(.5,weights[selected],radial.ravel()[order][selected])
    eigenvalues = np.linalg.eigvalsh(covariance)
    density_scalar = np.linalg.det(covariance)**.25
    return {'flux':float(total), 'centre_px':mean.tolist(),
            'offset_from_projected_centre_px':(mean-nominal_centre).tolist(),
            'sampled_peak':float(image.max()),
            'equivalent_axis_sigmas_px':np.sqrt(eigenvalues).tolist(),
            'covariance_axis_ratio':float(np.sqrt(eigenvalues[0]/eigenvalues[1])),
            'covariance_equivalent_FWHM_px':float(np.sqrt(8*np.log(2))*density_scalar),
            'half_light_parent_metric_equal_area_radius_px':float(part)}


assert registered['control']['sha256'] == registered['restore']['sha256'] == old
assert registered['without-base']['sha256'] == archive['without-base']['sha256']
assert registered['without-base-young']['sha256'] == registered['masked-restore']['sha256'] == archive['without-base-young']['sha256']
background = read_plane('without-base-young')
rows = []
if args.figure:
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(len(profile['slots']),3,figsize=(7.5,13.5),layout='constrained')
for row_index,target in enumerate(profile['slots']):
    slot = target['slot']
    projected = np.array(manifest['projectedWords'][str(slot)], dtype='<u4')
    p = projected.view('<f4').astype(float)
    q_max = p[3]
    kappa, detail = projected[7:8].view('<f2').astype(float)
    assert kappa <= 1e-5 and abs(q_max-6.2)<1e-5, (p,kappa)
    packed = int(projected[19])
    assert packed & 7 == 3
    single_tile = bool(packed & (1<<23))
    log_diam = (packed >> 24)/16
    fade = 1. - .94 * smoothstep(3.6,5.8,log_diam)
    warp_amp = 1.25 * smoothstep(2.6,5.0,log_diam)
    m = p.reshape(5,4)[1:4,:3]
    t = m[:,2]
    chord = 1./np.linalg.norm(t)
    tangent = t*chord
    b = (m[:,:2] - tangent[:,None]*(tangent@m[:,:2]))/scale
    metric = b.T@b
    area_sigma = np.linalg.det(metric)**(-.25)
    centre = p[:2]*scale+centre_canvas
    np.testing.assert_allclose(centre,target['pixel_centre_x_y'],atol=1e-4,rtol=0)
    delta = read_plane(f'restore-root-{slot}')-background
    a = np.abs(delta).sum()
    pos = np.round(centre).astype(int)
    lo = pos - 64
    hi = pos + 65
    crop = (slice(lo[1],hi[1]),slice(lo[0],hi[0]))
    raw = delta[crop]
    assert a > 0
    assert (a-np.abs(raw).sum())/a < 2e-6
    assert -np.clip(raw,None,0).sum()/a < 2e-6
    yy,xx = np.mgrid[lo[1]:hi[1],lo[0]:hi[0]]
    grid = np.stack((xx,yy),axis=-1).astype(float)
    dx = grid-centre
    q = np.einsum('...i,ij,...j->...',dx,metric,dx)
    ideal_basis = 1.364*np.exp(-1.1*q)+.247*np.exp(-.36*q)
    unbounded = p[18]*chord*px_area*ideal_basis
    tapered = unbounded*fade*(1.-smoothstep(.45*q_max,q_max,q))
    actual = np.maximum(raw,0.)
    sigma_analysis = 2.5 / (np.sqrt(8*np.log(2))*arcsec_px)
    matched_actual = gaussian_filter(actual,sigma_analysis,mode='constant')
    matched_tapered = gaussian_filter(tapered,sigma_analysis,mode='constant')
    if args.figure:
        crop_profile = np.s_[50:79,50:79]
        synthetic = tapered*(actual.sum()/tapered.sum())
        for index,image in enumerate((actual,synthetic,actual-synthetic)):
            ax = axes[row_index,index]
            if index == 2:
                vmax = .45*actual.max()
                ax.imshow(image[crop_profile],origin='lower',vmin=-vmax,vmax=vmax,cmap='RdBu_r')
            else:
                ax.imshow(image[crop_profile],origin='lower',vmin=0,vmax=actual.max(),cmap='gray')
            ax.set(xticks=[],yticks=[])
            if row_index == 0:
                ax.set_title(('Measured native','Tapered analytic, matched flux','Signed residual')[index])
            if index == 0:
                ax.set_ylabel(str(slot)+' '+target['diameter_bin']+' '+target['brightness_group'])
    norm_l1 = lambda left, right: float(np.abs(left/left.sum()-right/right.sum()).sum())
    rows.append({
        **target,
        'projected_pixel_centre_x_y':centre.tolist(),
        'projected_subpixel_phase_x_y':(centre-np.floor(centre)).tolist(),
        'root_projection':{'q_max':q_max,'micro_detail_raw_from_half':detail,
                           'turbulence_seed_u32':int(projected[15]),
                           'single_tile_flag':single_tile,'orthographic_chord':chord,
                           'rounded_log2_diameter_px':log_diam,'cluster_unresolved_fade':float(fade),
                           'texture_warp_scale':float(warp_amp),'analytic_axis_area_equivalent_sigma_px':area_sigma},
        'native':moments(actual,grid,centre,metric,area_sigma),
        'analytic_unbounded':moments(unbounded,grid,centre,metric,area_sigma),
        'analytic_taper_fade':moments(tapered,grid,centre,metric,area_sigma),
        'matched_native':moments(matched_actual,grid,centre,metric,area_sigma),
        'matched_analytic_taper_fade':moments(matched_tapered,grid,centre,metric,area_sigma),
        'native_to_analytic_taper_fade_flux_ratio':float(actual.sum()/tapered.sum()),
        'native_to_analytic_taper_fade_shape_L1':norm_l1(actual,tapered),
        'matched_to_analytic_taper_fade_shape_L1':norm_l1(matched_actual,matched_tapered),
        'native_to_intrinsic_F814W_flux_ratio':float(actual.sum()/target['unattenuated_intrinsic_f814w_nmgy']),
        'native_margin_outside_129px_crop_L1_fraction':float((a-np.abs(raw).sum())/a)
    })
if args.figure:
    figure.suptitle('EXP-0107 · Native F814W isolated young cluster profiles')
    figure.savefig(args.figure,dpi=130)
print(json.dumps({
    'manifest_sha256':sha256(manifest_raw).hexdigest(),
    'analysis_psf_fwhm_arcsec':2.5,
    'analysis_grid_arcsec_per_pixel':arcsec_px,
    'selection_definition':profile['selection'],
    'scope':'Six admitted young cluster root margins in one fixed DEV camera, no projective rephasing or transfer inversion.',
    'profiles':rows,
},indent=2,allow_nan=False))
