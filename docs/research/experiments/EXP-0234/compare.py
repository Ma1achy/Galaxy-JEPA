"""Project the registered manufactured scene at fixed tilted sightlines."""
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.special import ndtr

WORK = Path(sys.argv[1]).resolve()
sys.path[:0] = [str(WORK/"tools/realism_loop"), str(WORK/"src")]
from detector_psf_reference import integrate_detector_pixels
from gaussian_transport_reference import gaussian_ray_optical_depth
from galaxy_jepa.splats.spectra import attenuation_curve_k_lambda

HERE = Path(__file__).resolve().parent
SOURCE = HERE/"source-design.json"
assert sha256(SOURCE.read_bytes()).hexdigest() == "cf08c664f2d1331d52fe107a427ef1522eebaf5e89b0e9c3eec2a69d14169e7f"
design = json.loads(SOURCE.read_text())
FINE = design["fine_sampling_arcsec"]
DET = design["detector_sampling_arcsec"]
SIDE = design["fine_stamp_side_samples"]
AXIS = (np.arange(SIDE)-SIDE//2)*FINE
WIDTH = design["sheet_intrinsic_cross_fwhm_arcsec"]/2.354820045
HEIGHT = design["sheet_depth_sigma_scene_units"]
SCREEN = np.asarray(design["screen_gaussian_sigma_xyz_scene_units"])
CURVE = attenuation_curve_k_lambda(np.array([.15,.55,.81,1.99]))
TAU_V = design["main_minor_axis_infinite_optical_depth"]
SHEETS = design["sheet_projected_ridge_y_arcsec"]
PSF = design["common_effective_psf_fwhm_arcsec"]
WAVELENGTHS = [.15,.55,.81,1.99]
PROFILE_AXIS = np.linspace(-1.3,1.3,27)
PROFILE_MASKS = [
    (PROFILE_AXIS>=lo-1e-10) & (PROFILE_AXIS<=hi+1e-10)
    for lo,hi in design["primary_ridge_windows_y_arcsec"]
]
SIDE_MASK = np.abs(PROFILE_AXIS)>=1-1e-10
MEASURE = np.log(1.25)


def geometry(angle, y_sigma, z_sigma):
    c = np.cos(angle)
    s = np.sin(angle)
    var_y = (c*y_sigma)**2 + (s*z_sigma)**2
    correlation = c*s*(y_sigma*y_sigma-z_sigma*z_sigma)/var_y
    conditional_sigma = y_sigma*z_sigma/np.sqrt(var_y)
    return c,s,np.sqrt(var_y),correlation,conditional_sigma


def source_projection(angle, branch):
    c,s,sky_width,correlation,depth_sigma = geometry(angle,WIDTH,HEIGHT)
    bend = design["sheet_depth_half_range_scene_units"]*np.tanh(AXIS/design["sheet_depth_tanh_scale_arcsec"])
    positions = (bend,-bend) if branch=="crossing" else (-np.abs(bend),np.abs(bend))
    x_envelope = np.exp(-.5*(AXIS/design["sheet_intrinsic_along_sigma_arcsec"])**2)
    for y0,z0 in zip(SHEETS,positions,strict=True):
        y_mean = c*y0-s*z0
        centre_depth = s*y0+c*z0
        offset = AXIS[:,None]-y_mean[None,:]
        intensity = (WIDTH/sky_width)*np.exp(-.5*(offset/sky_width)**2)*x_envelope[None,:]
        yield intensity, centre_depth, centre_depth+correlation*offset, depth_sigma


def dust_projection(angle, side):
    _,_,width,correlation,sigma = geometry(angle,SCREEN[1],SCREEN[2])
    mean = correlation*AXIS[:,None]
    projected = (TAU_V*sigma/SCREEN[2])*np.exp(
        -.5*((AXIS[:,None]/width)**2+(AXIS[None,:]/SCREEN[0])**2))
    eye = ndtr((4*side-mean)/sigma)
    return mean,sigma,projected,eye


def fields(angle, side, branch, order, scale):
    dust_mean, dust_sigma, full, eye_cdf = dust_projection(angle,side)
    xi, w = hermgauss(order)
    w = w/np.sqrt(np.pi)
    all_fields = {key:np.zeros((SIDE,SIDE)) for key in ("intrinsic","finite","conditional_mean","whole_column")}
    for intensity, centre, depth, sigma in source_projection(angle,branch):
        all_fields["intrinsic"] += intensity
        at_mean = full * np.abs(eye_cdf-ndtr((depth-dust_mean)/dust_sigma))
        all_fields["conditional_mean"] += intensity*np.exp(-scale*at_mean)
        full_until_far = full * (eye_cdf if side==1 else 1-eye_cdf)
        behind = np.where(side*centre<0,1.,np.where(centre==0,.5,0.))
        all_fields["whole_column"] += intensity*np.exp(-scale*full_until_far*behind)
        gains = np.zeros_like(intensity)
        for node, weight in zip(xi,w,strict=True):
            z = depth+np.sqrt(2)*sigma*node
            column = full*np.abs(eye_cdf-ndtr((z-dust_mean)/dust_sigma))
            gains += weight*np.exp(-scale*column)
        all_fields["finite"] += intensity*gains
    return all_fields


def verify_columns():
    rows = []
    for theta, side in product((0,12,-24),(-1,1)):
        angle = np.deg2rad(theta)
        c,s,_,_,_ = geometry(angle,SCREEN[1],SCREEN[2])
        sky = np.array([0.,c,-s])
        toward = np.array([0.,s,c])
        mean,sigma,full,eye_cdf = dust_projection(angle,side)
        for xi,yi,depth in [(181,209,-.22),(204,190,.37),(200,200,0.)]:
            point = np.array([AXIS[xi],0.,0.])+AXIS[yi]*sky+4*side*toward
            oracle = gaussian_ray_optical_depth(point,-side*toward,np.zeros(3),SCREEN,np.eye(3),
                        TAU_V/(np.sqrt(2*np.pi)*SCREEN[2]),stop=4-side*depth)
            column = full[yi,xi]*abs(eye_cdf[yi,0]-ndtr((depth-mean[yi,0])/sigma))
            rows.append(float(abs(oracle-column)))
    assert max(rows)<1e-12
    return max(rows)


def observables(image, fwhm, phase=(0.,0.)):
    sigma = np.sqrt((fwhm/2.354820045)**2-DET**2/12)
    optical = gaussian_filter(image,sigma/FINE,mode="constant",truncate=5)
    detector = integrate_detector_pixels(optical*FINE**2,DET/FINE,np.asarray(phase)/FINE)/DET**2
    ratios = []
    for x in design["fixed_cut_x_arcsec"]:
        x_rel = x-design["centre_x_arcsec"]
        xx,yy = np.meshgrid(x_rel+np.array(design["fixed_cut_x_samples_relative_arcsec"]),PROFILE_AXIS)
        samples = map_coordinates(detector,[(yy-phase[1])/DET+SIDE//2,(xx-phase[0])/DET+SIDE//2],order=1,mode="constant").mean(axis=1)
        residual = samples - np.polyval(np.polyfit(PROFILE_AXIS[SIDE_MASK],samples[SIDE_MASK],1),PROFILE_AXIS)
        local = np.zeros(len(residual),dtype=bool)
        local[1:-1] = (residual[1:-1]>residual[:-2]) & (residual[1:-1]>=residual[2:])
        peaks = [float(residual[mask & local].max(initial=0.)) for mask in PROFILE_MASKS]
        ratios.append(float(np.log(peaks[1]/peaks[0])) if min(peaks)>0 else None)
    if any(x is None for x in ratios) or min(abs(x) for x in ratios)<MEASURE:
        category = "abstain"
    elif ratios[0]*ratios[1]<0:
        category = "reversal"
    else:
        category = "consistent"
    return dict(ratios=ratios,category=category)


def main():
    base = fields(0,-1,"crossing",24,1)
    target = observables(base["finite"],.30)["ratios"]
    np.testing.assert_allclose(target,[-.9636,.9636],atol=.002,rtol=0)
    rows = []
    ref_flux = float(base["intrinsic"].sum())
    max_gh = 0.
    figure_rows = {}
    for theta,side in product((0,12,-12,24,-24),(-1,1)):
        angle = np.deg2rad(theta)
        for branch in ("crossing","fixed_order"):
            for wavelength,k in zip(WAVELENGTHS,CURVE,strict=True):
                maps = fields(angle,side,branch,24,k)
                low = fields(angle,side,branch,12,k)["finite"]
                max_gh = max(max_gh,float(np.max(np.abs(low-maps["finite"]))))
                assert np.isclose(maps["intrinsic"].sum(),ref_flux,rtol=5e-13)
                if wavelength==.55 and side==-1:
                    figure_rows[(theta,branch)] = maps["finite"]
                for fwhm,phase in product(PSF,design["detector_phases_xy_arcsec"]):
                    outcome = {method:observables(maps[method],fwhm,phase)
                               for method in ("finite","conditional_mean","whole_column","intrinsic")}
                    for method in ("conditional_mean","whole_column"):
                        outcome[method]["native_relative_L1"] = float(
                            np.abs(maps[method]-maps["finite"]).sum()/maps["finite"].sum())
                    rows.append(dict(angle_deg=theta,observer_side=side,branch=branch,lambda_um=wavelength,
                                     psf_fwhm_arcsec=fwhm,detector_phase_xy_arcsec=phase,results=outcome))
    neutral = fields(np.deg2rad(24),1,"fixed_order",24,0.)
    for key,img in neutral.items():
        np.testing.assert_allclose(img,neutral["intrinsic"],rtol=5e-15,atol=4e-16)
    if len(sys.argv)>2:
        np.savez_compressed(sys.argv[2],**{f"{k[0]}_{k[1]}":v for k,v in figure_rows.items()})
    print(json.dumps(dict(source_design_sha256=sha256(SOURCE.read_bytes()).hexdigest(),
                          finite_column_max_abs_residual=verify_columns(),quad_12_24_max_abs_image=max_gh,
                          reproduced_face_on_log_ratios=target,bands_and_extinction=list(zip(WAVELENGTHS,CURVE.tolist())),
                          cases=rows),indent=2))


if __name__=="__main__":
    main()
