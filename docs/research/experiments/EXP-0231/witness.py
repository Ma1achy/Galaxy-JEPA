"""Scene-space curvature versus matched fixed-order control, safe CPU component scope."""
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.special import ndtr

here = Path(__file__).resolve().parent
work, p0208 = map(Path,sys.argv[1:3])
refs = work/"tools/realism_loop"
sys.path[:0] = [str(refs),str(p0208)]
from detector_psf_reference import integrate_detector_pixels
from gaussian_transport_reference import gaussian_ray_optical_depth
from profiles import profile_cut

names = ("gaussian_transport_reference.py","detector_psf_reference.py")
sources = {name:sha256((refs/name).read_bytes()).hexdigest() for name in names}
source_files = ["web/src/photometric/subsystems/hii-nebulae.ts",
                "web/src/photometric/subsystems/fractal-dust.ts",
                "docs/research/experiments/EXP-0162/README.md",
                "docs/research/experiments/EXP-0179/README.md"]
source_audit = {name:sha256((work/name).read_bytes()).hexdigest() for name in source_files}
design_bytes = (here/"design.json").read_bytes()
design_sha = sha256(design_bytes).hexdigest()
assert (here/"design.sha256").read_text().split()[0]==design_sha
g = json.loads(design_bytes)
cut_design = json.loads((p0208/"design.json").read_text())
fine = g["fine_sampling_arcsec"]
detector = g["detector_sampling_arcsec"]
n = g["fine_stamp_side_samples"]
origin = n//2
fine_axis = (np.arange(n)-origin)*fine
xc = g["centre_x_arcsec"]
screen_axes = np.array(g["screen_gaussian_sigma_xyz_scene_units"])
screen_center = np.array([xc,0.,0.])
sample_start,sample_stop,sample_step = g["profile_y_arcsec"]
y = np.linspace(sample_start,sample_stop,round((sample_stop-sample_start)/sample_step)+1)
window = [((y>=lo-1e-10)&(y<=hi+1e-10)) for lo,hi in g["primary_ridge_windows_y_arcsec"]]
side = np.abs(y)>=cut_design["background_sideband_min_absolute_y_arcsec"]-1e-8
sheet_y = np.array(g["sheet_projected_ridge_y_arcsec"])
along = np.exp(-.5*(fine_axis/g["sheet_intrinsic_along_sigma_arcsec"])**2)
across = np.exp(-.5*((fine_axis[None,:]-sheet_y[:,None])*2.354820045/g["sheet_intrinsic_cross_fwhm_arcsec"])**2)
intrinsic = across[:,:,None]*along[None,None,:]
bend = g["sheet_depth_half_range_scene_units"]*np.tanh(fine_axis/g["sheet_depth_tanh_scale_arcsec"])
depths = {"crossing":np.stack((bend,-bend)),
          "fixed_order":np.stack((-abs(bend),abs(bend)))}
assert np.array_equal(np.sort(depths["crossing"],axis=0),np.sort(depths["fixed_order"],axis=0))
gauss_nodes,weights = hermgauss(5)
offsets = gauss_nodes*np.sqrt(2)*g["sheet_depth_sigma_scene_units"]
weights /= np.sqrt(np.pi)

def projection(branch,eye,tau):
    gains = np.zeros_like(intrinsic)
    tau_cross_check = 0.
    direction = np.array([0.,0.,-np.sign(eye)])
    scale = tau/(np.sqrt(2*np.pi)*screen_axes[2])
    ray_origin = np.column_stack((np.zeros(n),fine_axis,np.full(n,eye)))
    for s in range(2):
        for idx,x in enumerate(xc+fine_axis):
            ray_origin[:,0] = x
            depth = depths[branch][s,idx]
            for dz,w in zip(offsets,weights):
                source = depth+dz
                dist = (source-eye)*direction[2]
                measured = gaussian_ray_optical_depth(ray_origin,direction,screen_center,screen_axes,np.eye(3),
                                                       scale,stop=dist)
                across_xy = np.exp(-.5*(((x-xc)/screen_axes[0])**2+(fine_axis/screen_axes[1])**2))
                independent = tau*across_xy*abs(ndtr(source/screen_axes[2])-ndtr(eye/screen_axes[2]))
                tau_cross_check = max(tau_cross_check,float(np.max(np.abs(measured-independent))))
                gains[s,:,idx] += w*np.exp(-measured)
    assert tau_cross_check<1e-12
    return intrinsic*gains,tau_cross_check

def detector_image(image,fwhm,phase):
    # Correct the Gaussian optical variance for the detector box second moment.
    opt_sigma = np.sqrt((fwhm/2.354820045)**2-detector**2/12)
    opt = gaussian_filter(image,opt_sigma/fine,mode="constant",truncate=5)
    integrated = integrate_detector_pixels(opt*fine**2,detector/fine,np.array(phase)/fine)
    return integrated/detector**2,float(integrated.sum()/(image.sum()*fine**2))

def cuts(det,phase):
    positions = []
    for x in g["fixed_cut_x_arcsec"]:
        xs = x+np.array(g["fixed_cut_x_samples_relative_arcsec"])
        xx,yy = np.meshgrid(xs,y)
        coords = [(yy-phase[1])/detector+origin,(xx-xc-phase[0])/detector+origin]
        values = map_coordinates(det,coords,order=1,mode="constant")
        positions.append(values.mean(axis=1))
    return positions

def assessment(samples):
    residual = samples-np.polyval(np.polyfit(y[side],samples[side],1),y)
    with_linear_continuum = samples + .40*y + 2.
    nuisance_residual = with_linear_continuum-np.polyval(np.polyfit(y[side],with_linear_continuum[side],1),y)
    assert np.max(np.abs(residual-nuisance_residual)) < 1e-12
    values = [float(np.max(residual[w])) for w in window]
    assert min(values)>0
    log_ratio = float(np.log(values[1]/values[0]))
    return {"y_arcsec":y.tolist(),"brightness":samples.tolist(),
            "fixed_sideband_residual":residual.tolist(),"window_peaks":values,
            "log_upper_to_lower":log_ratio,"inherited_peak_status":profile_cut(y,samples,np.ones(len(y),dtype=bool),cut_design)["status"]}

all_cases = []
max_tau_residual,max_x_column_error,max_energy_loss = 0.,0.,0.
point_fwhm = []
for psf,phase in product(g["common_effective_psf_fwhm_arcsec"],g["detector_phases_xy_arcsec"]):
    point = np.zeros((n,n))
    point[origin,origin]=1
    det,flux = detector_image(point,psf,phase)
    t = det[origin]
    right = t[origin:]
    left = t[:origin+1][::-1]
    def radius(side_signal):
        k = np.flatnonzero(side_signal<=np.max(t)/2)[0]
        return detector*(k-1+((side_signal[k-1]-.5*np.max(t))/(side_signal[k-1]-side_signal[k])))
    width = radius(left)+radius(right)
    assert abs(width-psf)<.025
    assert abs(flux-1)<1e-11
    point_fwhm.append({"requested":psf,"phase_xy":phase,"detector_row_FWHM":float(width),"energy_fraction":flux})
for tau,eye in product([g["main_minor_axis_infinite_optical_depth"],*g["stress_minor_axis_optical_depth"]],[-4.,4.]):
    native = {branch:projection(branch,eye,tau) for branch in depths}
    max_tau_residual = max(max_tau_residual,*[e for _,e in native.values()])
    ach = [components.sum(axis=0) for components,_ in native.values()]
    same_column = np.max(np.abs(ach[0].sum(axis=0)-ach[1].sum(axis=0)))
    max_x_column_error = max(max_x_column_error,float(same_column))
    assert same_column<1e-10
    if tau==0:
        assert np.array_equal(*ach)
    for psf,phase in product(g["common_effective_psf_fwhm_arcsec"],g["detector_phases_xy_arcsec"]):
        row = {"tau":tau,"eye_z":eye,"psf":psf,"phase_xy":phase,"branches":{}}
        images = []
        for branch,(components,_) in native.items():
            image,flux_ratio = detector_image(components.sum(axis=0),psf,phase)
            max_energy_loss = max(max_energy_loss,abs(1-flux_ratio))
            images.append(image)
            samples = list(map(assessment,cuts(image,phase)))
            row["branches"][branch] = samples
        if tau==0:
            assert np.array_equal(*images)
        if len(sys.argv)>3 and eye==-4 and tau==g["main_minor_axis_infinite_optical_depth"] and psf==.30 and phase==[0,0]:
            out = Path(sys.argv[3])
            np.savez_compressed(out,crossing=images[0],fixed_order=images[1],intrinsic=intrinsic.sum(axis=0),
                                bending_depth=depths["crossing"],fixed_depth=depths["fixed_order"],fine_axis=fine_axis)
        all_cases.append(row)

checks = []
for row in all_cases:
    if row["tau"]!=g["main_minor_axis_infinite_optical_depth"]:
        continue
    actual = [item["log_upper_to_lower"] for item in row["branches"]["crossing"]]
    control = [item["log_upper_to_lower"] for item in row["branches"]["fixed_order"]]
    passed = bool(actual[0]*actual[1]<0 and min(abs(np.array(actual)))>=np.log(1.25) and control[0]*control[1]>0)
    checks.append({"view":row["eye_z"],"psf":row["psf"],"phase_xy":row["phase_xy"],"crossing":actual,"fixed":control,"passed":passed})
assert all(r["passed"] for r in checks)
print(json.dumps({"state":"manufactured 3D scene and CPU transport only","design_sha256":design_sha,
                  "instrument_and_transport_refs":sources,"implementation_provenance":source_audit,
                  "fixed_cut_results":all_cases,"primary_checks":checks,
                  "native_per_x_total_flux_pair_max_residual":max_x_column_error,
                  "finite_ray_vs_closed_form_tau_max_residual":max_tau_residual,
                  "detector_integrated_energy_max_fractional_error":max_energy_loss,
                  "fixed_sidebands_exactly_remove_added_linear_continuum":True,
                  "zero_opacity_native_and_detector_images_exactly_equal":True,"point_beam_witness":point_fwhm},indent=2))
