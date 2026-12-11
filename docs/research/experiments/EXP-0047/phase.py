"""Instrumental phase witnesses using the actual Mode B kernel builder, CPU only."""
import argparse
from dataclasses import replace
import hashlib
import inspect
import json
from pathlib import Path
from time import perf_counter

from astropy.io import fits
import numpy as np
from scipy.ndimage import map_coordinates

from tools.realism_loop import forward_model as candidate
from tools.realism_loop import legacy_forward_model as legacy

ARCSEC_PER_RAD = 206264.806247
PHASES = [[0.,0.],[.07,.11],[.125,.1875],[.25,0.],[.25,.25],[.37,-.19],[-.48,.48],[.5,.5]]
PHASE_CODE = '''        if phase != (0., 0.):
            phase_fine = (gx * phase[0] + gy * phase[1]) * oversamp
            pupil_c *= np.exp((2j * math.pi / n) * phase_fine)

'''


def phase_optics(module, phase):
    source = inspect.getsource(module.compute_fourier_pupil_psf)
    field = source.index('        field = np.fft.')
    scoped = dict(vars(module),phase=tuple(phase))
    exec(compile(source[:field]+PHASE_CODE+source[field:],str(module.__file__), 'exec'),scoped)
    return scoped['compute_fourier_pupil_psf']


def production_stamp(module, band, profile, pixel, phase):
    original = module.compute_fourier_pupil_psf
    module.compute_fourier_pupil_psf = phase_optics(module, phase)
    module._FOURIER_PSF_CACHE.clear()
    try:
        return module.build_instrument_psf_kernel(band,pixel,profile.spider_type,profile.moffat_beta,profile.spike_energy_frac)
    finally:
        module.compute_fourier_pupil_psf = original
        module._FOURIER_PSF_CACHE.clear()


def radius_fraction(axis, phase, circle_radius):
    ox, oy = np.meshgrid(axis - phase[0], axis - phase[1], indexing='xy')
    sub = (np.arange(13) + .5) / 13 - .5
    return np.mean((ox[:,:,None,None]+sub[None,None,:,None])**2+
                   (oy[:,:,None,None]+sub[None,None,None,:])**2 <= circle_radius**2, axis=(-2,-1))


def measure(stamp, phase, pixel, radius):
    img = stamp.astype(np.float64)
    axis = np.arange(img.shape[1])-img.shape[1]//2
    xx,yy = np.meshgrid(axis,axis,indexing='xy')
    retained = float(img.sum())
    img /= retained
    xy = np.array([(img*xx).sum(),(img*yy).sum()])
    width = np.sqrt([(img*(xx-xy[0])**2).sum(),(img*(yy-xy[1])**2).sum()])
    aperture = radius_fraction(axis, phase, radius / pixel)
    return {'retained_before_metric_norm':retained,'xy':xy.tolist(),
            'centroid_residual_xy_pixels':(xy-phase).tolist(),
            'xy_rms_arcsec':(width*pixel).tolist(),'peak':float(img.max()),
            'EE':float((img*aperture).sum())}


def empirical_stamp(fields, offset, half):
    axis = np.arange(-half,half+1)
    xx,yy = np.meshgrid(50+(axis-offset[0])*4,50+(axis-offset[1])*4,indexing='xy')
    return [map_coordinates(field,[yy,xx],order=1,mode='constant',cval=0) for field in fields]


def grid_oversampling(module, band, profile, pixel):
    p = module.PUPIL_SPECS_BY_SPIDER[profile.spider_type]
    lam = band['effective_wavelength_um'] * (1+.5*p.filter_frac_bandwidth*np.linspace(-1,1,5))
    return np.ceil(p.aperture_diameter_m * pixel / (.46 * ARCSEC_PER_RAD * lam * 1e-6)).astype(int).tolist()


def centered_crop(img,half):
    c=len(img)//2
    return img[c-half:c+half+1,c-half:c+half+1]


def main(reference):
    bands = legacy.load_band_specs()
    with fits.open(reference) as hdus:
        fields = hdus[0].data.astype(np.float64)
    report = {}
    for label, survey, band_id, pixels, half, ee_radius in [
        ('SDSS_r_ModeA_384','sdss_dr17','sdss.r',.396*256/384,13,.6),
        ('SDSS_r_native','sdss_dr17','sdss.r',.396,11,.6),
        ('ACS_F814W_native','hst_archival','hst.acs.f814w',.05,11,.15),
        ('ACS_F814W_fine2','hst_archival','hst.acs.f814w',.025,11,.15),
    ]:
        profile=legacy.SURVEY_PROFILES[survey]
        band=bands[band_id]
        output={'pixels_arcsec':pixels,'EE_radius_arcsec':ee_radius,'half_width_pixels':half,
                'oversampling_per_wavelength_at_256':grid_oversampling(legacy,band,profile,pixels),
                'phases':[]}
        for xy in PHASES:
            variants={'phase_xy':xy}
            raw = {}
            for key, module in [('legacy',legacy),('candidate',candidate)]:
                start=perf_counter()
                kernel=production_stamp(module,band,profile,pixels,xy)
                elapsed=perf_counter()-start
                stamp=centered_crop(kernel,half)
                raw[key]=stamp/stamp.sum()
                variants[key]=measure(stamp,xy,pixels,ee_radius)
                variants[key]['build_ms']=elapsed*1000
                variants[key]['full_kernel_sum']=float(np.sum(kernel,dtype=np.float64))
                if xy == [0.,0.]:
                    exact=module.build_instrument_psf_kernel(band,pixels,profile.spider_type,profile.moffat_beta,profile.spike_energy_frac)
                    np.testing.assert_array_equal(kernel,exact)
                    module._FOURIER_PSF_CACHE.clear()
            variants['l1_psf_normalized']=float(abs(raw['legacy']-raw['candidate']).sum())
            if label=='ACS_F814W_native':
                measured=empirical_stamp(fields,xy,half)
                measures=[measure(stamp,xy,pixels,ee_radius) for stamp in measured]
                empirical=np.array([s/s.sum() for s in measured])
                variants['observed_acs_ePSF'] = {}
                for metric in ('xy','centroid_residual_xy_pixels','xy_rms_arcsec','peak','EE'):
                    variants['observed_acs_ePSF'][metric]=np.quantile([x[metric] for x in measures],[.05,.5,.95],axis=0).tolist()
                for key in ('legacy','candidate'):
                    variants[key]['l1_to_empirical_p05_median_p95'] = np.quantile(abs(empirical-raw[key]).sum(axis=(1,2)),[.05,.5,.95]).tolist()
            output['phases'].append(variants)
        report[label]=output
    # Exact production geometry including the registered F814W band, cardinal
    # pupil and unchanged integer and diagonal sample locations of the test.
    fence={}
    for key, module in [('legacy',legacy),('candidate',candidate)]:
        stamp=module.build_instrument_psf_kernel(bands['hst.acs.f814w'],.025,'4vane_0deg',spike_energy_frac=.08)
        i=len(stamp)//2
        fence[key]=float(stamp[i,i+14]/stamp[i+10,i+10])
    print(json.dumps({'reference_sha256':hashlib.sha256(reference.read_bytes()).hexdigest(),
                      'reference_fields':len(fields),'legacy_cardinal_ratio_threshold':2.5,
                      'cardinal_ratio':fence,'instruments':report},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('reference',type=Path)
    main(parser.parse_args().reference)
