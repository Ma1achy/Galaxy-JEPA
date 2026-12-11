"""Controlled reproduction of the frozen cardinal spike probe."""
from dataclasses import replace
import argparse
import hashlib
import inspect
import json
import math
import subprocess
import sys
import types

import numpy as np
from astropy.io import fits
from scipy.ndimage import map_coordinates

from tools.realism_loop import forward_model as fm

SCALE = .025
ARCSEC_PER_RAD = 206264.806247
BANDS = fm.load_band_specs()
ACS = BANDS["hst.acs.f814w"]
SDSS = BANDS["sdss.r"]
CARDINAL = fm.PUPIL_SPECS_BY_SPIDER["4vane_0deg"]
ACS_OPTICS = fm.PUPIL_SPECS_BY_SPIDER["4vane_45deg_airy"]
ACS_CARDINAL = replace(ACS_OPTICS, spider_vanes=tuple((a-45, w, o) for a,w,o in ACS_OPTICS.spider_vanes))


def ratios(stamp, pixel_scale, rotation=0., frozen=False):
    c = (stamp.shape[-1]-1)/2 if stamp.shape[-1]%2 else stamp.shape[-1]//2
    theta = np.deg2rad(np.arange(4)*90 + rotation)
    radii = np.arange(.25,.4501,.005)
    def sample(r, phi):
        r,phi=np.broadcast_arrays(r,phi)
        y=c+np.sin(phi)*r/pixel_scale
        x=c+np.cos(phi)*r/pixel_scale
        return map_coordinates(stamp.astype(np.float64), [y,x], order=1)
    on=sample(.35+theta*0,theta)
    off=sample(.35+theta*0,theta+np.pi/4)
    ann_on=sample(radii[:,None],theta[None,:])
    ann_off=sample(radii[:,None],theta[None,:]+np.pi/4)
    result=dict(mean_matched_radius=float(on.mean()/off.mean()),
                mean_fixed_radial_window=float(ann_on.mean()/ann_off.mean()),
                one_pair_frozen_angular_geometry=float(sample(np.array([.35]),theta[:1])[0]/
                    sample(np.array([.25*math.sqrt(2)]),theta[:1]+np.pi/4)[0]))
    if frozen:
        i=int(c)
        result.update(on=float(stamp[i,i+14]),off=float(stamp[i+10,i+10]),
                      frozen_ratio=float(stamp[i,i+14]/stamp[i+10,i+10]))
    return result


def effective(pupil, band):
    airy=1.028*band["effective_wavelength_um"]*1e-6/pupil.aperture_diameter_m*ARCSEC_PER_RAD
    return replace(pupil, seeing_fwhm_arcsec=math.sqrt(max(band["typical_psf_fwhm_arcsec"]**2-airy**2,0)))


def build(pupil, band, scale=SCALE, n=256, halo=.06, beta=3., supersampling=1, rotate_opd=0.):
    optics=fm.compute_fourier_pupil_psf
    if rotate_opd:
        source=inspect.getsource(optics).replace("phi = np.arctan2(ny, nx)",
            f"phi = np.arctan2(ny, nx) - ({math.radians(rotate_opd)!r})")
        scope=dict(vars(fm))
        exec(compile(source,"<rotated optical reference>","exec"),scope)
        optics=scope["compute_fourier_pupil_psf"]
    raw,_,_=optics(pupil,band["effective_wavelength_um"],scale/supersampling,n,5)
    half=min(max(round(band["typical_psf_fwhm_arcsec"]/scale*12),15),48)
    c=n//2
    offset=(2*half+1)*supersampling//2
    cropped=raw[c-offset:c+offset+1,c-offset:c+offset+1]
    if supersampling>1:
        cropped=cropped.reshape(2*half+1,supersampling,2*half+1,supersampling).sum(axis=(1,3),dtype=np.float64)
    else:
        cropped=cropped.astype(np.float64)
    coords=np.arange(-half,half+1,dtype=np.float64)
    radius2=coords[:,None]**2+coords[None,:]**2
    denom=2*math.sqrt(2**(1/beta)-1)
    alpha=2.8*band["typical_psf_fwhm_arcsec"]/scale/denom
    wing=(1+radius2/alpha**2)**(-1.85)
    return ((1-halo)*cropped/cropped.sum()+halo*wing/wing.sum()).astype(np.float32)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("empirical")
    cli.add_argument("--history", action="store_true", help="Replay historical builders in the current worktree")
    path=cli.parse_args().empirical
    frozen=fm.build_instrument_psf_kernel(ACS,SCALE,"4vane_0deg",spike_energy_frac=.08)
    for a in (.001,.02,.048,.08,.2):
        trial=fm.build_instrument_psf_kernel(ACS,SCALE,"4vane_0deg",spike_energy_frac=a)
        assert np.array_equal(frozen,trial)
    hybrid=effective(CARDINAL,ACS)
    np.testing.assert_array_equal(frozen,build(hybrid,ACS))
    production=fm.build_instrument_psf_kernel(ACS,SCALE,"4vane_45deg_airy",3.5,.048)
    np.testing.assert_array_equal(production,build(effective(ACS_OPTICS,ACS),ACS,beta=3.5))
    own=effective(ACS_CARDINAL,ACS)
    modeled={
      "frozen_exact":ratios(frozen,SCALE,frozen=True),
      "hybrid_without_vanes":ratios(build(replace(hybrid,spider_vanes=()),ACS),SCALE,frozen=True),
      "hybrid_without_seeing":ratios(build(replace(hybrid,seeing_fwhm_arcsec=0),ACS),SCALE,frozen=True),
      "hybrid_without_aureole":ratios(build(hybrid,ACS,halo=0),SCALE,frozen=True),
      "hybrid_without_seeing_or_aureole":ratios(build(replace(hybrid,seeing_fwhm_arcsec=0),ACS,halo=0),SCALE,frozen=True),
      "hybrid_double_pupil_resolution":ratios(build(hybrid,ACS,n=512),SCALE,frozen=True),
      "hybrid_quadruple_pupil_resolution":ratios(build(hybrid,ACS,n=1024),SCALE,frozen=True),
      "hybrid_integrate_output_cells_7x7":ratios(build(hybrid,ACS,n=1024,supersampling=7),SCALE,frozen=True),
      "acs_production_along_45deg":ratios(production,SCALE,45,frozen=True),
      "acs_rotated_to_cardinal_legacy_broadening":ratios(build(own,ACS,rotate_opd=-45),SCALE,frozen=True),
      "acs_rotated_to_cardinal_vacuum":ratios(build(replace(own,seeing_fwhm_arcsec=0),ACS,halo=0,rotate_opd=-45),SCALE,frozen=True),
      "acs_rotated_to_cardinal_vacuum_integrated_output_cells_7x7":ratios(
          build(replace(own,seeing_fwhm_arcsec=0),ACS,n=1024,halo=0,supersampling=7,rotate_opd=-45),SCALE,frozen=True),
      "sdss_r_production_oversampled_same_radius":ratios(fm.build_instrument_psf_kernel(
          SDSS,SCALE,"4vane_0deg",3.,.022),SCALE,frozen=True),
    }
    with fits.open(path) as f:
        fields=f[0].data
    empirical={}
    for angle in (0., 45.):
        rows=[ratios(field,.05/4,angle) for field in fields]
        empirical[str(angle)]={k:np.quantile([r[k] for r in rows],[0,.05,.5,.95,1]).tolist() for k in rows[0]}
    history = {}
    if cli.parse_args().history:
        for rev in ("4085c85", "37d8abb^"):
            mod = types.ModuleType("_exp0086_historic")
            mod.__file__ = fm.__file__
            sys.modules[mod.__name__] = mod
            src = subprocess.check_output(["git","show",rev+":tools/realism_loop/forward_model.py"],text=True)
            exec(compile(src,mod.__file__,"exec"),vars(mod))
            old = mod.build_instrument_psf_kernel(ACS,SCALE,"4vane_0deg",spike_energy_frac=.08)
            history[rev] = ratios(old,SCALE,frozen=True)
    print(json.dumps(dict(acs_band=ACS,sdss_band=SDSS,hybrid_effective_seeing=hybrid.seeing_fwhm_arcsec,
                          acs_effective_seeing=own.seeing_fwhm_arcsec,empirical_shape=fields.shape,
                          empirical_sha256=hashlib.sha256(open(path,"rb").read()).hexdigest(),
                          model=modeled,history=history,empirical_p0_p05_p50_p95_p100=empirical),indent=2))


if __name__=="__main__":
    main()
