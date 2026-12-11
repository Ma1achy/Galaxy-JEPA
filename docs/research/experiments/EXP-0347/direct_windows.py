"""Independent post hoc signed-bin extraction from the existing validated ESO cutout."""
from hashlib import sha256
import json
from pathlib import Path
from astropy.coordinates import SkyCoord
from astropy.io import fits
import astropy.units as u
from astropy.wcs import WCS
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

packet=Path(__file__).resolve().parent
raw=packet/"r2-soda.local.fits"
record=json.loads((packet/"measurement.json").read_text())
assert sha256(raw.read_bytes()).hexdigest()==record["receipt_sha256"]
anchor=SkyCoord(41.579375,-30.272333444444445,unit="deg")
line_centres=np.asarray(record["radius_sensitivity"]["1.5"]["line_centres_air_A"])
width=record["native_step_A"]
radius=record["primary_aperture_radius_arcsec"]
assert radius==1.5 and width==1.25
with fits.open(raw,memmap=True) as f:
    wcs=WCS(f["DATA"].header)
    assert wcs.wcs.compare(WCS(f["STAT"].header).wcs)
    z,y,x=f["DATA"].data.shape
    wave=wcs.spectral.pixel_to_world(np.arange(z)).to_value(u.AA)
    yy,xx=np.indices((y,x))
    aperture=wcs.celestial.pixel_to_world(xx,yy).separation(anchor).arcsec<=radius
    spectrum=f["DATA"].data[:,aperture].sum(axis=1,dtype=float)*1e-20
    variance=f["STAT"].data[:,aperture].sum(axis=1,dtype=float)*1e-40
    assert np.isfinite(spectrum).all() and np.all(variance>0)

windows={}
design=np.column_stack((np.ones_like(wave),wave-6600.))
for extra in (0.,.75):
    selected=((wave>=6557+extra)&(wave<=6565-extra))|((wave>=6624+extra)&(wave<=6632-extra))
    design_anchors=design[selected]
    precision=1/variance[selected]
    cov_cont=np.linalg.inv(design_anchors.T@(precision[:,None]*design_anchors))
    coefficients=cov_cont@(design_anchors.T@(spectrum[selected]*precision))
    continuum=design@coefficients
    window_results={}
    for w in (4.5,5.5,6.5):
        take=np.maximum(0,np.minimum(wave[:,None]+width/2,line_centres[None,:]+w)-
                  np.maximum(wave[:,None]-width/2,line_centres[None,:]-w))
        assert np.allclose(take.sum(axis=0),2*w) and not np.any(take[selected])
        observed=(spectrum-continuum)@take
        window_design=take.T@design
        cov=(take.T*variance)@take+window_design@cov_cont@window_design.T
        window_results[str(w)]={
            "line_flux_erg_cm2_s":observed.tolist(),"triplet_flux_erg_cm2_s":float(observed.sum()),
            "conditional_STAT_Diagonal_sigma_erg_cm2_s":float(np.sqrt(cov.sum())),
        }
    windows[str(extra)]={
        "continuum_at_6600":float(coefficients[0]),"continuum_slope":float(coefficients[1]),
        "windows":window_results}
stamp=record["radius_sensitivity"]["1.5"]
z0=stamp["redshift_air_barycentric"]
sig=stamp["gaussian_sigma_A"]
cont=stamp["fitted_continuum_at_6600_erg_cm2_s_A"]+stamp["fitted_continuum_slope_erg_cm2_s_A2"]*(wave-6600)
amplitudes=np.asarray(stamp["observed_line_flux_erg_cm2_s"])
from scipy.special import ndtr
line_grid=(ndtr((wave[:,None]+width/2-line_centres)/sig)-ndtr((wave[:,None]-width/2-line_centres)/sig))/width
model=line_grid@amplitudes+cont
res=(spectrum-model)
direct={"predeclared_primary_decision_unchanged":True,"status":"post hoc model sensitivity",
       "model_residual_DENSITY_rms_cgs_per_A":float(np.sqrt(np.mean(res**2))),
       "observed_direct_windows":windows}
(packet/"direct-windows.json").write_text(json.dumps(direct,indent=2)+"\n")
fig,axes=plt.subplots(2,1,figsize=(8,5),sharex=True,layout="constrained")
axes[0].plot(wave,spectrum*1e14,drawstyle="steps-mid",label="Observed",color="black")
axes[0].plot(wave,model*1e14,label="Shared-width Gaussian model",color="red")
axes[0].legend(frameon=False,loc="upper left")
axes[0].set(ylabel=r"$10^{-14}$ erg cm$^{-2}$ s$^{-1}$ Å$^{-1}$")
axes[1].plot(wave,res*1e14,drawstyle="steps-mid",color="black")
axes[1].axhline(0,color="#9e9e9e")
axes[1].set(xlabel="Barycentric air wavelength (Å)",ylabel="Residual (same units)")
for c in line_centres:
    for a in axes:
        a.axvspan(c-5.5,c+5.5,color="#567fa8",alpha=.14)
fig.savefig(packet/"r2-profile-residuals.png",dpi=150)
