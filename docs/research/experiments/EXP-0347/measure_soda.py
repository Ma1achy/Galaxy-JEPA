"""Measure the fixed NGC 1097 aperture in the one validated ESO SODA cutout."""
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.special import ndtr
from astropy.io import fits
from astropy.coordinates import SkyCoord
from astropy import units as u
from astropy.wcs import WCS
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PACKET=Path(__file__).resolve().parent
OBJECT="ADP.2017-06-14T09:12:09.449"
CENTRE=SkyCoord(41.579375,-30.272333444444445,unit="deg")
NUCLEUS=SkyCoord(41.579375,-30.274889,unit="deg")
REST_A=np.array([6548.05,6562.80,6583.45])
REFERENCE_WAVE=6600.
STEP_A=1.25
SCALE=1e-20
RNG=np.random.default_rng(14272)


def predict(wave, par, tie_ratio=False):
    """Bin-averaged line profile in archived spectral-density units."""
    z,sigma,ca,cb,*areas=par
    if tie_ratio:
        areas=[areas[1]/2.96,areas[0],areas[1]]
    mu=REST_A[None,:]*(1+z)
    bins=(ndtr((wave[:,None]+STEP_A/2-mu)/sigma)-
          ndtr((wave[:,None]-STEP_A/2-mu)/sigma))/STEP_A
    return ca+cb*(wave-REFERENCE_WAVE)+bins@areas


def solve(wave,spec,var,tie_ratio=False,start=None):
    error=np.sqrt(var)
    continuum=(wave>=6557)&(wave<=6565)|(wave>=6624)&(wave<=6632)
    assert continuum.sum()>=12 and np.isfinite(error).all() and np.all(error>0)
    b,a=np.polyfit(wave[continuum]-REFERENCE_WAVE,spec[continuum],1,w=1/error[continuum])
    guess_vel=.00424
    area_guess=[]
    for wavelength in REST_A*(1+guess_vel):
        core=np.abs(wave-wavelength) < 4.
        area_guess.append(max(1.0,float(STEP_A*np.sum((spec-a-b*(wave-REFERENCE_WAVE))[core]))))
    n=2 if tie_ratio else 3
    if start is None:
        start=[guess_vel,1.35,a,b,*(area_guess[1:] if tie_ratio else area_guess)]
    fit=least_squares(lambda p:(predict(wave,p,tie_ratio)-spec)/error,
         start,bounds=([.003,.65,-np.inf,-np.inf,*([0.]*n)],[.0054,4.,np.inf,np.inf,*([np.inf]*n)]),
         x_scale="jac",ftol=1e-11,gtol=1e-11,xtol=1e-11,max_nfev=500)
    if not fit.success or np.any(fit.active_mask):
        raise RuntimeError("Line profile fit failed or touched bound")
    return fit


def covariance(f):
    return np.linalg.inv(f.jac.T@f.jac)[4:,4:]


def pack_fit(f,wave,spec,var,bootstraps=0):
    area=f.x[4:] * SCALE
    diag=covariance(f) * SCALE**2
    predicted=predict(wave,f.x)
    resid=(spec-predicted)/np.sqrt(var)
    out={"observed_line_flux_erg_cm2_s":area.tolist(), "observed_triplet_sum_erg_cm2_s":float(area.sum()),
         "stat_diagonal_model_covariance_erg2_cm4_s2":diag.tolist(),
         "stat_diagonal_model_sigma_erg_cm2_s":np.sqrt(np.diag(diag)).tolist(),
         "stat_diagonal_model_triplet_sigma_erg_cm2_s":float(np.sqrt(diag.sum())),
         "redshift_air_barycentric":float(f.x[0]),"gaussian_sigma_A":float(f.x[1]),
         "line_centres_air_A":(REST_A*(1+f.x[0])).tolist(),
         "fitted_continuum_at_6600_erg_cm2_s_A":float(f.x[2]*SCALE),
         "fitted_continuum_slope_erg_cm2_s_A2":float(f.x[3]*SCALE),
         "chi_squared_per_dof":float(resid@resid/(len(wave)-len(f.x))),
         "maximum_abs_residual_in_diagonal_stat_sigmas":float(np.max(np.abs(resid)))}
    if bootstraps:
        sample=[]
        standardized=resid-np.median(resid)
        for _ in range(bootstraps):
            block_indices=RNG.integers(0,len(wave)-3,size=int(np.ceil(len(wave)/4)))
            indices=(block_indices[:,None]+np.arange(4)[None,:]).ravel()[:len(wave)]
            fake=predicted + standardized[indices]*np.sqrt(var)
            try:
                replica=solve(wave,fake,var,start=f.x)
            except RuntimeError:
                continue
            sample.append(replica.x[4:]*SCALE)
        sample=np.asarray(sample)
        assert len(sample)>=.95*bootstraps
        out["conditional_block_residual_intervals"]={"draws":bootstraps,"successful":len(sample),"block_channels":4,
             "triplet_sum_16_50_84":np.quantile(sample.sum(axis=1),[.16,.5,.84]).tolist(),
             "line_16_50_84":np.quantile(sample,[.16,.5,.84],axis=0).tolist()}
    return out


def fixed_width_areas(wave,cube,fit):
    """Show the three lines against a local spectral-continuum estimate for inspection."""
    mu=REST_A*(1+fit.x[0])
    mask_body=np.any(np.abs(wave[:,None]-mu[None,:])<=3.4,axis=1)
    control=(wave>=6557)&(wave<=6565)|(wave>=6624)&(wave<=6632)
    local=np.median(cube[control],axis=0)
    return np.sum(cube[mask_body]-local,axis=0)*STEP_A*SCALE,local*SCALE


receipt=json.loads((PACKET/"soda-receipt.json").read_text())
raw=PACKET/"r2-soda.local.fits"
assert sha256(raw.read_bytes()).hexdigest()==receipt["sha256"]=="fe2b23cf3a5edb3f6b2780b0563252f38e1d2ce22499067d0a28da9667100ad5"
with fits.open(raw,memmap=True) as h:
    assert [v.name for v in h]==["PRIMARY","DATA","STAT"]
    p,d,s=(v.header for v in h)
    assert p["ARCFILE"]==OBJECT+".fits" and p["PROG_ID"]=="097.B-0640(A)" and p["INSTRUME"]=="MUSE"
    assert p["SPECSYS"]=="BARYCENT" and p["OBJECT"]=="NGC 1097"
    assert abs(p["EXPTIME"]-3463.654)<.01
    assert p["ORIGFILE"]=="MU_SCBD_1324291_2016-07-31T08:07:37.920_WFM-NOAO-N_OBJ.fits"
    assert len([v for v in p if v.startswith("PROV") and v[4:].isdigit()])==8
    assert d["BUNIT"]=="10**(-20)*erg/s/cm**2/Angstrom"
    assert s["BUNIT"]=="(10**(-20)*erg/s/cm**2/Angstrom)**2"
    for header in (d,s):
        assert header["CTYPE3"]=="AWAV" and header["CUNIT3"]=="Angstrom" and header["BITPIX"]==-32
        assert header.get("BSCALE",1)==1 and header.get("BZERO",0)==0
    nx,ny,nz=(d[f"NAXIS{i}"] for i in (1,2,3))
    assert (nx,ny,nz)==(40,40,63)
    wcs=WCS(d)
    stat_wcs=WCS(s)
    assert wcs.wcs.compare(stat_wcs.wcs)
    wave=wcs.spectral.pixel_to_world(np.arange(nz)).to_value(u.AA)
    assert wave[0]>6555.0 and wave[-1]<6635.0 and np.allclose(np.diff(wave),STEP_A)
    wc=wcs.celestial
    y,x=np.indices((ny,nx))
    sky=wc.pixel_to_world(x,y)
    bounds=np.linspace(-.5,39.5,101)
    coords=wc.pixel_to_world(np.r_[bounds,bounds,np.full(101,-.5),np.full(101,39.5)],
                            np.r_[np.full(101,-.5),np.full(101,39.5),bounds,bounds])
    max_p=float(coords.separation(NUCLEUS).arcsec.max())
    max_local=float(coords.separation(CENTRE).arcsec.max())
    min_local=float(coords.separation(CENTRE).arcsec.min())
    assert max_p<16 and max_local<6.2 and min_local>3.35
    assert all(v.verify_checksum()==1 and v.verify_datasum()==1 for v in h)
    dist=sky.separation(CENTRE).arcsec
    assert np.all(np.isfinite(h["DATA"].data)) and np.all(np.isfinite(h["STAT"].data))
    det=np.abs(np.linalg.det(wc.pixel_scale_matrix))
    assert .195<np.sqrt(det)*3600<.205
    cube=h["DATA"].data.astype(float)
    variance=h["STAT"].data.astype(float)
    assert np.all(variance>0)

synthetic=np.array([.00422,1.2,11,0.08,800,4200,2350])
assert np.allclose(solve(wave,predict(wave,synthetic),np.ones_like(wave)).x,synthetic,atol=2e-8)
echo=dist<=1.5
off=(dist>=2.40)&(dist<=3.35)
fits_per_radius={}
for radius in (1.0,1.5,2.0):
    aperture=dist<=radius
    spectrum=cube[:,aperture].sum(axis=1)
    uncertainty=variance[:,aperture].sum(axis=1)
    best=solve(wave,spectrum,uncertainty)
    pack=pack_fit(best,wave,spectrum,uncertainty,256 if radius==1.5 else 0)
    pack["aperture_spaxels"]=int(aperture.sum())
    fits_per_radius[str(radius)]=pack
    if radius==1.5:
        primary=best
        primary_spectrum=spectrum
        primary_variance=uncertainty
        tied=solve(wave,spectrum,uncertainty,tie_ratio=True)
        background_spectrum=np.median(cube[:,off],axis=1)
        median_stat=np.median(variance[:,off],axis=1)
        broad_annulus_var=(np.pi/2)*aperture.sum()**2*median_stat/off.sum()
        annulus=solve(wave,spectrum-aperture.sum()*background_spectrum,uncertainty+broad_annulus_var)
        areas=[tied.x[5]/2.96,tied.x[4],tied.x[5]]
        ties={"lines_erg_cm2_s":(np.asarray(areas)*SCALE).tolist(),
              "triplet_erg_cm2_s":sum(areas)*SCALE,
              "chi_squared_per_dof":float(2*tied.cost/(len(wave)-len(tied.x)))}
        secondary={"aperture_background_spaxels":int(off.sum()),
            "annulus_subtraction":pack_fit(annulus,wave,spectrum-aperture.sum()*background_spectrum,uncertainty+broad_annulus_var)}
result={
 "receipt_sha256":receipt["sha256"],"product":OBJECT,"instrument":"MUSE","wavelength_convention":"barycentric air",
 "shape_zyx":[nz,ny,nx],"wavelength_first_last_A":wave[[0,-1]].tolist(),"native_step_A":STEP_A,
 "pixel_pitch_arcsec":float(np.sqrt(det)*3600),"finite_positive_variance_all_spaxels":True,
 "maximum_edge_radius_from_prior_nucleus_arcsec":max_p,"min_edge_radius_from_aperture_centre_arcsec":min_local,
 "target_pixel_xy_zero_based":[float(v) for v in wc.world_to_pixel(CENTRE)],
 "primary_aperture_radius_arcsec":1.5,"line_order":["[N II] 6548","Halpha","[N II] 6583"],
 "radius_sensitivity":fits_per_radius,"fixed_doublet_2p96_sensitivity":ties,
 "annulus_sensitivity":secondary,
 "uncertainty_limits":"STAT propagation assumes diagonal pixels and bins. Standardized residual block bootstrap is a conditional noise proxy. Cube resampling, sky, astrometry, profile mismatch and flux calibration systematics are not calibrated by either."
}
(PACKET/"measurement.json").write_text(json.dumps(result,indent=2)+"\n")
line_map,cont_map=fixed_width_areas(wave,cube,primary)
fig, ax=plt.subplots(1,3,figsize=(12,4),layout="constrained")
for a, im,label in zip(ax[:2],(line_map,cont_map),("Observed line blend","Local continuum"),strict=True):
    shown=a.imshow(im,origin="lower",cmap="magma")
    cx,cy=result["target_pixel_xy_zero_based"]
    for angle in (1.5,2.4,3.35):
        a.add_patch(plt.Circle((cx,cy),angle/(np.sqrt(det)*3600),color="white",ls=":" if angle!=1.5 else "-",fill=False))
    a.set(title=label,xticks=[],yticks=[])
    fig.colorbar(shown,ax=a,orientation="horizontal",shrink=.85)
p=ax[2]
p.step(wave,primary_spectrum*1e-2,where="mid",label="MUSE DATA",color="black")
p.plot(wave,predict(wave,primary.x)*1e-2,label="3 lines + continuum",color="#df4628")
p.axvspan(6557,6565,alpha=.10,color="#333333")
p.axvspan(6624,6632,alpha=.10,color="#333333")
for pos,name in zip(REST_A*(1+primary.x[0]),("[N II]","Hα","[N II]"),strict=True):
    p.axvline(pos,ls=":",alpha=.6,color="#254d85")
    p.text(pos,.98,name,transform=p.get_xaxis_transform(),ha="center",va="top",fontsize=8)
p.set(xlabel="Barycentric air wavelength [Å]",ylabel=r"$10^{-18}$ erg cm$^{-2}$ s$^{-1}$ Å$^{-1}$",title="Fixed 1.50″ aperture")
p.legend(loc="upper left",bbox_to_anchor=(0,.87),frameon=False,fontsize=8)
fig.savefig(PACKET/"r2-observed-spectroscopy.png",dpi=165)
