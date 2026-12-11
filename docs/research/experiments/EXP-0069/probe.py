"""Projected DIG sensitivity on EXP-0067 synthetic line and continuum tracks."""
from dataclasses import dataclass
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import argparse

import numpy as np
from scipy.fft import irfft2, next_fast_len, rfft2
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.signal import convolve2d

KPC_PER_ARCSEC = 8.58e3 / 206264.806247
ELL_VALUES = (.60, 1.0, 1.9, 3.0)
FRACTIONS = (.20, .37, .55)
A_NOMINAL = .15
CUT_IN_ELL = 6.0
STRATA = [(65,95), (95,125), (125,152)]
CROSS = np.arange(-25,25.01,.5)
DTHETA = np.radians(np.arange(-25,25.01,.5))

def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()

def kernel_weights(row_lag, col_lag, dy, dx, ell, core):
    distance = np.hypot(row_lag[:,None]*dy, col_lag[None,:]*dx)
    return np.where(distance <= CUT_IN_ELL*ell, np.exp(-distance/ell)/(distance**2 + core**2), 0.)

@dataclass
class Transfer:
    shape: tuple[int,int]
    fft_shape: tuple[int,int]
    spectrum: np.ndarray
    kernel_sum: float
    mean_offset_kpc: float
    kernel_hwhm_kpc: float
    core_cdf_100pc: float

    def __call__(self, source):
        padded = np.zeros(self.fft_shape)
        h,w = self.shape
        padded[:h, :w] = source
        output = irfft2(rfft2(padded) * self.spectrum, s=self.fft_shape)[:h,:w]
        slack = 5e-14 * max(float(np.max(source)),1e-50)
        assert float(output.min()) >= -slack
        return np.maximum(output, 0.0)

def transfer_operator(shape, dy, dx, ell, core):
    han, wan = int(np.floor(CUT_IN_ELL*ell/dy)), int(np.floor(CUT_IN_ELL*ell/dx))
    ky,kx = np.arange(-han,han+1), np.arange(-wan,wan+1)
    kernel = kernel_weights(ky,kx,dy,dx,ell,core)
    norm = float(kernel.sum(dtype=np.float64))
    kernel /= norm
    kernel_sum = float(kernel.sum(dtype=np.float64))
    assert abs(kernel_sum-1.) < 3e-15
    assert np.array_equal(kernel, kernel[::-1, ::-1])
    radial = np.hypot(ky[:,None]*dy,kx[None,:]*dx)
    mean_offset = float((kernel*radial).sum())
    hwhm = float(np.interp(kernel[han,wan]*.5, kernel[han,wan:][::-1], (np.arange(wan+1)*dx)[::-1]))
    core_cdf = float(kernel[radial<=.1].sum())
    del kernel, radial
    h,w = shape
    fh,fw = (next_fast_len(2*n-1) for n in (h,w))
    ry,rx = min(h-1,han),min(w-1,wan)
    cy,cx = np.arange(-ry,ry+1),np.arange(-rx,rx+1)
    wrapped = np.zeros((fh,fw))
    wrapped[np.ix_(cy % fh,cx % fw)] = kernel_weights(cy,cx,dy,dx,ell,core)/norm
    return Transfer(shape,(fh,fw),rfft2(wrapped),kernel_sum,mean_offset,hwhm,core_cdf)

def map_centroid(arr):
    yy,xx = np.ogrid[:arr.shape[0],:arr.shape[1]]
    total = arr.sum()
    return np.array([(arr*yy).sum(),(arr*xx).sum()])/total

def transfer_checks():
    dy,dx,ell,a = (.10,.11,.60,.15)
    shape=(99,103)
    T=transfer_operator(shape,dy,dx,ell,a)
    oy,ox = (int(np.floor(CUT_IN_ELL*ell/step)) for step in (dy,dx))
    ky,kx = np.arange(-oy,oy+1),np.arange(-ox,ox+1)
    kernel = kernel_weights(ky,kx,dy,dx,ell,a)
    kernel /= kernel.sum()
    # Discrete arithmetic and subpixel phase witness using bilinear point deposition.
    sum_errors, centroid_errors, real_oracle_errors = [],[],[]
    for fy,fx in product((0.,.25,.5,.75), repeat=2):
        point = np.zeros(shape)
        point[49:51,51:53]=np.outer([1.-fy,fy],[1.-fx,fx])
        projected = T(point)
        sum_errors.append(abs(float(projected.sum())-1.))
        centroid_errors.append(float(np.max(np.abs(map_centroid(projected)-map_centroid(point)))))
        oracle = convolve2d(point,kernel,mode='same')
        real_oracle_errors.append(float(np.max(np.abs(projected-oracle))))
    assert max(sum_errors)<3e-15
    assert max(centroid_errors)<5e-13
    assert max(real_oracle_errors)<5e-17
    edge = np.zeros(shape)
    edge[49,0]=1
    projected = T(edge)
    full=convolve2d(edge,kernel,mode='full')
    expected=full[oy:oy+shape[0],ox:ox+shape[1]]
    np.testing.assert_allclose(projected,expected,atol=1e-16,rtol=1e-13)
    ledger_error = abs(projected.sum()+full.sum()-expected.sum()-1.)
    assert ledger_error<3e-15
    assert np.max(np.abs(projected[:,ox+1:]))<1e-16
    assert np.array_equal(0.*projected+edge,edge)
    return {"phases":len(sum_errors),"no_transfer_identity":True,
            "max_flux_error":max(sum_errors),"max_centroid_error_px":max(centroid_errors),
            "max_direct_convolution_pixel_error":max(real_oracle_errors),
            "edge_spill":float(1.-projected.sum()),"edge_full_ledger_error":float(ledger_error)}

def load_scene(base, manifest, seed):
    side = manifest["side"]
    raw = {}
    for name in ("control","probe"):
        path = base/name/(seed+".f32")
        assert digest(path) == manifest["captures"][name][seed]
        raw[name] = np.memmap(path,dtype='<f4',mode='r',shape=(3,side,side))
        assert np.all(np.isfinite(raw[name]) & (raw[name]>=0))
    assert np.array_equal(raw["control"][0],raw["probe"][0])
    assert np.array_equal(raw["control"][2],raw["probe"][2])
    assert np.array_equal(raw["control"][0],raw["control"][1])
    total = raw['control'][0].astype(np.float64)
    line = raw['probe'][1].astype(np.float64)
    cont = raw['probe'][2].astype(np.float64)
    assert np.min(total - line) >= -1e-7 * total.max()
    data=base/("analysis-"+seed)/"planes.npz"
    track=base/("analysis-"+seed)/"continuum_tracks.npz"
    with np.load(data) as d:
        eligible=d["eligible"].copy()
        assert np.array_equal(d["line"],line) and np.array_equal(d["continuum"],cont)
    return total,line,cont,eligible,track

def profile_setup(track, eligible, scale, inclination):
    with np.load(track) as f:
        rad=f['radius_arcsec']
        tracks=f['arm_angle_rad']
    xc=yc=(eligible.shape[0]-1)/2
    cx,cy=rad[None,:]*np.cos(tracks),rad[None,:]*np.sin(tracks)
    tx,ty=np.gradient(cx,rad,axis=1),np.gradient(cy,rad,axis=1)
    norm=np.hypot(tx,ty)
    nx,ny=-ty/norm,tx/norm
    orientation=np.sign(nx*(-np.sin(tracks))+ny*np.cos(tracks))
    nx*=orientation
    ny*=orientation
    crossx=cx[:,:,None]+nx[:,:,None]*CROSS[None,None,:]
    crossy=cy[:,:,None]+ny[:,:,None]*CROSS[None,None,:]
    angles=tracks[:,:,None]+DTHETA[None,None,:]
    angx=rad[None,:,None]*np.cos(angles)
    angy=rad[None,:,None]*np.sin(angles)
    positions=[]
    for x,y in [(crossx,crossy),(angx,angy)]:
        positions.append(np.array([yc+y*np.cos(inclination)/scale,xc+x/scale]))
    ok=np.ones_like(tracks,dtype=bool)
    for position in positions:
        ok&=(map_coordinates(eligible.astype(float),position,order=0,mode='constant',cval=np.nan)==1).all(axis=2)
    rows=[]
    for lo,hi in STRATA:
        keep=np.zeros_like(ok)
        for a,start in product((0,1),range(lo,hi,5)):
            valid=np.flatnonzero(ok[a]&(rad>=start)&(rad<min(hi,start+5)))
            if len(valid)>=5: keep[a,valid]=True
        rows.append(keep)
    return positions,rows

def read_estimator(base):
    """Run only archived pure cross/angle metric functions; no data/fit code."""
    source=(base/'analysis-628'/'measure.py').read_text()
    fore=source.index('def summarize_cross(')
    aft=source.index('def safe_float(',fore)
    from scipy.ndimage import gaussian_filter1d
    env={"np":np,"cross":CROSS,"dtheta":DTHETA,"gaussian_filter1d":gaussian_filter1d}
    exec(compile(source[fore:aft],'<archived EXP-0067 metrics>','exec'),env)
    return env['summarize_cross'],env['summarize_angle']

def metrics(arr,tracker,scale,estimator):
    positions,rows=tracker
    B=gaussian_filter(arr,2.5/(2.35482*scale))
    cross,angle=(map_coordinates(B,p,order=1,mode='constant',cval=np.nan) for p in positions)
    out=[]
    for band,mask in zip(STRATA,rows):
        c,q=np.median(cross[mask],axis=0),np.median(angle[mask],axis=0)
        c_result=estimator[0](c)
        angle_result=estimator[1](q)
        nums=[float(v) if np.isfinite(v) else None for v in c_result+[angle_result]]
        out.append({"stratum_arcsec":band,"n_per_arm":mask.sum(axis=1).tolist(),
                    **dict(zip(("fwhm_arcsec","bounded_contrast","cross_peak_arcsec","amplitude",
                                "background_at_peak","angular_peak_deg"),nums))})
    return out

def radial_spectral_power(arr, scale):
    """Physical-band, mean-removed power in the same fixed central circular aperture."""
    side=arr.shape[0]
    ax=(np.arange(side)-(side-1)/2)*scale
    r=np.hypot(ax[:,None],ax[None,:])
    window=np.clip((163.0-r)/12,0,1)
    centered=window*(arr-(arr*window).sum()/window.sum())
    freqx=np.fft.rfftfreq(side,scale*KPC_PER_ARCSEC)
    freqy=np.fft.fftfreq(side,scale*KPC_PER_ARCSEC)
    k=np.hypot(freqy[:,None],freqx[None,:])
    power=np.abs(rfft2(centered))**2
    weights=np.ones_like(freqx)
    weights[1:-1]=2
    return [float((power*weights[None,:])[(k>=lo)&(k<hi)].sum()) for lo,hi in ((0.15,.5),(.5,2),(2,5))]

def run(base):
    manifest=json.loads((base/'manifest.json').read_text())
    scale=manifest['scenePixelArcsec']
    inclination=np.radians(manifest['camera']['inclDeg'])
    assert not manifest['camera']['autoPersp'] and manifest['camera']['persp']==0
    assert manifest['camera']['azDeg']==manifest['camera']['paDeg']==0
    dx=scale*KPC_PER_ARCSEC
    dy=dx/np.cos(inclination)
    estimator=read_estimator(base)
    total={}
    line={}
    compact={}
    trackers={}
    output={}
    baseline_metrics=json.loads((base/'summary.json').read_text())["scenes"]
    for seed in sorted(manifest['captures']['probe']):
        total[seed],line[seed],cont,eligible,track=load_scene(base,manifest,seed)
        trackers[seed]=profile_setup(track,eligible,scale,inclination)
        compact[seed]=np.minimum(line[seed],np.maximum(0.,line[seed]-gaussian_filter(line[seed],(.10/dy,.10/dx))))
        base_metrics=metrics(line[seed],trackers[seed],scale,estimator)
        cont_metrics=metrics(cont,trackers[seed],scale,estimator)
        for i in range(3):
            control=baseline_metrics[seed]["measurement_primary"][i]["measurements"]
            for archived,current in ((control["HA_SUB"],base_metrics[i]),(control["I"],cont_metrics[i])):
                for label in ("fwhm_arcsec","bounded_contrast","cross_peak_arcsec","angular_peak_deg"):
                    assert abs(archived[label]-current[label]) < 5e-12, (seed,i,label,archived[label],current[label])
        output[seed]={"continuum_tracks_sha256":digest(track),"nebular_fraction_of_total_band":float(line[seed].sum()/total[seed].sum()),
                      "compact_proxy_available_fraction":float(compact[seed].sum()/line[seed].sum()),
                      "line_baseline":base_metrics,"continuum_fixed":cont_metrics,
                      "baseline_power_by_frequency_band":radial_spectral_power(line[seed],scale),"candidates":[]}
    settings=[(ell,A_NOMINAL,FRACTIONS,"all") for ell in ELL_VALUES]
    settings += [(1.9,a,(.37,),"all") for a in (.075,.30)]
    settings += [(1.9,A_NOMINAL,(.37,),"compact_proxy")]
    for ell,core,fractions,route in settings:
        T=transfer_operator(line[next(iter(line))].shape,dy,dx,ell,core)
        for seed,baseline in line.items():
            source=baseline if route=="all" else compact[seed]
            projected=T(source)
            dispersed=float(projected.sum())
            full=float(source.sum())
            outside=max(full-dispersed,0.0)
            for f in fractions:
                kept=baseline-f*source+f*projected
                assert np.isfinite(kept).all() and (kept>=0).all()
                ledger=abs(float(kept.sum())+f*outside-float(baseline.sum()))/float(baseline.sum())
                assert ledger<3e-14
                props=metrics(kept,trackers[seed],scale,estimator)
                power=radial_spectral_power(kept,scale)
                output[seed]['candidates'].append({"lambda_kpc":ell,"core_kpc":core,"transfer_fraction":f,"source":route,
                    "kernel_mean_offset_kpc":T.mean_offset_kpc,"kernel_hwhm_kpc":T.kernel_hwhm_kpc,"kernel_fraction_within_100pc":T.core_cdf_100pc,
                    "redistributed_fraction_of_measured_nebular_flux":f*full/float(baseline.sum()),
                    "out_of_image_fraction_of_nebular_flux":f*outside/float(baseline.sum()),
                    "out_of_image_fraction_of_transferred_flux":outside/full,
                    "ledger_error_relative":ledger,
                    "ratio_power_by_frequency_band":(np.array(power)/output[seed]["baseline_power_by_frequency_band"]).tolist(),
                    "relative_whole_band_l1":float(np.abs(kept-baseline).sum()/total[seed].sum()),
                    "line_profiles":props
                })
    return {"manifest_sha256":digest(base/'manifest.json'),"input_pairs":manifest["captures"],
            "settings":{"distance_mpc":8.58,"pixel_dx_kpc":dx,"pixel_dy_deprojected_kpc":dy,"cutoff_attenuation_lengths":CUT_IN_ELL,
                        "power_bands_cyc_per_kpc":[[.15,.50],[.50,2],[2,5]],
                        "scales_kpc":ELL_VALUES,"primary_core_kpc":A_NOMINAL,"reallocated_fractions":FRACTIONS},
            "checks":transfer_checks(),"scenes":output}

if __name__ == "__main__":
    p=argparse.ArgumentParser(__doc__)
    p.add_argument("base",type=Path)
    args=p.parse_args()
    print(json.dumps(run(args.base),indent=2,allow_nan=False))
