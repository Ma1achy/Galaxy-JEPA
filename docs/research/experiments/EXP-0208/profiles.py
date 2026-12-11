"""Fixed cut estimator and Gaussian transfer model for the manufactured test."""
import numpy as np
from scipy.signal import find_peaks

def profile_cut(y, flux, supported, design):
    """Use the same fixed common support and baseline for every input cut."""
    if not supported.all() or not np.isfinite(flux).all():
        return {"status":"incomplete common support"}
    side = np.abs(y) >= design["background_sideband_min_absolute_y_arcsec"]-1e-8
    slope,intercept = np.polyfit(y[side],flux[side],1)
    f = flux - (slope * y + intercept)
    peaks = find_peaks(f)[0]
    peak_window = design["peak_search_max_absolute_y_arcsec"]
    primary = peaks[np.abs(y[peaks]) <= peak_window]
    if not len(primary):
        return {"status":"no interior local maximum"}
    i = primary[np.argmax(f[primary])]
    if f[i] <= 0:
        return {"status":"nonpositive profile"}
    competitors = peaks[(np.abs(y[peaks]-y[i]) >= .3) & (np.abs(y[peaks]) < 1.)]
    if np.any(f[competitors] >= .8*f[i]):
        return {"status":"multiple comparable ridges"}
    a,b,c = f[i-1:i+2]
    quadratic = .5 * (a+c) - b
    linear = .5 * (c-a)
    delta_p = np.clip(-linear/(2*quadratic),-.5,.5)
    apex = b + linear * delta_p + quadratic * delta_p**2
    if abs(y[i]+delta_p*(y[1]-y[0])) >= peak_window:
        return {"status":"apex outside frozen peak window"}
    half = .5*apex
    left = np.flatnonzero(f[:i] <= half)
    right = np.flatnonzero(f[i+1:] <= half)+i+1
    if not len(left) or not len(right):
        return {"status":"half maximum not bracketed"}
    l,r = left[-1],right[0]
    if max(abs(y[l]),abs(y[r])) >= design["background_sideband_min_absolute_y_arcsec"]+1e-8:
        return {"status":"sideband-limited peaks"}
    xl = np.interp(half,f[l:l+2],y[l:l+2])
    xr = np.interp(half,f[r-1:r+1][::-1],y[r-1:r+1][::-1])
    return {"status":"ok", "centre_arcsec":float(y[i]+delta_p*(y[1]-y[0])),
            "observed_fwhm_arcsec":float(xr-xl), "amplitude":float(apex),
            "baseline_slope":float(slope),"baseline_intercept":float(intercept)}

def offset(narrow, long):
    if narrow["status"] != "ok" or long["status"] != "ok":
        return None
    return long["centre_arcsec"]-narrow["centre_arcsec"]
