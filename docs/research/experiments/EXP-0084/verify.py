"""Validate a bounded M61 (NGC 4303) release cutout without opening protected assets."""
import argparse
import hashlib
import json
import re
from pathlib import Path

import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent
FITS = ROOT / "m61-dr10-south-r.fits"
HOST = "https://www.legacysurvey.org/viewer/fits-cutout"
QUERY = "?ra=185.4788&dec=4.4736&size=768&pixscale=0.300&layer=ls-dr10-south&bands=r&invvar=1&maskbits=1"
CENTRE = SkyCoord(185.4788, 4.4736, unit="deg")
ENVELOPE = 197.0
REQUEST = 164.0
GUARD = 120.0
DISTANCE_MPC = 17.0
PITCH_GEOMETRY = (23.5, 312.4)
MASK_REJECT = sum(1 << x for x in (1, 3, 6, 11))
IDENTITY = re.compile(r"ngc0*4303(?![0-9])|m0*61ngc|(?:pgc|leda)0*40001(?![0-9])|ugc0*7420(?![0-9])|vcc0*508(?![0-9])|evcc0*429(?![0-9])|j1221549[24]04282[45]")
FAMILY = re.compile(r"ngc0*430[13]a|ngc0*4292(?![0-9])|ngc0*4301(?![0-9])|(?:pgc|leda)0*(?:39922|40087)(?![0-9])|ugc0*(?:7404|7439)(?![0-9])|vcc0*552(?![0-9])|evcc0*450(?![0-9])|j1221164[58]043544|j1222272[24]043358")

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def identity(row, family=False):
    keys = ("uid", "object_id", "source_catalogue", "id", "target", "file", "npy_path")
    expressions = (IDENTITY, FAMILY) if family else (IDENTITY,)
    labels = [str(row.get(key,"")).lower() for key in keys]
    if any(re.search(r"(?<![a-z0-9])m[ _-]*0*61(?![0-9])", label) for label in labels):
        return True
    return any(exp.search(re.sub(r"[^a-z0-9]", "", label)) for exp in expressions for label in labels)

def screen(worktree):
    base = worktree / "datasets/splat_realism_bench"
    verified = []
    dev = []
    for filename, key in [("manifest.json", "entries"),
                          ("manifest_iter13_extended.json", "extended_cutouts")]:
        path = base / filename
        data = json.loads(path.read_text())
        rows = data[key]
        threshold = max(GUARD, data.get("min_dev_holdout_separation_arcsec", GUARD))
        protected = [r for r in rows if r["split"].upper() == "HOLDOUT"]
        assert all(not identity(row, family=True) for row in protected), "Object identity conflict"
        sky = SkyCoord([r["ra"] for r in protected], [r["dec"] for r in protected], unit="deg")
        radius = np.array([r["fov_deg"] for r in protected]) * 3600.0 / np.sqrt(2)
        clearance = float(np.min(CENTRE.separation(sky).arcsec - radius - ENVELOPE))
        assert clearance > threshold, "Insufficient footprint separation"
        verified.append({"manifest":filename, "sha256":digest(path),
                         "tested_protected_metadata_rows":len(protected),
                         "edge_clearance_arcsec": clearance,
                         "required_min_clearance_arcsec": threshold})
        for r in rows:
            if r["split"].upper() != "DEV" or not identity(r) or not r.get("calibration_allowed"):
                continue
            center_offset = CENTRE.separation(SkyCoord(r["ra"], r["dec"], unit="deg")).arcsec
            if r["fov_deg"] * 1800 - center_offset + 1e-7 >= ENVELOPE:
                dev.append(r.get("id", r.get("uid")))
    assert dev, "No positive same-object DEV footprint"
    assert REQUEST < ENVELOPE
    return {"approved_dev_rows":dev, "envelope_radius_arcsec":ENVELOPE,
            "predownload_max_request_offset_arcsec":REQUEST, "checked":verified}

def select_psf(image, ivar, valid, sampling):
    """Fit isolated candidate compact cores. Report effective image resolution."""
    detail = image - gaussian_filter(image, 5)
    margin = 12
    rows, cols = np.indices(image.shape)
    peaks = (detail == maximum_filter(detail, size=7)) & (detail > .04)
    peaks &= (rows > margin) & (cols > margin)
    peaks &= (rows < image.shape[0] - margin) & (cols < image.shape[1] - margin)
    cells = np.column_stack(np.where(peaks))
    distances = cKDTree(cells).query(cells, k=2)[0][:, 1]
    intensities = detail[tuple(cells.T)]
    # Avoid crowded galaxy center and select high-contrast finite candidates.
    outside = np.linalg.norm(cells - (np.array(image.shape) - 1) / 2, axis=1) > 90
    selected = cells[(distances > 13) & outside & (intensities > .08) & (intensities < 3.0)]
    grid_y, grid_x = np.mgrid[-6:7,-6:7]
    records = []
    for row, col in selected:
        slc = np.s_[row-6:row+7, col-6:col+7]
        if valid[slc].mean() < .99:
            continue
        z = image[slc]
        background = float(np.median(z[np.hypot(grid_x, grid_y) >= 5]))
        signal = float(z[6, 6]) - background
        if signal <= .08:
            continue
        weights = np.sqrt(ivar[slc])
        weights /= np.median(weights)
        def residual(params):
            center_x, center_y, amplitude, sx, sy, angle, base, bx, by = params
            dx, dy = grid_x - center_x, grid_y - center_y
            along = np.cos(angle) * dx + np.sin(angle) * dy
            across = -np.sin(angle) * dx + np.cos(angle) * dy
            model = base + bx * grid_x + by * grid_y
            model += amplitude * np.exp(-.5 * ((along / sx)**2 + (across / sy)**2))
            return ((model - z) * weights).ravel()
        fit = least_squares(residual,
                            [0, 0, signal, 1.5, 1.5, 0, background, 0, 0],
                            bounds=([-1.5,-1.5,.03,.8,.8,-np.pi,-np.inf,-np.inf,-np.inf],
                                    [1.5,1.5,4,4.5,4.5,np.pi,np.inf,np.inf,np.inf]),
                            loss="soft_l1", f_scale=.02)
        dx, dy, amp, sx, sy, _, _, _, _ = fit.x
        relative_rmse = np.sqrt(np.mean(fit.fun**2)) / amp
        if (not fit.success or relative_rmse > .12 or max(sx, sy) / min(sx, sy) > 1.35
            or min(sx, sy) < .85 or max(sx, sy) > 4 or max(abs(dx), abs(dy)) > 1.25):
            continue
        records.append([float(col+dx),float(row+dy),float(2.35482 * sampling * np.sqrt(sx * sy)),
                        float(relative_rmse)])
    detections = np.asarray(records)
    result = {"fit":"elliptical Gaussian plus local plane over 13x13 stamps",
              "potential_compact_sources":len(selected), "accepted_fits":len(records),
              "individual_columns":["x", "y", "geometric_fwhm_arcsec", "weighted_rms_over_peak"]}
    if len(records):
        result.update({"fwhm_p16_p50_p84_arcsec":np.percentile(detections[:,2],[16,50,84]).tolist(),
                       "median_fit_weighted_rms_over_peak":float(np.median(detections[:,3]))})
    return result, detections

def inspect_plot(im, good, dst, sampling):
    weights = gaussian_filter(good.astype(float), 50)
    smooth = gaussian_filter(np.where(good, im, 0), 50) / np.maximum(weights, .01)
    fine_weight = gaussian_filter(good.astype(float), 5)
    fine = gaussian_filter(np.where(good, im, 0), 5) / np.maximum(fine_weight, .01)
    residual = (fine - smooth) / np.maximum(smooth, .04)
    residual[fine_weight < .95] = np.nan
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.1), constrained_layout=True)
    width = im.shape[0] * sampling / 2
    extent = (width,-width,-width,width)
    axes[0].imshow(np.arcsinh(im / .11),origin="lower",extent=extent,
                   vmin=np.arcsinh(.01/.11),vmax=np.arcsinh(.60/.11),cmap="gray")
    axes[0].set_title("DR10 south r-band")
    axes[1].imshow(np.where(good, residual, np.nan),origin="lower",extent=extent,
                   vmin=-.18,vmax=.20,cmap="gray")
    axes[1].set_title("Masked residual • 1.5″ vs 15″ smooth")
    for ax in axes:
        ax.set_xlabel("East offset (arcsec)")
        ax.set_ylabel("North offset (arcsec)")
    fig.suptitle("M61 (NGC 4303) inner disk • 230.4″ square • Legacy Surveys / D. Lang (Perimeter Institute)",
                 size=10)
    fig.savefig(dst, dpi=125)
    plt.close(fig)

def inspect(screening):
    with fits.open(FITS) as hdus:
        hdus.verify("exception")
        assert tuple(x.header["IMAGETYP"] for x in hdus) == ("IMAGE","INVVAR","MASKBITS")
        header = hdus[0].header.copy()
        image, ivar, bits = [np.asarray(hdu.data).astype(dtype) for hdu,dtype in
                             zip(hdus,(float,float,np.int32))]
        assert image.shape == ivar.shape == bits.shape == (768,768)
        sky = WCS(header).celestial
        ny,nx = image.shape
        edge_x = np.linspace(-.5, nx-.5, nx+1)
        edge_y = np.linspace(-.5, ny-.5, ny+1)
        corners = sky.pixel_to_world([-.5,nx-.5,nx-.5,-.5],[-.5,-.5,ny-.5,ny-.5])
        edges = sky.pixel_to_world(np.r_[edge_x, edge_x, np.repeat([-.5,nx-.5],ny+1)],
                                   np.r_[np.repeat([-.5,ny-.5],nx+1), edge_y,edge_y])
        edge_radius = float(np.max(CENTRE.separation(edges).arcsec))
        assert edge_radius < screening["predownload_max_request_offset_arcsec"]
        for hdu in hdus[1:]:
            comparison_wcs = WCS(hdu.header).celestial
            comparison_corners = comparison_wcs.pixel_to_world([-.5,nx-.5,nx-.5,-.5],
                                                                [-.5,-.5,ny-.5,ny-.5])
            assert np.max(corners.separation(comparison_corners).arcsec) < 1e-6
        sampling = float(np.mean([s.to_value(u.arcsec) for s in sky.proj_plane_pixel_scales()]))
    finite = np.isfinite(image) & np.isfinite(ivar)
    good = finite & (ivar>0) & ((bits & MASK_REJECT)==0)
    psf, detections = select_psf(image, ivar, good, sampling)
    y, x = np.indices(image.shape)
    east = ((nx-1)/2 - x)*sampling
    north = (y - (ny-1)/2)*sampling
    inclination, pa = np.deg2rad(PITCH_GEOMETRY)
    major = east * np.sin(pa) + north * np.cos(pa)
    minor = (east * np.cos(pa) - north * np.sin(pa)) / np.cos(inclination)
    radius = np.hypot(major, minor)
    azimuth = np.rad2deg(np.arctan2(minor, major)) % 360
    audit = []
    for lo, hi in [(25,35),(35,45),(45,55),(55,65),(65,80)]:
        annulus = (radius >= lo) & (radius < hi)
        track = []
        for sector in range(36):
            part = annulus & (azimuth >= 10*sector) & (azimuth < 10*(sector+1))
            track.append(float(good[part].mean()))
        audit.append({"radii_arcsec":[lo,hi], "valid_pixel_fraction":float(good[annulus].mean()),
                      "10_deg_azimuth_blocks_at_least_70_percent_valid":sum(v>=.7 for v in track),
                      "10_deg_azimuth_blocks_below_25_percent_valid":sum(v<.25 for v in track)})
    np.savetxt(ROOT/"compact_fits.csv", detections, delimiter=",",
               header="x,y,fwhm_arcsec,weighted_rms_over_peak")
    inspect_plot(image, good, ROOT/"continuum_preview.png", sampling)
    return {"url":HOST+QUERY, "archive_date_utc":"2026-12-11", "shape":list(image.shape),
            "file":FITS.name, "sha256":digest(FITS), "bytes":FITS.stat().st_size,
            "survey":header["SURVEY"], "release":header["VERSION"], "band":header["BANDS"],
            "wcs":"ICRS TAN, North up, East left", "hdu_wcs_corner_mismatch_limit_arcsec":1e-6,
            "wcs_corners_icrs_degrees":np.column_stack([corners.ra.deg,corners.dec.deg]).tolist(),
            "max_edge_radius_arcsec":edge_radius, "sampling_arcsec":sampling,
            "field_width_arcsec":nx*sampling, "distance_assumption_mpc":DISTANCE_MPC,
            "sampling_pc":float(DISTANCE_MPC*1e6*np.deg2rad(sampling/3600)),
            "inclination_position_angle_degrees":PITCH_GEOMETRY,
            "image_finite_fraction":float(np.isfinite(image).mean()),
            "iv_positive_fraction":float((ivar>0).mean()),
            "iv_negative_fraction":float((ivar<0).mean()),
            "valid_fraction_with_recommended_mask":float(good.mean()),
            "iv_valid_pixel_noise_proxy_median":float(np.median(1/np.sqrt(ivar[good]))),
            "image_bit_rejections":[1,3,6,11],
            "maskbits_fraction": {str(i):float(np.count_nonzero(bits & (1<<i))/bits.size)
                                  for i in range(17) if np.any(bits & (1<<i))},
            "psf":psf, "annular_mask_audit":audit, "seed":"none, deterministic peak selection"}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("worktree",type=Path)
    p.add_argument("--screen-only",action="store_true")
    args = p.parse_args()
    checked = screen(args.worktree)
    report = dict(split=checked)
    if not args.screen_only:
        report["data"]=inspect(checked)
        (ROOT/"provenance.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()
