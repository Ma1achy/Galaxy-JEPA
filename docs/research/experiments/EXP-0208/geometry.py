"""Calculate the deterministic guarded-cut geometry; no image data."""
import json
from pathlib import Path

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord

def geometry(priors, apertures, design):
    region = json.loads((priors / "plan.json").read_text())["region"]
    apertures = json.loads((apertures / "apertures.json").read_text())["fields"]
    c = SkyCoord(*region["centre_icrs_deg"], unit="deg")
    pa = np.deg2rad(region["long_axis_pa_deg"])
    guard = design["kernel_guard_arcsec"]
    a, b, step = design["sample_y_arcsec"]
    x_width = max(abs(x) for x in design["cut_centres_relative_x_arcsec"])
    x_width += max(abs(x) for x in design["samples_per_cut_x_relative_arcsec"])
    assert guard == region["psf_guard_arcsec"]
    # An isotropic Gaussian kernel uses the 5-sigma radius of its increment,
    # followed by one native bilinear interpolation pixel and a diagonal shift.
    for band,fwhm in design["native_fwhm_arcsec"].items():
        sampling = .11 if band == "F770W" else .0313
        radius = 5 * np.sqrt(.34**2 - fwhm**2) / 2.35482
        assert radius + np.hypot(sampling,sampling) + np.hypot(.1,.1) < guard

    def sky(x, y):
        return c.spherical_offsets_by(
            (x*np.cos(pa)+y*np.sin(pa))*u.arcsec,
            (-x*np.sin(pa)+y*np.cos(pa))*u.arcsec,
        )

    specs = {}
    for name in design["template_ids"]:
        ap = SkyCoord(*apertures[name]["centre_icrs_deg"], unit="deg")
        east, north = [x.arcsec for x in c.spherical_offsets_to(ap)]
        x = east*np.cos(pa)-north*np.sin(pa)
        y = east*np.sin(pa)+north*np.cos(pa)
        bounds = [float(z) for z in (x-x_width-guard,y+a-guard,x+x_width+guard,y+b+guard)]
        x0,y0,x1,y1 = bounds
        assert max(abs(x0),abs(x1)) < region["width_height_arcsec"][0]/2+guard
        assert max(abs(y0),abs(y1)) < region["width_height_arcsec"][1]/2+guard
        corners = sky(np.array([x0,x1,x1,x0]), np.array([y0,y0,y1,y1]))
        specs[name] = {"centre_xy_arcsec":[float(x),float(y)], "guarded_bounds_xy_arcsec":bounds,
                       "cut_icrs_deg": [[float(s.ra.deg),float(s.dec.deg)] for s in
                                        sky(x+np.array(design["cut_centres_relative_x_arcsec"]),y)],
                       "guarded_corners_icrs_deg":list(zip(corners.ra.deg.tolist(),corners.dec.deg.tolist()))}
    return specs, sky
