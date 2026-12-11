"""Measure persistent secondary optical continuum ridges at fixed angular support."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

from astropy.io import fits
from astropy.wcs import WCS
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks, peak_prominences

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "EXP-0076"))
import phase_scan as phase


def circular_distance(a, b):
    return np.abs((a - b + np.pi) % (2 * np.pi) - np.pi)


def primary_curve_distances(radial_grid, chart):
    x = radial_grid[:, None] * np.cos(chart)
    y = radial_grid[:, None] * np.sin(chart)
    points = np.column_stack((phase.DISK_X.ravel(), phase.DISK_Y.ravel()))
    distance = []
    for arm in range(chart.shape[1]):
        nodes = np.column_stack((x[:, arm], y[:, arm]))
        direction = nodes[1:] - nodes[:-1]
        start = points[:, None, :] - nodes[None, :-1, :]
        fraction = np.clip(np.einsum("pij,ij->pi", start, direction) /
                           np.einsum("ij,ij->i", direction, direction), 0, 1)
        displacement = start - direction[None, :, :] * fraction[:, :, None]
        distance.append(np.sqrt(np.min(np.sum(displacement**2, axis=2), axis=1)))
    return np.stack(distance, axis=-1).reshape(*phase.DISK_X.shape, chart.shape[1])


def load_tracks(path):
    with np.load(path) as source:
        return np.stack([
            np.interp(phase.RADIUS, source["radius_arcsec"], np.unwrap(track))
            for track in source["arm_angle_rad"]
        ], axis=1)


def find_ridges(field, valid, primary, beam, threshold, minimum_span):
    """Link separately resolved peaks using the corresponding primary chart."""
    candidates = []
    distance_to_curve = primary_curve_distances(phase.RADIUS, primary)
    previous = []
    tracks = []
    # Clear the dominant ridge shoulders before measuring subordinate prominences.
    for radius, azimuths, profile, keep, distances in zip(phase.RADIUS, primary, field, valid, distance_to_curve, strict=True):
        if keep.mean() < 0.75:
            previous = []
            candidates.append([])
            continue
        arc_step = phase.PHI[1] * radius
        smoothed = gaussian_filter1d(np.where(keep, profile, 0.), .45 * beam / arc_step, mode="wrap")
        mask_weight = gaussian_filter1d(keep.astype(float), .45 * beam / arc_step, mode="wrap")
        usable = mask_weight > .995
        away = distances.min(axis=1) >= 2 * beam
        floor = np.median(smoothed[usable])
        residual = smoothed[usable & away] - np.median(smoothed[usable & away])
        mad = 1.4826 * np.median(np.abs(residual))
        extended = np.tile(smoothed, 3)
        n = len(smoothed)
        extent = int(np.ceil(3 * beam / arc_step))
        peaks = find_peaks(extended, distance=max(1, int(np.ceil(beam / arc_step))))[0]
        peaks = peaks[(peaks >= n) & (peaks < 2 * n)]
        prominence = peak_prominences(extended, peaks, wlen=2 * extent + 1)[0]
        here = []
        for point, strength in zip(peaks - n, prominence, strict=True):
            support = (point + np.arange(-extent, extent + 1)) % n
            if not (usable[support].all() and away[point]):
                continue
            if strength <= max(threshold * mad, .02 * max(smoothed[usable] - floor)):
                continue
            arm = int(np.argmin(distances[point]))
            phi = float(phase.PHI[point])
            offset = (phi - azimuths[arm] + np.pi) % (2 * np.pi) - np.pi
            here.append({"angle_deg":float(np.rad2deg(phi)),"arcsec":float(radius),
                         "arm":arm,"relative_angle":float(offset),"prominence":float(strength)})
        candidates.append(here)

        # Match mutually closest same-side points between contiguous radial bins.
        options = sorted((abs(a["relative_angle"] - b["relative_angle"]) * radius, i, j)
                         for i, (_, a) in enumerate(previous) for j, b in enumerate(here)
                         if a["arm"] == b["arm"] and a["relative_angle"] * b["relative_angle"] > 0)
        assigned_prev, assigned_current = set(), set()
        linked = []
        for distance, i, j in options:
            if distance > 2 * beam:
                break
            if i in assigned_prev or j in assigned_current:
                continue
            assigned_prev.add(i)
            assigned_current.add(j)
            tid = previous[i][0]
            tracks[tid].append(here[j])
            linked.append((tid, here[j]))
        for j, point in enumerate(here):
            if j not in assigned_current:
                linked.append((len(tracks), point))
                tracks.append([point])
        previous = linked

    persistent = [track for track in tracks if track[-1]["arcsec"] - track[0]["arcsec"] >= minimum_span * beam]
    retained_radii = {point["arcsec"] for track in persistent for point in track}
    return {
        "all_peak_counts": [len(row) for row in candidates],
        "n_tracks": len(persistent),
        "occupied_radial_bins": len(retained_radii),
        "all_secondary_candidates": candidates,
        "tracks": persistent,
    }


def controls(primary, mask, beam, threshold, minimum_span):
    r = phase.RADIUS[:, None]
    az = phase.PHI[None, :]
    features = sum(np.exp(-.5 * (circular_distance(az, track[:, None]) * r / 2.4)**2) for track in primary.T)
    ring = .8 * np.exp(-.5 * ((r - 104) / 3)**2)
    continuation_offset = 29 + .19 * (r - 88)
    envelope = .5 * (np.tanh((r - 87) / 2) - np.tanh((r - 119) / 2))
    spur_angle = primary[:, :1] + continuation_offset / r
    mirrored_spur_angle = primary[:, 1:] + continuation_offset / r
    spur = .65 * envelope * np.exp(-.5 * (circular_distance(az, spur_angle) * r / 1.5)**2)
    isolated = .9 * np.exp(-.5 * ((r - 100) / 1)**2) * np.exp(-.5 * (circular_distance(az, spur_angle) * r / 1.5)**2)
    cases = {"open": features, "open_plus_ring": features + ring,
             "open_plus_isolated_peak": features + isolated, "open_plus_secondary": features + spur,
             "open_plus_other_arm_secondary": features + .65 * envelope *
                 np.exp(-.5 * (circular_distance(az, mirrored_spur_angle) * r / 1.5)**2)}
    out = {label:find_ridges(values, mask, primary, beam, threshold, minimum_span)
           for label, values in cases.items()}
    assert all(out[label]["n_tracks"] == 0 for label in list(out)[:3])
    return out


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("research", type=Path)
    parser.add_argument("--threshold", type=float, default=.45)
    parser.add_argument("--min-span", type=float, default=3)
    parser.add_argument("--plot", type=Path)
    args = parser.parse_args()
    reference = args.archive / "m51_sings_dev/m51_sings_dev_common.fits"
    provenance = args.research / "EXP-0060/sings_analysis_provenance.json"
    synthetic = args.archive / "synthetic_m51_profiles"
    manifest = json.loads((synthetic / "manifest.json").read_text())
    assert phase.digest(reference) == json.loads(provenance.read_text())["common_artifact_sha256"]
    with fits.open(reference, checksum=True) as hdus:
        center = WCS(hdus["I"].header).world_to_pixel(phase.M51_CENTRE)
        mask = hdus["ANALYSIS_ANNULUS"].data.astype(bool)
        bands = {key: hdus[key].data.astype(float) for key in ("I", "R")}
    beam = phase.FWHM
    xy = phase.observed_xy(phase.DISK_X, phase.DISK_Y, center, .305)
    obs_tracks_file = args.archive / "m51_arm_profiles/continuum_tracks.npz"
    obs_tracks = load_tracks(obs_tracks_file)
    profiles = {}
    source = {"m51_fits":phase.digest(reference), "m51_primary":phase.digest(obs_tracks_file),
              "synthetic_manifest":phase.digest(synthetic / "manifest.json")}
    for key,native in (("I",1.553),("R",1.596)):
        values, keep = phase.analysis_image(bands[key], mask & np.isfinite(bands[key]), np.sqrt(beam**2-native**2), .305)
        profiles[f"m51_{key}"] = (*phase.polar(values, keep, xy), obs_tracks)
    side = manifest["side"]
    xy = phase.synthetic_xy(phase.DISK_X,phase.DISK_Y,((side-1)/2,)*2,.305)
    for seed, expected in manifest["captures"]["probe"].items():
        array = synthetic / "probe" / f"{seed}.f32"
        tracks_file = synthetic / f"analysis-{seed}/continuum_tracks.npz"
        assert phase.digest(array) == expected
        source[f"{seed}_probe"] = expected
        source[f"{seed}_primary"] = phase.digest(tracks_file)
        band = np.fromfile(array, dtype="<f4").reshape(3,side,side)[2].astype(float)
        values,keep = phase.analysis_image(band, np.isfinite(band), beam, .305)
        profiles[f"synthetic_{seed}"] = (*phase.polar(values,keep,xy), load_tracks(tracks_file))
    common = np.logical_and.reduce([valid for _,valid,_ in profiles.values()])
    wedge = ((np.rad2deg(phase.PHI) < 70) | (np.rad2deg(phase.PHI) >= 124))
    configurations = {"common":common,"wedge":common & wedge}
    output = {}
    for label,valid in configurations.items():
        test = controls(obs_tracks, valid, beam, args.threshold,args.min_span)
        if label == "common":
            assert max(test[k]["occupied_radial_bins"] for k in ("open_plus_secondary", "open_plus_other_arm_secondary")) >= 10
        output[label] = {
            "controls":{k:{"occupied_radial_bins":v["occupied_radial_bins"],"n_tracks":v["n_tracks"]} for k,v in test.items()},
            "maps": {key:find_ridges(values,valid,tracks,beam,args.threshold,args.min_span)
                     for key,(values,_,tracks) in profiles.items()},
        }
    if args.plot:
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(len(profiles), 1, figsize=(9,10), sharex=True, sharey=True)
        for ax, (key, (values, valid, primary)) in zip(axes, profiles.items(), strict=True):
            lower, upper = np.quantile(values[valid], [.02, .98])
            scaled = np.clip((values - lower) / (upper - lower), 0, 1)
            ax.imshow(np.where(valid, scaled, np.nan), cmap="gray", origin="lower", aspect="auto",
                      extent=[0, 360, phase.RADIUS[0], phase.RADIUS[-1]])
            for track in primary.T:
                angle = np.rad2deg(track) % 360
                angle[1:][np.abs(np.diff(angle)) > 180] = np.nan
                ax.plot(angle, phase.RADIUS, c="tab:cyan", alpha=.75, lw=.8)
            for track in output["common"]["maps"][key]["tracks"]:
                angle = np.array([point["angle_deg"] for point in track])
                angle[1:][np.abs(np.diff(angle)) > 180] = np.nan
                ax.plot(angle, [point["arcsec"] for point in track], c="tab:orange", lw=1.1)
            ax.set_title(key.replace("_", " "), loc="left")
            ax.set_ylabel("Radius (arcsec)")
        axes[-1].set_xlabel("Disk azimuth (degrees)")
        fig.tight_layout()
        fig.savefig(args.plot, dpi=150)
    print(json.dumps({"beam_arcsec":beam,"threshold_mad":args.threshold,
                      "min_radial_span_beams":args.min_span,"source":source,"results":output},
                     indent=2,allow_nan=False))


if __name__ == "__main__":
    main()
