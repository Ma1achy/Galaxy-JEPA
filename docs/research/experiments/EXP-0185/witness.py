"""CPU-only labelled polar ridge witness using archived EXP-0084 input hashes."""
import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import gaussian_filter
from scipy.optimize import linear_sum_assignment
from scipy.signal import find_peaks

ROOT = Path(sys.argv[1]).resolve()
OUT = Path(__file__).resolve().parent
EXPERIMENTS = ROOT / "docs/research/experiments"
ARCHIVE = ROOT / "datasets/splat_realism_bench/iteration16_takeover"
sys.path[:0] = [str(EXPERIMENTS / "EXP-0076"), str(EXPERIMENTS / "EXP-0084")]
import phase_scan as phase
import measure as source

RADII = source.BASE_RADII * source.M51_PC
ANGLE = phase.PHI
DEG = np.pi / 180
STEP = RADII[1] - RADII[0]


def wrapped(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def arclength(r, a):
    return float(np.hypot(np.diff(r), np.sqrt(r[1:] * r[:-1]) * wrapped(np.diff(a))).sum())


def peaks(field, mask, beam, floor=.045):
    span = phase.robust_range(field[mask])
    peak_lists = []
    for r, row, valid in zip(RADII, field, mask):
        clean = np.where(valid, row, np.nanmedian(row[valid]))
        tiled = np.tile(clean, 3)
        found, info = find_peaks(tiled, prominence=span * floor,
                                 distance=max(2, int(.7 * beam / (r * DEG))))
        good = (found >= ANGLE.size) & (found < 2 * ANGLE.size)
        pts = []
        for ind, prominence in zip(found[good], info["prominences"][good]):
            near = max(2, int(beam / (r * DEG)))
            if not np.all(valid[np.arange(ind-near, ind+near+1) % ANGLE.size]):
                continue
            center = tiled[ind]
            left, right = tiled[ind-1], tiled[ind+1]
            denominator = left - 2*center + right
            offset = float(np.clip(.5 * (left-right) / denominator, -.5, .5)) if denominator else 0.
            pts.append(((ind % ANGLE.size + offset) * DEG, float(prominence / span)))
        peak_lists.append(pts)
    return peak_lists


def tracks(field, mask, beam, floor):
    """One-to-one peak linking with a one-step gap recorded as separate tracks."""
    found = peaks(field, mask, beam, floor)
    result = []
    recent = []
    for row, pts in enumerate(found):
        angles = np.array([angle for angle, score in pts])
        assigned = {}
        if recent and pts:
            cost = []
            for track in recent:
                last = track[-1][1]
                increment = wrapped(last - track[-2][1]) if len(track) > 1 else 0.
                predicted = (last + increment) % (2*np.pi)
                limit = 4.5 * STEP / RADII[row] + .45 * beam / RADII[row]
                distance = abs(wrapped(angles - predicted)) / limit
                absolute = abs(wrapped(angles - last)) / limit
                cost.append(np.where(absolute < 1.6, distance, 99.))
            cost = np.array(cost)
            rows, cols = linear_sum_assignment(cost)
            for ri, ci in zip(rows, cols):
                if cost[ri, ci] <= 1.:
                    assigned[int(ci)] = recent[ri]
        recent = []
        for index, (angle, prominence) in enumerate(pts):
            t = assigned.get(index)
            if t is None:
                t = []
                result.append(t)
            t.append((row, angle, prominence))
            recent.append(t)
    return [np.array(t) for t in result if len(t) >= 3]


def primary(traces, row_start):
    """Order by extent × accumulated prominence; constrain one pair at pivot."""
    pivot = row_start + 3
    eligible = [t for t in traces if t[0, 0] <= pivot <= t[-1, 0] and t[-1, 0] - pivot >= 3]
    eligible.sort(key=lambda t: len(t) * np.median(t[:, 2]), reverse=True)
    if not eligible:
        return []
    first = eligible[0]
    phi = first[first[:, 0] == pivot, 1][0]
    match = [t for t in eligible[1:] if abs(wrapped(t[t[:, 0] == pivot, 1][0] - phi)) > 105 * DEG]
    return [first, *match[:1]]


def topology(traces, leaders, field, mask, beam):
    """Record a connected-arm image witness, not a physical branch classification."""
    reports = []
    for parent in leaders:
        parent_by_row = {int(k): (a, v) for k, a, v in parent}
        for child in traces:
            if any(child is track for track in leaders):
                continue
            first, last = int(child[0, 0]), int(child[-1, 0])
            nrows = [int(k) for k in child[:, 0] if int(k) in parent_by_row]
            if len(nrows) < 4 or nrows[0] != first or first == 0 or first-1 not in parent_by_row:
                continue
            overlap = child[:len(nrows)]
            p = np.array([parent_by_row[k][0] for k in nrows])
            r = RADII[nrows]
            # Nearest Cartesian distance to the parent chart, not same-radius separation.
            all_r = RADII[parent[:, 0].astype(int)]
            all_a = parent[:, 1]
            chart = all_r[:, None] * np.column_stack((np.cos(all_a), np.sin(all_a)))
            coords = r[:, None] * np.column_stack((np.cos(overlap[:, 1]), np.sin(overlap[:, 1])))
            distance = np.linalg.norm(coords[:, None, :] - chart[None, :, :], axis=2).min(axis=1) / beam
            tip_tangent = np.arctan2(coords[1, 1]-coords[0, 1], coords[1, 0]-coords[0, 0])
            backward_values = coords[0] - .65*beam*np.array([np.cos(tip_tangent), np.sin(tip_tangent)])
            attach = float(np.min(np.linalg.norm(chart-backward_values, axis=1)) / beam)
            reported_start = float(distance[0])
            stable = np.flatnonzero(distance >= 1.)
            contig = np.split(stable, np.where(np.diff(stable) > 1)[0]+1)
            segment_lengths = [arclength(r[s], overlap[s, 1]) / beam for s in contig if len(s) >= 3]
            length = max(segment_lengths, default=0.)
            if length < 3.:
                continue
            a, b = p[0], overlap[0, 1]
            line = (a + np.linspace(0., 1., 11) * wrapped(b-a)) % (2*np.pi)
            ix = np.rint(line / DEG).astype(int) % len(ANGLE)
            earlier = int(first-1)
            bridge_value = None
            if np.all(mask[first, ix]) and np.all(mask[earlier, ix]):
                ped = float(np.median(field[first, mask[first]]))
                scale = float(min(field[first, ix[0]], field[first, ix[-1]]) - ped)
                if scale > 0:
                    bridge_value = float((field[first, ix].min() - ped) / scale)
            reports.append({
                "first_last_radius_pc": [float(RADII[first]), float(RADII[last])],
                "attachment_back_extrapolated_fwhm": attach,
                "start_normal_fwhm": reported_start,
                "separated_arclength_fwhm": length,
                "junction_saddle_ratio": bridge_value,
                "eligible_attached": bool(attach <= 1. and reported_start <= 1.6 and
                                          bridge_value is not None and bridge_value >= .50),
            })
    return reports


def signal(field, mask):
    """Canonical least-squares harmonic convention, excluding unobserved angles."""
    out = np.full(len(RADII), np.nan + 1j*np.nan)
    for k, valid in enumerate(mask):
        fit = phase.HARMONICS[valid]
        if valid.mean() >= .75 and np.linalg.cond(fit) <= 30:
            p, *_ = np.linalg.lstsq(fit, field[k, valid], rcond=None)
            out[k] = (p[3] - 1j * p[4]) / 2
    return out


def gaussian(phi, theta, width, radius):
    return np.exp(-.5 * (wrapped(phi-theta) * radius / width)**2)


def models(r):
    u = np.clip((r - 3850.) / 1650., 0., 1.)
    g = np.sin(np.pi*u)**4
    base = 3.2*np.log(r / 3500.) + .52
    fade = np.sin(np.pi*np.clip((r-4150.)/2500., 0., 1.))**2
    return g, base, fade


def manufactured(r, phi, variant):
    g, base, fade = models(r)
    primary_displacement = np.zeros_like(r)
    relative = np.zeros_like(r)
    if variant in ("control", "pitch", "weight", "branch", "detached", "shoulder", "knots"):
        relative = .34 + .12 * np.sin((r-2500.) / 1800.)
    if variant == "pitch":
        primary_displacement = .10 * g
    a = base + primary_displacement
    b = base + np.pi + relative + primary_displacement
    fraction = .5 + (.31*g if variant in ("weight", "antipodal_weight") else 0.)
    width = 85.
    amp = 75*np.exp(-(r-2700.)/11500.)
    pa = gaussian(phi, a, width, r)
    pb = gaussian(phi, b, width, r)
    patch = np.zeros_like(r)
    child = a
    if variant in ("branch", "detached", "shoulder", "knots"):
        growth = np.clip((r-4050.)/1700., 0., 1.)
        child = a - (.65*growth if variant == "branch" else .52)
        patch = .88*fade
        if variant == "detached":
            patch *= (r >= 4550.)
        if variant == "shoulder":
            child = a-.08
        if variant == "knots":
            patch *= np.maximum(0., np.cos((r-4400.)/43.))**9
    pc = gaussian(phi, child, width, r)
    # Angular density normalized by the continuum Gaussian integral. Verify sample closure separately.
    field = .13 + amp*r/(np.sqrt(2*np.pi)*width) * ((1-fraction)*((1-patch)*pa+patch*pc)+fraction*pb)
    return field, a, b


def projected(variant, beam, inc=22.):
    pixel = 24.
    axis = (np.arange(601)-300.) * pixel
    y, x = np.meshgrid(axis/np.cos(inc*DEG), axis, indexing="ij")
    r = np.maximum(np.hypot(x, y), 1.)
    values, _, _ = manufactured(r, np.arctan2(y, x), variant)
    processed = gaussian_filter(values, beam / (2.354820045*pixel), mode='constant')
    x = 300. + RADII[:, None]*np.cos(ANGLE) / pixel
    y = 300. + RADII[:, None]*np.sin(ANGLE)*np.cos(inc*DEG) / pixel
    return phase.polar(processed, np.ones(processed.shape, dtype=bool), (x, y))[0]


def observation_fields(beam, hashes):
    s51 = ARCHIVE / "m51_sings_dev/m51_sings_dev_common.fits"
    s51_meta = EXPERIMENTS / "EXP-0060/sings_analysis_provenance.json"
    s61_meta = EXPERIMENTS / "EXP-0084/provenance.json"
    p51 = json.loads(s51_meta.read_text())
    p61 = json.loads(s61_meta.read_text())
    s61 = ARCHIVE / "m61_matched_resolved_continuum" / p61["data"]["file"]
    for name, path, digest in (("M51", s51, p51["common_artifact_sha256"]),
                               ("M61", s61, p61["data"]["sha256"])):
        actual = phase.digest(path)
        assert actual == digest, (name, actual, digest)
        hashes[name] = actual
    fields = {}
    with fits.open(s51, checksum=True) as hdus:
        wcs = WCS(hdus["R"].header).celestial
        center = wcs.world_to_pixel(phase.M51_CENTRE)
        mask = hdus["ANALYSIS_ANNULUS"].data.astype(bool)
        for band, native in (("R", 1.596), ("I", 1.553)):
            field = hdus[band].data.astype(float)
            smooth, valid = phase.analysis_image(field, mask & np.isfinite(field),
                        np.sqrt((beam/source.M51_PC)**2 - native**2), .305)
            for tag, pa, inc in poses(phase.PA, phase.INC):
                coords = phase.observed_xy(phase.DISK_X, phase.DISK_Y, center, .305, pa, inc)
                fields[f"M51 {band}/{tag}"] = phase.polar(smooth, valid, coords)
    with fits.open(s61) as hdus:
        field, variance, bits = [hdu.data.astype(dtype) for hdu, dtype in zip(hdus,(float,float,int))]
        native = p61["data"]["psf"]["fwhm_p16_p50_p84_arcsec"][1]
        scale = p61["data"]["sampling_arcsec"]
        reject = sum(1 << b for b in p61["data"]["image_bit_rejections"])
        mask = np.isfinite(field) & np.isfinite(variance) & (variance > 0) & ((bits & reject) == 0)
        center = WCS(hdus[0].header).celestial.world_to_pixel_values(*source.M61_CENTER)
        smooth, valid = phase.analysis_image(field, mask, np.sqrt((beam/source.M61_PC)**2-native**2), scale)
        ratio = source.M51_PC / source.M61_PC
        for tag, pa, inc in poses(source.M61_PA, source.M61_INC):
            coords = phase.observed_xy(phase.DISK_X*ratio, phase.DISK_Y*ratio, center, scale, pa, inc)
            fields[f"M61 r/{tag}"] = phase.polar(smooth, valid, coords)
    # Preserve EXP-0084's exact all-seven-map nominal support, including the synthetic planes.
    synth = ARCHIVE / "synthetic_m51_profiles"
    manifest = json.loads((synth/"manifest.json").read_text())
    side = manifest["side"]
    center_s = ((side-1)/2,)*2
    assert manifest["scenePixelArcsec"] == .305
    assert manifest["camera"]["inclDeg"] == 22
    assert manifest["camera"]["paDeg"] == manifest["camera"]["azDeg"] == manifest["camera"]["persp"] == 0
    for seed in ("7", "628", "941"):
        item = synth / "probe" / f"{seed}.f32"
        digest = phase.digest(item)
        assert digest == manifest["captures"]["probe"][seed]
        hashes[f"Synthetic {seed}"] = digest
        plane = np.fromfile(item, dtype="<f4").reshape(3, side, side)[2].astype(float)
        smooth, valid = phase.analysis_image(plane, np.isfinite(plane), beam/source.M51_PC, .305)
        xy = phase.synthetic_xy(phase.DISK_X, phase.DISK_Y, center_s, .305)
        fields[f"Synthetic {seed}/nominal"] = phase.polar(smooth, valid, xy)
    return fields


def poses(pa, inc):
    return (("nominal",pa,inc), ("PA -5",pa-5,inc), ("PA +5",pa+5,inc),
            ("incl -3",pa,inc-3), ("incl +3",pa,inc+3))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inspect(field, use, beam, floor):
    traces = tracks(field, use, beam, floor)
    pivot = np.flatnonzero(RADII >= 3800.)[0]
    leaders = primary(traces, pivot)
    branches = topology(traces, leaders, field, use, beam)
    harmonic = signal(field, use)
    rows = np.arange(len(RADII)) >= pivot
    reliable = rows & np.isfinite(harmonic)
    harmonic_phase = -.5*np.unwrap(np.angle(harmonic[reliable]))
    leader_results = []
    for t in leaders:
        good = t[t[:, 0] >= pivot]
        r = RADII[good[:, 0].astype(int)]
        angle = np.unwrap(good[:, 1])
        projected_advance = float(np.rad2deg(angle[-1]-angle[0]))
        nbeam = int(np.ceil(3*beam/STEP))
        expressed = []
        for j in range(0, len(r)-nbeam, nbeam):
            slot = slice(j, j+nbeam+1)
            slope = np.polyfit(np.log(r[slot]), angle[slot], 1)[0]
            expressed.append(float(phase.pitch(slope)))
        leader_results.append({"range_pc": [float(r[0]), float(r[-1])],
                               "advance_deg": projected_advance,
                               "median_peak_over_field_range": float(np.median(good[:, 2])),
                               "three_beam_block_pitch_deg": expressed})
    report = {"ridges": len(traces), "primary": leader_results, "branches": branches,
              "candidate_attachments": sum(int(x["eligible_attached"]) for x in branches),
              "m2_advance_deg": float(np.rad2deg(harmonic_phase[-1]-harmonic_phase[0])),
              "minimum_polar_coverage": float(use[rows].mean(axis=1).min())}
    return report, (field, use, traces, leaders)


def exact_controls():
    r = RADII[:, None]
    phi = (np.arange(16384)/16384*2*np.pi)[None, :]
    expected = ["control","pitch","weight","antipodal","antipodal_weight","branch","detached","shoulder","knots"]
    c2, totals = {}, {}
    for key in expected:
        f, _, _ = manufactured(r, phi, key)
        c2[key] = np.mean(f*np.exp(-2j*phi), axis=1)
        totals[key] = np.mean(f, axis=1)
    total_err = max(float(np.max(abs(t-totals["control"])/totals["control"])) for t in totals.values())
    assert total_err < 1e-12, total_err
    d_phase = {k: float(np.rad2deg(np.max(abs(wrapped(np.angle(c2[k] / c2[
        "antipodal" if k=="antipodal_weight" else "control"])) * .5)))) for k in expected if k != "antipodal"}
    assert d_phase["antipodal_weight"] < 1e-10, d_phase
    assert abs(d_phase["pitch"] - np.rad2deg(.10*max(models(RADII)[0]))) < 1e-10
    assert d_phase["weight"] > 3., d_phase
    return {"max_relative_annular_flux_error": total_err, "m2_peak_shift_deg": d_phase}


def matched_label_offsets(first, other, beam):
    """Compare anchored tracks with the nearest as-yet unassigned peer."""
    comparisons = []
    unassigned = other.copy()
    for t in first:
        best = None
        for u in unassigned:
            common, a, b = np.intersect1d(t[:, 0],u[:, 0], return_indices=True)
            if len(common) < int(3*beam/STEP):
                continue
            distance = abs(wrapped(t[a,1]-u[b,1]))*RADII[common.astype(int)]/beam
            if best is None or np.median(distance) < best[0]:
                best = (float(np.median(distance)), u, common, distance)
        if best is not None and best[0] < 3.:
            median, u, common, distance = best
            unassigned = [v for v in unassigned if v is not u]
            comparisons.append({"common_contiguous_rows": len(common),
                                "median_same_radius_arc_offset_fwhm": median,
                                "p90_same_radius_arc_offset_fwhm": float(np.quantile(distance,.90))})
    return comparisons


def ridge_shift(final_labels, variant):
    """Measure each linked track against initial planted centre, without refitting it."""
    out = []
    a0, b0 = manufactured(RADII, ANGLE[0], "antipodal" if variant=="antipodal_weight" else "control")[1:]
    for expected in (a0,b0):
        candidates = []
        for t in final_labels:
            rix = t[:, 0].astype(int)
            angle = wrapped(t[:, 1]-expected[rix])
            candidates.append((float(np.median(abs(angle))), t, rix, angle))
        if candidates:
            median, t, rix, angle = min(candidates, key=lambda k:k[0])
            bump = (RADII[rix] > 3900) & (RADII[rix] < 5400)
            if median < .5 and bump.any():
                out.append({"rows": len(rix), "median_offset_deg": float(np.rad2deg(np.median(angle))),
                            "max_offset_in_bump_deg": float(np.rad2deg(np.max(abs(angle[bump]))))})
    return out


def figure(artifacts, filename):
    fig, axs = plt.subplots(3, 3, sharex=True, sharey=True, figsize=(13, 10))
    for ax, (title, (vals, mask, all_tracks, leaders)) in zip(axs.flat, artifacts.items()):
        p10, p95 = np.quantile(vals[mask], [.1,.95])
        ax.imshow(np.where(mask, np.clip((vals-p10)/(p95-p10),0.,1.), np.nan),
                  origin='lower', aspect='auto', extent=(0,360,RADII[0]/1000,RADII[-1]/1000),cmap='gray')
        for tracks_list, color, opacity, size in ((all_tracks,'cyan',.46,1.5),(leaders,'orange',1.,4.)):
            for t in tracks_list:
                ax.scatter(np.rad2deg(t[:, 1]) % 360,RADII[t[:, 0].astype(int)]/1000,
                           s=size,c=color,alpha=opacity,linewidth=0)
        ax.axhline(3.8,color='white',linewidth=.5,alpha=.8)
        ax.set_title(title)
    for ax in axs.flat[len(artifacts):]:
        ax.set_visible(False)
    fig.supxlabel('Disk azimuth (degrees)')
    fig.supylabel('Deprojected radius (kpc)')
    fig.tight_layout()
    fig.savefig(filename, dpi=125)
    plt.close(fig)


def main():
    result = {"experiment": "EXP-0185", "status": "CPU diagnostic",
              "source_digests": {"phase_scan_0076": digest(Path(phase.__file__)),
                                 "measure_0084": digest(Path(source.__file__))},
              "exact_annular_controls": exact_controls(), "variants": {}}
    all_controls = ["control","pitch","weight","antipodal_weight","branch","detached","shoulder","knots"]
    for sky_beam in (200.,220.):
        measured = {}
        row = result["variants"][f"{sky_beam:.0f}pc"] = {"controls": {}, "observations": {}}
        fields = observation_fields(sky_beam, result["source_digests"])
        nominal = np.logical_and.reduce([mask for label, (field,mask) in fields.items() if label.endswith("/nominal")])
        hard = np.logical_and.reduce([mask for field,mask in fields.values()])
        wedge = (ANGLE < 70*DEG) | (ANGLE >= 124*DEG)
        controls_maps = {}
        disk_beam = sky_beam / min(np.cos(source.M61_INC*DEG),np.cos(phase.INC*DEG))
        projected_fields = {key: projected(key, sky_beam) for key in [*all_controls, "antipodal"]}
        for label in all_controls:
            field = projected_fields[label]
            row["controls"][label] = {}
            for mask_id, keep in (("full",np.ones_like(field,dtype=bool)), ("dev_common",nominal), ("dev_wedge",nominal & wedge)):
                analysis, art = inspect(field, keep, disk_beam, .045)
                analysis["offsets_from_planted_baseline"] = ridge_shift(art[3],label)
                ref = "antipodal" if label == "antipodal_weight" else "control"
                candidate, baseline = signal(field, keep), signal(projected_fields[ref], keep)
                common = np.isfinite(candidate) & np.isfinite(baseline) & (abs(baseline) > 0)
                angle = np.rad2deg(abs(wrapped(np.angle(candidate[common] / baseline[common]))) / 2)
                analysis["all_support_peak_phase_shift_deg"] = float(angle.max())
                row["controls"][label][mask_id] = analysis
                if mask_id == "dev_common":
                    controls_maps[label] = art
        for label, (field, valid) in fields.items():
            tag = label.split('/')[-1]
            for mask_id, keep in (("nominal", nominal & valid), ("all_pose_common",hard & valid), ("dev_wedge",nominal & valid & wedge)):
                if tag != "nominal" and mask_id != "all_pose_common":
                    continue
                for floor in (.045, .065):
                    analysis, art = inspect(field, keep, disk_beam, floor)
                    ident = f"{label}/{mask_id}/{floor:.3f}"
                    row["observations"][ident] = analysis
                    if floor == .045 and mask_id == "nominal":
                        measured[label] = art
        m51r = measured["M51 R/nominal"]
        m51i = measured["M51 I/nominal"]
        row["M51_common_label_offsets"] = matched_label_offsets(m51r[3], m51i[3], disk_beam)
        if sky_beam == 200.:
            figure(controls_maps, OUT/"controls.png")
            figure(measured, OUT/"observations.png")
    (OUT/"report.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
