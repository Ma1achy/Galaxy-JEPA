"""Paired recreation scores: each render against the one real galaxy it was conditioned on.

The population scores in loop.py ask "could these renders be drawn from the cell's reals?". These
ask the stricter question "is this render *that* galaxy?", in four ways:

- Re-identification: rank of the original real among a gallery of reals, by C4 distance from
  the render. Chance is a median rank of (N+1)/2.
- Noise floor: the median C4 distance from the observed stamp to copies with a second survey
  noise draw. PSF-smoothed and copy-to-copy floors are diagnostics.
- Round-trip pixels: per-band reduced chi^2 and an azimuthally averaged residual profile in
  noise units. Pixel chi^2 is dominated by position-angle mismatch: no PA column exists in the
  probe_v2 metadata.csv, the bench manifest, Hart+16 or Simard+11 table 1, so the
  render's azimuth is a hash of the id and the azimuthal profile is the structured statistic.
- GZ2 votes: frozen linear probes from C4 embeddings to raw GZ2 vote fractions (probe_v2
  metadata; the project forbids debiased fractions), fitted on probe-train bank stamps only, read
  on the render and compared with that galaxy's own votes.

Everything here is array-in, array-out except the vote loader; loop.py owns the encoder pass.
"""

from __future__ import annotations

import csv
import json
import math
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
from tools.realism_loop.forward_model import SURVEY_PROFILES

GAIN = SURVEY_PROFILES["sdss_dr17"].shot_gain_e_per_unit
SDSS_PX = 0.396
CORNER_PX = 20
#: Noise realisations per target for the floor.
K_COPIES = 8
#: rot90, rot180, mirror: C4 should place each next to its original if it is orientation-blind.
ORIENTATIONS = ("rot90", "rot180", "flip")
TOP_K = (1, 10, 100)
#: name -> (task, answer) in GZ2 column naming. Fractions past t01 are conditional on the
#: tree reaching the task, and N is that task's own vote count.
VOTE_QUESTIONS = {
    "smooth": ("t01_smooth_or_features", "a01_smooth"),
    "features": ("t01_smooth_or_features", "a02_features_or_disk"),
    "edge_on": ("t02_edgeon", "a04_yes"),
    "bar": ("t03_bar", "a06_bar"),
    "spiral": ("t04_spiral", "a08_spiral"),
    "bulge_obvious": ("t05_bulge_prominence", "a12_obvious"),
    "odd": ("t06_odd", "a14_yes"),
    "round": ("t07_rounded", "a16_completely_round"),
    "irregular": ("t08_odd_feature", "a22_irregular"),
    "arms_2": ("t11_arms_number", "a32_2"),
}
RIDGE_ALPHAS = (1e-1, 1.0, 10.0, 100.0, 1000.0, 1e4)


# --------------------------------------------------------------------------- re-identification


def pairwise(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    sq = (a * a).sum(1)[:, None] + (b * b).sum(1)[None] - 2 * a @ b.T
    return np.sqrt(np.maximum(sq, 0.0))


def reid_ranks(queries: np.ndarray, gallery: np.ndarray, target_rows: Sequence[int]) -> np.ndarray:
    """1 + the number of gallery members strictly closer to each query than its own original.

    A tie with the original does not count against the render, so an exact copy ranks 1.
    """
    d = pairwise(queries, gallery)
    own = d[np.arange(len(d)), np.asarray(target_rows)]
    return 1 + (d < own[:, None]).sum(1)


def rank_summary(ranks: np.ndarray, n_gallery: int, *, n_boot: int = 2000, seed: int = 0) -> dict:
    """Median and mean-log rank, top-k rates and their chance values, CIs over renders.

    The median rank of 12 renders often bootstraps to a zero-width interval, so compare reads the
    mean log10 rank, whose interval only collapses when every rank is equal.
    """
    ranks = np.asarray(ranks, np.float64)
    rng = np.random.default_rng(seed)
    boots = ranks[rng.integers(0, ranks.size, (n_boot, ranks.size))]

    def ci(values: np.ndarray) -> list[float]:
        return np.percentile(values, [2.5, 97.5]).tolist()

    out = {
        "n_gallery": int(n_gallery),
        "ranks": ranks.astype(int).tolist(),
        "median_rank": float(np.median(ranks)),
        "median_rank_ci95": ci(np.median(boots, 1)),
        "median_percentile": float(np.median(ranks) / n_gallery),
        "median_percentile_ci95": (np.asarray(ci(np.median(boots, 1))) / n_gallery).tolist(),
        "mean_log10_rank": float(np.log10(ranks).mean()),
        "mean_log10_rank_ci95": ci(np.log10(boots).mean(1)),
        "chance": {
            "median_rank": (n_gallery + 1) / 2,
            "mean_log10_rank": float(np.log10(np.arange(1, n_gallery + 1)).mean()),
        },
    }
    for k in TOP_K:
        out[f"top{k}"] = float((ranks <= k).mean())
        out[f"top{k}_ci95"] = ci((boots <= k).mean(1))
        out["chance"][f"top{k}"] = min(k / n_gallery, 1.0)
    return out


# --------------------------------------------------------------------------- noise model


def corners(chw: np.ndarray, k: int = CORNER_PX) -> np.ndarray:
    c = chw.shape[0]
    return np.concatenate(
        [
            chw[:, :k, :k].reshape(c, -1),
            chw[:, :k, -k:].reshape(c, -1),
            chw[:, -k:, :k].reshape(c, -1),
            chw[:, -k:, -k:].reshape(c, -1),
        ],
        axis=1,
    ).astype(np.float64)


def sky_and_sigma(chw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-band corner sky level and its MAD sigma (isolate_central's corners)."""
    c = corners(np.asarray(chw))
    sky = np.median(c, axis=1)
    return sky, 1.4826 * np.median(np.abs(c - sky[:, None]), axis=1)


def pixel_variance(chw: np.ndarray, sigma_sky: np.ndarray | None = None, gain: float = GAIN):
    """Sky variance plus source Poisson variance, max(sky-subtracted, 0) / gain, in nMgy^2."""
    chw = np.asarray(chw, np.float64)
    sky, sigma = sky_and_sigma(chw)
    if sigma_sky is not None:
        sigma = np.asarray(sigma_sky, np.float64)
    return sigma[:, None, None] ** 2 + np.maximum(chw - sky[:, None, None], 0.0) / gain


def psf_sigma_px(psf_fwhm_arcsec: float) -> float:
    return psf_fwhm_arcsec / (2 * math.sqrt(2 * math.log(2))) / SDSS_PX


def noise_copies(
    chw: np.ndarray,
    k: int,
    rng: np.random.Generator,
    *,
    smooth_px: float | None,
    gain: float = GAIN,
) -> np.ndarray:
    """K survey-noise realisations of a real stamp.

    With smooth_px set, PSF-scale smoothing removes most of the original noise before one
    draw is added. The smoothing also blurs real structure and increased the real-to-copy C4
    distance on the S2 baselines. Copy-to-copy distances share the same smoothed structure.
    With smooth_px None, the observed stamp takes a second draw, giving about sqrt(2) sigma
    total noise. This two-draw variant supplies the primary real-to-copy floor.
    """
    from scipy import ndimage

    chw = np.asarray(chw, np.float64)
    _, sigma = sky_and_sigma(chw)  # measured on the observed stamp: smoothing hides the sky noise
    base = chw
    if smooth_px is not None:
        base = np.stack([ndimage.gaussian_filter(band, smooth_px) for band in chw])
    std = np.sqrt(pixel_variance(base, sigma, gain))
    return (base[None] + rng.standard_normal((k, *chw.shape)) * std[None]).astype(np.float32)


def floor_distances(e_real: np.ndarray, e_copies: np.ndarray) -> dict:
    """C4 distances real-to-copy (K) and copy-to-copy (K(K-1)/2) for one target."""
    rc = pairwise(e_real[None], e_copies)[0]
    cc = pairwise(e_copies, e_copies)[np.triu_indices(len(e_copies), 1)]
    return {
        "real_to_copy_median": float(np.median(rc)),
        "copy_to_copy_median": float(np.median(cc)),
    }


def orientations(chw: np.ndarray) -> list[np.ndarray]:
    return [
        np.ascontiguousarray(np.rot90(chw, 1, axes=(1, 2))),
        np.ascontiguousarray(np.rot90(chw, 2, axes=(1, 2))),
        np.ascontiguousarray(np.flip(chw, axis=2)),
    ]


# --------------------------------------------------------------------------- pixels


def reduced_chi2(render: np.ndarray, real: np.ndarray, gain: float = GAIN) -> list[float]:
    """Per-band mean of (render - real)^2 over the sum of both stamps' pixel variances."""
    a, b = np.asarray(render, np.float64), np.asarray(real, np.float64)
    var = pixel_variance(a, gain=gain) + pixel_variance(b, gain=gain)
    diff = (a - sky_and_sigma(a)[0][:, None, None]) - (b - sky_and_sigma(b)[0][:, None, None])
    return (diff**2 / var).mean(axis=(1, 2)).tolist()


def azimuthal_residual(
    render: np.ndarray, real: np.ndarray, radius_px: float, *, width: float = 2.0, gain=GAIN
) -> dict:
    """Annulus-median residual profile about the stamp centre, in noise units, per band.

    The median of the difference image in each annulus, so a field star in either stamp is an
    outlier rather than a shift, and where the two agree the difference is symmetric noise whose
    median has error 1.2533 sigma / sqrt(n). A turned copy of an elongated galaxy leaves a
    difference symmetric about zero in every annulus, so position angle barely enters.
    """
    a, b = np.asarray(render, np.float64), np.asarray(real, np.float64)
    var = pixel_variance(a, gain=gain) + pixel_variance(b, gain=gain)
    a = a - sky_and_sigma(a)[0][:, None, None]
    b = b - sky_and_sigma(b)[0][:, None, None]
    h, w = a.shape[1:]
    rr = np.hypot(*(np.mgrid[:h, :w] - np.array([(h - 1) / 2, (w - 1) / 2])[:, None, None]))
    edges = np.arange(0.0, max(radius_px, 2 * width) + width / 2, width)
    profiles = []
    for band in range(a.shape[0]):
        z = []
        for lo, hi in zip(edges[:-1], edges[1:], strict=True):
            ring = (rr >= lo) & (rr < hi)
            n = int(ring.sum())
            if n < 4:
                continue
            err = 1.2533 * math.sqrt(var[band][ring].mean() / n)
            z.append(np.median(a[band][ring] - b[band][ring]) / err)
        profiles.append(np.asarray(z))
    return {
        "radius_px": float(edges[-1]),
        "annulus_px": width,
        "rms_sigma": [float(np.sqrt((z**2).mean())) for z in profiles],
        "mean_sigma": [float(z.mean()) for z in profiles],
        "profile_r_sigma": profiles[1].round(2).tolist() if len(profiles) > 1 else [],
    }


# --------------------------------------------------------------------------- GZ2 vote probes


def ridge_fit(x: np.ndarray, y: np.ndarray, w: np.ndarray, alpha: float) -> np.ndarray:
    """Weighted ridge on standardised features; returns [bias, coefs...] for raw-x prediction."""
    mu = np.average(x, axis=0, weights=w)
    sd = x.std(0) + 1e-8
    z = (x - mu) / sd
    ym = np.average(y, weights=w)
    zw = z * w[:, None]
    beta = np.linalg.solve(z.T @ zw + alpha * np.eye(z.shape[1]), zw.T @ (y - ym))
    coef = beta / sd
    return np.concatenate([[ym - mu @ coef], coef])


def ridge_predict(params: np.ndarray, x: np.ndarray) -> np.ndarray:
    return np.clip(params[0] + np.asarray(x, np.float64) @ params[1:], 0.0, 1.0)


def fit_vote_probe(
    x: np.ndarray,
    frac: np.ndarray,
    n_votes: np.ndarray,
    *,
    alphas: Sequence[float] = RIDGE_ALPHAS,
    folds: int = 5,
    seed: int = 0,
) -> dict:
    """Vote-count-weighted linear probe from frozen embeddings to one vote fraction.

    Alpha by k-fold CV inside the fit set (vote-weighted MSE), then refit on all of it. Rows with
    no votes for the task (a bar fraction on a smooth galaxy) carry no information and leave.
    """
    x, frac, n_votes = np.asarray(x, np.float64), np.asarray(frac, float), np.asarray(n_votes)
    keep = np.isfinite(frac) & (n_votes > 0)
    x, frac, w = x[keep], frac[keep], n_votes[keep].astype(np.float64)
    if keep.sum() < 10 * folds:
        raise ValueError(f"Only {keep.sum()} voted rows to fit a probe")
    fold = np.random.default_rng(seed).permutation(len(frac)) % folds
    cv = {}
    for alpha in alphas:
        err = 0.0
        for f in range(folds):
            tr, te = fold != f, fold == f
            p = ridge_predict(ridge_fit(x[tr], frac[tr], w[tr], alpha), x[te])
            err += float((w[te] * (p - frac[te]) ** 2).sum())
        cv[alpha] = err / w.sum()
    alpha = min(cv, key=cv.get)
    params = ridge_fit(x, frac, w, alpha)
    resid = ridge_predict(params, x) - frac
    var = float(np.average((frac - np.average(frac, weights=w)) ** 2, weights=w))
    return {
        "params": params,
        "alpha": alpha,
        "n_fit": int(keep.sum()),
        "cv_weighted_mse": cv[alpha],
        "cv_r2": 1.0 - cv[alpha] / var if var > 0 else float("nan"),
        "train_weighted_mae": float(np.average(np.abs(resid), weights=w)),
    }


def vote_agreement(pred: np.ndarray, frac: np.ndarray, n_votes: np.ndarray) -> dict:
    """Predicted against observed vote fractions, weighted by and with errors from vote counts.

    Each galaxy's fraction is uncertain as Beta(fN + 1/2, (1-f)N + 1/2) (Jeffreys); a prediction
    "agrees" when it falls inside that posterior's central 95%. Galaxies without votes leave.
    """
    from scipy.stats import beta

    pred, frac, n = (np.asarray(v, np.float64) for v in (pred, frac, n_votes))
    keep = np.isfinite(frac) & np.isfinite(pred) & (n > 0)
    pred, frac, n = pred[keep], frac[keep], n[keep]
    if not len(n):
        return {"n": 0}
    a, b = frac * n + 0.5, (1 - frac) * n + 0.5
    lo, hi = beta.ppf(0.025, a, b), beta.ppf(0.975, a, b)
    sd = beta.std(a, b)
    return {
        "n": int(len(n)),
        "weighted_mae": float(np.average(np.abs(pred - frac), weights=n)),
        "median_abs_z": float(np.median(np.abs(pred - frac) / sd)),
        "within_beta95": float(((pred >= lo) & (pred <= hi)).mean()),
        "median_votes": float(np.median(n)),
    }


def distribution(values: Iterable[float]) -> dict:
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], np.float64)
    if not len(v):
        return {"n": 0}
    q = np.percentile(v, [25, 50, 75])
    return {"n": int(len(v)), "median": float(q[1]), "iqr": [float(q[0]), float(q[2])]}


def ks(a: Sequence[float], b: Sequence[float]) -> dict:
    from scipy.stats import ks_2samp

    a = [x for x in a if x is not None and np.isfinite(x)]
    b = [x for x in b if x is not None and np.isfinite(x)]
    if len(a) < 3 or len(b) < 3:
        return {"statistic": None, "p": None}
    r = ks_2samp(a, b)
    return {"statistic": float(r.statistic), "p": float(r.pvalue)}


def _vote_header(header: Sequence[str]) -> dict[str, tuple[str, list[str]]]:
    """Per question: its raw fraction column and the count columns of its task."""
    out = {}
    for name, (task, answer) in VOTE_QUESTIONS.items():
        fraction = f"{task}_{answer}_fraction"
        counts = [h for h in header if h.startswith(f"{task}_") and h.endswith("_count")]
        if fraction not in header or not counts:
            raise KeyError(f"Vote table lacks {fraction} or the {task} count columns")
        out[name] = (fraction, counts)
    return out


def parse_vote_row(row: dict, columns: dict[str, tuple[str, list[str]]]) -> dict:
    out = {}
    for name, (fraction, counts) in columns.items():
        n = sum(float(row[c] or 0) for c in counts)
        f = float(row[fraction]) if row[fraction] not in ("", None) else float("nan")
        out[name] = [f if n > 0 and math.isfinite(f) else None, n]
    return out


def gz2_votes(object_ids: Iterable[str], cache_path: Path, source: Path) -> dict[str, dict | None]:
    """Raw GZ2 vote fractions and per-task vote counts by object id, cached as JSON.

    The caller vouches that every id is clean (probe-train, not HOLDOUT); the table also lists
    HOLDOUT objects, so rows are filtered by id as they stream past and only requested ids are
    kept. An id with no row (a pretraining stamp, never in GZ2) carries no votes: None.
    """
    ids = sorted(set(object_ids))
    cached = json.loads(cache_path.read_text()) if cache_path.is_file() else {"rows": {}}
    if missing := [i for i in ids if i not in cached["rows"]]:
        want = set(missing)
        with source.open(newline="") as fh:
            reader = csv.DictReader(fh)
            columns = _vote_header(reader.fieldnames or [])
            for row in reader:
                if row["object_id"] in want:
                    cached["rows"][row["object_id"]] = parse_vote_row(row, columns)
        for i in missing:
            cached["rows"].setdefault(i, None)  # unvoted; don't rescan for it
        cached.update(source=str(source), questions=VOTE_QUESTIONS)
        cache_path.write_text(json.dumps(cached) + "\n")
    return {i: cached["rows"][i] for i in ids}
