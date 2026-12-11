#!/usr/bin/env python3
"""C4 LeJEPA survey-match judge: renders against a leak-free bank of real SDSS stamps.

    judge.py bank  --n 20000                      # encode eligible cache stamps once
    judge.py score BATCH --pixel-scale 0.099 --flux catalogue-r --targets dev_sample_manifest.json
    judge.py score MODE_B_FITS_DIR --fits         # already forward-modelled 256² nMgy FITS
    judge.py score ... --matched-reals NATIVE_DIR  # also score the reals the batch imitates
    judge.py control --kind blob --n 64           # synthetic batches that must score worse

Every statistic is printed beside its real-vs-real floor. Each draw takes two disjoint real
subsets from the bank, A (the render batch's size) and a reference B, and scores both A and
the renders against the same B, so sample-size bias is shared and the floor is like-for-like.
Intervals are percentiles over draws of disjoint subsets, never resampling with replacement:
duplicates would shrink the k-NN radii and the energy distance's within-set terms. The batch
itself is held fixed, so a score interval covers reference draws only; it is not a bootstrap
over renders. Read a score against the floor's interval.

The bank floor answers "is this a plausible draw from all SDSS galaxies?". A batch selected by
morphology fails that even when it is real, so pass the batch's own real counterparts with
--matched-reals (or a --gz2-column bank): on 12 real two-arm spirals the population-bank SW
is 2x its floor.

The real bank excludes every realism-bench HOLDOUT object and every galaxy the probe split does
not place in train. The probe split is assigned over every cache id, not only the probe
corpus, which over-excludes about 30% of the pretraining stamps; that is cheap and is recorded.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT / "src"), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from galaxy_jepa.data.orchestrate import ProbeSplit, assign_three_way  # noqa: E402
from galaxy_jepa.data.transforms import AsinhStretch, NormalisationFreeze, Pipeline  # noqa: E402
from realism_loop.lejepa_dev_bank import C4_PIPELINE, C4_SHA256, sha256  # noqa: E402

CACHE_DIR = Path("/Volumes/X10 Pro/galaxy-jepa/runs/m_v2/cache") / C4_PIPELINE
CHECKPOINT = Path("/Volumes/X10 Pro/galaxy-jepa/runs/exp_v1/c4_lejepa_d4/encoder.pt")
CONFIG = REPO_ROOT / "configs" / "pretrain_v2.yaml"
MANIFEST = REPO_ROOT / "datasets" / "splat_realism_bench" / "manifest.json"
BANK_DIR = REPO_ROOT / "datasets" / "splat_realism_bench" / "c4_bank"
#: The probe split's seed in configs/pretrain_v2.yaml; the bench DEV gate uses the same coordinate.
PROBE_SEED = 0
PROBE_RATIOS = (0.70, 0.15, 0.15)
SDSS_PX_ARCSEC = 0.396
STAMP = 256
#: Larger is worse for these; smaller is worse for the k-NN fidelity/diversity figures.
LOWER_IS_BETTER = ("sliced_wasserstein", "energy_distance", "median_nn_distance")


# --------------------------------------------------------------------------- exclusion


def holdout_ids(manifest_path: Path = MANIFEST) -> frozenset[int]:
    """Every SDSS-style integer id a HOLDOUT entry names, aliases and paired objects included."""
    manifest = json.loads(manifest_path.read_text())
    ids: set[int] = set()
    for entry in manifest["entries"]:
        if entry["split"] != "HOLDOUT":
            continue
        extra = entry.get("extra") or {}
        for value in (
            entry.get("object_id"),
            entry.get("dr7objid"),
            entry.get("specobjid"),
            extra.get("paired_object_id"),
        ):
            if value is not None and str(value).isdecimal():
                ids.add(int(value))
    if not ids:
        raise ValueError(f"No integer HOLDOUT ids in {manifest_path}; the exclusion would be empty")
    return frozenset(ids)


def probe_split(ids: Iterable[int]) -> ProbeSplit:
    return assign_three_way(ids, seed=PROBE_SEED, ratios=PROBE_RATIOS)


def assert_clean(ids: Iterable[int], holdout: frozenset[int]) -> None:
    """Refuse any id that is HOLDOUT or not in probe train. Runs on every bank build and load."""
    ids = frozenset(int(o) for o in ids)
    leaked_holdout = ids & holdout
    split = probe_split(ids)
    leaked_probe = split.val | split.test
    if leaked_holdout or leaked_probe:
        raise ValueError(
            f"Real bank leaks {len(leaked_holdout)} HOLDOUT and {len(leaked_probe)} probe val/test "
            f"ids (first: {sorted(leaked_holdout | leaked_probe)[:3]})"
        )


def eligible_ids(cache_ids: Sequence[int], holdout: frozenset[int]) -> tuple[frozenset[int], dict]:
    cache_set = frozenset(int(o) for o in cache_ids)
    in_cache = cache_set & holdout
    # A string-against-int comparison would match nothing and exclude nothing in silence.
    if not in_cache:
        raise ValueError("No HOLDOUT id matched the cache; the id types or the manifest are wrong")
    split = probe_split(cache_set)
    eligible = split.train - holdout
    assert_clean(eligible, holdout)
    counts = {
        "cache": len(cache_set),
        "holdout_ids": len(holdout),
        "holdout_in_cache": len(in_cache),
        "probe_val": len(split.val),
        "probe_test": len(split.test),
        "holdout_in_probe_train": len(split.train & holdout),
        "eligible": len(eligible),
    }
    return eligible, counts


# --------------------------------------------------------------------------- encoder


def c4_pipeline(config_path: Path = CONFIG) -> Pipeline:
    # The construction in lejepa_dev_bank.main, which the cache was baked under.
    config = yaml.safe_load(config_path.read_text())
    freeze = NormalisationFreeze.model_validate(config["normalisation"])
    pipeline = Pipeline((AsinhStretch(q=config["q"]), freeze.to_normalise()))
    from galaxy_jepa.data.cache import pipeline_hash

    if pipeline_hash(pipeline) != C4_PIPELINE:
        raise ValueError("Input preprocessing does not match the frozen training cache")
    return pipeline


def baked(nmgy: np.ndarray, pipeline: Pipeline) -> np.ndarray:
    """SDSS g,r,i nMgy/px → the cache's fp16 model input, as float32."""
    if nmgy.shape != (3, STAMP, STAMP) or not np.isfinite(nmgy).all():
        raise ValueError(f"Expected finite (3, {STAMP}, {STAMP}) nMgy, got {nmgy.shape}")
    out = np.asarray(pipeline(np.asarray(nmgy, dtype=np.float32)), dtype=np.float16).astype(
        np.float32
    )
    if not np.isfinite(out).all():
        raise ValueError("Non-finite transformed input")
    return out


def resolve_device(name: str) -> str:
    import torch

    if name == "auto":
        return "mps" if torch.backends.mps.is_available() else "cpu"
    if name == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS requested but unavailable")
    return name


def load_c4(device: str):
    import torch

    from galaxy_jepa.core.encoder import assert_frozen
    from galaxy_jepa.models.vit import load_frozen_encoder

    if sha256(CHECKPOINT) != C4_SHA256:
        raise ValueError("Checkpoint does not match the verified real-only C4 export")
    encoder = load_frozen_encoder(CHECKPOINT, map_location="cpu").to(torch.device(device))
    assert_frozen(encoder)
    return encoder


def encode(encoder, device: str, batches: Iterable[np.ndarray]) -> np.ndarray:
    import torch

    out = []
    with torch.inference_mode():
        for batch in batches:
            x = torch.from_numpy(np.ascontiguousarray(batch, dtype=np.float32)).to(device)
            out.append(encoder.encode(x).float().cpu().numpy())
    matrix = np.concatenate(out)
    if matrix.ndim != 2 or matrix.shape[1] != 384 or not np.isfinite(matrix).all():
        raise ValueError(f"Invalid C4 embedding output {matrix.shape}")
    return matrix


def chunks(items: Sequence, size: int) -> Iterator[Sequence]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


# --------------------------------------------------------------------------- statistics


def pairwise(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Euclidean distances through one matrix product; scipy's cdist is ~50x slower here."""
    a, b = a.astype(np.float64, copy=False), b.astype(np.float64, copy=False)
    d2 = (a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2.0 * (a @ b.T)
    return np.sqrt(np.maximum(d2, 0.0))


def self_distances(x: np.ndarray) -> np.ndarray:
    d = pairwise(x, x)
    np.fill_diagonal(d, 0.0)
    return d


def projections(dim: int, *, n_proj: int = 256, seed: int = 0) -> np.ndarray:
    theta = np.random.default_rng(seed).standard_normal((dim, n_proj))
    return theta / np.linalg.norm(theta, axis=0, keepdims=True)


#: Common quantile levels let sliced Wasserstein compare a batch of n with a reference of m.
LEVELS = (np.arange(64) + 0.5) / 64


class Reference:
    """One draw's reference reals, with everything the floor and the score both reuse."""

    def __init__(self, points: np.ndarray, *, k: int, theta: np.ndarray):
        if len(points) <= k:
            raise ValueError(f"k-NN statistics need more than k={k} reference samples")
        d = self_distances(points)
        self.points, self.k, self.theta = points, k, theta
        self.within = d.sum() / (len(points) * (len(points) - 1))
        self.radii = np.partition(d, k, axis=1)[:, k]  # index 0 is the self-distance
        self.quantiles = np.quantile(points @ theta, LEVELS, axis=0)

    def statistics(self, sample: np.ndarray) -> dict[str, float]:
        """Sliced W2, energy distance (U-statistic), PRDC (Kynkäänniemi; Naeem), NN distance."""
        n, k = len(sample), self.k
        if n <= k:
            raise ValueError(f"A batch of {n} is too small for k={k}")
        d_ss = self_distances(sample)
        d_rs = pairwise(self.points, sample)
        inside = d_rs < self.radii[:, None]
        r_sample = np.partition(d_ss, k, axis=1)[:, k]
        swd = np.mean((np.quantile(sample @ self.theta, LEVELS, axis=0) - self.quantiles) ** 2)
        return {
            "sliced_wasserstein": float(np.sqrt(swd)),
            "energy_distance": float(2 * d_rs.mean() - d_ss.sum() / (n * (n - 1)) - self.within),
            "precision": float(inside.any(axis=0).mean()),
            "recall": float((d_rs < r_sample[None, :]).any(axis=1).mean()),
            "density": float(inside.sum() / (k * n)),
            "coverage": float((d_rs.min(axis=1) < self.radii).mean()),
            "median_nn_distance": float(np.median(d_rs.min(axis=0))),
        }


def judge(
    bank: np.ndarray, sample: np.ndarray, *, draws: int, ref_size: int, k: int, seed: int
) -> dict:
    """Score `sample` against `draws` reference subsets, each with its own disjoint real control."""
    n = len(sample)
    if n <= k:
        raise ValueError(f"A batch of {n} is too small for k={k}")
    if len(bank) < n + ref_size:
        raise ValueError(
            f"Bank of {len(bank)} cannot hold disjoint control {n} + reference {ref_size}"
        )
    rng = np.random.default_rng(seed)
    theta = projections(bank.shape[1], seed=seed)
    floor: dict[str, list[float]] = {}
    score: dict[str, list[float]] = {}
    for _ in range(draws):
        order = rng.permutation(len(bank))
        reference = Reference(bank[order[n : n + ref_size]], k=k, theta=theta)
        for target, rows in ((floor, bank[order[:n]]), (score, sample)):
            for name, value in reference.statistics(rows).items():
                target.setdefault(name, []).append(value)
    summary = {}
    for name in score:
        s, f = np.asarray(score[name]), np.asarray(floor[name])
        worse = s > f if name in LOWER_IS_BETTER else s < f
        summary[name] = {
            "score": float(np.median(s)),
            "score_ci95": np.percentile(s, [2.5, 97.5]).tolist(),
            "floor": float(np.median(f)),
            "floor_ci95": np.percentile(f, [2.5, 97.5]).tolist(),
            "excess_ci95": np.percentile(s - f, [2.5, 97.5]).tolist(),
            "fraction_draws_worse_than_floor": float(worse.mean()),
        }
    return summary


def nearest_reals(
    bank: np.ndarray, bank_ids: np.ndarray, sample: np.ndarray, sample_ids: Sequence[str]
) -> list[dict]:
    distances = pairwise(sample, bank)
    nearest = distances.argmin(axis=1)
    return [
        {"id": sid, "nn_distance": float(distances[i, j]), "nearest_real_id": str(bank_ids[j])}
        for i, (sid, j) in enumerate(zip(sample_ids, nearest, strict=True))
    ]


def summary_line(label: str, stats: dict) -> str:
    parts = [
        f"{name} {v['score']:.4g} (floor {v['floor']:.4g}, "
        f"worse in {100 * v['fraction_draws_worse_than_floor']:.0f}%)"
        for name, v in stats.items()
    ]
    return f"{label}: " + " | ".join(parts)


# --------------------------------------------------------------------------- bank


def gz2_mask(cache_dir: Path, index, column: str, minimum: float) -> np.ndarray:
    from galaxy_jepa.data.cache import load_probe_columns

    values = load_probe_columns(cache_dir, index).column(column)
    return np.isfinite(values) & (values >= minimum)


def build_bank(args: argparse.Namespace) -> None:
    from galaxy_jepa.data.cache import TensorCache

    started = time.perf_counter()
    cache = TensorCache(args.cache)
    if cache.index.pipeline_hash != C4_PIPELINE:
        raise ValueError(f"Cache pipeline {cache.index.pipeline_hash} is not the C4 pipeline")
    holdout = holdout_ids(args.manifest)
    eligible, counts = eligible_ids(cache.object_ids, holdout)
    ids = np.asarray(cache.object_ids, dtype=np.int64)
    keep = np.fromiter((int(o) in eligible for o in ids), dtype=bool, count=len(ids))
    if args.gz2_column:
        keep &= gz2_mask(Path(args.cache), cache.index, args.gz2_column, args.gz2_min)
        counts["after_gz2_cut"] = int(keep.sum())
    rows = np.flatnonzero(keep)
    if len(rows) < args.n:
        raise ValueError(f"Only {len(rows)} eligible stamps for a bank of {args.n}")
    # Sorted rows turn 20k random reads from a 416 GB file into one forward sweep.
    rows = np.sort(np.random.default_rng(args.seed).choice(rows, size=args.n, replace=False))
    bank_ids = ids[rows]
    assert_clean(bank_ids.tolist(), holdout)
    print(
        f"Selected {args.n} of {len(np.flatnonzero(keep))} eligible stamps in "
        f"{time.perf_counter() - started:.1f}s; exclusions {counts}",
        flush=True,
    )

    device = resolve_device(args.device)
    encoder = load_c4(device)
    t0 = time.perf_counter()

    def batches() -> Iterator[np.ndarray]:
        for i, chunk in enumerate(chunks(rows, args.batch)):
            yield np.asarray(cache.data[chunk]).astype(np.float32)
            if i % 20 == 0:
                done = min((i + 1) * args.batch, len(rows))
                print(
                    f"  {done}/{len(rows)} at {done / (time.perf_counter() - t0):.0f} img/s",
                    flush=True,
                )

    embeddings = encode(encoder, device, batches())
    seconds = time.perf_counter() - t0
    name = f"c4_bank_n{args.n}_seed{args.seed}" + (
        f"_{args.gz2_column}_ge{args.gz2_min:g}" if args.gz2_column else ""
    )
    out = args.out / f"{name}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, embeddings=embeddings.astype(np.float32), object_ids=bank_ids)
    import torch

    provenance = {
        "encoder_sha256": C4_SHA256,
        "pipeline_hash": C4_PIPELINE,
        "feature": "mean_b11",
        "cache_dir": str(args.cache),
        "manifest_sha256": sha256(args.manifest),
        "sample_seed": args.seed,
        "n": args.n,
        "probe_split": {
            "seed": PROBE_SEED,
            "ratios": PROBE_RATIOS,
            "kept": "train",
            "assigned_over": "every cache id",
        },
        "gz2_cut": {"column": args.gz2_column, "minimum": args.gz2_min}
        if args.gz2_column
        else None,
        "exclusion_counts": counts,
        "device": device,
        "torch_version": torch.__version__,
        "encode_seconds": round(seconds, 1),
        "images_per_second": round(args.n / seconds, 1),
    }
    out.with_suffix(".json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(
        f"Wrote {out} ({args.n} stamps, {seconds:.0f}s, {args.n / seconds:.0f} img/s on {device})"
    )


def load_bank(path: Path, manifest: Path) -> tuple[np.ndarray, np.ndarray, dict]:
    provenance = json.loads(path.with_suffix(".json").read_text())
    if provenance["encoder_sha256"] != C4_SHA256 or provenance["pipeline_hash"] != C4_PIPELINE:
        raise ValueError(f"Bank {path} was not encoded by C4 under the cache pipeline")
    with np.load(path) as bank:
        embeddings, ids = bank["embeddings"], bank["object_ids"]
    if embeddings.shape != (len(ids), 384) or len(set(ids.tolist())) != len(ids):
        raise ValueError(f"Malformed bank {path}")
    assert_clean(ids.tolist(), holdout_ids(manifest))
    return embeddings, ids, provenance


def default_bank() -> Path:
    # Only uncut banks qualify: a morphology-restricted bank must be asked for by name.
    banks = sorted(BANK_DIR.glob("c4_bank_n*_seed*.npz"), key=lambda p: p.stat().st_size)
    banks = [p for p in banks if p.stem.rsplit("_seed", 1)[1].isdecimal()]
    if not banks:
        raise FileNotFoundError(f"No uncut bank under {BANK_DIR}; run `judge.py bank` first")
    return banks[-1]


# --------------------------------------------------------------------------- renders


def render_spec(path: Path) -> Path:
    if path.is_file():
        return path
    specs = [p for p in sorted(path.glob("*.json")) if '"linearOutPath"' in p.read_text()]
    if len(specs) != 1:
        raise ValueError(
            f"Expected one batch spec with linearOutPath in {path}, found {[p.name for p in specs]}"
        )
    return specs[0]


def read_renders(spec_path: Path) -> list[tuple[str, np.ndarray]]:
    """Linear (3, H, W) float32 readbacks named by a webgpu_batch_render spec, in g,r,i order."""
    spec = json.loads(spec_path.read_text())
    renders = []
    for job in spec["jobs"]:
        if job.get("bandIds") != ["sdss.g", "sdss.r", "sdss.i"]:
            raise ValueError(f"Job {job['id']} is not an SDSS g,r,i readback: {job.get('bandIds')}")
        path = Path(job["linearOutPath"])
        if not path.is_absolute():
            path = spec_path.parent / path
        shape = (3, job.get("linearHeight", 512), job.get("linearWidth", 512))
        frame = np.fromfile(path, dtype="<f4")
        if frame.size != math.prod(shape):
            raise ValueError(f"{path} holds {frame.size} floats, not {shape}")
        frame = frame.reshape(shape)
        if not np.isfinite(frame).all() or frame[1].sum() <= 0:
            raise ValueError(f"{path} is non-finite or carries no r-band light")
        renders.append((str(job["id"]), frame))
    if not renders:
        raise ValueError(f"No jobs in {spec_path}")
    return renders


def catalogue_targets(path: Path) -> dict[str, float]:
    raw = json.loads(path.read_text())
    rows = raw["entries"] if isinstance(raw, dict) else raw
    return {str(row["object_id"]): float(row["modelMag_r"]) for row in rows}


def forward_renders(
    renders: list[tuple[str, np.ndarray]],
    *,
    pixel_scale: float,
    flux: str,
    targets: dict[str, float] | None,
    seed: int,
) -> list[np.ndarray]:
    """Bring linear readbacks to SDSS nMgy at 0.396″/px through the shared forward model.

    The readback carries neither flux units nor an angular scale, so both are declared by the
    caller. `catalogue-r` rescales each frame by one scalar so its total r flux equals the
    target's catalogue modelMag_r (no band-specific tuning); `nmgy` trusts the readback as-is.
    """
    from realism_loop.forward_model import apply_mode_b_forward_model, load_band_specs

    registry = load_band_specs()
    out = []
    for i, (rid, frame) in enumerate(renders):
        if flux == "catalogue-r":
            if targets is None or rid not in targets:
                raise ValueError(f"No catalogue modelMag_r for render {rid}")
            frame = frame * (
                10 ** ((22.5 - targets[rid]) / 2.5) / float(frame[1].sum(dtype=np.float64))
            )
        out.append(
            apply_mode_b_forward_model(
                frame, pixel_scale, "sdss_dr17", rng=seed + i, registry_bands=registry
            )
        )
    return out


def read_mode_b_fits(directory: Path) -> list[tuple[str, np.ndarray]]:
    from astropy.io import fits

    out = []
    for path in sorted(directory.glob("*.fits")):
        with fits.open(path, memmap=False) as image:
            header = image[0].header
            if (
                header.get("BANDS") != "g,r,i"
                or header.get("BUNIT") != "nanomaggy/pixel"
                or not np.isclose(header.get("PIXSCALE", 0), SDSS_PX_ARCSEC, rtol=0, atol=1e-6)
            ):
                raise ValueError(f"Expected calibrated SDSS-like Mode B FITS: {path}")
            out.append((path.stem, np.asarray(image[0].data, dtype=np.float32)))
    if not out:
        raise ValueError(f"No FITS in {directory}")
    return out


# --------------------------------------------------------------------------- controls


def synthetic_batch(kind: str, n: int, seed: int) -> list[tuple[str, np.ndarray]]:
    """Nonsense in nMgy at 0.396″/px with SDSS sky noise: Gaussian blobs, or sky alone."""
    from realism_loop.forward_model import SURVEY_PROFILES

    sky = np.asarray(SURVEY_PROFILES["sdss_dr17"].sky_sigma, dtype=np.float32)[:, None, None]
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:STAMP, :STAMP] - (STAMP - 1) / 2
    out = []
    for i in range(n):
        image = rng.standard_normal((3, STAMP, STAMP)).astype(np.float32) * sky
        if kind == "blob":
            sigma = rng.uniform(2.0, 15.0)
            q, angle = rng.uniform(0.3, 1.0), rng.uniform(0, np.pi)
            u = xx * np.cos(angle) + yy * np.sin(angle)
            v = -xx * np.sin(angle) + yy * np.cos(angle)
            profile = np.exp(-0.5 * (u**2 + (v / q) ** 2) / sigma**2)
            profile /= profile.sum()
            colour = np.asarray([0.6, 1.0, 1.3])[:, None, None] * rng.uniform(0.7, 1.3, (3, 1, 1))
            image += (10 ** ((22.5 - rng.uniform(14.0, 17.5)) / 2.5) * colour * profile).astype(
                np.float32
            )
        elif kind != "noise":
            raise ValueError(f"Unknown control kind {kind}")
        out.append((f"{kind}_{i:04d}", image))
    return out


# --------------------------------------------------------------------------- commands


def run_judgement(
    args: argparse.Namespace,
    label: str,
    sample_ids: list[str],
    sample: np.ndarray,
    bank: np.ndarray,
    bank_ids: np.ndarray,
    provenance: dict,
    extra: dict,
    matched: tuple[list[str], np.ndarray] | None = None,
) -> None:
    started = time.perf_counter()
    if matched is not None:
        # The batch's own real counterparts leave the bank so they cannot be their own neighbours.
        keep = ~np.isin(bank_ids, [int(o) for o in matched[0]])
        bank, bank_ids = bank[keep], bank_ids[keep]
    settings = {"draws": args.draws, "ref_size": args.ref_size, "k": args.k, "seed": args.seed}
    stats = judge(bank, sample, **settings)
    report = {
        "label": label,
        "n": len(sample),
        "bank": str(args.bank),
        "bank_n": len(bank),
        "bank_provenance": provenance,
        "draws": args.draws,
        "ref_size": args.ref_size,
        "k": args.k,
        "seed": args.seed,
        **extra,
        "statistics": stats,
        "per_sample": nearest_reals(bank, bank_ids, sample, sample_ids),
    }
    if matched is not None:
        report["matched_reals"] = {
            "statistics": judge(bank, matched[1], **settings),
            "per_sample": nearest_reals(bank, bank_ids, matched[1], matched[0]),
        }
    report["judge_seconds"] = round(time.perf_counter() - started, 1)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"bank {Path(args.bank).name} ({len(bank)} reals)")
    print(summary_line(label, stats))
    if matched is not None:
        print(
            summary_line(f"matched-reals[{len(matched[0])}]", report["matched_reals"]["statistics"])
        )


def embed_nmgy(images: list[np.ndarray], device: str) -> np.ndarray:
    pipeline = c4_pipeline()
    encoder = load_c4(device)
    model_inputs = np.stack([baked(image, pipeline) for image in images])
    return encode(encoder, device, chunks(model_inputs, 64))


def read_native_fits(directory: Path) -> list[tuple[str, np.ndarray]]:
    """Real SDSS g,r,i nMgy cutouts named by objID, as the bench stores them (no header)."""
    from astropy.io import fits

    out = [
        (path.stem, np.asarray(fits.getdata(path), dtype=np.float32))
        for path in sorted(directory.glob("*.fits"))
    ]
    if not out or not all(rid.isdecimal() for rid, _ in out):
        raise ValueError(f"Expected objID-named real FITS in {directory}")
    return out


def score(args: argparse.Namespace) -> None:
    args.bank = args.bank or default_bank()
    bank, bank_ids, provenance = load_bank(args.bank, args.manifest)
    if args.fits:
        named = read_mode_b_fits(args.batch)
        extra = {"input": "mode_b_fits", "source": str(args.batch)}
    else:
        if args.pixel_scale is None or args.flux is None:
            raise ValueError(
                "A linear readback has no angular scale or flux unit: pass --pixel-scale and --flux"
            )
        spec = render_spec(args.batch)
        renders = read_renders(spec)
        targets = catalogue_targets(args.targets) if args.targets else None
        nmgy = forward_renders(
            renders, pixel_scale=args.pixel_scale, flux=args.flux, targets=targets, seed=args.seed
        )
        named = [(rid, image) for (rid, _), image in zip(renders, nmgy, strict=True)]
        extra = {
            "input": "linear_readback",
            "spec": str(spec),
            "pixel_scale_arcsec": args.pixel_scale,
            "flux": args.flux,
            "targets": str(args.targets) if args.targets else None,
        }
    device = resolve_device(args.device or provenance["device"])
    extra["device"] = device
    sample = embed_nmgy([image for _, image in named], device)
    matched = None
    if args.matched_reals:
        reals = read_native_fits(args.matched_reals)
        matched = ([rid for rid, _ in reals], embed_nmgy([image for _, image in reals], device))
        assert_clean([int(rid) for rid in matched[0]], holdout_ids(args.manifest))
        extra["matched_reals"] = str(args.matched_reals)
    run_judgement(
        args,
        f"renders[{len(named)}]",
        [rid for rid, _ in named],
        sample,
        bank,
        bank_ids,
        provenance,
        extra,
        matched,
    )


def control(args: argparse.Namespace) -> None:
    args.bank = args.bank or default_bank()
    bank, bank_ids, provenance = load_bank(args.bank, args.manifest)
    if args.kind == "real":
        # Held-out reals: removed from the bank so they can never be their own neighbours.
        held = np.random.default_rng(args.seed + 1).choice(len(bank), size=args.n, replace=False)
        rest = np.setdiff1d(np.arange(len(bank)), held)
        run_judgement(
            args,
            f"real[{args.n}]",
            [str(o) for o in bank_ids[held]],
            bank[held],
            bank[rest],
            bank_ids[rest],
            provenance,
            {"input": "held_out_reals"},
        )
        return
    named = synthetic_batch(args.kind, args.n, args.seed)
    device = resolve_device(args.device or provenance["device"])
    sample = embed_nmgy([image for _, image in named], device)
    run_judgement(
        args,
        f"{args.kind}[{args.n}]",
        [rid for rid, _ in named],
        sample,
        bank,
        bank_ids,
        provenance,
        {"input": f"synthetic_{args.kind}", "device": device},
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    commands = parser.add_subparsers(dest="command", required=True)

    bank = commands.add_parser("bank", help="Encode a seeded sample of eligible real stamps")
    bank.add_argument("--n", type=int, default=20_000)
    bank.add_argument("--seed", type=int, default=0)
    bank.add_argument(
        "--gz2-column",
        help="Restrict to a probe_columns vote fraction, e.g. t04_spiral_a08_spiral_fraction",
    )
    bank.add_argument("--gz2-min", type=float, default=0.8)
    bank.add_argument("--cache", type=Path, default=CACHE_DIR)
    bank.add_argument("--batch", type=int, default=128)
    bank.add_argument("--device", default="auto", choices=("auto", "mps", "cpu"))
    bank.add_argument("--out", type=Path, default=BANK_DIR)

    for name, help_text in (
        ("score", "Score a render batch against the bank"),
        ("control", "Score a control batch against the bank"),
    ):
        sub = commands.add_parser(name, help=help_text)
        sub.add_argument("--bank", type=Path)
        sub.add_argument("--draws", type=int, default=100)
        sub.add_argument("--ref-size", type=int, default=2000)
        sub.add_argument("--k", type=int, default=5)
        sub.add_argument("--seed", type=int, default=0)
        sub.add_argument(
            "--device", choices=("auto", "mps", "cpu"), help="Defaults to the bank's device"
        )
        sub.add_argument("--out", type=Path, help="JSON report path")
        if name == "score":
            sub.add_argument(
                "batch",
                type=Path,
                help="Batch spec JSON or its directory, or a Mode B FITS directory",
            )
            sub.add_argument(
                "--fits", action="store_true", help="BATCH is a directory of Mode B nMgy FITS"
            )
            sub.add_argument("--pixel-scale", type=float, help="Readback arcsec per pixel")
            sub.add_argument("--flux", choices=("nmgy", "catalogue-r"))
            sub.add_argument(
                "--targets", type=Path, help="JSON with object_id and modelMag_r per render"
            )
            sub.add_argument(
                "--matched-reals",
                type=Path,
                help="objID-named real nMgy FITS the batch imitates, scored as a second control",
            )
        else:
            sub.add_argument("--kind", required=True, choices=("real", "blob", "noise"))
            sub.add_argument("--n", type=int, default=64)

    args = parser.parse_args(argv)
    {"bank": build_bank, "score": score, "control": control}[args.command](args)


if __name__ == "__main__":
    main()
