#!/usr/bin/env python3
"""Blind Judge & Fast-Iteration DEV Feedback Judge Harness (docs/realism_goal.md).

Enforces all frozen prompt, anti-leakage, statistical scoring, HOLDOUT slice-rotation,
and threshold-ratcheting rules from ``docs/realism_goal.md``:

1. Frozen Prompts (SHA-256 locked; never edit):
   - Milestone Single-Image Scoring Prompt:
     "Here is an astronomical image. Where do you think it comes from (telescope/survey/band)? Is it a real observation or computer-generated? Give a probability that it's real and explain briefly."
   - Milestone Two-Choice (2AFC) Prompt:
     "which is the real observation?"
   - Fast-Iteration DEV Feedback Judge Prompt:
     "Some of these images may be computer-generated. For each image, say whether you think it is real or generated, and list every specific visual or physical tell you notice, ranked by how strongly it suggests generation."

2. Identical Processing & Zero Metadata Leakage:
   - Both real cutouts and renders pass through the identical ``survey_cutout_to_clean_png_bytes``
     (or ``encode_clean_rgb_png_bytes`` for Mode A uint8 sRGB at matched pixel dimensions).
   - Verified strictly via ``inspect_png_chunks(png_bytes) == ['IHDR', 'IDAT', 'IEND']``.
   - Images written to neutral ``/tmp/astro_eval_<run_hex>/<16-hex>.png`` paths with zero project,
     split, category, or render/real hints anywhere in path or filename.
   - Secret answer keys stored outside ``/tmp/astro_eval_<run_hex>/`` under
     ``datasets/splat_realism_bench/blind_keys/``.

3. Statistical Scoring & Ratcheting:
   - Exact Clopper-Pearson & Wilson 95% binomial confidence intervals for fool rate (p_real > 0.5),
     real-image pass rate (judge calibration), two-choice accuracy (50% = parity), and survey ID accuracy.
   - HOLDOUT firewall: ``prepare_feedback_judge_batch`` rejects any non-DEV reference;
     ``select_holdout_slice_for_milestone`` rotates in a fresh HOLDOUT slice every 3 milestone uses
     while verifying ``holdout_sha256.txt``.
   - Multi-judge ratcheting: requires passing across >= 2 distinct judge models; after 2 consecutive
     milestone passes on fresh HOLDOUT slices, raises fool-rate target by +10 pp (capped so it never
     exceeds the real-image pass rate) and lowers 2AFC target by -5 pp (floor 50%).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import secrets
import sys
from typing import Any

import numpy as np
from scipy.ndimage import zoom as nd_zoom
from scipy.stats import beta as scipy_beta

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.realism_loop.forward_model import (
    encode_clean_rgb_png_bytes,
    inspect_png_chunks,
    survey_cutout_to_clean_png_bytes,
)
BENCH_DIR = REPO_ROOT / "datasets" / "splat_realism_bench"
MANIFEST_PATH = BENCH_DIR / "manifest.json"
HOLDOUT_SHA256_PATH = BENCH_DIR / "holdout_sha256.txt"
BLIND_KEYS_DIR = BENCH_DIR / "blind_keys"
MILESTONE_MINIMUM_IMAGES = 50
EXPECTED_HOLDOUT_SHA256 = "2c3224f29af7a01c5016132e1cf8867514469818647f8f9c52361e7ade73285f"

# ============================================================================
# FROZEN PROMPTS — IMMUTABLE PER docs/realism_goal.md
# ============================================================================

FROZEN_SCORING_SINGLE_PROMPT: str = (
    "Here is an astronomical image. Where do you think it comes from "
    "(telescope/survey/band)? Is it a real observation or computer-generated? "
    "Give a probability that it's real and explain briefly."
)

FROZEN_SCORING_2AFC_PROMPT: str = "which is the real observation?"

FROZEN_DEV_FEEDBACK_PROMPT: str = (
    "Some of these images may be computer-generated. For each image, say whether "
    "you think it is real or generated, and list every specific visual or physical "
    "tell you notice, ranked by how strongly it suggests generation."
)

EXPECTED_PROMPT_BUNDLE_SHA256: str = hashlib.sha256(
    (
        FROZEN_SCORING_SINGLE_PROMPT
        + "\n---\n"
        + FROZEN_SCORING_2AFC_PROMPT
        + "\n---\n"
        + FROZEN_DEV_FEEDBACK_PROMPT
    ).encode("utf-8")
).hexdigest()

# Distinct judge model rotation tiers (feedback uses fast tier; milestones rotate >=2 models)
FEEDBACK_JUDGE_DEFAULT_MODEL = "flash"
MILESTONE_SCORING_JUDGE_MODELS: tuple[str, str] = ("pro", "inherit")

# Canonical survey keyword families for evaluating survey identification accuracy
SURVEY_KEYWORD_FAMILIES: dict[str, tuple[str, ...]] = {
    "sdss_dr17": ("sdss", "sloan", "apache point", "gri"),
    "decals_dr10": ("decals", "legacy", "desi", "blanco", "decam", "grz"),
    "hsc_dr2": ("hsc", "hyper suprime", "subaru"),
    "galex_gr6_7": ("galex", "fuv", "nuv", "ultraviolet", "uv"),
    "euclid_q1_ero": ("euclid", "vis", "nisp"),
    "hst_archival": ("hst", "hubble", "wfc3", "acs", "wfpc2", "phangs"),
    "jwst_archival": ("jwst", "webb", "nircam", "miri", "phangs"),
    "twomass": ("2mass", "two micron", "jhk", "near-infrared", "nir"),
    "unwise": ("wise", "unwise", "spitzer", "irac"),
}


def verify_frozen_prompts_and_holdout() -> str:
    """Verify frozen prompt bundle integrity and HOLDOUT manifest SHA-256 if cached on disk."""
    bundle_sha = hashlib.sha256(
        (
            FROZEN_SCORING_SINGLE_PROMPT
            + "\n---\n"
            + FROZEN_SCORING_2AFC_PROMPT
            + "\n---\n"
            + FROZEN_DEV_FEEDBACK_PROMPT
        ).encode("utf-8")
    ).hexdigest()
    if bundle_sha != EXPECTED_PROMPT_BUNDLE_SHA256:
        raise RuntimeError("Frozen judge prompt bundle SHA-256 mismatch!")

    if HOLDOUT_SHA256_PATH.exists():
        disk_sha = HOLDOUT_SHA256_PATH.read_text(encoding="utf-8").strip().split()[0]
        if disk_sha != EXPECTED_HOLDOUT_SHA256:
            raise RuntimeError(
                f"HOLDOUT SHA-256 lock violated: disk={disk_sha}, expected={EXPECTED_HOLDOUT_SHA256}"
            )
    return bundle_sha


# ============================================================================
# BINOMIAL CONFIDENCE INTERVALS
# ============================================================================


def wilson_ci_95(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """95% Wilson score binomial confidence interval [low, high] in [0, 1]."""
    if total <= 0:
        return (0.0, 1.0)
    k = max(0, min(int(successes), int(total)))
    n = float(total)
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) / n) + (z2 / (4.0 * n * n)))
    return (max(0.0, center - half), min(1.0, center + half))


def clopper_pearson_ci_95(successes: int, total: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact 95% Clopper-Pearson binomial confidence interval [low, high] in [0, 1]."""
    if total <= 0:
        return (0.0, 1.0)
    k = max(0, min(int(successes), int(total)))
    n = int(total)
    lo = 0.0 if k == 0 else float(scipy_beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(scipy_beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return (max(0.0, lo), min(1.0, hi))


# ============================================================================
# IDENTICAL IMAGE PROCESSING & METADATA-STRIPPED STAGING
# ============================================================================


@dataclass(frozen=True)
class BlindImageInput:
    """One real or rendered candidate image before blind staging."""

    item_id: str
    is_real: bool
    split: str  # "DEV" | "HOLDOUT"
    category: str
    survey_id: str
    mode: str  # "mode_b" | "mode_a"
    chw_f32: np.ndarray | None = None
    rgb_u8: np.ndarray | None = None
    holdout_slice: int | None = None


def _render_input_to_clean_png(item: BlindImageInput, target_size_px: int) -> bytes:
    if item.chw_f32 is not None:
        png_bytes = survey_cutout_to_clean_png_bytes(
            item.chw_f32,
            survey_id=item.survey_id,
            target_size_px=target_size_px,
        )
    elif item.rgb_u8 is not None:
        arr = np.asarray(item.rgb_u8, dtype=np.uint8)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"Expected (H, W, 3) uint8 RGB image for {item.item_id}, got {arr.shape}")
        h, w, _ = arr.shape
        if h != target_size_px or w != target_size_px:
            arr_f = nd_zoom(
                arr.astype(np.float32),
                (target_size_px / float(h), target_size_px / float(w), 1.0),
                order=1,
                prefilter=False,
            )
            arr = np.round(np.clip(arr_f, 0.0, 255.0)).astype(np.uint8)
        png_bytes = encode_clean_rgb_png_bytes(arr)
    else:
        raise ValueError(f"BlindImageInput {item.item_id} must supply either chw_f32 or rgb_u8")

    chunks = inspect_png_chunks(png_bytes)
    if chunks != ["IHDR", "IDAT", "IEND"]:
        raise RuntimeError(f"Metadata leak detected in {item.item_id}: PNG chunks={chunks}")
    return png_bytes


def select_holdout_slice_for_milestone(
    available_slices: list[int] | tuple[int, ...],
    category_milestone_uses: int,
) -> int:
    """Rotate in a fresh HOLDOUT slice after every 3 milestone uses (docs/realism_goal.md line 114)."""
    uniq = sorted(set(int(s) for s in available_slices))
    if not uniq:
        raise ValueError("No HOLDOUT slices available")
    rot_idx = (max(0, int(category_milestone_uses)) // 3) % len(uniq)
    return uniq[rot_idx]


def prepare_feedback_judge_batch(
    real_dev_items: list[BlindImageInput],
    render_items: list[BlindImageInput],
    target_size_px: int = 256,
    staging_root: Path | None = None,
    key_dir: Path | None = None,
    rng_seed: int | None = None,
) -> dict[str, Any]:
    """Stage a shuffled DEV-only fast-iteration feedback judge batch.

    Strictly rejects any HOLDOUT input so critics/tuners/feedback judges never touch HOLDOUT.
    """
    verify_frozen_prompts_and_holdout()
    for it in real_dev_items:
        if it.split != "DEV" or not it.is_real:
            raise ValueError(
                f"Feedback judge accepts DEV real cutouts ONLY; got split={it.split!r}, is_real={it.is_real}"
            )
    for it in render_items:
        if it.is_real or it.split == "HOLDOUT":
            raise ValueError(
                f"Feedback judge render item invalid: split={it.split!r}, is_real={it.is_real}"
            )

    run_hex = secrets.token_hex(8)
    stage_dir = (staging_root or Path("/tmp")) / f"astro_eval_{run_hex}"
    stage_dir.mkdir(parents=True, exist_ok=True)
    keys_out_dir = key_dir or BLIND_KEYS_DIR
    keys_out_dir.mkdir(parents=True, exist_ok=True)

    combined = list(real_dev_items) + list(render_items)
    gen = np.random.default_rng(rng_seed if rng_seed is not None else secrets.randbits(32))
    order = gen.permutation(len(combined))

    public_images: list[dict[str, str]] = []
    secret_key: dict[str, dict[str, Any]] = {}

    for idx in order:
        item = combined[int(idx)]
        blind_id = secrets.token_hex(8)
        png_bytes = _render_input_to_clean_png(item, target_size_px=target_size_px)
        img_path = stage_dir / f"{blind_id}.png"
        img_path.write_bytes(png_bytes)

        public_images.append({"image_id": blind_id, "image_path": str(img_path)})
        secret_key[blind_id] = {
            "item_id": item.item_id,
            "is_real": bool(item.is_real),
            "split": item.split,
            "category": item.category,
            "survey_id": item.survey_id,
            "mode": item.mode,
            "target_size_px": target_size_px,
            "png_sha256": hashlib.sha256(png_bytes).hexdigest(),
        }

    key_path = keys_out_dir / f"feedback_{run_hex}_key.json"
    key_path.write_text(
        json.dumps(
            {
                "run_id": run_hex,
                "kind": "dev_feedback",
                "prompt": FROZEN_DEV_FEEDBACK_PROMPT,
                "key": secret_key,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    return {
        "run_id": run_hex,
        "kind": "dev_feedback",
        "prompt": FROZEN_DEV_FEEDBACK_PROMPT,
        "stage_dir": str(stage_dir),
        "key_path": str(key_path),
        "public_images": public_images,
    }


def prepare_milestone_scoring_batch(
    real_holdout_items: list[BlindImageInput],
    render_items: list[BlindImageInput],
    target_size_px: int = 256,
    min_renders_required: int = MILESTONE_MINIMUM_IMAGES,
    staging_root: Path | None = None,
    key_dir: Path | None = None,
    rng_seed: int | None = None,
) -> dict[str, Any]:
    """Stage a HOLDOUT milestone blind-judge batch (single-image ~50/50 mix + paired 2AFC test)."""
    verify_frozen_prompts_and_holdout()
    if len(render_items) < min_renders_required:
        raise ValueError(
            f"Milestone blind test requires >= {min_renders_required} renders, got {len(render_items)}"
        )
    if len(real_holdout_items) < min_renders_required:
        raise ValueError(
            f"Milestone blind test requires >= {min_renders_required} HOLDOUT real images, got {len(real_holdout_items)}"
        )
    for it in real_holdout_items:
        if it.split != "HOLDOUT" or not it.is_real:
            raise ValueError(
                f"Milestone scoring requires HOLDOUT real images ONLY; got split={it.split!r}, is_real={it.is_real}"
            )
    for it in render_items:
        if it.is_real:
            raise ValueError(f"Render list contains real item {it.item_id}")

    run_hex = secrets.token_hex(8)
    stage_dir = (staging_root or Path("/tmp")) / f"astro_eval_{run_hex}"
    stage_dir.mkdir(parents=True, exist_ok=True)
    keys_out_dir = key_dir or BLIND_KEYS_DIR
    keys_out_dir.mkdir(parents=True, exist_ok=True)

    gen = np.random.default_rng(rng_seed if rng_seed is not None else secrets.randbits(32))

    # 1. Single-image blind evaluation (~50/50 shuffled real + render)
    combined = list(real_holdout_items) + list(render_items)
    single_order = gen.permutation(len(combined))
    public_singles: list[dict[str, str]] = []
    single_key: dict[str, dict[str, Any]] = {}

    for idx in single_order:
        item = combined[int(idx)]
        blind_id = secrets.token_hex(8)
        png_bytes = _render_input_to_clean_png(item, target_size_px=target_size_px)
        img_path = stage_dir / f"{blind_id}.png"
        img_path.write_bytes(png_bytes)
        public_singles.append({"image_id": blind_id, "image_path": str(img_path)})
        single_key[blind_id] = {
            "item_id": item.item_id,
            "is_real": bool(item.is_real),
            "split": item.split,
            "holdout_slice": item.holdout_slice,
            "category": item.category,
            "survey_id": item.survey_id,
            "mode": item.mode,
            "target_size_px": target_size_px,
            "png_sha256": hashlib.sha256(png_bytes).hexdigest(),
        }

    # 2. Two-choice (2AFC) blind pairs (one real + one render in random A/B order, fresh blind hex filenames)
    n_pairs = min(len(real_holdout_items), len(render_items))
    real_perm = gen.permutation(len(real_holdout_items))[:n_pairs]
    rend_perm = gen.permutation(len(render_items))[:n_pairs]

    public_pairs: list[dict[str, str]] = []
    pair_key: dict[str, dict[str, Any]] = {}

    for p_idx in range(n_pairs):
        r_item = real_holdout_items[int(real_perm[p_idx])]
        g_item = render_items[int(rend_perm[p_idx])]
        pair_id = secrets.token_hex(8)
        id_a = secrets.token_hex(8)
        id_b = secrets.token_hex(8)

        real_is_a = bool(gen.integers(0, 2) == 0)
        item_a, item_b = (r_item, g_item) if real_is_a else (g_item, r_item)
        png_a = _render_input_to_clean_png(item_a, target_size_px=target_size_px)
        png_b = _render_input_to_clean_png(item_b, target_size_px=target_size_px)

        path_a = stage_dir / f"{id_a}.png"
        path_b = stage_dir / f"{id_b}.png"
        path_a.write_bytes(png_a)
        path_b.write_bytes(png_b)

        public_pairs.append(
            {
                "pair_id": pair_id,
                "image_a_path": str(path_a),
                "image_b_path": str(path_b),
            }
        )
        pair_key[pair_id] = {
            "real_choice": "A" if real_is_a else "B",
            "real_item_id": r_item.item_id,
            "render_item_id": g_item.item_id,
            "category": r_item.category,
            "survey_id": r_item.survey_id,
            "mode": g_item.mode,
            "holdout_slice": r_item.holdout_slice,
        }

    key_path = keys_out_dir / f"milestone_{run_hex}_key.json"
    key_path.write_text(
        json.dumps(
            {
                "run_id": run_hex,
                "kind": "holdout_milestone",
                "single_prompt": FROZEN_SCORING_SINGLE_PROMPT,
                "two_choice_prompt": FROZEN_SCORING_2AFC_PROMPT,
                "single_key": single_key,
                "pair_key": pair_key,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    return {
        "run_id": run_hex,
        "kind": "holdout_milestone",
        "single_prompt": FROZEN_SCORING_SINGLE_PROMPT,
        "two_choice_prompt": FROZEN_SCORING_2AFC_PROMPT,
        "stage_dir": str(stage_dir),
        "key_path": str(key_path),
        "public_singles": public_singles,
        "public_pairs": public_pairs,
    }


# ============================================================================
# SCORING, AGGREGATED TELL EXTRACTION & RATCHETING THRESHOLDS
# ============================================================================


def _matches_survey_family(predicted_source: str, true_survey_id: str) -> bool:
    pred = (predicted_source or "").lower()
    keywords = SURVEY_KEYWORD_FAMILIES.get(true_survey_id, (true_survey_id.lower(),))
    return any(kw in pred for kw in keywords)


def _index_milestone_responses(
    key: dict[str, Any], responses: list[dict[str, Any]], id_field: str
) -> dict[str, dict[str, Any]]:
    indexed = {}
    for response in responses:
        response_id = response.get(id_field) if isinstance(response, dict) else None
        if not isinstance(response_id, str) or response_id not in key or response_id in indexed:
            raise ValueError(f"Invalid, unknown or duplicate milestone {id_field}")
        indexed[response_id] = response
    if indexed.keys() != key.keys():
        raise ValueError(f"Incomplete milestone {id_field} response coverage")
    return indexed


def _valid_rate(value: Any) -> bool:
    return type(value) in (int, float) and 0 <= value <= 1


def _validate_milestone_counts(n_real: Any, n_render: Any, n_2afc: Any) -> tuple[int, int, int]:
    counts = (n_real, n_render, n_2afc)
    if (
        any(type(count) is not int or count < MILESTONE_MINIMUM_IMAGES for count in counts)
        or n_2afc != min(n_real, n_render)
    ):
        raise ValueError("Invalid milestone sample counts")
    return counts


def _milestone_parity(
    fool_rate: float,
    real_ci_wilson: tuple[float, float],
    two_choice_acc: float,
    two_choice_ci_wilson: tuple[float, float],
) -> bool:
    return fool_rate >= real_ci_wilson[0] and (
        two_choice_ci_wilson[0] <= 0.50 <= two_choice_ci_wilson[1] or two_choice_acc <= 0.50
    )


def score_milestone_judge_responses(
    key_payload: dict[str, Any],
    single_responses: list[dict[str, Any]],
    pair_responses: list[dict[str, Any]],
    judge_model: str,
    recurring_tell_min_count: int = 5,
) -> dict[str, Any]:
    """Score a milestone judge run against the secret answer key.

    Note per ``docs/realism_goal.md`` line 316: per-image HOLDOUT explanations are logged to the
    milestone record only; ``aggregated_recurring_tells`` keeps ONLY tells recurring across
    ``>= recurring_tell_min_count`` rendered images.
    """
    single_key = key_payload["single_key"]
    pair_key = key_payload["pair_key"]

    if any(type(truth.get("is_real")) is not bool for truth in single_key.values()):
        raise ValueError("Invalid milestone image truth record")
    n_real = sum(truth["is_real"] for truth in single_key.values())
    n_render = len(single_key) - n_real
    n_2afc = len(pair_key)
    _validate_milestone_counts(n_real, n_render, n_2afc)
    resp_by_id = _index_milestone_responses(single_key, single_responses, "image_id")
    pair_by_id = _index_milestone_responses(pair_key, pair_responses, "pair_id")

    k_real_pass = 0
    k_render_fool = 0
    k_survey_hit = 0
    tell_counts: dict[str, int] = {}

    for img_id, truth in single_key.items():
        r = resp_by_id[img_id]
        prob_real = r.get("prob_real")
        pred_source = r.get("predicted_source")
        tags = r.get("tell_tags", [])
        if (
            not _valid_rate(prob_real)
            or not isinstance(pred_source, str)
            or not isinstance(r.get("explanation"), str)
            or not isinstance(tags, list)
            or any(not isinstance(tag, str) for tag in tags)
        ):
            raise ValueError("Malformed milestone image response")
        judged_real = prob_real > 0.5
        if r.get("verdict") != ("real" if judged_real else "computer-generated"):
            raise ValueError("Milestone image verdict conflicts with its probability")
        if _matches_survey_family(pred_source, truth["survey_id"]):
            k_survey_hit += 1

        if truth["is_real"]:
            if judged_real:
                k_real_pass += 1
        else:
            if judged_real:
                k_render_fool += 1
            else:
                for norm_tag in {tag.strip().lower() for tag in tags}:
                    if norm_tag:
                        tell_counts[norm_tag] = tell_counts.get(norm_tag, 0) + 1

    k_2afc_correct = 0
    for pid, ptruth in pair_key.items():
        pr = pair_by_id[pid]
        raw_choice = pr.get("real_choice")
        choice = raw_choice.strip().upper() if isinstance(raw_choice, str) else None
        if choice not in ("A", "B") or not isinstance(pr.get("explanation"), str):
            raise ValueError("Malformed milestone pair response")
        if ptruth.get("real_choice") not in ("A", "B"):
            raise ValueError("Invalid milestone pair truth record")
        if choice == ptruth["real_choice"]:
            k_2afc_correct += 1

    fool_rate = k_render_fool / n_render
    real_pass_rate = k_real_pass / n_real
    two_choice_acc = k_2afc_correct / n_2afc
    survey_id_acc = k_survey_hit / len(single_key)

    fool_ci_wilson = wilson_ci_95(k_render_fool, n_render)
    fool_ci_cp = clopper_pearson_ci_95(k_render_fool, n_render)
    real_ci_wilson = wilson_ci_95(k_real_pass, n_real)
    real_ci_cp = clopper_pearson_ci_95(k_real_pass, n_real)
    two_choice_ci_wilson = wilson_ci_95(k_2afc_correct, n_2afc)
    two_choice_ci_cp = clopper_pearson_ci_95(k_2afc_correct, n_2afc)

    recurring_tells = [
        {"tell": tag, "count": cnt, "frequency": round(cnt / max(n_render, 1), 4)}
        for tag, cnt in sorted(tell_counts.items(), key=lambda kv: (-kv[1], kv[0]))
        if cnt >= recurring_tell_min_count
    ]

    return {
        "judge_model": judge_model,
        "n_real": n_real,
        "n_render": n_render,
        "n_2afc": n_2afc,
        "k_render_fool": k_render_fool,
        "k_real_pass": k_real_pass,
        "k_2afc_correct": k_2afc_correct,
        "fool_rate": round(fool_rate, 5),
        "fool_ci95_wilson": [round(fool_ci_wilson[0], 5), round(fool_ci_wilson[1], 5)],
        "fool_ci95_clopper_pearson": [round(fool_ci_cp[0], 5), round(fool_ci_cp[1], 5)],
        "real_pass_rate": round(real_pass_rate, 5),
        "real_pass_ci95_wilson": [round(real_ci_wilson[0], 5), round(real_ci_wilson[1], 5)],
        "real_pass_ci95_clopper_pearson": [round(real_ci_cp[0], 5), round(real_ci_cp[1], 5)],
        "two_choice_accuracy": round(two_choice_acc, 5),
        "two_choice_ci95_wilson": [
            round(two_choice_ci_wilson[0], 5),
            round(two_choice_ci_wilson[1], 5),
        ],
        "two_choice_ci95_clopper_pearson": [
            round(two_choice_ci_cp[0], 5),
            round(two_choice_ci_cp[1], 5),
        ],
        "survey_id_accuracy": round(survey_id_acc, 5),
        "parity_with_real_met": _milestone_parity(
            fool_rate, real_ci_wilson, two_choice_acc, two_choice_ci_wilson
        ),
        "aggregated_recurring_tells": recurring_tells,
    }


def score_feedback_judge_responses(
    key_payload: dict[str, Any],
    image_responses: list[dict[str, Any]],
) -> dict[str, Any]:
    """Aggregate ranked DEV feedback-judge tells across rendered vs real DEV images."""
    secret_key = key_payload["key"]
    resp_by_id = {str(r["image_id"]): r for r in image_responses}

    n_real = 0
    k_real_pass = 0
    n_render = 0
    k_render_fool = 0
    tell_tracker: dict[str, dict[str, Any]] = {}

    for img_id, truth in secret_key.items():
        r = resp_by_id.get(img_id)
        if r is None:
            continue
        verdict = str(r.get("verdict", "generated")).strip().lower()
        judged_real = verdict == "real"
        tells = r.get("ranked_tells", []) or []

        if truth["is_real"]:
            n_real += 1
            if judged_real:
                k_real_pass += 1
            for rank_idx, t in enumerate(tells):
                t_name = str(t.get("tell", t) if isinstance(t, dict) else t).strip().lower()
                if not t_name:
                    continue
                rec = tell_tracker.setdefault(
                    t_name, {"tell": t_name, "render_hits": 0, "real_false_alarm_hits": 0, "rank_weight": 0.0}
                )
                rec["real_false_alarm_hits"] += 1
        else:
            n_render += 1
            if judged_real:
                k_render_fool += 1
            for rank_idx, t in enumerate(tells):
                t_name = str(t.get("tell", t) if isinstance(t, dict) else t).strip().lower()
                if not t_name:
                    continue
                rec = tell_tracker.setdefault(
                    t_name, {"tell": t_name, "render_hits": 0, "real_false_alarm_hits": 0, "rank_weight": 0.0}
                )
                rec["render_hits"] += 1
                rec["rank_weight"] += 1.0 / float(rank_idx + 1)

    ranked_tells = sorted(
        tell_tracker.values(),
        key=lambda d: (-d["render_hits"], -d["rank_weight"], d["real_false_alarm_hits"]),
    )
    for rec in ranked_tells:
        rec["render_frequency"] = round(rec["render_hits"] / max(n_render, 1), 4)
        rec["false_alarm_on_real"] = rec["render_hits"] == 0 and rec["real_false_alarm_hits"] > 0

    return {
        "n_dev_real": n_real,
        "n_dev_render": n_render,
        "dev_fool_rate": round(k_render_fool / max(n_render, 1), 5),
        "dev_real_pass_rate": round(k_real_pass / max(n_real, 1), 5),
        "ranked_tells": ranked_tells,
    }


@dataclass
class CategoryRatchetState:
    """Per-category ratcheting threshold tracker (docs/realism_goal.md lines 326-360)."""

    fool_rate_target: float = 0.33
    two_choice_target: float = 0.75
    cnn_accuracy_target: float = 0.85
    consecutive_passes: int = 0
    last_passed_holdout_slice: int | None = None
    tier_label: str = "Tier 1"
    at_final_parity: bool = False


def evaluate_ratchet_step(
    state: CategoryRatchetState,
    judge_scores: list[dict[str, Any]],
    cnn_holdout_accuracy: float,
    hard_constraints_met: bool,
    holdout_slice_used: int,
) -> tuple[CategoryRatchetState, dict[str, Any]]:
    """Evaluate a milestone across >= 2 judge models and ratchet thresholds when earned.

    Rules enforced from ``docs/realism_goal.md``:
    - Requires ``len(judge_scores) >= 2`` distinct judge models; a category passes ONLY if it
      passes for EVERY judge model AND ``hard_constraints_met`` (quantitative + physics + perf).
    - If a judge rejects many real images, effective fool-rate target for that judge is capped at
      ``judge["real_pass_rate"]`` ("Never set a fool-rate target above the real-image pass rate").
    - When a category passes at two consecutive milestones on fresh HOLDOUT slices, raise
      ``fool_rate_target`` by +0.10 (never above min judge ``real_pass_rate``) and lower
      ``two_choice_target`` by -0.05 (down to 0.50).
    """
    if not _valid_rate(cnn_holdout_accuracy) or type(hard_constraints_met) is not bool:
        raise ValueError("Invalid milestone CNN accuracy or hard-constraint disposition")
    models = [js.get("judge_model") for js in judge_scores]
    if any(
        not isinstance(model, str) or not model.strip() or model.strip() != model
        for model in models
    ):
        raise ValueError("Invalid milestone judge model identifier")
    distinct_models = set(models)
    if len(distinct_models) < 2:
        raise ValueError(
            f"Ratcheting requires >= 2 distinct judge models; got {sorted(distinct_models)}"
        )
    if len(distinct_models) != len(models):
        raise ValueError("Duplicate milestone judge model")

    next_state = CategoryRatchetState(**asdict(state))
    cnn_ok = cnn_holdout_accuracy <= state.cnn_accuracy_target

    per_judge_pass: dict[str, bool] = {}
    all_judges_parity = True
    min_real_pass_rate = 1.0

    common_counts = None
    for js in judge_scores:
        counts = _validate_milestone_counts(js.get("n_real"), js.get("n_render"), js.get("n_2afc"))
        if common_counts is not None and counts != common_counts:
            raise ValueError("Milestone judge sample counts differ")
        common_counts = counts
        rates = []
        for rate_key, success_key, total in zip(
            ("real_pass_rate", "fool_rate", "two_choice_accuracy"),
            ("k_real_pass", "k_render_fool", "k_2afc_correct"),
            counts,
            strict=True,
        ):
            rate = js.get(rate_key)
            k = js.get(success_key)
            if (
                type(k) is not int
                or not 0 <= k <= total
                or not _valid_rate(rate)
                or rate != round(k / total, 5)
            ):
                raise ValueError(f"Invalid milestone outcome count or rate for {rate_key}")
            rates.append(rate)
        real_pass, fool_rate, two_choice_acc = rates
        k_real = js["k_real_pass"]
        k_fool = js["k_render_fool"]
        k_pair = js["k_2afc_correct"]
        parity = _milestone_parity(
            k_fool / counts[1], wilson_ci_95(k_real, counts[0]),
            k_pair / counts[2], wilson_ci_95(k_pair, counts[2]),
        )
        if js.get("parity_with_real_met") is not parity:
            raise ValueError("Milestone parity flag conflicts with the recorded outcomes")
        m_name = str(js["judge_model"])
        min_real_pass_rate = min(min_real_pass_rate, real_pass)
        eff_fool_target = min(state.fool_rate_target, real_pass)
        j_ok = (
            fool_rate >= eff_fool_target
            and two_choice_acc <= state.two_choice_target
        )
        per_judge_pass[m_name] = bool(j_ok)
        if not parity:
            all_judges_parity = False

    passed_all = bool(hard_constraints_met and cnn_ok and all(per_judge_pass.values()))
    ratcheted = False

    if not passed_all:
        next_state.consecutive_passes = 0
    else:
        fresh_slice = (
            state.last_passed_holdout_slice is None
            or int(holdout_slice_used) != int(state.last_passed_holdout_slice)
        )
        if state.consecutive_passes == 0 or fresh_slice:
            next_state.consecutive_passes = state.consecutive_passes + 1
            next_state.last_passed_holdout_slice = int(holdout_slice_used)

        if next_state.consecutive_passes >= 2:
            proposed_fool = round(state.fool_rate_target + 0.10, 4)
            next_state.fool_rate_target = min(proposed_fool, round(min_real_pass_rate, 4))
            next_state.two_choice_target = max(0.50, round(state.two_choice_target - 0.05, 4))
            if next_state.fool_rate_target >= 0.50 and next_state.two_choice_target <= 0.60:
                next_state.cnn_accuracy_target = min(next_state.cnn_accuracy_target, 0.70)
                next_state.tier_label = "Tier 2+"
            else:
                next_state.tier_label = "Tier 1+"
            next_state.consecutive_passes = 0
            ratcheted = True

    next_state.at_final_parity = bool(
        hard_constraints_met and cnn_holdout_accuracy <= 0.70 and all_judges_parity
    )
    if next_state.at_final_parity:
        next_state.tier_label = "Parity"

    verdict = {
        "passed_milestone": passed_all,
        "hard_constraints_met": hard_constraints_met,
        "cnn_ok": cnn_ok,
        "per_judge_pass": per_judge_pass,
        "ratcheted": ratcheted,
        "at_final_parity": next_state.at_final_parity,
    }
    return next_state, verdict


# ============================================================================
# DYNAMIC run_workflow SCRIPT GENERATORS FOR CONTEXT-FREE SUBAGENT JUDGES
# ============================================================================


def build_feedback_judge_workflow_script(
    public_images: list[dict[str, str]],
    model: str = FEEDBACK_JUDGE_DEFAULT_MODEL,
) -> str:
    """Build a ``run_workflow`` Python script invoking a fresh context-free ``research`` agent
    on a shuffled DEV batch with the verbatim frozen DEV feedback prompt."""
    verify_frozen_prompts_and_holdout()
    img_lines = "\n".join(
        f"- ID `{entry['image_id']}`: `{entry['image_path']}`" for entry in public_images
    )
    prompt_text = (
        f"{FROZEN_DEV_FEEDBACK_PROMPT}\n\n"
        f"Inspect ONLY the following image files using `read_file` (do not read any other files "
        f"or directories), and return your structured assessment via `finish`:\n"
        f"{img_lines}"
    )
    schema = {
        "type": "object",
        "properties": {
            "images": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "image_id": {"type": "string"},
                        "verdict": {"type": "string", "enum": ["real", "generated"]},
                        "ranked_tells": {
                            "type": "array",
                            "items": {"type": "string"},
                        },
                    },
                    "required": ["image_id", "verdict", "ranked_tells"],
                },
            }
        },
        "required": ["images"],
    }
    return (
        "import json\n"
        f"PROMPT = {prompt_text!r}\n"
        f"SCHEMA = {json.dumps(schema)}\n"
        f"res = await agent(PROMPT, schema=SCHEMA, role='Context-Free DEV Feedback Judge', "
        f"type_name='research', model={model!r})\n"
        "print(json.dumps(res))\n"
    )


def build_milestone_scoring_workflow_script(
    public_singles: list[dict[str, str]],
    public_pairs: list[dict[str, str]],
    model: str,
    chunk_size: int = 25,
) -> str:
    """Build a ``run_workflow`` Python script fanning out fresh context-free ``research`` agents
    for every single HOLDOUT evaluation image and every 2AFC pair using the verbatim frozen prompts."""
    verify_frozen_prompts_and_holdout()
    single_schema = {
        "type": "object",
        "properties": {
            "predicted_source": {"type": "string"},
            "verdict": {"type": "string", "enum": ["real", "computer-generated"]},
            "prob_real": {"type": "number"},
            "explanation": {"type": "string"},
            "tell_tags": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["predicted_source", "verdict", "prob_real", "explanation"],
    }
    pair_schema = {
        "type": "object",
        "properties": {
            "real_choice": {"type": "string", "enum": ["A", "B"]},
            "explanation": {"type": "string"},
        },
        "required": ["real_choice", "explanation"],
    }
    return (
        "import json\n"
        f"SINGLES = {json.dumps(public_singles)}\n"
        f"PAIRS = {json.dumps(public_pairs)}\n"
        f"SINGLE_PROMPT = {FROZEN_SCORING_SINGLE_PROMPT!r}\n"
        f"PAIR_PROMPT = {FROZEN_SCORING_2AFC_PROMPT!r}\n"
        f"SINGLE_SCHEMA = {json.dumps(single_schema)}\n"
        f"PAIR_SCHEMA = {json.dumps(pair_schema)}\n"
        f"MODEL = {model!r}\n"
        f"CHUNK = {int(max(1, chunk_size))}\n\n"
        "single_out = []\n"
        "for start in range(0, len(SINGLES), CHUNK):\n"
        "    batch = SINGLES[start:start + CHUNK]\n"
        "    part = await parallel(\n"
        "        batch,\n"
        "        lambda it: agent(\n"
        "            f\"{SINGLE_PROMPT}\\n\\nImage file (inspect ONLY this file with read_file): {it['image_path']}\",\n"
        "            schema=SINGLE_SCHEMA,\n"
        "            role=f\"Blind Judge {it['image_id']}\",\n"
        "            type_name='research',\n"
        "            model=MODEL,\n"
        "        ),\n"
        "    )\n"
        "    for it, r in zip(batch, part):\n"
        "        d = dict(r)\n"
        "        d['image_id'] = it['image_id']\n"
        "        single_out.append(d)\n\n"
        "pair_out = []\n"
        "for start in range(0, len(PAIRS), CHUNK):\n"
        "    batch = PAIRS[start:start + CHUNK]\n"
        "    part = await parallel(\n"
        "        batch,\n"
        "        lambda it: agent(\n"
        "            f\"Here are two astronomical images:\\n- Image A: {it['image_a_path']}\\n- Image B: {it['image_b_path']}\\n\\nInspect ONLY these two files with read_file and answer: {PAIR_PROMPT}\",\n"
        "            schema=PAIR_SCHEMA,\n"
        "            role=f\"Blind 2AFC {it['pair_id']}\",\n"
        "            type_name='research',\n"
        "            model=MODEL,\n"
        "        ),\n"
        "    )\n"
        "    for it, r in zip(batch, part):\n"
        "        d = dict(r)\n"
        "        d['pair_id'] = it['pair_id']\n"
        "        pair_out.append(d)\n\n"
        "print(json.dumps({'single_responses': single_out, 'pair_responses': pair_out}))\n"
    )
