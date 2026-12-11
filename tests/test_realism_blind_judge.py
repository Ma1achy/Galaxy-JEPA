"""Unit tests for the frozen Blind Judge & Fast-Iteration DEV Feedback Judge Harness."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import re
import struct
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.realism_loop.blind_judge_harness import (
    CategoryRatchetState,
    FROZEN_DEV_FEEDBACK_PROMPT,
    FROZEN_SCORING_2AFC_PROMPT,
    FROZEN_SCORING_SINGLE_PROMPT,
    BlindImageInput,
    build_feedback_judge_workflow_script,
    build_milestone_scoring_workflow_script,
    clopper_pearson_ci_95,
    evaluate_ratchet_step,
    prepare_feedback_judge_batch,
    prepare_milestone_scoring_batch,
    score_feedback_judge_responses,
    score_milestone_judge_responses,
    select_holdout_slice_for_milestone,
    verify_frozen_prompts_and_holdout,
    wilson_ci_95,
)
from tools.realism_loop.forward_model import inspect_png_chunks

GOAL_MD_PATH = REPO_ROOT / "docs" / "realism_goal.md"


def _make_synthetic_chw(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:64, 0:64]
    r2 = (xx - 32.0) ** 2 + (yy - 32.0) ** 2
    prof = np.exp(-r2 / 90.0).astype(np.float32)
    noise = rng.normal(0.0, 0.02, size=(3, 64, 64)).astype(np.float32)
    return np.stack([0.8 * prof, 1.0 * prof, 1.25 * prof], axis=0) + noise


def test_frozen_prompts_match_goal_md_verbatim() -> None:
    verify_frozen_prompts_and_holdout()
    goal_text = " ".join(GOAL_MD_PATH.read_text(encoding="utf-8").split())
    assert FROZEN_SCORING_SINGLE_PROMPT in goal_text
    assert FROZEN_SCORING_2AFC_PROMPT in goal_text
    assert FROZEN_DEV_FEEDBACK_PROMPT in goal_text


def test_holdout_firewall_and_clean_png_staging(tmp_path: Path) -> None:
    stage_root = tmp_path / "neutral_tmp"
    keys_root = tmp_path / "private_keys"

    dev_reals = [
        BlindImageInput(
            item_id=f"dev_real_{i}",
            is_real=True,
            split="DEV",
            category="spirals",
            survey_id="sdss_dr17",
            mode="mode_b",
            chw_f32=_make_synthetic_chw(100 + i),
        )
        for i in range(4)
    ]
    dev_renders = [
        BlindImageInput(
            item_id=f"dev_rend_{i}",
            is_real=False,
            split="DEV",
            category="spirals",
            survey_id="sdss_dr17",
            mode="mode_b",
            chw_f32=_make_synthetic_chw(200 + i),
        )
        for i in range(4)
    ]

    # Passing a HOLDOUT item to feedback judge MUST fail immediately
    bad_holdout = BlindImageInput(
        item_id="hold_0",
        is_real=True,
        split="HOLDOUT",
        category="spirals",
        survey_id="sdss_dr17",
        mode="mode_b",
        chw_f32=_make_synthetic_chw(1),
        holdout_slice=0,
    )
    with pytest.raises(ValueError, match="DEV real cutouts ONLY"):
        prepare_feedback_judge_batch([bad_holdout], dev_renders, staging_root=stage_root, key_dir=keys_root)

    fb = prepare_feedback_judge_batch(
        dev_reals,
        dev_renders,
        target_size_px=128,
        staging_root=stage_root,
        key_dir=keys_root,
        rng_seed=42,
    )
    assert len(fb["public_images"]) == 8
    stage_dir = Path(fb["stage_dir"])
    # Ensure secret key is NOT inside stage_dir
    assert not any("key" in p.name for p in stage_dir.iterdir())
    assert Path(fb["key_path"]).parent == keys_root

    hex_re = re.compile(r"^[0-9a-f]{16}\.png$")
    for entry in fb["public_images"]:
        p = Path(entry["image_path"])
        assert hex_re.match(p.name), f"Non-blind filename: {p.name}"
        raw = p.read_bytes()
        assert inspect_png_chunks(raw) == ["IHDR", "IDAT", "IEND"]
        w, h = struct.unpack(">II", raw[16:24])
        assert (w, h) == (128, 128)


def test_milestone_batch_50_minimum_2afc_and_scoring(tmp_path: Path) -> None:
    stage_root = tmp_path / "neutral_tmp"
    keys_root = tmp_path / "private_keys"

    holdout_reals = [
        BlindImageInput(
            item_id=f"ho_real_{i}",
            is_real=True,
            split="HOLDOUT",
            category="spirals",
            survey_id="sdss_dr17",
            mode="mode_b",
            chw_f32=_make_synthetic_chw(300 + i),
            holdout_slice=0,
        )
        for i in range(50)
    ]
    renders = [
        BlindImageInput(
            item_id=f"ho_rend_{i}",
            is_real=False,
            split="Render",
            category="spirals",
            survey_id="sdss_dr17",
            mode="mode_b",
            chw_f32=_make_synthetic_chw(400 + i),
        )
        for i in range(50)
    ]

    # < 50 renders must raise
    with pytest.raises(ValueError, match=">= 50 renders"):
        prepare_milestone_scoring_batch(
            holdout_reals, renders[:12], target_size_px=64, staging_root=stage_root, key_dir=keys_root
        )

    ms = prepare_milestone_scoring_batch(
        holdout_reals,
        renders,
        target_size_px=64,
        staging_root=stage_root,
        key_dir=keys_root,
        rng_seed=7,
    )
    assert len(ms["public_singles"]) == 100
    assert len(ms["public_pairs"]) == 50

    key_payload = json.loads(Path(ms["key_path"]).read_text(encoding="utf-8"))

    # Simulate judge responses: 90% real pass rate (45/50), 40% fool rate (20/50), 66% 2AFC (33/50)
    single_resps = []
    real_seen = 0
    rend_seen = 0
    for img_id, truth in key_payload["single_key"].items():
        if truth["is_real"]:
            prob = 0.85 if real_seen < 45 else 0.20
            real_seen += 1
            tags = []
        else:
            prob = 0.72 if rend_seen < 20 else 0.15
            tags = ["symmetric spiral pitch"] if rend_seen >= 20 else []
            rend_seen += 1
        single_resps.append(
            {
                "image_id": img_id,
                "predicted_source": "SDSS gri optical cutout",
                "verdict": "real" if prob > 0.5 else "computer-generated",
                "prob_real": prob,
                "explanation": "synthetic test",
                "tell_tags": tags,
            }
        )

    pair_resps = []
    for idx, (pid, ptruth) in enumerate(key_payload["pair_key"].items()):
        correct = ptruth["real_choice"]
        wrong = "B" if correct == "A" else "A"
        pair_resps.append(
            {
                "pair_id": pid,
                "real_choice": correct if idx < 33 else wrong,
                "explanation": "synthetic 2AFC",
            }
        )

    scored = score_milestone_judge_responses(
        key_payload=key_payload,
        single_responses=single_resps,
        pair_responses=pair_resps,
        judge_model="pro",
        recurring_tell_min_count=5,
    )
    assert scored["fool_rate"] == pytest.approx(0.40)
    assert scored["real_pass_rate"] == pytest.approx(0.90)
    assert scored["two_choice_accuracy"] == pytest.approx(0.66)
    assert scored["survey_id_accuracy"] == pytest.approx(1.0)
    assert scored["fool_ci95_wilson"][0] < 0.40 < scored["fool_ci95_wilson"][1]
    assert scored["fool_ci95_clopper_pearson"][0] < 0.40 < scored["fool_ci95_clopper_pearson"][1]
    assert scored["aggregated_recurring_tells"][0]["tell"] == "symmetric spiral pitch"
    assert scored["aggregated_recurring_tells"][0]["count"] == 30


def test_complete_valid_unique_responses_required_for_scoring() -> None:
    key = {
        "single_key": {
            f"single-{i}": {"is_real": i < 50, "survey_id": "sdss_dr17"}
            for i in range(100)
        },
        "pair_key": {f"pair-{i}": {"real_choice": "A"} for i in range(50)},
    }
    singles = [
        {"image_id": image_id, "prob_real": .75, "verdict": "real",
         "predicted_source": "SDSS", "explanation": "Manufactured"}
        for image_id in key["single_key"]
    ]
    pairs = [
        {"pair_id": pair_id, "real_choice": "A", "explanation": "Manufactured"}
        for pair_id in key["pair_key"]
    ]
    assert score_milestone_judge_responses(key, singles, pairs, "pro")["n_2afc"] == 50
    for invalid_singles in (
        [],
        singles[:-1],
        singles + singles[:1],
        [{**singles[0], "image_id": "unknown"}, *singles[1:]],
        [{**singles[0], "verdict": "computer-generated"}, *singles[1:]],
        *(
            [{**singles[0], "prob_real": p}, *singles[1:]]
            for p in (float("nan"), float("inf"), True, -0.1, 1.1, "0.75")
        ),
    ):
        with pytest.raises(ValueError):
            score_milestone_judge_responses(key, invalid_singles, pairs, "pro")
    for invalid_pairs in (
        pairs[:-1], pairs + pairs[:1], [{**pairs[0], "real_choice": "C"}, *pairs[1:]],
    ):
        with pytest.raises(ValueError):
            score_milestone_judge_responses(key, singles, invalid_pairs, "pro")
    with pytest.raises(ValueError, match="sample counts"):
        score_milestone_judge_responses(
            {**key, "pair_key": dict(list(key["pair_key"].items())[:-1])},
            singles, pairs[:-1], "pro",
        )


def test_slice_rotation_and_multi_judge_ratcheting() -> None:
    slices = [0, 1, 2]
    assert [select_holdout_slice_for_milestone(slices, u) for u in range(10)] == [
        0,
        0,
        0,
        1,
        1,
        1,
        2,
        2,
        2,
        0,
    ]

    lo_w, hi_w = wilson_ci_95(25, 50)
    lo_cp, hi_cp = clopper_pearson_ci_95(25, 50)
    assert 0.35 < lo_w < 0.50 < hi_w < 0.65
    assert 0.35 < lo_cp < 0.50 < hi_cp < 0.65

    st = CategoryRatchetState()
    sample_counts = {"n_real": 100, "n_render": 100, "n_2afc": 100}
    j_pro = {
        **sample_counts,
        "judge_model": "pro",
        "fool_rate": 0.38,
        "real_pass_rate": 0.88,
        "two_choice_accuracy": 0.70,
        "k_render_fool": 38,
        "k_real_pass": 88,
        "k_2afc_correct": 70,
        "parity_with_real_met": False,
    }
    j_inh = {
        **sample_counts,
        "judge_model": "inherit",
        "fool_rate": 0.41,
        "real_pass_rate": 0.90,
        "two_choice_accuracy": 0.68,
        "k_render_fool": 41,
        "k_real_pass": 90,
        "k_2afc_correct": 68,
        "parity_with_real_met": False,
    }

    # Single judge model must raise
    with pytest.raises(ValueError, match=">= 2 distinct judge models"):
        evaluate_ratchet_step(st, [j_pro], cnn_holdout_accuracy=0.80, hard_constraints_met=True, holdout_slice_used=0)

    # Pass 1 on slice 0 -> consecutive_passes = 1, no ratchet yet
    st1, v1 = evaluate_ratchet_step(
        st, [j_pro, j_inh], cnn_holdout_accuracy=0.80, hard_constraints_met=True, holdout_slice_used=0
    )
    assert v1["passed_milestone"] is True
    assert v1["ratcheted"] is False
    assert st1.consecutive_passes == 1

    # Re-evaluating on SAME slice 0 does NOT ratify a second consecutive fresh-slice pass
    st1b, v1b = evaluate_ratchet_step(
        st1, [j_pro, j_inh], cnn_holdout_accuracy=0.80, hard_constraints_met=True, holdout_slice_used=0
    )
    assert v1b["ratcheted"] is False
    assert st1b.consecutive_passes == 1

    # Pass 2 on FRESH slice 1 -> ratchets +10 pp fool rate (0.43), -5 pp 2AFC (0.70)!
    st2, v2 = evaluate_ratchet_step(
        st1b, [j_pro, j_inh], cnn_holdout_accuracy=0.80, hard_constraints_met=True, holdout_slice_used=1
    )
    assert v2["passed_milestone"] is True
    assert v2["ratcheted"] is True
    assert st2.fool_rate_target == pytest.approx(0.43)
    assert st2.two_choice_target == pytest.approx(0.70)

    # Hard-constraint violation (e.g. physics or perf regression) forces milestone pass = False
    st3, v3 = evaluate_ratchet_step(
        st2,
        [
            {**j_pro, "fool_rate": 0.60, "two_choice_accuracy": 0.55,
             "k_render_fool": 60, "k_2afc_correct": 55},
            {**j_inh, "fool_rate": 0.62, "two_choice_accuracy": 0.54,
             "k_render_fool": 62, "k_2afc_correct": 54},
        ],
        cnn_holdout_accuracy=0.65,
        hard_constraints_met=False,
        holdout_slice_used=2,
    )
    assert v3["passed_milestone"] is False
    assert st3.consecutive_passes == 0

    for overrides in (
        {"n_2afc": 0}, {"n_2afc": 200}, {"n_real": 101},
        {"k_real_pass": 101}, {"k_2afc_correct": True},
        {"real_pass_rate": float("nan")}, {"fool_rate": 0.3},
        {"parity_with_real_met": True},
    ):
        with pytest.raises(ValueError):
            evaluate_ratchet_step(st, [j_pro, {**j_inh, **overrides}], .55, True, 0)
    with pytest.raises(ValueError, match="Duplicate"):
        evaluate_ratchet_step(st, [j_pro, j_inh, j_pro], .55, True, 0)
    with pytest.raises(ValueError, match="CNN accuracy"):
        evaluate_ratchet_step(st, [j_pro, j_inh], float("nan"), True, 0)


def test_feedback_scoring_and_workflow_scripts_compile() -> None:
    key_payload = {
        "key": {
            "a1": {"is_real": True},
            "a2": {"is_real": False},
            "a3": {"is_real": False},
        }
    }
    fb_scored = score_feedback_judge_responses(
        key_payload,
        [
            {"image_id": "a1", "verdict": "real", "ranked_tells": ["sensor noise"]},
            {"image_id": "a2", "verdict": "generated", "ranked_tells": ["cartoon background spirals", "even arms"]},
            {"image_id": "a3", "verdict": "generated", "ranked_tells": ["cartoon background spirals"]},
        ],
    )
    assert fb_scored["dev_real_pass_rate"] == 1.0
    assert fb_scored["dev_fool_rate"] == 0.0
    assert fb_scored["ranked_tells"][0]["tell"] == "cartoon background spirals"
    assert fb_scored["ranked_tells"][0]["render_hits"] == 2
    assert fb_scored["ranked_tells"][-1]["false_alarm_on_real"] is True

    s_fb = build_feedback_judge_workflow_script(
        [{"image_id": "0123456789abcdef", "image_path": "/tmp/astro_eval_x/0123456789abcdef.png"}]
    )
    s_ms = build_milestone_scoring_workflow_script(
        [{"image_id": "0123456789abcdef", "image_path": "/tmp/astro_eval_x/0123456789abcdef.png"}],
        [
            {
                "pair_id": "fedcba9876543210",
                "image_a_path": "/tmp/astro_eval_x/a.png",
                "image_b_path": "/tmp/astro_eval_x/b.png",
            }
        ],
        model="pro",
    )
    # workflow scripts use top-level await; wrap in async def to validate Python syntax via ast.parse
    ast.parse("async def _wf():\n" + "\n".join("    " + line for line in s_fb.splitlines()))
    ast.parse("async def _wf():\n" + "\n".join("    " + line for line in s_ms.splitlines()))
