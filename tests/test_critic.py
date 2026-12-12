"""High-resolution critic: views and crops, prompt/schema/parse, capped batches, calibration
scoring and the critique-matrix sampler, against a fake client (no network), synthetic arrays
(no bench data) and no GPU."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from tools.realism_loop import critic as cr
from tools.realism_loop import critic_calibration as cc
from tools.realism_loop import critic_matrix as cm
from tools.realism_loop import judge_sweep as js
from tools.realism_loop import visual_judge as vj
from tools.realism_loop.forward_model import inspect_png_chunks

STAR_YX = (200, 60)


def _scene(size: int = 256, seed: int = 0, star: bool = True) -> np.ndarray:
    """A g,r,i galaxy (red bulge, bluer disc) with one bright field star and white sky noise."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:size, :size].astype(float)
    r = np.hypot(yy - size / 2, xx - size / 2)
    bulge = 3.0 * np.exp(-r / 4)
    disc = 0.6 * np.exp(-r / 18)
    bands = [bulge * a + disc * b for a, b in ((0.4, 0.8), (1.0, 1.0), (1.5, 1.1))]
    if star:
        rs = np.hypot(yy - STAR_YX[0], xx - STAR_YX[1])
        bands = [b + 6.0 * np.exp(-(rs**2) / (2 * 1.2**2)) for b in bands]
    return np.stack([b + rng.normal(0, 0.02, b.shape) for b in bands]).astype(np.float32)


def _ccfg() -> vj.CriticConfig:
    return vj.CriticConfig(
        models=["claude-sonnet-5-5", "claude-opus-5-5"],
        reference_model="claude-haiku-5-5",
        effort={"claude-sonnet-5-5": "high", "claude-opus-5-5": "high", "claude-haiku-5-5": "high"},
        max_tokens=4000,
        calibration_cap_usd=8.0,
        matrix_cap_usd=4.0,
        whole_px=1024,
        crop_px=768,
        reference_px=768,
        n_references=2,
        rubrics="configs/critic_rubrics.yaml",
    )


def _critique(categories=("noise_correlated",), severity="moderate", score=4.0) -> str:
    return json.dumps(
        {
            "issues": [
                {
                    "view": "R1",
                    "region": "sky",
                    "category": c,
                    "what": "x",
                    "severity": severity,
                    "likely_cause": "y",
                    "subsystem": "noise_detector",
                    "knob": "z",
                }
                for c in categories
            ],
            "overall_score": score,
            "overall_rationale": "r",
        }
    )


def _message(text: str, stop: str = "end_turn") -> SimpleNamespace:
    return SimpleNamespace(
        stop_reason=stop,
        model="m",
        content=[SimpleNamespace(type="text", text=text)],
        usage=SimpleNamespace(input_tokens=8000, output_tokens=1500),
    )


# --------------------------------------------------------------------------- views and crops


@pytest.mark.unit
def test_fit_is_exact_nearest_neighbour_and_respects_the_long_edge():
    rgb = np.random.default_rng(0).integers(0, 255, (64, 64, 3), dtype=np.uint8)
    up = cr.fit(rgb, 768)
    assert up.shape == (768, 768, 3)
    assert np.array_equal(up[::12, ::12], rgb) and np.array_equal(up[11::12, 11::12], rgb)
    big = np.zeros((2048, 1024, 3), np.uint8)
    assert max(cr.fit(big, 1024).shape[:2]) == 1024
    with pytest.raises(ValueError, match="downscale"):
        cr.png_bytes(np.zeros((1600, 10, 3), np.uint8))


@pytest.mark.unit
def test_crops_find_nucleus_star_and_sky_from_pixels_alone():
    rgb = cr.stretch(_scene())
    g = cr.measure(rgb)
    assert abs(g.centre[0] - 128) <= 2 and abs(g.centre[1] - 128) <= 2
    assert cr.find_crop(rgb, "nucleus", g).contains(128, 128)
    assert cr.find_crop(rgb, "brightest_star", g).contains(*STAR_YX)
    assert cr.find_crop(rgb, "sharpest_star", g).contains(*STAR_YX)
    bg = cr.find_crop(rgb, "background", g)
    assert not bg.contains(128, 128) and not bg.contains(*STAR_YX)
    assert cr.find_crop(cr.stretch(_scene(star=False)), "brightest_star") is None


@pytest.mark.unit
def test_frame_views_are_clean_pngs_within_limits_and_report_missing_crops():
    frame = cr.Frame(
        "R", cr.stretch(_scene(star=False)), "note", crops=("nucleus", "brightest_star")
    )
    views = frame.views()
    assert [v.label.split(" ")[0] for v in views] == ["R0", "R1"]
    assert frame.missing == ["brightest_star"]
    for v in views:
        assert inspect_png_chunks(v.png) == ["IHDR", "IDAT", "IEND"]
        assert max(vj._png_size(v.png)) <= cr.MAX_LONG_EDGE
    assert vj._png_size(views[0].png) == (1024, 1024)
    assert vj._png_size(views[1].png) == (768, 768)


@pytest.mark.unit
def test_aligned_frame_reuses_windows_scaled():
    w = cr.Window(10, 20, 64)
    assert w.scaled(4) == cr.Window(40, 80, 256)
    native = cr.Frame(
        "N",
        np.zeros((1024, 1024, 3), np.uint8),
        "n",
        crops=("nucleus",),
        windows={"nucleus": w.scaled(4)},
    )
    assert native.views()[1].window == cr.Window(40, 80, 256)


# --------------------------------------------------------------------------- prompt, schema, parse


@pytest.mark.invariant
def test_fault_map_is_frozen_vocabulary_and_covers_every_planted_fault():
    planted = {
        "colour_bluer",
        "colour_redder",
        "compactness",
        "psf_soft",
        "psf_sharp",
        "noise_clean",
        "noise_texture",
        "splat_blobs",
        "star_oversharp",
        "stars_missing",
    }
    assert set(cr.FAULT_CATEGORIES) == planted == set(cr.FAULT_FAMILIES)
    for f, cats in cr.FAULT_CATEGORIES.items():
        assert cats <= set(cr.CATEGORIES) and cats <= cr.FAULT_FAMILIES[f]
        assert len(cats) == 1  # strict: one directional category per fault
    item = cr.OUTPUT_SCHEMA["properties"]["issues"]["items"]["properties"]
    assert item["category"]["enum"] == list(cr.CATEGORIES)
    assert item["severity"]["enum"] == list(cr.SEVERITIES)


@pytest.mark.invariant
def test_request_has_no_thinking_budget_and_every_image_fits():
    rubrics = cr.load_rubrics(cfg=_ccfg())
    render, refs = cc.critic_frames(_scene(), [_scene(seed=1), _scene(seed=2)], _ccfg(), rubrics)
    content = cr.user_content(
        cr.brief_text(cr.Brief("survey_stamp", "sdss"), rubrics), [render], refs
    )
    params = cr.request_params(content, "claude-sonnet-5-5", "high", 4000)
    assert "thinking" not in params and "budget_tokens" not in json.dumps(params)
    assert params["output_config"]["effort"] == "high"
    assert params["output_config"]["format"]["schema"] is cr.OUTPUT_SCHEMA
    assert cr.n_images(params) == 4 + 2 * 2  # whole + nucleus/arm|sky/star; refs whole + sky
    text = " ".join(b["text"] for b in content if b["type"] == "text")
    assert "REAL REFERENCES" in text and "Seeing" in text


@pytest.mark.unit
def test_parse_critique_outcomes():
    ok = cr.parse_critique(_message(_critique(("noise_correlated", "too_compact"))))
    assert ok["outcome"] == "ok" and len(ok["issues"]) == 2
    assert cr.categories_found(ok) == {"noise_correlated", "too_compact"}
    minor = cr.parse_critique(_message(_critique(severity="minor")))
    assert cr.categories_found(minor, "moderate") == set()
    assert cr.parse_critique(_message(_critique(("not_a_category",))))["outcome"] == "invalid"
    assert cr.parse_critique(_message(_critique(score=11)))["outcome"] == "invalid"
    assert cr.parse_critique(_message("{", "max_tokens"))["outcome"] == "truncated"
    assert cr.parse_critique(_message("", "refusal"))["outcome"] == "refusal"
    empty = cr.parse_critique(_message(_critique(())))
    assert empty["outcome"] == "ok" and cr.categories_found(empty) == set()


# --------------------------------------------------------------------------- capped batches


class FakeBatches:
    def __init__(self, text_for):
        self.created: list[list[dict]] = []
        self.text_for = text_for

    def create(self, requests):
        self.created.append(requests)
        return SimpleNamespace(id=f"b{len(self.created)}", processing_status="in_progress")

    def retrieve(self, batch_id):
        return SimpleNamespace(id=batch_id, processing_status="ended")

    def results(self, batch_id):
        for req in self.created[int(batch_id[1:]) - 1]:
            yield SimpleNamespace(
                custom_id=req["custom_id"],
                result=SimpleNamespace(type="succeeded", message=_message(self.text_for(req))),
            )


class FakeClient:
    def __init__(self, text_for=lambda req: _critique()):
        self.messages = SimpleNamespace(
            batches=FakeBatches(text_for),
            count_tokens=lambda **kw: SimpleNamespace(input_tokens=8000),
        )


def _requests(n: int, model: str = "claude-sonnet-5-5") -> list[cr.Request]:
    params = cr.request_params([{"type": "text", "text": "x"}], model, "high", 4000)
    return [cr.Request(f"critic-{i}", model, params) for i in range(n)]


@pytest.mark.invariant
def test_cap_refuses_before_any_batch_is_created(tmp_path):
    cfg = vj.load_config()
    client = FakeClient()
    ledger = js.Ledger.load(tmp_path / "ledger.json", 0.05)
    # Sonnet worst case per request: 8864 in x $1/M + 4000 out x $5/M = $0.029 at batch prices.
    with pytest.raises(js.CapExceeded):
        cr.run_batches(client, ledger, _requests(3), cfg, tmp_path / "r.jsonl")
    assert client.messages.batches.created == []


@pytest.mark.invariant
def test_open_batches_are_collected_before_a_chunk_that_would_cross_the_cap(tmp_path):
    cfg = vj.load_config()
    client = FakeClient()
    # Per Sonnet request: worst case $0.029 (8864 in, 4000 out), actual $0.0155. Two fit open;
    # the third is submitted only after both are collected.
    ledger = js.Ledger.load(tmp_path / "ledger.json", 0.065)
    cr.run_batches(client, ledger, _requests(3), cfg, tmp_path / "r.jsonl", chunk=1)
    assert len(client.messages.batches.created) == 3
    assert ledger.spent == pytest.approx(3 * 0.0155) and all(b["collected"] for b in ledger.batches)


@pytest.mark.unit
def test_run_batches_books_cost_and_resumes_without_resubmitting(tmp_path):
    cfg = vj.load_config()
    client = FakeClient()
    ledger = js.Ledger.load(tmp_path / "ledger.json", 5.0)
    recs = cr.run_batches(client, ledger, _requests(5), cfg, tmp_path / "r.jsonl", chunk=2)
    assert len(client.messages.batches.created) == 3 and len(recs) == 5
    assert ledger.spent == pytest.approx(5 * (8000 * 1e-6 + 1500 * 5e-6))
    again = js.Ledger.load(tmp_path / "ledger.json", 5.0)
    cr.run_batches(client, again, _requests(5), cfg, tmp_path / "r.jsonl")
    assert len(client.messages.batches.created) == 3
    assert len(cr.load_results(tmp_path / "r.jsonl")) == 5


# --------------------------------------------------------------------------- calibration


def _trial(i: int, fault: str, severity: str, kind: str = "fault") -> js.SweepTrial:
    return js.SweepTrial(
        f"t{i:03d}",
        kind,
        fault,
        severity,
        f"it{i}",
        str(1000 + i),
        ("item:x", "real:a", "real:b", "real:c"),
        1,
    )


@pytest.mark.unit
def test_select_trials_takes_quotas_and_interleaves_rounds():
    trials = [_trial(i, "noise_texture", "mild") for i in range(5)]
    trials += [_trial(10 + i, "clean", "none", "clean_control") for i in range(5)]
    sel = cc.select_trials(trials, per_stratum=2, n_clean=4, n_star=0)
    assert [t.stratum for t in sel[:2]] == ["clean/none", "noise_texture/mild"]
    assert sum(t.kind == "clean_control" for t in sel) == 4 and len(sel) == 6


@pytest.mark.invariant
def test_references_never_hold_the_base_or_holdout():
    pool = {
        f"u{i}": {
            "category": "spirals",
            "object_id": str(i),
            "petroRad_r": 10 + i,
            "modelMag_r": 16,
        }
        for i in range(6)
    }
    base = {"category": "spirals", "petroRad_r": 11, "modelMag_r": 16, "object_id": "1"}
    refs = cc.match_references(base, pool, 2, {"1", "2"})
    assert refs == ["u0", "u3"]
    item = cc.CalItem("t1", "fault", "noise_texture", "mild", "it", "1", "spirals", ("u1", "u3"))
    with pytest.raises(AssertionError, match="planted base"):
        cc.check_items([item], pool, frozenset())
    item = cc.CalItem("t1", "fault", "noise_texture", "mild", "it", "9", "spirals", ("u0", "u3"))
    with pytest.raises(AssertionError, match="HOLDOUT"):
        cc.check_items([item], pool, frozenset({"3"}))


@pytest.mark.unit
def test_recall_is_compared_with_the_same_category_on_controls():
    items = [
        cc.CalItem(f"f{i}", "fault", "noise_texture", "mild", f"i{i}", "1", "s", ())
        for i in range(4)
    ]
    items += [
        cc.CalItem(f"c{i}", "clean_control", "clean", "none", f"j{i}", "2", "s", ())
        for i in range(4)
    ]
    m = "claude-sonnet-5-5"
    results = {}
    for i, it in enumerate(items):
        cats = (
            ("noise_correlated",)
            if (it.kind == "fault" and i < 3) or it.trial_id == "c0"
            else ("other",)
        )
        rec = cr.parse_critique(_message(_critique(cats)))
        rec.update(cost_usd=0.01, usage={"output_tokens": 1500})
        results[(m, f"critic-sonnet-{it.trial_id}")] = rec
    out = cc.score_critic(items, results, [m], {"star_sites": {}, "crops": {}})[m]
    assert out["per_fault"]["noise_texture"]["strict"]["rate"] == 0.75
    assert out["per_fault"]["noise_texture"]["control_rate"]["rate"] == 0.25
    assert out["controls"]["clean_control"]["any_mapped_category"]["hits"] == 1
    assert out["cost_per_critique_usd"] == pytest.approx(0.01)


@pytest.mark.unit
def test_blind_pairs_compare_same_trials():
    trials = [_trial(i, "splat_blobs", "gross") for i in range(4)]
    m = "claude-haiku-5-5"
    sweep = {(m, t.trial_id): {"outcome": "ok", "pick": 2} for t in trials}
    x4 = {
        (m, f"blindx4-haiku-{t.trial_id}"): {"outcome": "ok", "pick": 1, "cost_usd": 0.001}
        for t in trials
    }
    post = [_trial(9, "noise_texture", "gross")]
    sweep[(m, post[0].trial_id)] = {"outcome": "ok", "pick": 2}
    x4[(m, f"blindx4-haiku-{post[0].trial_id}")] = {"outcome": "ok", "pick": 1, "cost_usd": 0.0}
    groups = cc.score_blind_pairs(trials + post, sweep, x4, [m])[m]["groups"]
    g = groups["all faults (pre-planned)"]
    assert g["px256"]["rate"] == 0.0 and g["px1024"]["rate"] == 1.0 and g["only_1024"] == 4
    # A stratum added after the results is kept out of the pre-planned pool.
    assert groups["positive control (post hoc)"]["px1024"]["n"] == 1


# --------------------------------------------------------------------------- matrix


@pytest.mark.invariant
def test_rubrics_load_and_cells_respect_element_constraints():
    rubrics = cr.load_rubrics(cfg=_ccfg())
    cells = cm.valid_cells(rubrics)
    assert cells and all(c.element != "survey_stamp" for c in cells)
    assert {c.morphology for c in cells if c.element == "bar"} == {"barred"}
    space = set(rubrics.elements["diffraction_spikes"].instruments)
    assert {c.instrument for c in cells if c.element == "diffraction_spikes"} == space
    assert all(c.band == rubrics.instruments[c.instrument].band for c in cells)
    assert all(rubrics.bands[c.band].supported for c in cells)


@pytest.mark.unit
def test_sampler_spreads_over_axes_and_favours_uncovered_cells():
    rubrics = cr.load_rubrics(cfg=_ccfg())
    cells = cm.valid_cells(rubrics)
    first = cm.sample_cells(cells, [], 13, seed=1)
    assert first == cm.sample_cells(cells, [], 13, seed=1)
    assert len({c.element for c in first}) == 13  # one round touches every element once
    assert len({c.instrument for c in first}) == len(rubrics.instruments)
    done = [{**c.__dict__, "cell_id": c.cell_id} for c in first]
    second = cm.sample_cells(cells, done, 13, seed=1)
    assert not {c.cell_id for c in second} & {c.cell_id for c in first}


@pytest.mark.unit
def test_build_job_settles_and_frames_per_rubric(tmp_path):
    rubrics = cr.load_rubrics(cfg=_ccfg())
    ck = json.loads(cm.CHECKPOINTS.read_text())["checkpoints"]
    job = cm.build_job(
        cm.Cell("star_closeup", "hst_acs", "optical", "elliptical", "closeup"),
        rubrics,
        tmp_path / "a.png",
        ck,
    )
    assert job["settleFrames"] == 60 and job["pngOutPath"].endswith("a.png")
    assert job["params"]["subjectMode"] == "star" and job["camera"]["panGal"] == [0.0, 0.0, 0.0]
    assert job["obs"]["viewSurveyMode"] == "mode_a" and job["obs"]["telescopeOptics"] == "hst"
    job = cm.build_job(
        cm.Cell("dust_lanes", "sdss", "optical", "lenticular", "regional"),
        rubrics,
        tmp_path / "b.png",
        ck,
    )
    pan = ck["S3"]["views"][0]["camera"]["panGal"]
    assert job["camera"]["panGal"] == pytest.approx([v * 0.4 for v in pan])
    job = cm.build_job(
        cm.Cell("sky_noise", "sdss", "optical", "edge_on", "whole"), rubrics, tmp_path / "c.png", ck
    )
    assert job["obs"]["viewSurveyMode"] == "sdss" and "telescopeOptics" not in job["obs"]
    assert job["camera"]["inclDeg"] == 86.0 and job["surveyPreset"] == "sdss_opt"


@pytest.mark.unit
def test_hires_references_match_instrument_and_element_then_fall_back(tmp_path, monkeypatch):
    from PIL import Image
    from tools.realism_loop import reference_library as rl

    # Only rows the library curated for the element count; "y" is curated for the bar only.
    curated = {"x": ("dust_lanes",), "y": ("bar",), "z": ("dust_lanes", "edge_on")}
    monkeypatch.setattr(rl, "ELEMENT_TAGS", curated)

    Image.fromarray(np.full((300, 200, 3), 80, np.uint8)).save(tmp_path / "a.png")
    np.save(tmp_path / "b.npy", np.random.default_rng(0).normal(1, 0.1, (2, 64, 80)))

    def row(i, path, instrument, elements, morphology, composite=None):
        return {
            "id": i,
            "path": path,
            "composite_path": composite,
            "instrument": instrument,
            "bands": ["F435W", "F814W"],
            "elements": elements,
            "morphology": morphology,
            "pixel_scale_arcsec": 0.05,
            "licence": "PD",
        }

    manifest = tmp_path / "manifest.json"
    rows = [
        row("x", "b.npy", "hst_wfc3_uvis", ["dust_lanes"], "barred_spiral"),
        row("y", "b.npy", "hst_acs", ["bar"], "barred_spiral"),
        row("z", "b.npy", "hst_acs", ["dust_lanes", "edge_on"], "nebula", composite="a.png"),
        row("u", "b.npy", "unwise", ["nucleus"], "star_field"),
    ]
    manifest.write_text(json.dumps({"images": rows}))
    rubrics = cr.load_rubrics(cfg=_ccfg())
    cell = cm.Cell("dust_lanes", "hst_acs", "optical", "barred", "whole")
    frames, source = cm.reference_frames(
        cell, rubrics, _ccfg(), None, manifest, holdout=frozenset({"1"})
    )
    # Library tags are translated (hst_wfc3_uvis -> hst_acs, barred_spiral -> barred), the
    # same-morphology row leads, and npy pixels and composites both reach a display frame.
    assert source == "references_hires" and [f.note.split()[4] for f in frames] == ["(x,", "(z,"]
    assert all(f.rgb.ndim == 3 and f.rgb.shape[2] == 3 for f in frames)
    other = cm.Cell("dust_lanes", "sdss", "optical", "barred", "whole")
    pool = ({"sdss_barred_1": _scene()}, {"sdss_barred_1": "barred"})
    frames, source = cm.reference_frames(other, rubrics, _ccfg(), pool, manifest, frozenset())
    assert source == "sdss_dev_fallback" and len(frames) == 1
    missing = tmp_path / "m.json"
    assert cm.reference_frames(other, rubrics, _ccfg(), None, missing, frozenset())[1] == (
        "rubric only"
    )
    manifest.write_text(json.dumps({"images": [*rows, row("w", "b.npy", "chandra", [], None)]}))
    with pytest.raises(ValueError, match="chandra"):
        cm.reference_frames(cell, rubrics, _ccfg(), None, manifest, frozenset())
    leak = row("sdss_spirals_123456789012345678", "b.npy", "sdss", ["nucleus"], "elliptical")
    manifest.write_text(json.dumps({"images": [*rows, leak]}))
    with pytest.raises(ValueError, match="HOLDOUT"):
        cm.reference_frames(
            cell, rubrics, _ccfg(), None, manifest, frozenset({"123456789012345678"})
        )


@pytest.mark.unit
def test_config_has_critic_section_with_priced_models():
    cfg = vj.load_config()
    assert cfg.critic is not None and cfg.critic.models == ["claude-sonnet-5-5", "claude-opus-5-5"]
    assert all(cfg.critic.effort[m] == "high" for m in cfg.critic.models)
    with pytest.raises(ValueError, match="no effort"):
        vj.CriticConfig(**{**_ccfg().model_dump(), "effort": {"claude-sonnet-5-5": "high"}})


@pytest.mark.unit
def test_matrix_custom_ids_fit_the_batch_limit():
    import re

    rubrics = cr.load_rubrics(cfg=_ccfg())
    ids = {cm.custom_id("claude-sonnet-5-5", c) for c in cm.valid_cells(rubrics)}
    assert len(ids) == len(cm.valid_cells(rubrics))
    assert all(re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", i) for i in ids)


@pytest.mark.unit
def test_subset_takes_controls_first_then_fault_rounds():
    items = [
        cc.CalItem(f"c{i}", "clean_control", "clean", "none", "x", "1", "s", ()) for i in range(5)
    ]
    items += [cc.CalItem(f"f{i}", "fault", "psf_soft", "mild", "x", "1", "s", ()) for i in range(5)]
    items += [
        cc.CalItem(f"s{i}", "star_control", "star_injected", "control", "x", "1", "s", ())
        for i in range(5)
    ]
    sel = cc.subset(items, n_clean=3, n_star=2, fault_rounds=1)
    assert [i.trial_id for i in sel] == ["c0", "c1", "c2", "f0", "s0", "s1"]


@pytest.mark.unit
def test_render_frames_align_native_crops_to_the_stamp():
    stamp = _scene()
    native = np.repeat(np.repeat(stamp, 4, axis=1), 4, axis=2) / 16  # same sky, 4x finer pixels
    frames = cr.render_frames(stamp, _ccfg(), ("nucleus", "background"), native=native)
    r, n = frames
    assert [f.name for f in frames] == ["R", "N"]
    assert n.windows["nucleus"] == r.window_map()["nucleus"].scaled(4)
    # Surface brightness is matched, so the native view is the stamp's at 4x up to the corner-sky
    # estimate (20 corner px cover less sky at 4x finer pixels).
    assert abs(n.rgb.mean() - r.rgb.mean()) < 2


@pytest.mark.unit
def test_parser_follows_the_request_kind():
    blind = json.dumps({"pick": 2, "tell": "t", "confidence": 0.5, "notes": ""})
    assert cr.parse_by_id(_message(blind), "blindx4-haiku-t0001")["pick"] == 2
    assert cr.parse_by_id(_message(_critique()), "critic-haiku-t0001")["outcome"] == "ok"


@pytest.mark.unit
def test_critique_render_submits_once_and_returns_stored_critique_on_repeat(tmp_path):
    client = FakeClient(lambda req: _critique(("field_stars_missing",)))
    kw = dict(models=["claude-sonnet-5-5"], cap=1.0, name="my render.npy", cfg=vj.load_config())
    first = cr.critique_render(client, _scene(), tmp_path, **kw)
    assert len(first) == 1 and cr.categories_found(first[0]) == {"field_stars_missing"}
    cid = first[0]["custom_id"]
    assert cid.startswith("adhoc-sonnet-my_render_npy-") and len(cid) <= 64
    again = cr.critique_render(client, _scene(), tmp_path, **kw)
    assert again[0]["custom_id"] == cid and len(client.messages.batches.created) == 1
    changed = cr.critique_render(client, _scene(seed=5), tmp_path, **kw)
    assert changed[0]["custom_id"] != cid and len(client.messages.batches.created) == 2


@pytest.mark.unit
def test_sampler_weights_favour_single_galaxies_over_full_scenes():
    rubrics = cr.load_rubrics(cfg=_ccfg())
    cells = cm.valid_cells(rubrics)
    weights = {"morphology": {k: v.weight for k, v in rubrics.morphologies.items()}}
    assert weights["morphology"]["merger"] < 1.0

    def mergers(w):
        done: list[dict] = []
        for _ in range(6):
            picks = cm.sample_cells(cells, done, 13, seed=3, weights=w)
            done += [{**c.__dict__, "cell_id": c.cell_id} for c in picks]
        return sum(d["morphology"] == "merger" for d in done)

    assert mergers(weights) < mergers(None)
