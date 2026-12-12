"""Physically matched close-up references (closeup_refs.py) and the critique matrix's close-up
plumbing (per-morphology scenes, artefact close-ups), on synthetic arrays and manifests: no
bench data, no network, no GPU."""

import json

import numpy as np
import pytest
from tools.realism_loop import closeup_refs as crf
from tools.realism_loop import critic as cr
from tools.realism_loop import critic_matrix as cm
from tools.realism_loop import visual_judge as vj


def _ccfg() -> vj.CriticConfig:
    return vj.CriticConfig(
        models=["claude-sonnet-5-5"],
        reference_model="claude-haiku-5-5",
        effort={"claude-sonnet-5-5": "high", "claude-haiku-5-5": "high"},
        max_tokens=4000,
        calibration_cap_usd=8.0,
        matrix_cap_usd=4.0,
        whole_px=1024,
        crop_px=768,
        reference_px=768,
        n_references=2,
        rubrics="configs/critic_rubrics.yaml",
    )


def _cfg(**kw) -> crf.CropsConfig:
    base = {
        "kpc_per_scale_length": 3.5,
        "px_per_scale_length_zoom1": 303.75,
        "min_field_px": 128,
        "distance_source": "test",
        "distances": {"near": {"mpc": 8.0, "quality": "primary-method"}},
    }
    return crf.CropsConfig.model_validate({**base, **kw})


def _checkpoints() -> dict:
    return json.loads(cm.CHECKPOINTS.read_text())["checkpoints"]


def _galaxy(size: int) -> np.ndarray:
    """g,r,i float bands: a bright knot off centre so the image is not up-down symmetric."""
    yy, xx = np.mgrid[:size, :size].astype(float)
    disc = np.exp(-np.hypot(yy - size / 2, xx - size / 2) / (size / 6))
    knot = 4 * np.exp(-(np.hypot(yy - size / 4, xx - size / 2) ** 2) / 8)
    return np.stack([disc + k * knot for k in (1.2, 1.0, 0.6)]).astype(np.float32)


def _row(i, path, instrument, elements, morphology="barred_spiral", scale=0.04, composite=None):
    return {
        "id": i,
        "path": path,
        "composite_path": composite,
        "instrument": instrument,
        "bands": ["g", "r", "i"],
        "elements": elements,
        "morphology": morphology,
        "target": i,
        "pixel_scale_arcsec": scale,
        "licence": "test",
    }


@pytest.mark.unit
def test_frame_width_follows_the_renderers_nominal_scale():
    rubrics, ck, cfg = cr.load_rubrics(cfg=_ccfg()), _checkpoints(), _cfg()
    closeup = cm.Cell("hii_regions", "hst_acs", "optical", "barred", "closeup")
    regional = cm.Cell("hii_regions", "hst_acs", "optical", "barred", "regional")
    # 1024 px / (303.75 px per h_R x zoom) x 3.5 kpc: zoom 18 -> 0.66 kpc, zoom 4.6 -> 2.57 kpc.
    assert crf.frame_kpc(closeup, rubrics, ck, cfg) == pytest.approx(0.6555, abs=1e-3)
    assert crf.frame_kpc(regional, rubrics, ck, cfg) == pytest.approx(2.565, abs=1e-3)
    assert crf.kpc_per_px(8.0, 0.04) == pytest.approx(8e3 * 0.04 / 206264.806)


@pytest.mark.unit
def test_array_displays_are_flipped_north_up_and_composites_are_not(tmp_path):
    from PIL import Image

    chw = _galaxy(64)
    np.save(tmp_path / "a.npy", chw)
    rgb_array, _ = cm.hires_rgb(_row("a", "a.npy", "hst_acs", []), tmp_path)
    # The library's composite of the same array is the north-up (vertically flipped) display.
    Image.fromarray(np.ascontiguousarray(rgb_array[::-1])).save(tmp_path / "a.png")
    crf._DISPLAY.clear()
    flipped, _ = crf.display_rgb(_row("a", "a.npy", "hst_acs", []), tmp_path)
    composite, _ = crf.display_rgb(_row("b", "a.npy", "hst_acs", [], composite="a.png"), tmp_path)
    assert np.array_equal(flipped, composite)
    # The knot sits in the top quarter of the array, so in the bottom quarter once north-up.
    lum = flipped.astype(float).mean(-1)
    assert np.unravel_index(np.argmax(lum), lum.shape)[0] > 32


@pytest.mark.unit
def test_matched_references_trust_curation_respect_the_floor_and_label_fallbacks(tmp_path):
    np.save(tmp_path / "big.npy", _galaxy(600))
    np.save(tmp_path / "small.npy", _galaxy(64))
    rows = [
        # Curated, own instrument, well resolved: 0.66 kpc at 8 Mpc and 0.04"/px is ~423 px.
        _row("near_hst", "big.npy", "hst_acs", ["hii_regions"]),
        # Default-tagged (not in the curation): never an element reference.
        _row("near_raw", "big.npy", "hst_acs", ["hii_regions"]),
        # Curated but 1"/px: the same field is ~17 px, under the 128 px floor.
        _row("near_ls", "big.npy", "legacy_dr10", ["hii_regions"], scale=1.0),
        # Curated, other instrument, same band: a labelled fallback; image smaller than the field.
        _row("near_dec", "small.npy", "legacy_dr10", ["hii_regions"], scale=0.04),
        # No distance for its target.
        _row("far_hst", "big.npy", "hst_acs", ["hii_regions"]),
    ]
    curated = {
        "near_hst": ("hii_regions",),
        "near_ls": ("hii_regions",),
        "near_dec": ("hii_regions",),
        "far_hst": ("hii_regions",),
    }
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"images": rows}))
    rubrics, ck = cr.load_rubrics(cfg=_ccfg()), _checkpoints()
    cfg = _cfg(target_of={"near": "near"})
    cell = cm.Cell("hii_regions", "hst_acs", "optical", "barred", "closeup")
    crf._DISPLAY.clear()
    picked, rec = crf.matched_references(
        cell, rubrics, ck, 4, cfg, manifest, frozenset(), element_tags=curated
    )
    # One crop per target: near_dec shares near_hst's galaxy, so only the HST crop is shown.
    assert [m.image_id for m, _ in picked] == ["near_hst"]
    m, crop = picked[0]
    assert m.fallback == "" and m.clamped == 1.0 and crop.shape[0] == m.field_px
    assert m.field_px == round(m.field_kpc / crf.kpc_per_px(8.0, 0.04))
    assert rec["skipped"] == {"element tags not curated": 1, "no distance": 1}
    assert any("unresolved" in t["why"] for t in rec["tried"] if t["id"] == "near_ls")

    # Without the HST row, Legacy stands in, labelled, and clamped to its 64 px image.
    curated.pop("near_hst")
    crf._DISPLAY.clear()
    picked, _ = crf.matched_references(
        cell, rubrics, ck, 2, cfg, manifest, frozenset(), element_tags=curated
    )
    (m, crop), *_ = picked
    assert m.image_id == "near_dec" and m.fallback.startswith("different instrument (decals")
    assert crop.shape[:2] == (64, 64) and m.clamped > 6
    frame = crf.reference_frame("A", m, crop, "hii", _ccfg())
    assert "Fallback" in frame.note and "smaller than that field" in frame.note
    # The render's crop is a quarter of the wanted field, wider than this clamped image.
    win = frame.windows["hii"]
    assert win.size == 64 and win.y0 == win.x0 == 0
    side = 400
    m2 = crf.Match(**{**vars(m), "clamped": 1.0, "field_px": side, "other_morphology": "edge_on"})
    frame = crf.reference_frame("A", m2, np.zeros((side, side, 3), np.uint8), "hii", _ccfg())
    assert frame.windows["hii"] == cr.Window(150, 150, 100) and "differs" in frame.note

    # A hand placement overrides the finder; a drop removes the image for the element.
    crf._DISPLAY.clear()
    placed = _cfg(boxes={"near_dec": {"hii_regions": [10, 50]}})
    picked, _ = crf.matched_references(
        cell, rubrics, ck, 1, placed, manifest, frozenset(), element_tags=curated
    )
    m = picked[0][0]
    assert m.centre == (10, 50) and m.locator.startswith("hand placement")
    dropped = _cfg(drops={"near_dec": {"all": "test"}})
    picked, rec = crf.matched_references(
        cell, rubrics, ck, 1, dropped, manifest, frozenset(), element_tags=curated
    )
    assert picked == [] and rec["skipped"]["dropped in reference_crops.yaml"] == 1

    leak = _row("sdss_123456789012345678", "big.npy", "sdss", ["hii_regions"])
    manifest.write_text(json.dumps({"images": [*rows, leak]}))
    with pytest.raises(ValueError, match="HOLDOUT"):
        crf.matched_references(
            cell, rubrics, ck, 1, cfg, manifest, frozenset({"123456789012345678"}), curated
        )


@pytest.mark.unit
def test_nedd_distances_prefer_primary_methods(tmp_path):
    header = '"FRN","Exclusion Code","D","G","Galaxy ID","m-M","err","D (Mpc)","Method","REFCODE"'
    rows = [
        ("NGC 1", "10.0", "TRGB"),
        ("NGC 1", "12.0", "Cepheids"),
        ("NGC 1", "30.0", "Tully-Fisher"),
        ("NGC 2", "5.0", "Tully-Fisher"),
        ("NGC 2", "7.0", "Tully-Fisher"),
        ("NGC 3", "1.0", "TRGB"),
    ]
    lines = [header] + [f'"","1","1","{n}","30","0.1","{d}","{m}","2000X"' for n, d, m in rows]
    path = tmp_path / "nedd.csv"
    path.write_text("\n".join(lines) + "\n")
    out = crf.nedd_distances(path, {"a": "NGC 1", "b": "NGC 2"})
    assert out["a"]["mpc"] == 11.0 and out["a"]["quality"] == "primary-method"
    assert out["b"]["mpc"] == 6.0 and out["b"]["quality"] == "secondary-only"
    assert set(out) == {"a", "b"}


@pytest.mark.unit
def test_closeup_scenes_take_per_morphology_pans_and_artefact_close_ups_stay_in_survey_view(
    tmp_path,
):
    rubrics, ck = cr.load_rubrics(cfg=_ccfg()), _checkpoints()
    pans = rubrics.elements["outer_disc"].scene_by_scale["closeup"].camera_by_morphology
    for morph in rubrics.elements["outer_disc"].morphologies:
        cell = cm.Cell("outer_disc", "sdss", "optical", morph, "closeup")
        job = cm.build_job(cell, rubrics, tmp_path / "a.png", ck)
        want = pans.get(morph, {}).get("panGal", [2.3, 0.9, 0.0])
        assert job["camera"]["panGal"] == want  # absolute: pan_factor does not scale it
        assert job["obs"]["enableMilkyWayStars"] is False
    art = cm.Cell("survey_artefacts", "hst_acs", "optical", "barred", "closeup")
    job = cm.build_job(art, rubrics, tmp_path / "b.png", ck)
    assert job["obs"]["viewSurveyMode"] == "hst" and "telescopeOptics" not in job["obs"]
    assert job["camera"]["zoom"] == 0.62 and job["obs"]["artefactMode"] == "ghost"
    assert cm.artefact_mode(art, rubrics) == "ghost" and cm.survey_view(art, rubrics)
    assert "survey preview" in cm.render_note(art, rubrics)
    whole = cm.Cell("survey_artefacts", "hst_acs", "optical", "barred", "whole")
    assert cm.artefact_mode(whole, rubrics) is None
    kinds = {
        cm.scene_obs(cm.Cell("survey_artefacts", "sdss", "optical", m, "closeup"), rubrics)[
            "artefactMode"
        ]
        for m in rubrics.morphologies
    }
    assert kinds == set(cm.ARTEFACT_TAGS)


@pytest.mark.unit
def test_artefact_window_lands_on_the_overlay_and_is_imposed_only():
    rng = np.random.default_rng(0)
    clean = rng.integers(20, 40, (512, 512, 3)).astype(np.uint8)
    art = clean.copy()
    art[300:304, 100:400] = 255  # a short bright trail
    win = cm.artefact_window(art, clean, 128)
    # Any stretch of the trail will do: the window holds its row and sits along its length.
    assert win is not None and win.size == 128 and win.contains(302, win.x0 + 64)
    assert 100 <= win.x0 + 64 < 400
    assert cm.artefact_window(clean, clean, 128) is None
    with pytest.raises(ValueError, match="imposed window"):
        cr.find_crop(art, "artefact")
    frame = cr.Frame("R", art, "test", crops=["artefact"], windows={"artefact": win})
    views = frame.views()
    assert len(views) == 2 and "survey artefact overlay" in views[1].label


@pytest.mark.unit
def test_live_crops_config_loads_and_names_its_distance_source():
    cfg = crf.load_config()
    assert cfg.min_field_px >= 64 and "NED-D" in cfg.distance_source
    assert all(d["mpc"] > 0 and d["quality"] for d in cfg.distances.values())
    assert set(cfg.target_of.values()) <= set(cfg.distances)


@pytest.mark.unit
def test_uv_and_mid_ir_cells_never_borrow_another_band(tmp_path):
    np.save(tmp_path / "big.npy", _galaxy(600))
    rows = [_row("near_hst", "big.npy", "hst_acs", ["hii_regions"])]
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"images": rows}))
    rubrics, ck, curated = (
        cr.load_rubrics(cfg=_ccfg()),
        _checkpoints(),
        {"near_hst": ("hii_regions",)},
    )
    for inst, n in (("galex", 0), ("jwst_miri", 0), ("euclid", 1)):
        cell = cm.Cell("hii_regions", inst, rubrics.instruments[inst].band, "barred", "closeup")
        picked, _ = crf.matched_references(
            cell, rubrics, ck, 2, _cfg(), manifest, frozenset(), element_tags=curated
        )
        assert len(picked) == n
    assert picked[0][0].fallback == "different instrument and band (hst_acs, optical)"


@pytest.mark.unit
def test_trust_is_per_element_curated_and_in_the_manifest():
    curated = {"a": ("hii_regions", "resolved_stars"), "b": ("nucleus",)}
    hii = crf.library_tags_for("hii_regions")
    # The manifest still carries a morphology default for "a", but it agrees on HII regions.
    assert crf.trusted({"id": "a", "elements": ["hii_regions"]}, curated, hii)
    # Curated for the nucleus only: a defaulted hii_regions tag in the manifest is not trusted.
    assert not crf.trusted({"id": "b", "elements": ["hii_regions", "nucleus"]}, curated, hii)
    # Not curated at all.
    assert not crf.trusted({"id": "c", "elements": ["hii_regions"]}, curated, hii)
    assert crf.library_tags_for("survey_artefacts") >= {"artefacts", "ghost", "cosmic_rays"}


@pytest.mark.unit
def test_artefact_references_need_curation_a_hand_window_and_no_drop(tmp_path, monkeypatch):
    from tools.realism_loop import reference_library as rl

    np.save(tmp_path / "a.npy", _galaxy(200))
    rows = [
        _row("cr_boxed", "a.npy", "hst_acs", ["cosmic_rays", "artefacts"]),
        _row("cr_unboxed", "a.npy", "hst_acs", ["cosmic_rays"]),
        _row("cr_dropped", "a.npy", "hst_acs", ["cosmic_rays"]),
        _row("cr_default", "a.npy", "legacy_dr10", ["cosmic_rays"]),
    ]
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"images": rows}))
    curated = {r: ("cosmic_rays",) for r in ("cr_boxed", "cr_unboxed", "cr_dropped")}
    monkeypatch.setattr(rl, "ELEMENT_TAGS", curated)
    cfg = _cfg(
        boxes={
            "cr_boxed": {"survey_artefacts": [20, 180]},
            "cr_dropped": {"survey_artefacts": [0, 0]},
        },
        drops={"cr_dropped": {"survey_artefacts": "test"}},
    )
    monkeypatch.setattr(crf, "load_config", lambda: cfg)
    crf._DISPLAY.clear()
    cell = cm.Cell("survey_artefacts", "sdss", "optical", "flocculent", "closeup")
    frames, prov = cm.artefact_references(cell, "cosmic", _ccfg(), frozenset(), manifest)
    assert [f.note.split("(")[1].split(",")[0] for f in frames] == ["cr_boxed"]
    assert prov["rows"] == {
        "cr_boxed": "used",
        "cr_unboxed": "no hand-placed artefact window",
        "cr_dropped": "dropped: test",
        "cr_default": "tag not curated",
    }
    # The window is the 0.375 crop clipped into the frame, and the note flags the instrument.
    assert frames[0].windows["artefact"] == cr.Window(0, 125, 75)
    assert "different instrument" in frames[0].note
