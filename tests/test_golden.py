"""Golden render harness (J0): metrics, tolerance logic, scene-spec validation and the GPU lock,
on small synthetic arrays and tmp directories (no GPU, no browser)."""

import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import yaml
from pydantic import ValidationError
from tools.realism_loop import golden as g


def _blob(size: int = 64, sigma: float = 5.0, cx: float = 32.0, cy: float = 32.0) -> np.ndarray:
    yy, xx = np.indices((size, size), dtype=np.float64)
    b = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma**2))
    return np.stack([b * 0.5, b * 1.0, b * 1.5]).astype(np.float32)


# --------------------------------------------------------------------------- metrics


def test_metrics_of_a_gaussian():
    img = _blob(sigma=5.0, cx=30.0, cy=34.0)
    m = g.image_metrics(img)
    assert m["cx"] == pytest.approx(30.0, abs=1e-6)
    assert m["cy"] == pytest.approx(34.0, abs=1e-6)
    assert m["mxx"] == pytest.approx(25.0, rel=1e-3)
    assert m["myy"] == pytest.approx(25.0, rel=1e-3)
    assert m["mxy"] == pytest.approx(0.0, abs=1e-6)
    # Circular Gaussian: r50 = sigma * sqrt(2 ln 2), to pixelisation.
    assert m["r50"] == pytest.approx(5.0 * math.sqrt(2 * math.log(2)), rel=0.02)
    assert m["colour_01"] == pytest.approx(-2.5 * math.log10(0.5), abs=1e-6)
    assert m["flux_1"] == pytest.approx(2 * math.pi * 25.0, rel=1e-3)


def test_metrics_undefined_without_positive_flux():
    m = g.image_metrics(np.zeros((3, 16, 16), np.float32))
    assert m["r50"] is None and m["cx"] is None and m["colour_01"] is None
    assert m["flux_0"] == 0.0


def test_metrics_reject_wrong_shape():
    with pytest.raises(ValueError):
        g.image_metrics(np.zeros((16, 16)))


def test_metric_change_kinds_and_undefined():
    a = g.image_metrics(_blob())
    b = g.image_metrics(_blob() * 1.01)
    assert g.metric_change("flux_1", a, b) == pytest.approx(0.01, rel=1e-4)
    assert g.metric_change("colour_01", a, b) == pytest.approx(0.0, abs=1e-9)
    shifted = g.image_metrics(_blob(cx=33.0))
    assert g.metric_change("cx", a, shifted) == pytest.approx(1.0, abs=1e-6)
    empty = g.image_metrics(np.zeros((3, 64, 64), np.float32))
    assert g.metric_change("r50", empty, empty) == 0.0
    assert g.metric_change("r50", a, empty) == math.inf


def test_ssim_and_psnr():
    a = _blob()
    same = g.compare_images(a, a.copy(), "scene")
    assert same["psnr"] == math.inf and same["ssim"] == 1.0 and same["max_abs_diff"] == 0.0
    rng = np.random.default_rng(0)
    noisy = a + rng.normal(0, 0.01, a.shape).astype(np.float32)
    c = g.compare_images(a, noisy, "scene")
    assert 20 < c["psnr"] < 60
    assert c["ssim"] < 1.0
    worse = g.compare_images(a, a + rng.normal(0, 0.1, a.shape).astype(np.float32), "scene")
    assert worse["psnr"] < c["psnr"] and worse["ssim"] < c["ssim"]
    with pytest.raises(ValueError):
        g.compare_images(a, a[:, :32], "scene")


def test_ssim_of_identical_planes_is_one():
    x = np.random.default_rng(1).random((3, 32, 32))
    assert g.ssim(x, x) == pytest.approx(1.0)


# --------------------------------------------------------------------------- tolerances


def test_bit_identical_reruns_fall_back_to_floors():
    a = _blob()
    spread = g.measure_spread([a, a.copy(), a.copy()], "scene")
    assert spread.bit_identical and spread.psnr == math.inf
    tol = g.tolerance_from_spread(spread, g.DEFAULT_FLOORS["linear"])
    assert tol["bit_identical"] is True
    assert tol["metrics"]["flux_1"]["tol"] == g.DEFAULT_FLOORS["linear"]["flux_1"]
    assert tol["metrics"]["psnr"]["min"] == g.DEFAULT_FLOORS["linear"]["psnr"]


def test_variance_widens_tolerance_beyond_floor():
    a = _blob()
    b = a * 1.001  # 1e-3 relative flux wobble, far above the 1e-5 floor
    spread = g.measure_spread([a, b], "scene")
    assert not spread.bit_identical
    tol = g.tolerance_from_spread(spread, g.DEFAULT_FLOORS["linear"], factor=3.0)
    assert tol["metrics"]["flux_1"]["tol"] == pytest.approx(3e-3, rel=1e-3)
    # The measured wobble itself must pass under its own tolerance ...
    status, detail = g.judge(a, b, "scene", tol)
    assert status == "PASS", detail["failed"]
    # ... and a change well beyond it must fail on flux.
    status, detail = g.judge(a, a * 1.02, "scene", tol)
    assert status == "FAIL" and "flux_1" in detail["failed"]


def test_metric_groups_share_the_worst_spread():
    a = _blob()
    b = a.copy()
    b[0] *= 1.001  # only band 0 moved across the reruns
    tol = g.tolerance_from_spread(g.measure_spread([a, b], "scene"), g.DEFAULT_FLOORS["linear"])
    assert tol["metrics"]["flux_2"]["tol"] == tol["metrics"]["flux_0"]["tol"] > 1e-3
    assert tol["metrics"]["flux_2"]["spread"] == 0.0


def test_racy_scene_pools_linear_taps(tmp_path):
    runs = [_fake_capture(tmp_path / f"r{i}", "t") for i in range(2)]
    raster = runs[1] / "s1" / "raster.npy"
    np.save(raster, np.load(raster) * 1.001)  # the race shows in raster only
    doc = g.variance(runs)
    row = doc["scenes"]["s1"]
    assert row["racy"] and not doc["scenes"]["s2"]["racy"]
    assert row["scene"]["bit_identical"] is True
    assert row["scene"]["metrics"]["flux_1"]["tol"] == row["raster"]["metrics"]["flux_1"]["tol"]
    assert doc["scenes"]["s2"]["scene"]["metrics"]["flux_1"]["tol"] == 1e-5


def test_judge_states():
    a = _blob()
    tol = g.default_tolerance("scene")
    assert g.judge(a, a.copy(), "scene", tol)[0] == "IDENTICAL"
    tiny = a.copy()
    tiny[1, 32, 32] += 1e-6
    assert g.judge(a, tiny, "scene", tol)[0] == "PASS"
    assert g.judge(a, _blob(cx=34.0), "scene", tol)[0] == "FAIL"
    assert g.judge(a, a[:, :32], "scene", tol)[0] == "FAIL"


@pytest.mark.parametrize("before,after", [(100, 101), (0, 1), (254, 255), (37, 36)])
def test_display_floor_allows_one_code(tmp_path, before, after):
    # Through the real PNG path, so the decode precision is what is tested; the frame carries a
    # galaxy so shape metrics are well posed, and the flipped pixel is a corner.
    a = np.round(_blob(64, sigma=8.0) / 1.5 * 200) / 255
    a[:, 0, 0] = before / 255
    b = a.copy()
    b[0, 0, 0] = after / 255
    g.write_png(tmp_path / "a.png", a)
    g.write_png(tmp_path / "b.png", b)
    pa, pb = g.read_png(tmp_path / "a.png"), g.read_png(tmp_path / "b.png")
    status, detail = g.judge(pa, pb, "display", g.default_tolerance("display"))
    assert status == "PASS", detail["failed"]


def test_display_two_codes_fail_on_identical_scene():
    a = np.full((3, 32, 32), 100 / 255, np.float64)
    b = a.copy()
    b[0, 5, 5] = 102 / 255
    status, detail = g.judge(a, b, "display", g.default_tolerance("display"))
    assert status == "FAIL" and "max_abs_diff_rel" in detail["failed"]


# --------------------------------------------------------------------------- scene spec

_CHECKPOINTS = {
    "S2": {
        "views": [
            {"id": "v1", "camera": {"mode": "orbit", "zoom": 1.0, "width": 1920, "height": 1080}}
        ]
    },
    "S6": {
        "frames": [{"frame_index": 4, "camera": {"mode": "fly", "width": 1920, "height": 1080}}]
    },
}


def _cfg(**over):
    doc = {
        "anchor": None,
        "resolution": 128,
        "obs_defaults": {"autoExposure": False, "exposureScale": 0.2},
        "scenes": [
            {
                "id": "a",
                "preset": "spiral",
                "seed": 1,
                "camera": "S2/v1",
                "bands": ["sdss.g", "sdss.r", "sdss.i"],
            }
        ],
    }
    doc.update(over)
    return doc


def test_repo_scene_config_is_valid():
    cfg = g.load_config()
    checkpoints = g.load_checkpoints()
    assert len(cfg.scenes) >= 12
    hashes = {g.canonical_hash(g.resolve_scene(s, cfg, checkpoints)) for s in cfg.scenes}
    assert len(hashes) == len(cfg.scenes)


def test_camera_references_resolve_and_drop_frozen_size():
    assert g.resolve_camera("S2/v1", _CHECKPOINTS) == {"mode": "orbit", "zoom": 1.0}
    assert g.resolve_camera("S6/frame/4", _CHECKPOINTS) == {"mode": "fly"}
    assert g.resolve_camera({"zoom": 2.0, "width": 9}, _CHECKPOINTS) == {"zoom": 2.0}
    for bad in ("S2/nope", "S9/v1", "S6/frame/99", "S2"):
        with pytest.raises((KeyError, ValueError)):
            g.resolve_camera(bad, _CHECKPOINTS)


@pytest.mark.parametrize(
    "over",
    [
        {"obs_defaults": {"autoExposure": True, "exposureScale": 0.2}},
        {"obs_defaults": {"autoExposure": False}},
        {"bogus": 1},
        {"scenes": []},
    ],
)
def test_config_rejects(over):
    with pytest.raises(ValidationError):
        g.GoldenConfig.model_validate(_cfg(**over))


@pytest.mark.parametrize(
    "scene_over",
    [
        {"id": "Bad-Id"},
        {"bands": ["sdss.g", "sdss.r"]},
        {"params": {"seed": 3}},
        {"unknown": 1},
        {"obs": {"autoExposure": True}},
    ],
)
def test_scene_rejects(scene_over):
    doc = _cfg()
    doc["scenes"] = [{**doc["scenes"][0], **scene_over}]
    with pytest.raises(ValidationError):
        g.GoldenConfig.model_validate(doc)


def test_duplicate_scene_ids_rejected():
    doc = _cfg()
    doc["scenes"] = doc["scenes"] * 2
    with pytest.raises(ValidationError, match="Duplicate"):
        g.GoldenConfig.model_validate(doc)


def test_jobs_cover_linear_taps_and_display(tmp_path):
    cfg = g.GoldenConfig.model_validate(_cfg())
    jobs = g.build_jobs(cfg, _CHECKPOINTS, tmp_path)
    assert [j["linearStage"] for j in jobs] == ["raster", "scene", "optics"]
    assert jobs[0]["pngOutPath"].endswith("a/display.png")
    assert all("pngOutPath" not in j for j in jobs[1:])
    assert all(j["params"]["seed"] == 1 and j["obs"]["autoExposure"] is False for j in jobs)
    assert all(j["echoState"] and j["cameraMode"] == "orbit" for j in jobs)


def test_capture_id_separates_dirty_trees():
    clean = {"commit": "a" * 40, "webDirty": False, "webInputSha256": "f" * 64}
    assert g.capture_id(clean) == "a" * 12
    assert g.capture_id({**clean, "webDirty": True}) == "a" * 12 + "-dirty-ffffffff"


def test_capture_id_names_a_foreign_web_root():
    src = {"commit": "b" * 40, "webDirty": False, "webInputSha256": "f" * 64}
    assert g.capture_id({**src, "webRoot": "/x/Rosse/photoreal"}) == "photoreal-" + "b" * 12


def test_render_passes_web_root_only_when_given(tmp_path, monkeypatch):
    calls = []

    def fake_run(cmd, **kw):
        calls.append(cmd)
        (tmp_path / "batch_report.json").write_text('{"ok": true}')

    monkeypatch.setattr(g.subprocess, "run", fake_run)
    cfg = g.load_config()
    g._render([], cfg, tmp_path)
    g._render([], cfg, tmp_path, tmp_path / "photoreal")
    assert "--web-root" not in calls[0]
    i = calls[1].index("--web-root")
    assert calls[1][i + 1] == str((tmp_path / "photoreal").resolve())
    assert calls[1][-2:] == calls[0][-2:]


def test_render_names_the_headless_entry_only_when_asked(tmp_path, monkeypatch):
    def fake_run(cmd, **kw):
        (tmp_path / "batch_report.json").write_text('{"ok": true}')

    monkeypatch.setattr(g.subprocess, "run", fake_run)
    cfg = g.load_config()
    g._render([], cfg, tmp_path)
    assert "entry" not in json.loads((tmp_path / "batch_spec.json").read_text())
    g._render([], cfg, tmp_path, entry="headless")
    assert json.loads((tmp_path / "batch_spec.json").read_text())["entry"] == "headless"


@pytest.fixture
def fake_batch_render(monkeypatch):
    def configure(*, optics_scale=1.0, unsupported=False):
        def render(cmd, **_):
            spec = json.loads(Path(cmd[-2]).read_text())
            results = []
            for job in spec["jobs"]:
                result = {"id": job["id"], "elapsedMs": 0.0}
                tap = job["linearStage"]
                if tap == "optics" and unsupported:
                    results.append({**result, "unsupportedStage": tap})
                    continue
                raw = Path(job["linearOutPath"])
                raw.parent.mkdir(exist_ok=True)
                image = _blob(size=job["linearWidth"])
                if tap == "optics":
                    image *= optics_scale
                image.astype("<f4").tofile(raw)
                if "pngOutPath" in job:
                    g.write_png(Path(job["pngOutPath"]), g.asinh_preview(image))
                results.append({**result, "state": {"params": job["params"], "obs": job["obs"]}})
            report = {"ok": True, "rendererSource": {"commit": "abc123"}, "results": results}
            Path(cmd[-1]).write_text(json.dumps(report))

        monkeypatch.setattr(g.subprocess, "run", render)
        monkeypatch.setattr(g, "load_checkpoints", lambda: _CHECKPOINTS)

    return configure


def test_capture_saves_optics_and_physics(tmp_path, fake_batch_render):
    fake_batch_render()
    cfg = g.GoldenConfig.model_validate(_cfg())
    capture = g.capture(cfg=cfg, root=tmp_path, lock_path=tmp_path / ".gpu.lock")
    meta = json.loads((capture / "metadata.json").read_text())
    assert meta["taps"] == list(g.TAPS)
    assert meta["scenes"]["a"]["optics_physics"]["flux_ratio"] == [1.0, 1.0, 1.0]
    np.testing.assert_array_equal(g.load_tap(capture, "a", "optics"), _blob(size=128))
    assert (capture / "a" / "optics_preview.png").is_file()


def test_capture_rejects_unsupported_optics_unless_legacy(tmp_path, fake_batch_render):
    fake_batch_render(unsupported=True)
    cfg = g.GoldenConfig.model_validate(_cfg())
    kwargs = {"cfg": cfg, "root": tmp_path, "lock_path": tmp_path / ".gpu.lock"}
    with pytest.raises(RuntimeError, match="rejected the required optics stage for a"):
        g.capture(**kwargs)
    capture = g.capture(**kwargs, allow_legacy_optics=True)
    meta = json.loads((capture / "metadata.json").read_text())
    assert meta["taps"] == ["raster", "scene", "display"]
    assert not (capture / "a" / "optics.npy").exists()


def test_capture_fails_on_flux_loss_and_keeps_the_report(tmp_path, fake_batch_render, capsys):
    fake_batch_render(optics_scale=0.99)
    cfg = g.GoldenConfig.model_validate(_cfg())
    out = tmp_path / "capture"
    with pytest.raises(RuntimeError, match="Optics physics checks failed for a"):
        g.capture(out, cfg=cfg, root=tmp_path, lock_path=tmp_path / ".gpu.lock")
    assert "a/optics PSF FAIL" in capsys.readouterr().out
    meta = json.loads((out / "metadata.json").read_text())
    physics = meta["scenes"]["a"]["optics_physics"]
    assert physics["flux_ratio"] == pytest.approx([0.99] * 3)
    assert len(physics["failed"]) == 3


# --------------------------------------------------------------------------- diff end to end


def _fake_capture(root, name, scale=1.0, *, optics=True):
    d = root / name
    scenes = {}
    linear_taps = g.LINEAR_TAPS if optics else ("raster", "scene")
    for sid in ("s1", "s2"):
        (d / sid).mkdir(parents=True)
        img = _blob() * scale
        for tap in linear_taps:
            np.save(d / sid / f"{tap}.npy", img)
        g.write_png(d / sid / "display.png", np.clip(img / img.max(), 0, 1))
        scenes[sid] = {"scene_hash": "h", "resolved_state_hash": "r"}
    meta = {
        "capture_id": name,
        "renderer_source": {},
        "browser_version": "x",
        "gpu_adapter": None,
        "resolution": 64,
        "taps": [*linear_taps, "display"],
        "scenes": scenes,
    }
    (d / "metadata.json").write_text(json.dumps(meta))
    return d


def test_diff_end_to_end(tmp_path, capsys):
    a = _fake_capture(tmp_path, "a")
    ok, report = g.diff(a, _fake_capture(tmp_path, "same"), tolerances=None, out=tmp_path / "d1")
    assert ok and {r["status"] for r in report["rows"]} == {"IDENTICAL"}
    assert (tmp_path / "d1" / "contact_sheet.png").exists()
    ok, report = g.diff(
        a, _fake_capture(tmp_path, "bright", 1.05), tolerances=None, out=tmp_path / "d2"
    )
    assert not ok
    assert any(r["status"] == "FAIL" and "flux_1" in r["detail"]["failed"] for r in report["rows"])
    assert "FAILED" in capsys.readouterr().out


def test_diff_compares_optics_with_the_linear_tolerances(tmp_path):
    a = _fake_capture(tmp_path, "a")
    b = _fake_capture(tmp_path, "b")
    np.save(b / "s1" / "optics.npy", np.roll(_blob(), 1, axis=2))
    ok, report = g.diff(a, b)
    assert not ok
    failures = [r for r in report["rows"] if r["status"] == "FAIL"]
    assert len(failures) == 1 and failures[0]["tap"] == "optics"
    assert "cx" in failures[0]["detail"]["failed"]
    assert all(not r["detail"]["failed"] for r in report["optics_physics"])


@pytest.mark.parametrize("optics", [True, False])
def test_diff_allows_legacy_anchors(tmp_path, capsys, optics):
    a = _fake_capture(tmp_path, "legacy", optics=False)
    b = _fake_capture(tmp_path, "candidate", optics=optics)
    ok, report = g.diff(a, b)
    assert ok
    assert [r["status"] for r in report["rows"] if r["tap"] == "optics"] == ["NO-ANCHOR"] * 2
    assert len(report["optics_physics"]) == (2 if optics else 0)
    assert "'NO-ANCHOR': 2" in capsys.readouterr().out


@pytest.mark.parametrize("side", ["a", "b"])
def test_diff_fails_if_a_declared_optics_file_is_missing(tmp_path, side):
    a, b = [_fake_capture(tmp_path, name) for name in ("a", "b")]
    (tmp_path / side / "s1" / "optics.npy").unlink()
    ok, report = g.diff(a, b)
    assert not ok
    assert [r["detail"]["error"] for r in report["rows"] if r["status"] == "FAIL"] == [
        f"optics.npy missing from {side.upper()}"
    ]


@pytest.mark.parametrize("scale,passes", [(0.9995, True), (0.998, False), (1.002, False)])
def test_diff_reports_flux_ratios_even_without_an_optics_anchor(tmp_path, capsys, scale, passes):
    a = _fake_capture(tmp_path, "legacy", optics=False)
    b = _fake_capture(tmp_path, "candidate")
    image = _blob()
    image[1] *= scale
    np.save(b / "s1" / "optics.npy", image)
    ok, report = g.diff(a, b)
    assert ok is passes
    detail = report["optics_physics"][0]["detail"]
    assert detail["flux_ratio"] == pytest.approx([1.0, scale, 1.0])
    assert bool(detail["failed"]) is not passes
    assert g.flake_verdict([report]).passed is passes
    assert "optics/scene band sums" in capsys.readouterr().out


@pytest.mark.parametrize("negative,passes", [(-0.5e-6, True), (-2e-6, False)])
def test_documented_edge_loss_still_checks_negative_pixels(tmp_path, negative, passes):
    a = _fake_capture(tmp_path, "legacy", optics=False)
    b = _fake_capture(tmp_path, "candidate")
    image = _blob() * 0.5
    image[1, 0, 0] = negative * image[1].max()
    np.save(b / "s1" / "optics.npy", image)
    meta_path = b / "metadata.json"
    meta = json.loads(meta_path.read_text())
    meta["scenes"]["s1"]["optics_frame_edge_loss"] = "Bright star clipped by the frame"
    meta_path.write_text(json.dumps(meta))
    ok, report = g.diff(a, b)
    assert ok is passes
    detail = report["optics_physics"][0]["detail"]
    assert detail["flux_ratio"] == pytest.approx([0.5] * 3)
    assert detail["frame_edge_loss"] == "Bright star clipped by the frame"
    if passes:
        assert not detail["failed"]
    else:
        assert len(detail["failed"]) == 1 and "band 1 negative optics pixel" in detail["failed"][0]


def test_diff_flags_input_drift(tmp_path):
    a = _fake_capture(tmp_path, "a")
    b = _fake_capture(tmp_path, "b", 1.001)
    meta = json.loads((b / "metadata.json").read_text())
    meta["scenes"]["s1"]["scene_hash"] = "other"
    (b / "metadata.json").write_text(json.dumps(meta))
    ok, report = g.diff(a, b, tolerances=None, out=tmp_path / "d")
    assert not ok
    assert any(r["detail"].get("input_drift") == "scene spec changed" for r in report["rows"])


def test_variance_writes_tolerances(tmp_path):
    runs = [_fake_capture(tmp_path / f"r{i}", "same-tree") for i in range(3)]
    out = tmp_path / "tol.json"
    doc = g.variance(runs, tolerances_out=out)
    assert json.loads(out.read_text())["scenes"]["s1"]["scene"]["bit_identical"] is True
    assert doc["derived_from"]["n_runs"] == 3


def test_tolerances_from_another_scene_spec_fall_back_to_floors(tmp_path):
    runs = [_fake_capture(tmp_path / f"r{i}", "t") for i in range(2)]
    tol = g.variance(runs)
    tol["scenes"]["s1"]["scene_hash"] = "stale"
    ok, report = g.diff(runs[0], runs[1], tolerances=tol, out=tmp_path / "d")
    assert ok
    assert report["warnings"] == ["s1: tolerances were measured on another scene spec; floors only"]


def test_variance_refuses_mixed_trees(tmp_path):
    runs = [_fake_capture(tmp_path, "x"), _fake_capture(tmp_path, "y")]
    with pytest.raises(ValueError, match="one tree"):
        g.variance(runs)


# --------------------------------------------------------------------------- GPU lock


def test_lock_is_exclusive_and_released(tmp_path):
    lock = tmp_path / ".gpu.lock"
    with g.gpu_lock(lock):
        assert lock.is_dir()
        with pytest.raises(TimeoutError):
            with g.gpu_lock(lock, timeout_sec=0.2, backoff_max_sec=0.05):
                pass
        assert lock.is_dir()
    assert not lock.exists()


def test_stale_lock_is_broken(tmp_path):
    lock = tmp_path / ".gpu.lock"
    lock.mkdir()
    old = time.time() - 31 * 60
    os.utime(lock, (old, old))
    with g.gpu_lock(lock, timeout_sec=1):
        owner = json.loads((lock / "owner.json").read_text())
        assert owner["pid"] == os.getpid()
    assert not lock.exists()


def test_lock_taken_over_by_another_owner_is_not_removed(tmp_path):
    lock = tmp_path / ".gpu.lock"
    with g.gpu_lock(lock):
        (lock / "owner.json").write_text(json.dumps({"token": "someone-else"}))
    assert lock.exists()


def test_scene_yaml_round_trips_through_yaml():
    doc = yaml.safe_load(g.SCENES_PATH.read_text())
    assert g.GoldenConfig.model_validate(doc).resolution == doc["resolution"]


# --------------------------------------------------------------------------- flake rule


def _row(scene, status="IDENTICAL", tap="raster", racy=False, **detail):
    d = {"changes": {}, "failed": [], "racy": racy, "was_bit_identical": not racy, **detail}
    return {"scene": scene, "tap": tap, "status": status, "detail": d}


def _report(*rows):
    return {"rows": list(rows)}


def _racy_fail(scene="antennae"):
    return _row(scene, "FAIL", racy=True, was_bit_identical=False)


def _recapturer(*reports):
    """A recapture callable that replays `reports` and records the scenes it was asked for."""
    asked = []
    it = iter(reports)

    def recapture(scenes):
        asked.append(list(scenes))
        return False, next(it)

    return recapture, asked


def test_flake_rule_passes_without_recapture():
    recapture, asked = _recapturer()
    first = _report(_row("spiral"), _row("antennae", "PASS", racy=True, was_bit_identical=False))
    v = g.apply_flake_rule(first, recapture)
    assert v.passed and v.captures == 1 and asked == []


def test_flake_rule_one_of_three_is_a_flake():
    recapture, asked = _recapturer(_report(_row("antennae", racy=True)), _report())
    v = g.apply_flake_rule(_report(_row("spiral"), _racy_fail()), recapture)
    assert v.passed and v.captures == 3 and v.fails == {"antennae": 1}
    assert asked == [["antennae"], ["antennae"]]


def test_flake_rule_two_of_two_counts_without_a_third_capture():
    recapture, asked = _recapturer(_report(_racy_fail()))
    v = g.apply_flake_rule(_report(_racy_fail()), recapture)
    assert not v.passed and v.counted == ["antennae"] and v.captures == 2 and len(asked) == 1


def test_flake_rule_fail_pass_fail_counts():
    recapture, asked = _recapturer(_report(_row("antennae", racy=True)), _report(_racy_fail()))
    v = g.apply_flake_rule(_report(_racy_fail()), recapture)
    assert not v.passed and v.fails == {"antennae": 2} and v.captures == 3


def test_flake_rule_recaptures_only_undecided_suspects():
    recapture, asked = _recapturer(
        _report(_racy_fail("mice"), _row("antennae", racy=True)),
        _report(_row("antennae", racy=True)),
    )
    v = g.apply_flake_rule(_report(_racy_fail("mice"), _racy_fail("antennae")), recapture)
    assert asked == [["mice", "antennae"], ["antennae"]]
    assert not v.passed and v.counted == ["mice"] and v.fails["antennae"] == 1


def test_flake_rule_non_racy_fail_is_immediate():
    recapture, asked = _recapturer()
    v = g.apply_flake_rule(_report(_row("spiral", "FAIL"), _racy_fail()), recapture)
    assert not v.passed and asked == [] and v.immediate == ["spiral/raster: FAIL"]


@pytest.mark.parametrize(
    "row",
    [
        _row(
            "antennae", "FAIL", racy=True, was_bit_identical=False, input_drift="scene spec changed"
        ),
        {"scene": "antennae", "tap": "-", "status": "FAIL", "detail": {"error": "missing from B"}},
        {
            "scene": "antennae",
            "tap": "raster",
            "status": "FAIL",
            "detail": {"error": "shape", "racy": True},
        },
    ],
)
def test_flake_rule_drift_and_broken_captures_are_immediate_on_racy_scenes(row):
    recapture, asked = _recapturer()
    v = g.apply_flake_rule(_report(row), recapture)
    assert not v.passed and asked == [] and v.immediate


def test_flake_rule_any_change_on_a_bit_identical_scene_is_immediate():
    recapture, asked = _recapturer()
    v = g.apply_flake_rule(_report(_row("spiral", "PASS")), recapture)
    assert not v.passed and asked == []
    assert v.immediate == ["spiral/raster: changed on a scene whose reruns were bit-identical"]


def test_flake_rule_checks_recaptures_for_immediate_failures():
    drift = _row("antennae", "FAIL", racy=True, was_bit_identical=False, input_drift="x")
    recapture, asked = _recapturer(_report(drift))
    v = g.apply_flake_rule(_report(_racy_fail()), recapture)
    assert not v.passed and v.immediate and v.captures == 2


def test_diff_marks_racy_scenes_and_limits_to_requested_scenes(tmp_path):
    runs = [_fake_capture(tmp_path / f"r{i}", "t") for i in range(2)]
    tol = g.variance(runs)
    tol["scenes"]["s1"]["racy"] = True
    _, report = g.diff(runs[0], runs[1], tolerances=tol, out=tmp_path / "d", scenes=["s1"])
    assert {r["scene"] for r in report["rows"]} == {"s1"}
    assert all(r["detail"]["racy"] for r in report["rows"])
    _, report = g.diff(runs[0], runs[1], tolerances=tol, out=tmp_path / "d2")
    assert {r["scene"]: r["detail"]["racy"] for r in report["rows"]} == {"s1": True, "s2": False}


def _faked_check(tmp_path, monkeypatch, first_scale, retry_scales):
    """Drive `golden.py check` with captures faked on disk: s1 is racy, so a FAIL there is
    retried; returns the exit code and the scene lists each recapture was asked for."""
    anchor = _fake_capture(tmp_path, "anchor")
    tol = g.variance([anchor, _fake_capture(tmp_path / "r", "anchor")])
    tol["scenes"]["s1"]["racy"] = True
    tol["scenes"]["s2"]["bit_identical"] = False  # s2 neither racy nor bit-identical here
    for tap in g.TAPS:
        tol["scenes"]["s2"][tap]["bit_identical"] = False
    asked = []
    scales = iter([first_scale, *retry_scales])

    def fake_capture(out, *, cfg, web_root=None, entry="app", **_):
        asked.append([s.id for s in cfg.scenes])
        return _fake_capture(out.parent, out.name, next(scales))

    cfg = g.GoldenConfig.model_validate(
        _cfg(scenes=[{**_cfg()["scenes"][0], "id": sid} for sid in ("s1", "s2")])
    )
    monkeypatch.setattr(g, "capture", fake_capture)
    monkeypatch.setattr(g, "load_config", lambda: cfg)
    monkeypatch.setattr(g, "_anchor_dir", lambda c: anchor)
    monkeypatch.setattr(g, "load_tolerances", lambda: tol)
    monkeypatch.setattr(g, "GOLDEN_DIR", tmp_path / "golden")
    with pytest.raises(SystemExit) as exc:
        g.main(["check"])
    return exc.value.code, asked


def test_check_cli_fails_at_once_when_a_non_racy_scene_fails(tmp_path, monkeypatch, capsys):
    # The fake capture moves both scenes by 5%; s2 is not racy, so nothing is re-captured.
    code, asked = _faked_check(tmp_path, monkeypatch, 1.05, [1.0, 1.0])
    assert code == 1 and asked == [["s1", "s2"]]
    assert "IMMEDIATE FAIL: s2/" in capsys.readouterr().out


def test_check_cli_recaptures_a_racy_fail(tmp_path, monkeypatch, capsys):
    real_fake = _fake_capture

    def racy_only(root, name, scale=1.0):
        d = real_fake(root, name, 1.0)
        if scale != 1.0:  # move only the racy scene
            img = _blob() * scale
            for tap in g.LINEAR_TAPS:
                np.save(d / "s1" / f"{tap}.npy", img)
        return d

    monkeypatch.setattr(sys.modules[__name__], "_fake_capture", racy_only)
    code, asked = _faked_check(tmp_path, monkeypatch, 1.05, [1.0, 1.0])
    assert code == 0 and asked == [["s1", "s2"], ["s1"], ["s1"]]
    assert "racy s1: FAIL in 1 of 3 captures (flake)" in capsys.readouterr().out

    code, asked = _faked_check(tmp_path / "again", monkeypatch, 1.05, [1.05])
    assert code == 1 and asked == [["s1", "s2"], ["s1"]]
