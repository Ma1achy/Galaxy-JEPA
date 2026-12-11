"""Blind visual judge: trial plan, leak guards, presentation parity, scoring and the API paths,
all against a fake client (no network) and small synthetic arrays (no bench data)."""

import argparse
import json
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from tools.realism_loop import visual_judge as vj
from tools.realism_loop.forward_model import inspect_png_chunks

K = 4


def _galaxy(seed: int, size: int = 256) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:size, :size] - size / 2
    blob = np.exp(-(xx**2 + yy**2) / (2 * (8 + seed % 5) ** 2))
    return np.stack([blob * a + rng.normal(0, 0.02, blob.shape) for a in (0.5, 1.0, 1.4)]).astype(
        np.float32
    )


def _pool(n_reals: int = 6, n_renders: int = 3) -> vj.CellPool:
    cell = vj.Cell(scale="S2", morphology="spiral", scene="isolated", instrument="sdss")
    return vj.CellPool(
        cell,
        "sdss_dr17",
        {f"real{i}": _galaxy(i) for i in range(n_reals)},
        {f"render{i}": _galaxy(100 + i) for i in range(n_renders)},
    )


def _config_dict(**over) -> dict:
    cfg = yaml.safe_load(vj.CONFIG_PATH.read_text())
    cfg.update(over)
    return cfg


# --------------------------------------------------------------------------- trial plan


@pytest.mark.unit
def test_grid_has_one_render_at_its_recorded_position_and_no_repeats():
    trials = vj.plan_trials(_pool(), n_trials=200, k=K, control_fraction=0.25, seed=1)
    for t in trials:
        assert len(t.image_ids) == K and len(set(t.image_ids)) == K
        renders = [i for i, x in enumerate(t.image_ids, start=1) if x.startswith("render")]
        if t.kind == "render":
            assert renders == [t.render_position]
        else:
            assert renders == [] and t.render_position is None


@pytest.mark.unit
def test_render_position_is_seeded_and_roughly_uniform():
    a = vj.plan_trials(_pool(), n_trials=400, k=K, control_fraction=0.0, seed=7)
    b = vj.plan_trials(_pool(), n_trials=400, k=K, control_fraction=0.0, seed=7)
    c = vj.plan_trials(_pool(), n_trials=400, k=K, control_fraction=0.0, seed=8)
    assert a == b and a != c
    counts = Counter(t.render_position for t in a)
    assert set(counts) == {1, 2, 3, 4}
    assert vj.position_chi_square([counts[p] for p in range(1, K + 1)])["p"] > 1e-3


@pytest.mark.unit
@pytest.mark.parametrize(("n", "fraction", "controls"), [(40, 0.25, 10), (10, 0.2, 2), (8, 0.0, 0)])
def test_controls_ratio(n, fraction, controls):
    trials = vj.plan_trials(_pool(), n_trials=n, k=K, control_fraction=fraction, seed=3)
    assert len(trials) == n
    assert sum(t.kind == "control" for t in trials) == controls


@pytest.mark.unit
def test_too_few_reals_or_no_controls_fail_loudly():
    with pytest.raises(ValueError, match="cannot fill"):
        vj.plan_trials(_pool(n_reals=3), n_trials=8, k=K, control_fraction=0.25, seed=0)
    with pytest.raises(ValueError, match="no controls"):
        vj.plan_trials(_pool(), n_trials=1, k=K, control_fraction=0.25, seed=0)


# --------------------------------------------------------------------------- HOLDOUT


def _bench(tmp_path, *, overlap: bool = False):
    entries = []
    for i in range(5):
        uid = f"sdss_spirals_{i}"
        np.save(tmp_path / f"{uid}.npy", _galaxy(i))
        entries.append(
            {
                "uid": uid,
                "object_id": str(i),
                "category": "spirals",
                "survey": "sdss_dr17",
                "split": "DEV",
                "bands": ["sdss.g", "sdss.r", "sdss.i"],
                "cutout_px": 256,
                "petroRad_r": 10.0 + i,
                "npy_path": f"{uid}.npy",
            }
        )
    for i in range(5, 8):
        # HOLDOUT files deliberately do not exist: opening one would raise FileNotFoundError.
        entries.append(
            {
                "uid": f"sdss_spirals_h{i}",
                "object_id": "0" if overlap and i == 5 else str(i),
                "category": "spirals",
                "survey": "sdss_dr17",
                "split": "HOLDOUT",
                "bands": ["sdss.g", "sdss.r", "sdss.i"],
                "cutout_px": 256,
                "petroRad_r": 12.0,
                "npy_path": f"missing_holdout_{i}.npy",
            }
        )
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"entries": entries}))
    return manifest


@pytest.mark.invariant
def test_references_are_dev_only_and_never_open_holdout_files(tmp_path):
    ref = vj.ReferenceSource(bench_categories=["spirals"])
    reals = vj.load_bench_references(ref, "sdss_dr17", _bench(tmp_path))
    assert sorted(reals) == [f"sdss_spirals_{i}" for i in range(5)]


@pytest.mark.invariant
def test_reference_sharing_an_id_with_holdout_is_refused(tmp_path):
    ref = vj.ReferenceSource(bench_categories=["spirals"])
    with pytest.raises(ValueError, match="HOLDOUT"):
        vj.load_bench_references(ref, "sdss_dr17", _bench(tmp_path, overlap=True))


@pytest.mark.invariant
def test_holdout_conditioned_render_is_refused():
    with pytest.raises(ValueError, match="HOLDOUT"):
        vj.assert_no_holdout(["123", "7"], frozenset({"7"}), "Render batch")


@pytest.mark.unit
def test_where_filter_and_padded_reals():
    ref = vj.ReferenceSource(bench_categories=["spirals"], where={"petroRad_r": (None, 12.0)})
    assert vj._within({"petroRad_r": 11.9}, ref.where) and not vj._within(
        {"petroRad_r": 12.0}, ref.where
    )
    padded = _galaxy(0)
    padded[:, :40, :] = 0.0
    kept, dropped = vj.drop_padded({"a": _galaxy(1), "b": padded})
    assert list(kept) == ["a"] and dropped == ["b"]


@pytest.mark.unit
def test_folder_references_refuse_display_images(tmp_path):
    (tmp_path / "m51.png").write_bytes(b"not linear")
    with pytest.raises(ValueError, match="linear CHW"):
        vj.load_folder_references(tmp_path, 3, 256)


# --------------------------------------------------------------------------- presentation


@pytest.mark.invariant
def test_reals_and_renders_share_one_display_pipeline(monkeypatch):
    chw = _galaxy(4)
    pool = vj.CellPool(_pool().cell, "sdss_dr17", {"real": chw}, {"render": chw.copy()})
    images, names = vj.build_images([pool])
    # Same pixels in, same bytes out, whichever side of the key they sit on.
    assert images["real"] == images["render"]
    assert inspect_png_chunks(images["render"]) == ["IHDR", "IDAT", "IEND"]
    assert vj._png_size(images["real"]) == (256, 256)

    calls = []
    real_present = vj.present
    monkeypatch.setattr(
        vj, "present", lambda c, s, g=None: calls.append(s) or real_present(c, s, g)
    )
    vj.build_images([_pool()])
    assert calls == ["sdss_dr17"] * 9


@pytest.mark.invariant
def test_gz2_stretch_is_shared_and_hue_preserving():
    gz2 = vj.Gz2Stretch(q=3.5, alpha=0.06, band_scales_gri=(1.818, 1.176, 1.0), input_scale=20.0)
    chw = _galaxy(6)
    pool = vj.CellPool(_pool().cell, "sdss_dr17", {"real": chw}, {"render": chw.copy()}, gz2)
    images, _ = vj.build_images([pool])
    assert images["real"] == images["render"]
    assert inspect_png_chunks(images["real"]) == ["IHDR", "IDAT", "IEND"]
    # A grey source stays grey: the ratio between channels survives the stretch.
    flat = np.zeros((3, 64, 64), np.float32)
    flat[:, 24:40, 24:40] = np.array([1 / 1.818, 1 / 1.176, 1.0])[:, None, None]
    rgb = vj.gz2_rgb_u8(flat, gz2)[32, 32].astype(int)
    assert max(rgb) - min(rgb) <= 1 and rgb[0] > 0


@pytest.mark.unit
def test_request_carries_no_ids_and_labels_every_image():
    pool = _pool()
    images, _ = vj.build_images([pool])
    trial = vj.plan_trials(pool, n_trials=4, k=K, control_fraction=0.25, seed=0)[0]
    spec = vj.load_config().models["claude-opus-5-5"]
    params = vj.request_params(trial, images, "claude-opus-5-5", spec, 4000)
    content = params["messages"][0]["content"]
    assert [b["text"] for b in content[:-1:2]] == [f"Image {n}" for n in range(1, K + 1)]
    assert all(b["type"] == "image" for b in content[1:-1:2])
    flat = json.dumps(params)
    assert not [i for i in (*pool.reals, *pool.renders) if i in flat]
    texts = " ".join(b["text"] for b in content if b["type"] == "text")
    assert "real" not in texts and "render" not in texts
    assert not {"temperature", "thinking", "tool_choice"} & set(params)
    assert params["output_config"]["effort"] == "high"
    assert params["system"][0]["cache_control"] == {"type": "ephemeral"}


# --------------------------------------------------------------------------- scoring


@pytest.mark.unit
def test_wilson_interval_matches_reference_values():
    lo, hi = vj.wilson_ci(5, 10)
    assert lo == pytest.approx(0.2366, abs=1e-4) and hi == pytest.approx(0.7634, abs=1e-4)
    assert vj.wilson_ci(0, 0) == (0.0, 1.0)
    assert vj.wilson_ci(10, 10)[1] == pytest.approx(1.0)


def _record(kind, pick, position, outcome="ok", tell="arms too smooth"):
    return {
        "model": "m",
        "cell_id": "c",
        "kind": kind,
        "pick": pick,
        "render_position": position,
        "outcome": outcome,
        "tell": tell,
        "confidence": 0.5,
        "cost_usd": 0.01,
    }


@pytest.mark.unit
def test_score_detection_chance_and_exclusions():
    rows = [_record("render", 2, 2)] * 6 + [_record("render", 1, 3)] * 2
    rows += [_record("render", None, 1, outcome="refusal")] * 3
    rows += [_record("control", p, None) for p in (1, 1, 2, 3, 4)]
    s = vj.score(rows, K)["m|c"]
    assert s["render_trials"] == 8 and s["hits"] == 6  # refusals stay out of the denominator
    assert s["detection_rate"] == 0.75 and s["fooled_rate"] == 0.25 and s["chance"] == 0.25
    assert s["detection_wilson95"] == vj.wilson_ci(6, 8)
    assert s["p_above_chance"] < 0.01
    assert s["outcomes"] == {"ok": 13, "refusal": 3}
    assert s["control_pick_counts"] == [2, 1, 1, 1]
    assert s["control_position_chi2"]["low_n"] is True
    assert s["top_tells_correct"]["texts"][0] == ("arms too smooth", 6)


@pytest.mark.unit
def test_planted_position_bias_is_detected_and_uniform_is_not():
    assert vj.position_chi_square([100, 0, 0, 0])["p"] < 1e-6
    assert vj.position_chi_square([25, 25, 25, 25])["p"] == pytest.approx(1.0)


# --------------------------------------------------------------------------- responses


def _message(stop="end_turn", text=None, model="claude-opus-5-5", category=None):
    content = [SimpleNamespace(type="thinking", thinking="")]
    if text is not None:
        content.append(SimpleNamespace(type="text", text=text))
    return SimpleNamespace(
        stop_reason=stop,
        model=model,
        content=content,
        stop_details=SimpleNamespace(category=category, explanation="declined")
        if category
        else None,
        usage=SimpleNamespace(
            input_tokens=1000,
            output_tokens=500,
            cache_creation_input_tokens=0,
            cache_read_input_tokens=0,
            iterations=None,
        ),
    )


@pytest.mark.unit
def test_refusal_truncation_and_invalid_verdicts_are_recorded_not_read():
    refused = vj.parse_response(_message("refusal", category="general_harms"), K)
    assert refused["outcome"] == "refusal" and refused["refusal_category"] == "general_harms"
    assert vj.parse_response(_message("max_tokens"), K)["outcome"] == "truncated"
    bad = json.dumps({"pick": 9, "tell": "x", "confidence": 0.5, "notes": ""})
    assert vj.parse_response(_message(text=bad), K)["outcome"] == "invalid"
    good = json.dumps({"pick": 3, "tell": "Image 3 core", "confidence": 0.8, "notes": ""})
    parsed = vj.parse_response(_message(text=good), K)
    assert parsed["outcome"] == "ok" and parsed["pick"] == 3 and parsed["confidence"] == 0.8


@pytest.mark.unit
def test_cost_from_usage_includes_cache_and_batch_discount():
    spec = vj.load_config().models["claude-opus-5-5"]
    usage = {
        "input_tokens": 1_000_000,
        "output_tokens": 100_000,
        "cache_creation_input_tokens": 1_000_000,
        "cache_read_input_tokens": 1_000_000,
    }
    assert vj.cost_usd(usage, spec, batch=False) == pytest.approx(4 + 2 + 5 + 0.2)
    assert vj.cost_usd(usage, spec, batch=True) == pytest.approx((4 + 2 + 5 + 0.2) / 2)


# --------------------------------------------------------------------------- fake client


class FakeClient:
    """Records every call; answers by picking position `answer`."""

    def __init__(self, answer=1, refuse_model=None):
        self.calls = []
        self.answer = answer
        self.refuse_model = refuse_model
        self.messages = SimpleNamespace(
            create=self._create(beta=False),
            count_tokens=self._count,
            batches=SimpleNamespace(
                create=self._batch_create,
                retrieve=self._batch_retrieve,
                results=self._batch_results,
            ),
        )
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create(beta=True)))
        self._batch: list[dict] = []

    def _reply(self, model):
        if model == self.refuse_model:
            return _message("refusal", model=model, category="general_harms")
        verdict = {"pick": self.answer, "tell": "smooth arms", "confidence": 0.7, "notes": ""}
        return _message(text=json.dumps(verdict), model=model)

    def _create(self, *, beta):
        def create(**kw):
            self.calls.append(("beta" if beta else "plain", kw))
            return self._reply(kw["model"])

        return create

    def _count(self, **kw):
        self.calls.append(("count", kw))
        return SimpleNamespace(input_tokens=1200)

    def _batch_create(self, requests):
        self.calls.append(("batch", requests))
        self._batch = requests
        return SimpleNamespace(id="b1", processing_status="in_progress")

    def _batch_retrieve(self, batch_id):
        return SimpleNamespace(id=batch_id, processing_status="ended")

    def _batch_results(self, batch_id):
        for req in reversed(self._batch):  # out of order: results must be keyed by custom_id
            yield SimpleNamespace(
                custom_id=req["custom_id"],
                result=SimpleNamespace(
                    type="succeeded", message=self._reply(req["params"]["model"])
                ),
            )


def _trials_and_images():
    pool = _pool()
    images, _ = vj.build_images([pool])
    return vj.plan_trials(pool, n_trials=8, k=K, control_fraction=0.25, seed=2), images


@pytest.mark.unit
def test_sync_uses_server_fallback_except_on_haiku():
    cfg = vj.load_config()
    trials, images = _trials_and_images()
    client = FakeClient()
    for model in ("claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5"):
        vj.run_sync(client, trials[:1], images, cfg, model, 4000, vj.Budget(None), 1)
    (kind_o, opus), (kind_s, sonnet), (kind_h, haiku) = client.calls
    assert kind_o == kind_s == "beta" and kind_h == "plain"
    assert opus["fallbacks"] == sonnet["fallbacks"] == "default"
    assert opus["betas"] == [vj.FALLBACK_BETA] and "fallbacks" not in haiku
    assert [c["output_config"]["effort"] for c in (opus, sonnet, haiku)] == [
        "high",
        "high",
        "medium",
    ]


@pytest.mark.unit
def test_sync_records_refusals_and_respects_the_budget():
    cfg = vj.load_config()
    trials, images = _trials_and_images()
    refused = vj.run_sync(
        FakeClient(refuse_model="claude-haiku-5-5"),
        trials,
        images,
        cfg,
        "claude-haiku-5-5",
        4000,
        vj.Budget(None),
        2,
    )
    assert {r["outcome"] for r in refused} == {"refusal"}
    # Opus worst case at 4000 output tokens is $0.09: a $0.1 cap admits one call, then
    # its $0.014 spend plus the next worst case is over.
    budget = vj.Budget(cap=0.1)
    got = vj.run_sync(FakeClient(), trials, images, cfg, "claude-opus-5-5", 4000, budget, 1)
    sent = [r for r in got if r["outcome"] != "not_sent_budget"]
    assert (
        0 < len(sent) < len(trials)
        and budget.spent <= 0.1
        and budget.stopped == len(trials) - len(sent)
    )


@pytest.mark.unit
def test_batch_results_are_keyed_by_custom_id_and_halved():
    cfg = vj.load_config()
    trials, images = _trials_and_images()
    client = FakeClient(answer=2)
    got = vj.run_batch(client, trials, images, cfg, "claude-opus-5-5", 4000, sleep=lambda s: None)
    assert [r["trial_id"] for r in got] == [t.trial_id for t in trials]
    requests = client.calls[0][1]
    assert all("fallbacks" not in r["params"] and "betas" not in r["params"] for r in requests)
    assert got[0]["cost_usd"] == pytest.approx(
        vj.cost_usd(got[0]["usage"], cfg.models["claude-opus-5-5"], batch=False) / 2
    )


@pytest.mark.unit
def test_cost_gate_needs_yes_above_threshold_and_batch_worst_case_under_cap(capsys):
    cfg = vj.load_config()
    trials, images = _trials_and_images()
    est = vj.estimate_cost(
        FakeClient(), trials, images, cfg, ["claude-opus-5-5"], 16000, batch=False
    )
    # 8 trials x (1200 in at $4/M + 2000 out at $20/M)
    assert est["claude-opus-5-5"]["expected_usd"] == pytest.approx(8 * (1200 * 4 + 2000 * 20) / 1e6)
    with pytest.raises(SystemExit, match="--yes"):
        vj.cost_gate(est, 0.1, False, None, batch=False)
    vj.cost_gate(est, 0.1, True, None, batch=False)
    with pytest.raises(SystemExit, match="worst case"):
        vj.cost_gate(est, 10.0, True, 1.0, batch=True)
    assert "Estimated cost" in capsys.readouterr().out


@pytest.mark.unit
def test_config_rejects_unknown_keys_and_unknown_scales(tmp_path):
    with pytest.raises(ValueError, match="extra"):
        vj.JudgeConfig.model_validate(_config_dict(surprise=1))
    bad = _config_dict()
    bad["axes"]["scales"] = ["S1", "S9"]
    with pytest.raises(ValueError, match="S9"):
        vj.JudgeConfig.model_validate(bad)


# --------------------------------------------------------------------------- end to end


@pytest.mark.integration
def test_run_end_to_end_with_fake_client(tmp_path, monkeypatch):
    bench = tmp_path / "bench"
    bench.mkdir()
    manifest = _bench(bench)
    batch_dir = bench / "batch"
    batch_dir.mkdir()
    jobs, rows = [], []
    for i in range(3):
        _galaxy(200 + i).clip(0).tofile(batch_dir / f"r{i}.f32")
        jobs.append(
            {
                "id": f"9{i}",
                "bandIds": ["sdss.g", "sdss.r", "sdss.i"],
                "linearWidth": 256,
                "linearHeight": 256,
                "linearOutPath": f"r{i}.f32",
            }
        )
        rows.append({"object_id": f"9{i}", "modelMag_r": 15.0, "psfWidth_r": 1.3})
    (batch_dir / "spec.json").write_text(json.dumps({"jobs": jobs}))
    (batch_dir / "cat.json").write_text(json.dumps({"entries": rows}))
    cfg = _config_dict(
        cells=[
            {
                "scale": "S2",
                "morphology": "spiral",
                "scene": "isolated",
                "instrument": "sdss",
                "render": {
                    "spec": "batch/spec.json",
                    "pixel_scale_arcsec": 0.396,
                    "flux": "catalogue-r",
                    "catalogue": "batch/cat.json",
                    "psf_fwhm_r_key": "psfWidth_r",
                },
                "reference": {"bench_categories": ["spirals"]},
            }
        ]
    )
    config = tmp_path / "judge.yaml"
    config.write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr(vj, "BENCH_DIR", bench)
    monkeypatch.setattr(vj, "MANIFEST_PATH", manifest)
    args = argparse.Namespace(
        config=config,
        mode="sync",
        model=["claude-haiku-5-5", "claude-opus-5-5"],
        effort=None,
        cells=None,
        trials=8,
        control_fraction=0.25,
        max_tokens=2000,
        concurrency=2,
        max_cost=1.0,
        yes=False,
        out=tmp_path / "runs",
    )
    client = FakeClient(answer=1)
    run_dir = vj.run(args, client_factory=lambda: client)
    lines = [json.loads(x) for x in (run_dir / "trials.jsonl").read_text().splitlines()]
    assert len(lines) == 16 and {r["model"] for r in lines} == {
        "claude-haiku-5-5",
        "claude-opus-5-5",
    }
    # Both models saw byte-identical trials.
    sent = [c[1]["messages"] for c in client.calls if c[0] in ("beta", "plain")]
    assert sorted(map(json.dumps, sent[:8])) == sorted(map(json.dumps, sent[8:]))
    summary = json.loads((run_dir / "summary.json").read_text())
    assert set(summary["cells"]) == {
        "claude-haiku-5-5|S2-spiral-isolated-sdss",
        "claude-opus-5-5|S2-spiral-isolated-sdss",
    }
    plan = json.loads((run_dir / "plan.json").read_text())
    assert all("sdss_spirals_h" not in i for t in plan["trials"] for i in t["image_ids"])
    assert all(len(p.stem) == 16 for p in (run_dir / "images").iterdir())
