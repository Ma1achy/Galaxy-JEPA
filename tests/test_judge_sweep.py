"""Judge tier sweep: trial leak rules, the spend cap, resume and scoring, against a fake batch
client (no network) and small synthetic arrays (no bench data)."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from tools.realism_loop import judge_sweep as js
from tools.realism_loop import visual_judge as vj

FAULTS = [("clean", "none"), ("colour_bluer", "mild"), ("psf_soft", "gross")]


def _galaxy(seed: int, size: int = 256) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:size, :size] - size / 2
    blob = np.exp(-(xx**2 + yy**2) / (2 * (8 + seed % 5) ** 2))
    return np.stack([blob * a + rng.normal(0, 0.02, blob.shape) for a in (0.5, 1.0, 1.4)]).astype(
        np.float32
    )


def _items(tmp_path, n_bases: int = 4) -> list[dict]:
    (tmp_path / "arrays").mkdir(exist_ok=True)
    items = []
    for b in range(n_bases):
        for f, s in FAULTS:
            iid = f"{f}_{s}_{b}"
            np.save(tmp_path / "arrays" / f"{iid}.npy", _galaxy(50 + b))
            items.append(
                {
                    "id": iid,
                    "base_id": f"real:sdss_spirals_{b}",
                    "base_kind": "real",
                    "base_meta": {"uid": f"sdss_spirals_{b}", "object_id": str(1000 + b)},
                    "fault_type": f,
                    "severity": s,
                    "array_path": f"arrays/{iid}.npy",
                }
            )
    return items


def _pool_ids(n: int = 6) -> dict[str, str]:
    # Bases 0..3 are also in the pool, as they are in the real DEV pool.
    return {f"sdss_spirals_{i}": str(1000 + i) for i in range(n)}


def _setup(tmp_path, n_max=None):
    items = _items(tmp_path)
    ids = _pool_ids()
    trials = js.plan_trials(items, ids, frozenset({"999"}), seed=3, n_max=n_max)
    arrays = {uid: _galaxy(i) for i, uid in enumerate(ids)}
    return trials, js.build_images(trials, tmp_path, arrays)


class FakeBatches:
    def __init__(self, answer):
        self.created: list[list[dict]] = []
        self.answer = answer

    def create(self, requests):
        self.created.append(requests)
        return SimpleNamespace(id=f"b{len(self.created)}", processing_status="in_progress")

    def retrieve(self, batch_id):
        return SimpleNamespace(id=batch_id, processing_status="ended")

    def results(self, batch_id):
        for req in self.created[int(batch_id[1:]) - 1]:
            text = json.dumps(
                {"pick": self.answer, "tell": "noise", "confidence": 0.6, "notes": ""}
            )
            usage = SimpleNamespace(input_tokens=1000, output_tokens=2000)
            message = SimpleNamespace(
                stop_reason="end_turn",
                model=req["params"]["model"],
                content=[SimpleNamespace(type="text", text=text)],
                usage=usage,
            )
            yield SimpleNamespace(
                custom_id=req["custom_id"],
                result=SimpleNamespace(type="succeeded", message=message),
            )


class FakeClient:
    def __init__(self, answer: int = 1):
        self.messages = SimpleNamespace(
            batches=FakeBatches(answer),
            count_tokens=lambda **kw: SimpleNamespace(input_tokens=1000),
        )


# --------------------------------------------------------------------------- trials


@pytest.mark.invariant
def test_planted_base_never_among_its_comparisons_and_answer_key_holds(tmp_path):
    trials, _ = _setup(tmp_path)
    js.check_trials(trials, _pool_ids())
    assert len(trials) == len(_items(tmp_path))
    for t in trials:
        reals = [i.removeprefix("real:") for i in t.image_ids if i.startswith("real:")]
        assert t.base_object_id not in {_pool_ids()[u] for u in reals}
        assert len(set(t.image_ids)) == js.K
        assert t.image_ids[t.planted_position - 1] == f"item:{t.item_id}"
    kinds = {t.stratum: t.kind for t in trials}
    assert kinds["clean/none"] == "clean_control" and kinds["psf_soft/gross"] == "fault"


@pytest.mark.invariant
def test_check_trials_catches_a_base_among_its_comparisons(tmp_path):
    t = _setup(tmp_path)[0][0]
    base_uid = f"real:sdss_spirals_{int(t.base_object_id) - 1000}"
    first_real = next(i for i in t.image_ids if i.startswith("real:"))
    ids = tuple(base_uid if i == first_real else i for i in t.image_ids)
    with pytest.raises(AssertionError, match="planted base"):
        js.check_trials([js.SweepTrial(**{**t.__dict__, "image_ids": ids})], _pool_ids())


@pytest.mark.invariant
def test_holdout_base_is_refused(tmp_path):
    with pytest.raises(ValueError, match="HOLDOUT"):
        js.plan_trials(_items(tmp_path), _pool_ids(), frozenset({"1002"}), seed=0)


@pytest.mark.unit
def test_every_prefix_is_stratified_and_plan_is_seeded(tmp_path):
    items = _items(tmp_path)
    a = js.plan_trials(items, _pool_ids(), frozenset(), seed=1)
    assert a == js.plan_trials(items, _pool_ids(), frozenset(), seed=1)
    # One round is every stratum once, plus the extra clean visit.
    assert sorted(t.stratum for t in a[:4]) == sorted(
        ["clean/none", "clean/none", "colour_bluer/mild", "psf_soft/gross"]
    )


@pytest.mark.invariant
def test_glitched_base_items_are_screened_out(tmp_path):
    items = _items(tmp_path)
    bad = _galaxy(7)
    bad[2, 100:140, 100:140] = 50.0  # a single-band block only the i band carries
    np.save(tmp_path / "arrays" / "clean_none_1.npy", bad)
    kept, excluded = js.screen_bases(items, tmp_path)
    assert "real:sdss_spirals_1" in excluded
    assert all(it["base_id"] != "real:sdss_spirals_1" for it in kept)


# --------------------------------------------------------------------------- spend and batches


@pytest.mark.unit
def test_prices_match_config():
    js.check_prices(vj.load_config())


@pytest.mark.unit
def test_tiers_get_identical_requests_apart_from_model(tmp_path):
    trials, images = _setup(tmp_path, n_max=4)
    client = FakeClient()
    js.run_sweep(
        client,
        tmp_path,
        trials,
        images,
        vj.load_config(),
        upto=4,
        max_tokens=4000,
        chunk=10,
        sleep=lambda s: None,
    )
    created = client.messages.batches.created
    assert len(created) == len(js.TIERS)
    stripped = [
        [json.dumps({**r["params"], "model": None, "output_config": None}) for r in reqs]
        for reqs in created
    ]
    assert stripped[0] == stripped[1] == stripped[2]
    assert [r["params"]["model"] for r in (reqs[0] for reqs in created)] == list(js.TIERS)


@pytest.mark.invariant
def test_cap_refuses_before_any_create(tmp_path):
    trials, images = _setup(tmp_path, n_max=4)
    client = FakeClient()
    ledger = js.Ledger(tmp_path / "ledger.json", 0.5, [])  # 4 x $0.16 worst
    with pytest.raises(js.CapExceeded, match="REFUSED"):
        js.submit(client, ledger, trials, images, vj.load_config(), "claude-opus-5-5", 16000, 1000)
    assert client.messages.batches.created == []
    # A sweep whose single paired trial cannot fit stops before calling create at all.
    with pytest.raises(js.CapExceeded, match="not even one"):
        js.run_sweep(
            client,
            tmp_path,
            trials,
            images,
            vj.load_config(),
            upto=4,
            max_tokens=16000,
            chunk=10,
            cap=0.1,
            sleep=lambda s: None,
        )
    assert client.messages.batches.created == []


@pytest.mark.unit
def test_rounds_shrink_to_fit_and_spend_stays_under_cap(tmp_path):
    trials, images = _setup(tmp_path)
    cfg = vj.load_config()
    client = FakeClient()
    # Worst case per paired trial at 4000 tokens ~ $0.067; the cap admits only a few per round.
    with pytest.raises(js.CapExceeded):
        js.run_sweep(
            client,
            tmp_path,
            trials,
            images,
            cfg,
            upto=len(trials),
            max_tokens=4000,
            chunk=50,
            cap=0.3,
            sleep=lambda s: None,
        )
    ledger = js.Ledger.load(tmp_path / "ledger.json", 0.3)
    assert 0 < ledger.spent <= 0.3
    assert all(b["reserved_usd"] >= b["spent_usd"] for b in ledger.batches)


@pytest.mark.unit
def test_batch_cost_is_half_price_and_resume_does_not_resubmit(tmp_path):
    trials, images = _setup(tmp_path, n_max=3)
    cfg = vj.load_config()
    client = FakeClient()
    ledger = js.run_sweep(
        client,
        tmp_path,
        trials,
        images,
        cfg,
        upto=3,
        max_tokens=4000,
        chunk=10,
        sleep=lambda s: None,
    )
    opus = cfg.models["claude-opus-5-5"]
    full = 1000 * 4.0 / 1e6 + 2000 * 20.0 / 1e6
    opus_batch = next(b for b in ledger.batches if b["model"] == "claude-opus-5-5")
    assert opus_batch["spent_usd"] == pytest.approx(3 * full / 2)
    assert opus.usd_per_mtok_in == 4.0
    n = len(client.messages.batches.created)
    js.run_sweep(
        client,
        tmp_path,
        trials,
        images,
        cfg,
        upto=3,
        max_tokens=4000,
        chunk=10,
        sleep=lambda s: None,
    )
    assert len(client.messages.batches.created) == n


@pytest.mark.unit
def test_uncollected_batch_is_collected_on_resume_not_resubmitted(tmp_path):
    trials, images = _setup(tmp_path, n_max=2)
    cfg = vj.load_config()
    client = FakeClient()
    ledger = js.Ledger(tmp_path / "ledger.json", js.CAP_USD, [])
    for m in js.TIERS:
        js.submit(client, ledger, trials, images, cfg, m, 4000, 1000)
    assert ledger.reserved > 0 and ledger.spent == 0  # as if the process died while polling
    js.run_sweep(
        client,
        tmp_path,
        trials,
        images,
        cfg,
        upto=2,
        max_tokens=4000,
        chunk=10,
        sleep=lambda s: None,
    )
    assert len(client.messages.batches.created) == len(js.TIERS)
    assert js.Ledger.load(tmp_path / "ledger.json", js.CAP_USD).reserved == 0


# --------------------------------------------------------------------------- scoring


def _record(model, t, pick, conf=0.6, cost=0.01):
    return {
        "model": model,
        "trial_id": t.trial_id,
        "outcome": "ok",
        "pick": pick,
        "confidence": conf,
        "cost_usd": cost,
        "usage": {"output_tokens": 100},
    }


@pytest.mark.unit
def test_score_counts_wilson_controls_and_pairs(tmp_path):
    trials, _ = _setup(tmp_path)
    models = ["claude-haiku-5-5", "claude-opus-5-5"]
    results = {}
    for t in trials:
        # Opus always right; Haiku always picks a slot that is not the planted one.
        wrong = 1 if t.planted_position != 1 else 2
        results[("claude-opus-5-5", t.trial_id)] = _record(
            "claude-opus-5-5", t, t.planted_position, 0.9
        )
        results[("claude-haiku-5-5", t.trial_id)] = _record("claude-haiku-5-5", t, wrong, 0.3)
    s = js.score(trials, results, models)
    n_faults = sum(t.kind == "fault" for t in trials)
    opus = s["tiers"]["claude-opus-5-5"]
    assert opus["faults_overall"]["hits"] == n_faults
    assert opus["faults_overall"]["wilson95"] == list(vj.wilson_ci(n_faults, n_faults))
    assert s["tiers"]["claude-haiku-5-5"]["faults_overall"]["hits"] == 0
    assert opus["controls"]["clean_control"]["rate"] == 1.0
    assert opus["per_severity"]["mild"]["n"] == sum(t.severity == "mild" for t in trials)
    pair = s["paired"]["claude-haiku-5-5|claude-opus-5-5"]
    assert (pair["a_only"], pair["b_only"], pair["n"]) == (0, n_faults, n_faults)
    # Haiku at conf 0.3 never escalates at 0.4, so that cascade detects nothing.
    pol = {p["policy"]: p for p in s["policies"]}
    assert pol["claude-haiku-5-5 >= 0.4 -> claude-opus-5-5 (flag >= 0.0)"]["detect"] == 0.0
    assert pol["claude-haiku-5-5 >= 0.3 -> claude-opus-5-5 (flag >= 0.0)"]["detect"] == 1.0
    rec = js.recommend(s, models)
    assert any("opus beats" in line for line in rec)
    md = js.markdown(
        {
            **s,
            "spent_usd": 0.1,
            "cap_usd": 6.0,
            "efforts": {},
            "max_tokens_used": [4000],
            "recommendation": rec,
        },
        models,
    )
    assert "| all faults |" in md and "## Recommendation" in md


@pytest.mark.invariant
def test_comparison_pool_is_dev_galaxies_only_and_never_opens_holdout(tmp_path):
    entries = []
    for i, (split, cat) in enumerate(
        [("DEV", "spirals")] * 3 + [("DEV", "bright_stars"), ("HOLDOUT", "spirals")]
    ):
        uid = f"sdss_{cat}_{i}"
        if split == "DEV":  # HOLDOUT files do not exist: opening one would raise
            np.save(tmp_path / f"{uid}.npy", _galaxy(i))
        entries.append(
            {
                "uid": uid,
                "object_id": str(1237000000000000000 + i),
                "category": cat,
                "survey": "sdss_dr17",
                "split": split,
                "pixel_scale_arcsec": 0.396,
                "petroRad_r": 10.0,
                "modelMag_r": 16.0,
                "specz": 0.05,
                "npy_path": f"{uid}.npy",
            }
        )
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"entries": entries}))
    arrays, object_ids, holdout, _ = js.comparison_pool(manifest)
    assert sorted(arrays) == [f"sdss_spirals_{i}" for i in range(3)]
    assert str(1237000000000000004) in holdout
    assert not set(object_ids.values()) & holdout
