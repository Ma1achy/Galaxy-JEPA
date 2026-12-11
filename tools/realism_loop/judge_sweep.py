#!/usr/bin/env python3
"""Which Claude tier is the best visual realism judge per dollar? Measured on planted faults.

    judge_sweep.py plan                         # trials, answer key; no network
    judge_sweep.py run --upto 10                # pilot: the first 10 trials on every tier
    judge_sweep.py estimate                     # size the full run under the cap
    judge_sweep.py run --upto 120 --max-tokens 8000
    judge_sweep.py report                       # summary.json + table.md, table printed

A trial is the visual judge's odd-one-out grid (visual_judge.py: same system prompt, schema,
presentation and request params) with k = 4 images: one planted image from the fault calibration
set (calibration_faults/v1) and three DEV reals from the pool fault_inject.py drew its bases from.
The planted image is a fault on a real base, the unmodified base (``clean``: the false-positive
control, chance 1/4) or the base with a matched star injected (``star_injected``: the floor
``star_oversharp`` must beat). Faults on render bases are left out by default: there the render
itself is a tell, so the fault is not what is being detected. The planted base's own object_id
never appears among its comparison reals; HOLDOUT ids never appear anywhere.

Every tier sees identical trials, so tiers are compared on paired outcomes. Spend is tracked from
response usage at batch (half) prices and the cap covers the whole sweep: a batch cannot be
stopped once submitted, so each submission reserves its worst case (count_tokens input plus
max_tokens output per request) and is refused before the API call if spent + reserved + worst
would cross the cap. Batch ids are written to the ledger before polling, so an interrupted run
resumes without resubmitting.

Outputs (gitignored) go to datasets/splat_realism_bench/judge_sweep/v1/: plan.json, ledger.json,
results.jsonl, summary.json and table.md.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tools.realism_loop import fault_inject as fi  # noqa: E402
from tools.realism_loop import visual_judge as vj  # noqa: E402
from tools.realism_loop.reference_qa import drop_glitched  # noqa: E402

CAL_DIR = vj.BENCH_DIR / "calibration_faults" / "v1"
OUT_DIR = vj.BENCH_DIR / "judge_sweep" / "v1"
SURVEY_ID = "sdss_dr17"
K = 4  # one planted image among three comparison reals
CAP_USD = 6.00
# $ per MTok (in, out) at standard rates; the batch API halves both. Must match the config.
PRICES = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-opus-5-5": (4.0, 20.0),
}
TIERS = tuple(PRICES)
CELL_ID = "calibration_faults_v1"
Kind = Literal["fault", "clean_control", "star_control"]
CONTROL_KINDS = {("clean", "none"): "clean_control", ("star_injected", "control"): "star_control"}
SEVERITY_ORDER = {"mild": 0, "moderate": 1, "gross": 2, "none": 3, "control": 4}
CONF_THRESHOLDS = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8)
MIN_POLICY_DETECT = 0.05
ALPHA = 0.05


class CapExceeded(RuntimeError):
    """A submission would cross the spend cap. Raised before the API call."""


# --------------------------------------------------------------------------- trials


@dataclass(frozen=True)
class SweepTrial:
    trial_id: str
    kind: Kind
    fault: str
    severity: str
    item_id: str
    base_object_id: str
    image_ids: tuple[str, ...]  # display order; position n is "Image n+1"
    planted_position: int  # 1-based

    @property
    def stratum(self) -> str:
        return f"{self.fault}/{self.severity}"

    def as_vj(self) -> vj.Trial:
        """The visual judge's trial, so prompt and params are its own, byte for byte."""
        return vj.Trial(self.trial_id, CELL_ID, "render", self.image_ids, self.planted_position)


def load_items(cal_dir: Path = CAL_DIR, include_render_bases: bool = False) -> list[dict]:
    items = json.loads((cal_dir / "manifest.json").read_text())["items"]
    return [it for it in items if include_render_bases or it["base_kind"] == "real"]


def comparison_pool(
    manifest_path: Path = vj.MANIFEST_PATH,
) -> tuple[dict[str, np.ndarray], dict[str, str], frozenset[str], dict]:
    """DEV SDSS galaxies from fault_inject's base pool, minus frame-edge and glitched stamps.

    Returns arrays by uid, object_id by uid, the HOLDOUT id set and what was dropped.
    """
    dev, holdout = fi.load_dev_entries(manifest_path)
    entries = [
        e
        for e in dev
        if e["survey"] == fi.SURVEY_ID
        and e["category"] in fi.REAL_CATEGORIES
        and str(e["uid"]) not in holdout
        and str(e["object_id"]) not in holdout
    ]
    vj.assert_no_holdout([e["object_id"] for e in entries], holdout, "Comparison pool")
    arrays = {e["uid"]: fi.load_real_base(e, manifest_path.parent).chw for e in entries}
    arrays, padded = vj.drop_padded(arrays)
    arrays, glitched = drop_glitched(arrays)
    object_ids = {e["uid"]: str(e["object_id"]) for e in entries if e["uid"] in arrays}
    return arrays, object_ids, holdout, {"padded": padded, "glitched": sorted(glitched)}


def plan_trials(
    items: Sequence[dict],
    pool_object_ids: dict[str, str],
    holdout: frozenset[str],
    *,
    seed: int,
    n_max: int | None = None,
    clean_weight: int = 2,
) -> list[SweepTrial]:
    """Seeded, stratified plan whose every prefix is roughly balanced.

    Rounds visit every fault x severity stratum once (clean controls ``clean_weight`` times) in
    a seeded order, each visit taking that stratum's next unused item, so a pilot is just the
    first trials of the full run. Comparison reals and the planted position are drawn per trial
    from a seed keyed on the trial index, independent of the stratum.
    """
    strata: dict[tuple[str, str], list[dict]] = {}
    for it in items:
        base_obj = str(it["base_meta"].get("object_id", ""))
        vj.assert_no_holdout(
            [x for x in (base_obj, it["base_meta"].get("uid")) if x], holdout, f"Item {it['id']}"
        )
        strata.setdefault((it["fault_type"], it["severity"]), []).append(it)
    rng = np.random.default_rng(vj._stable_seed(seed, "sweep-strata"))
    keys = sorted(strata, key=lambda k: (k[0], SEVERITY_ORDER.get(k[1], 9)))
    for key in keys:
        strata[key] = [strata[key][i] for i in rng.permutation(len(strata[key]))]
    order = [keys[i] for i in rng.permutation(len(keys))]
    order += [k for k in order if k == ("clean", "none")] * (clean_weight - 1)
    pool_uids = sorted(pool_object_ids)
    cursors = Counter[tuple[str, str]]()
    trials: list[SweepTrial] = []
    while n_max is None or len(trials) < n_max:
        took = False
        for key in order:
            if cursors[key] >= len(strata[key]) or (n_max is not None and len(trials) >= n_max):
                continue
            it = strata[key][cursors[key]]
            cursors[key] += 1
            took = True
            t = len(trials)
            trng = np.random.default_rng(vj._stable_seed(seed, "sweep-trial", t))
            base_obj = str(it["base_meta"]["object_id"])
            chosen: list[str] = []
            seen_obj = {base_obj}
            for i in trng.permutation(len(pool_uids)):
                uid = pool_uids[i]
                if pool_object_ids[uid] not in seen_obj:
                    chosen.append(f"real:{uid}")
                    seen_obj.add(pool_object_ids[uid])
                if len(chosen) == K - 1:
                    break
            if len(chosen) < K - 1:
                raise ValueError(f"Pool of {len(pool_uids)} cannot fill a {K}-image grid")
            position = int(trng.integers(1, K + 1))
            chosen.insert(position - 1, f"item:{it['id']}")
            trials.append(
                SweepTrial(
                    trial_id=f"t{t:04d}",
                    kind=CONTROL_KINDS.get(key, "fault"),  # type: ignore[arg-type]
                    fault=key[0],
                    severity=key[1],
                    item_id=it["id"],
                    base_object_id=base_obj,
                    image_ids=tuple(chosen),
                    planted_position=position,
                )
            )
        if not took:
            break
    return trials


def screen_bases(items: Sequence[dict], cal_dir: Path) -> tuple[list[dict], dict]:
    """Drop items whose real base the comparison pool would itself refuse (frame-edge padding,
    single-band glitch): the comparisons never carry those artefacts, so a planted image that
    did would be told apart by them rather than by its fault."""
    clean = {
        it["base_id"]: np.load(cal_dir / it["array_path"])
        for it in items
        if it["fault_type"] == "clean" and it["base_kind"] == "real"
    }
    kept, padded = vj.drop_padded(clean)
    _, glitched = drop_glitched(kept)
    bad = {**dict.fromkeys(padded, "frame-edge padding"), **dict.fromkeys(glitched, "glitch")}
    return [it for it in items if it["base_id"] not in bad], bad


def check_trials(trials: Sequence[SweepTrial], pool_object_ids: dict[str, str]) -> None:
    """The leak rules, asserted on the finished plan rather than trusted from its builder."""
    for t in trials:
        reals = [i.removeprefix("real:") for i in t.image_ids if i.startswith("real:")]
        objs = [pool_object_ids[u] for u in reals]
        if len(reals) != K - 1 or len(set(objs)) != K - 1:
            raise AssertionError(f"{t.trial_id}: comparison reals {reals} are not {K - 1} objects")
        if t.base_object_id in objs:
            raise AssertionError(f"{t.trial_id}: the planted base appears among its comparisons")
        if t.image_ids[t.planted_position - 1] != f"item:{t.item_id}":
            raise AssertionError(f"{t.trial_id}: answer key does not point at the planted image")


def build_images(
    trials: Sequence[SweepTrial], cal_dir: Path, pool_arrays: dict[str, np.ndarray]
) -> dict[str, bytes]:
    """PNGs through vj.present (survey_cutout_to_rgb_u8, sdss_dr17) for planted and real alike."""
    images: dict[str, bytes] = {}
    for t in trials:
        for image_id in t.image_ids:
            if image_id in images:
                continue
            if image_id.startswith("item:"):
                chw = np.load(cal_dir / "arrays" / f"{image_id.removeprefix('item:')}.npy")
            else:
                chw = pool_arrays[image_id.removeprefix("real:")]
            images[image_id] = vj.present(np.asarray(chw, dtype=np.float32), SURVEY_ID)
    return images


# --------------------------------------------------------------------------- spend ledger


def check_prices(cfg: vj.JudgeConfig) -> None:
    for model, (p_in, p_out) in PRICES.items():
        spec = cfg.models[model]
        if (spec.usd_per_mtok_in, spec.usd_per_mtok_out) != (p_in, p_out):
            raise ValueError(
                f"{model}: config prices ${spec.usd_per_mtok_in}/${spec.usd_per_mtok_out} "
                f"differ from the sweep's ${p_in}/${p_out} per MTok"
            )


def worst_case_usd(n: int, input_tokens: int, max_tokens: int, spec: vj.ModelSpec) -> float:
    """Every request billed its full input uncached plus max_tokens output, at batch prices."""
    usage = {
        "input_tokens": input_tokens,
        "output_tokens": max_tokens,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 0,
    }
    return n * vj.cost_usd(usage, spec, batch=True)


@dataclass
class Ledger:
    path: Path
    cap: float
    batches: list[dict]

    @classmethod
    def load(cls, path: Path, cap: float) -> Ledger:
        if path.exists():
            raw = json.loads(path.read_text())
            if raw["cap"] != cap:
                raise ValueError(f"Ledger cap ${raw['cap']} differs from ${cap}")
            return cls(path, cap, raw["batches"])
        return cls(path, cap, [])

    def save(self) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"cap": self.cap, "batches": self.batches}, indent=1))
        tmp.replace(self.path)

    @property
    def spent(self) -> float:
        return sum(b["spent_usd"] for b in self.batches if b["collected"])

    @property
    def reserved(self) -> float:
        return sum(b["reserved_usd"] for b in self.batches if not b["collected"])

    def claimed(self, model: str) -> set[str]:
        return {t for b in self.batches if b["model"] == model for t in b["trial_ids"]}


def _custom_id(model: str, trial_id: str) -> str:
    return f"{model.removeprefix('claude-')}-{trial_id}"


def submit(
    client: Any,
    ledger: Ledger,
    trials: Sequence[SweepTrial],
    images: dict[str, bytes],
    cfg: vj.JudgeConfig,
    model: str,
    max_tokens: int,
    input_tokens: int,
) -> str:
    """One batch for one tier. Refused before the API call if it could cross the cap."""
    spec = cfg.models[model]
    worst = worst_case_usd(len(trials), input_tokens, max_tokens, spec)
    if ledger.spent + ledger.reserved + worst > ledger.cap:
        raise CapExceeded(
            f"REFUSED: {model} batch of {len(trials)} could cost ${worst:.3f}; spent "
            f"${ledger.spent:.3f} + reserved ${ledger.reserved:.3f} + that > cap ${ledger.cap:.2f}"
        )
    requests = [
        {
            "custom_id": _custom_id(model, t.trial_id),
            "params": vj.request_params(t.as_vj(), images, model, spec, max_tokens),
        }
        for t in trials
    ]
    batch = client.messages.batches.create(requests=requests)
    batch_id = vj._get(batch, "id")
    ledger.batches.append(
        {
            "batch_id": batch_id,
            "model": model,
            "trial_ids": [t.trial_id for t in trials],
            "max_tokens": max_tokens,
            "input_tokens_est": input_tokens,
            "reserved_usd": worst,
            "collected": False,
            "spent_usd": 0.0,
            "submitted_at": time.time(),
        }
    )
    ledger.save()
    print(f"  submitted {batch_id} {model}: {len(trials)} requests, reserved ${worst:.3f}")
    return batch_id


def collect(
    client: Any,
    ledger: Ledger,
    entry: dict,
    cfg: vj.JudgeConfig,
    results_path: Path,
    poll_s: float = 20.0,
    sleep: Callable[[float], None] = time.sleep,
) -> list[dict]:
    """Wait for one batch, parse it with the visual judge's parser and book its cost."""
    spec = cfg.models[entry["model"]]
    batch = client.messages.batches.retrieve(entry["batch_id"])
    while vj._get(batch, "processing_status") != "ended":
        sleep(poll_s)
        batch = client.messages.batches.retrieve(entry["batch_id"])
    by_cid = {_custom_id(entry["model"], t): t for t in entry["trial_ids"]}
    got: dict[str, dict] = {}
    for item in client.messages.batches.results(entry["batch_id"]):
        result = vj._get(item, "result")
        kind = vj._get(result, "type")
        if kind == "succeeded":
            message = vj._get(result, "message")
            record = vj.parse_response(message, K)
            record["usage"] = vj.usage_dict(vj._get(message, "usage"))
            record["cost_usd"] = vj.cost_usd(record["usage"], spec, batch=True)
        else:
            record = {"outcome": f"batch_{kind}", "error": str(vj._get(result, "error"))[:500]}
        got[vj._get(item, "custom_id")] = record
    records = [
        {
            "model": entry["model"],
            "trial_id": tid,
            "batch_id": entry["batch_id"],
            "max_tokens": entry["max_tokens"],
            **got.get(cid, {"outcome": "batch_missing"}),
        }
        for cid, tid in by_cid.items()
    ]
    with results_path.open("a") as fh:
        for r in records:
            fh.write(json.dumps(r, default=str) + "\n")
    entry["collected"] = True
    entry["spent_usd"] = sum(r.get("cost_usd", 0.0) for r in records)
    ledger.save()
    outcomes = Counter(r["outcome"] for r in records)
    print(
        f"  collected {entry['batch_id']} {entry['model']}: {dict(outcomes)} "
        f"${entry['spent_usd']:.4f} (total spent ${ledger.spent:.4f})"
    )
    return records


def count_input_tokens(
    client: Any, trial: SweepTrial, images: dict[str, bytes], cfg: vj.JudgeConfig, model: str
) -> int:
    """count_tokens (free) on one trial; images are all 256^2, so one trial stands for all.
    Padded by 10% + 64 so the reservation is an upper bound."""
    params = vj.request_params(trial.as_vj(), images, model, cfg.models[model], 1024)
    counted = client.messages.count_tokens(
        model=model,
        system=params["system"],
        messages=params["messages"],
        output_config=params["output_config"],
    )
    return int(int(vj._get(counted, "input_tokens")) * 1.1) + 64


def run_sweep(
    client: Any,
    out_dir: Path,
    trials: Sequence[SweepTrial],
    images: dict[str, bytes],
    cfg: vj.JudgeConfig,
    *,
    upto: int,
    max_tokens: int,
    chunk: int,
    cap: float = CAP_USD,
    models: Sequence[str] = TIERS,
    poll_s: float = 20.0,
    sleep: Callable[[float], None] = time.sleep,
) -> Ledger:
    """Bring every tier up to the first ``upto`` trials in paired rounds.

    Each round gives every tier the same n trials, n the largest (<= chunk) whose summed worst
    case fits under the cap; if not even one trial per tier fits, stop loudly.
    """
    ledger = Ledger.load(out_dir / "ledger.json", cap)
    results_path = out_dir / "results.jsonl"
    for entry in [b for b in ledger.batches if not b["collected"]]:
        print(f"  resuming {entry['batch_id']} ({entry['model']})")
        collect(client, ledger, entry, cfg, results_path, poll_s, sleep)
    by_id = {t.trial_id: t for t in trials}
    target = [t.trial_id for t in trials[:upto]]
    tokens = {m: count_input_tokens(client, trials[0], images, cfg, m) for m in models}
    while True:
        pending = {m: [t for t in target if t not in ledger.claimed(m)] for m in models}
        if not any(pending.values()):
            break
        n = min(chunk, max(len(p) for p in pending.values()))
        remaining = cap - ledger.spent - ledger.reserved

        def worst(n: int, pending: dict = pending) -> float:
            return sum(
                worst_case_usd(min(n, len(pending[m])), tokens[m], max_tokens, cfg.models[m])
                for m in models
            )

        while n > 0 and worst(n) > remaining:
            n -= 1
        if n == 0:
            raise CapExceeded(
                f"REFUSED: not even one more paired trial fits; spent ${ledger.spent:.3f}, "
                f"cap ${cap:.2f}, one trial on every tier could cost ${worst(1):.3f}. "
                f"Pending: { {m: len(p) for m, p in pending.items()} }"
            )
        print(f"Round: {n} trials per tier, worst case ${worst(n):.3f} of ${remaining:.3f} left")
        submitted = []
        for m in models:
            if batch_trials := [by_id[t] for t in pending[m][:n]]:
                submit(client, ledger, batch_trials, images, cfg, m, max_tokens, tokens[m])
                submitted.append(ledger.batches[-1])
        for entry in submitted:
            collect(client, ledger, entry, cfg, results_path, poll_s, sleep)
    return ledger


# --------------------------------------------------------------------------- scoring


def load_results(path: Path) -> dict[tuple[str, str], dict]:
    """Latest record per (model, trial)."""
    out: dict[tuple[str, str], dict] = {}
    if path.exists():
        for line in path.read_text().splitlines():
            r = json.loads(line)
            out[(r["model"], r["trial_id"])] = r
    return out


def _rate(hits: int, n: int) -> dict:
    lo, hi = vj.wilson_ci(hits, n)
    return {"hits": hits, "n": n, "rate": hits / n if n else None, "wilson95": [lo, hi]}


def _binom_p(hits: int, n: int, p: float, alternative: str) -> float | None:
    from scipy.stats import binomtest

    return float(binomtest(hits, n, p, alternative=alternative).pvalue) if n else None


def score(
    trials: Sequence[SweepTrial], results: dict[tuple[str, str], dict], models: Sequence[str]
) -> dict:
    """Detection by stratum and pooled, controls against chance, cost, paired tier comparisons,
    confidence-threshold operating points and simulated escalation policies."""
    from scipy.stats import binomtest

    by_id = {t.trial_id: t for t in trials}
    out: dict[str, Any] = {"chance": 1 / K, "tiers": {}, "paired": {}, "policies": []}
    ok: dict[str, dict[str, dict]] = {}
    for m in models:
        rows = {tid: r for (mm, tid), r in results.items() if mm == m and tid in by_id}
        ok[m] = {tid: r for tid, r in rows.items() if r["outcome"] == "ok"}
        hit = {tid: r["pick"] == by_id[tid].planted_position for tid, r in ok[m].items()}
        faults = [tid for tid in ok[m] if by_id[tid].kind == "fault"]

        def group(pred: Callable[[SweepTrial], bool], m_hit: dict = hit, m_ok: dict = ok[m]):
            tids = [tid for tid in m_ok if pred(by_id[tid])]
            return _rate(sum(m_hit[t] for t in tids), len(tids))

        strata = sorted(
            {by_id[t].stratum for t in ok[m]},
            key=lambda s: (s.split("/")[0], SEVERITY_ORDER.get(s.split("/")[1], 9)),
        )
        per_stratum = {s: group(lambda t, s=s: t.stratum == s) for s in strata}
        per_fault = {
            f: group(lambda t, f=f: t.kind == "fault" and t.fault == f)
            for f in sorted({by_id[t].fault for t in faults})
        }
        per_severity = {
            s: group(lambda t, s=s: t.kind == "fault" and t.severity == s)
            for s in ("mild", "moderate", "gross")
        }
        overall = group(lambda t: t.kind == "fault")
        controls = {}
        for kind in ("clean_control", "star_control"):
            tids = [t for t in ok[m] if by_id[t].kind == kind]
            g = _rate(sum(hit[t] for t in tids), len(tids))
            g["p_vs_chance_two_sided"] = _binom_p(g["hits"], g["n"], 1 / K, "two-sided")
            g["mean_confidence"] = (
                float(np.mean([ok[m][t]["confidence"] for t in tids])) if tids else None
            )
            controls[kind] = g
        overall["p_above_chance"] = _binom_p(overall["hits"], overall["n"], 1 / K, "greater")
        # Operating points: a flag is a pick at confidence >= c. On a fault trial it must also be
        # the planted image; on a clean control any flag is a false alarm (nothing to find).
        cleans = [t for t in ok[m] if by_id[t].kind == "clean_control"]
        thresholds = {}
        for c in CONF_THRESHOLDS:
            tp = sum(hit[t] and ok[m][t]["confidence"] >= c for t in faults)
            fp = sum(ok[m][t]["confidence"] >= c for t in cleans)
            thresholds[str(c)] = {"tpr": _rate(tp, len(faults)), "fpr": _rate(fp, len(cleans))}
        costs = [r.get("cost_usd", 0.0) for r in rows.values()]
        outs = [r["usage"]["output_tokens"] for r in rows.values() if r.get("usage")]
        n_sent = len(rows)
        total = float(sum(costs))
        lift = (overall["rate"] - 1 / K) if overall["rate"] is not None else None
        out["tiers"][m] = {
            "outcomes": dict(Counter(r["outcome"] for r in rows.values())),
            "per_stratum": per_stratum,
            "per_fault": per_fault,
            "per_severity": per_severity,
            "faults_overall": overall,
            "controls": controls,
            "thresholds": thresholds,
            "mean_confidence_fault_hit": float(
                np.mean([ok[m][t]["confidence"] for t in faults if hit[t]])
            )
            if any(hit[t] for t in faults)
            else None,
            "trials_sent": n_sent,
            "cost_usd": total,
            "cost_per_trial_usd": total / n_sent if n_sent else None,
            "output_tokens_mean": float(np.mean(outs)) if outs else None,
            "output_tokens_max": int(max(outs)) if outs else None,
            "pick_positions": vj.position_chi_square(
                [sum(r["pick"] == q for r in ok[m].values()) for q in range(1, K + 1)]
            ),
            "pick_counts": [sum(r["pick"] == q for r in ok[m].values()) for q in range(1, K + 1)],
            "detections_above_chance_per_usd": (lift * n_sent / total)
            if lift is not None and total > 0
            else None,
        }
    # Paired: same fault trials, both tiers ok. b = A right & B wrong, c = the reverse.
    for i, a in enumerate(models):
        for b in models[i + 1 :]:
            both = [t for t in ok[a] if t in ok[b] and by_id[t].kind == "fault"]
            ha = {t: ok[a][t]["pick"] == by_id[t].planted_position for t in both}
            hb = {t: ok[b][t]["pick"] == by_id[t].planted_position for t in both}
            nb = sum(ha[t] and not hb[t] for t in both)
            nc = sum(hb[t] and not ha[t] for t in both)
            p = float(binomtest(nb, nb + nc, 0.5).pvalue) if nb + nc else None
            out["paired"][f"{a}|{b}"] = {
                "n": len(both),
                "a_only": nb,
                "b_only": nc,
                "mcnemar_exact_p": p,
            }
    out["policies"] = simulate_policies(trials, ok, models)
    return out


def simulate_policies(
    trials: Sequence[SweepTrial], ok: dict[str, dict[str, dict]], models: Sequence[str]
) -> list[dict]:
    """Escalation cascades replayed on the paired trials.

    Stage 1 judges every grid; a grid escalates when stage 1's confidence >= the threshold, and
    the final stage re-judges it blind. Detection = the final stage picks the planted image on a
    fault trial; false alarm = a clean control escalated to and flagged (confidence >= the final
    threshold) by the final stage. Cost = stage-1 cost on every grid + later stages on escalated
    ones, each at that tier's observed mean cost per trial.
    """
    by_id = {t.trial_id: t for t in trials}
    mean_cost = {
        m: float(np.mean([r.get("cost_usd", 0.0) for r in ok[m].values()])) if ok[m] else 0.0
        for m in models
    }
    common = [t for t in by_id if all(t in ok[m] for m in models)]
    faults = [t for t in common if by_id[t].kind == "fault"]
    cleans = [t for t in common if by_id[t].kind == "clean_control"]
    if not faults:
        return []

    def hit(m: str, t: str) -> bool:
        return ok[m][t]["pick"] == by_id[t].planted_position

    policies = []
    for m in models:  # single tier, flag at any confidence
        policies.append(
            {
                "policy": m,
                "detect": sum(hit(m, t) for t in faults) / len(faults),
                "clean_false_alarm": 1.0 if cleans else None,
                "cost_per_grid": mean_cost[m],
            }
        )
    chains = [(models[i], models[j]) for i in range(len(models)) for j in range(i + 1, len(models))]
    for first, last in chains:
        for c in CONF_THRESHOLDS:
            for c_last in (0.0, 0.5):
                esc = [t for t in common if ok[first][t]["confidence"] >= c]
                esc_f = [t for t in faults if t in esc]
                det = sum(hit(last, t) and ok[last][t]["confidence"] >= c_last for t in esc_f)
                fa = sum(ok[last][t]["confidence"] >= c_last for t in cleans if t in esc)
                policies.append(
                    {
                        "policy": f"{first} >= {c} -> {last} (flag >= {c_last})",
                        "detect": det / len(faults),
                        "clean_false_alarm": fa / len(cleans) if cleans else None,
                        "escalated_fraction": len(esc) / len(common),
                        "cost_per_grid": mean_cost[first]
                        + mean_cost[last] * len(esc) / len(common),
                    }
                )
    return policies


# --------------------------------------------------------------------------- report


def recommend(summary: dict, models: Sequence[str]) -> list[str]:
    """The tiering call the numbers support, stated with the numbers.

    A tier earns its price only if paired trials show it beating a cheaper one (McNemar p <
    ALPHA); a cascade needs confidence that separates fault hits from clean controls. A cell
    counts as seen when its Wilson lower bound clears chance.
    """
    tiers = summary["tiers"]
    cost = {m: tiers[m]["cost_per_trial_usd"] or 0.0 for m in models}
    cheapest = min(models, key=lambda m: cost[m])
    out = []
    wins = [
        (pair, p)
        for pair, p in summary["paired"].items()
        if p["mcnemar_exact_p"] is not None and p["mcnemar_exact_p"] < ALPHA
    ]
    overall = ", ".join(
        f"{_short(m)} {_cell(tiers[m]['faults_overall'])} at ${cost[m]:.5f}/grid" for m in models
    )
    out.append(f"Detection on all faults vs chance {1 / K:.2f}: {overall}.")
    if not wins:
        ps = ", ".join(
            f"{_short(a)}-{_short(b)} p={p['mcnemar_exact_p']:.2g}"
            for (a, b), p in ((k.split("|"), v) for k, v in summary["paired"].items())
        )
        out.append(
            f"No tier beats another on paired fault trials ({ps}), so cost decides: use "
            f"{_short(cheapest)} as the single judge ("
            + ", ".join(
                f"{cost[m] / cost[cheapest]:.0f}x cheaper than {_short(m)}"
                for m in models
                if m != cheapest and cost[cheapest] > 0
            )
            + ")."
        )
    else:
        for pair, p in wins:
            a, b = pair.split("|")
            better = a if p["a_only"] > p["b_only"] else b
            out.append(
                f"{_short(better)} beats the other in {_short(a)}-{_short(b)} on paired trials "
                f"({p['a_only']} vs {p['b_only']}, p={p['mcnemar_exact_p']:.2g})."
            )
    gaps = {
        m: (tiers[m]["mean_confidence_fault_hit"] or 0.0)
        - (tiers[m]["controls"]["clean_control"]["mean_confidence"] or 0.0)
        for m in models
    }
    out.append(
        "Confidence gap, fault hits minus clean controls: "
        + ", ".join(f"{_short(m)} {g:+.2f}" for m, g in gaps.items())
        + (
            ". Too small to gate escalation on, so no screen/confirm/adjudicate cascade is "
            "supported by these data."
            if max(gaps.values()) < 0.1
            else "."
        )
    )
    for m in models:
        seen = [
            s
            for s, g in tiers[m]["per_stratum"].items()
            if g["n"] and g["wilson95"][0] > 1 / K and not s.startswith(("clean/", "star_inj"))
        ]
        out.append(f"{_short(m)} sees (Wilson lower bound > chance): {', '.join(seen) or 'none'}.")
    blind = [
        f
        for f in sorted({f for m in models for f in tiers[m]["per_fault"]})
        if all(tiers[m]["per_fault"][f]["wilson95"][0] <= 1 / K for m in models)
    ]
    out.append(f"No tier sees, pooled over severity: {', '.join(blind) or 'none'}.")
    return out


def _short(m: str) -> str:
    return m.removeprefix("claude-").removesuffix("-5-5")


def _cell(g: dict) -> str:
    if not g or not g["n"]:
        return "-"
    lo, hi = g["wilson95"]
    return f"{g['rate']:.2f} [{lo:.2f},{hi:.2f}] n={g['n']}"


def markdown(summary: dict, models: Sequence[str]) -> str:
    tiers = summary["tiers"]
    head = "| " + " | ".join(["stratum", *[_short(m) for m in models]]) + " |"
    sep = "|" + "---|" * (len(models) + 1)
    lines = [
        f"# Judge tier sweep (k={K}, chance {1 / K:.2f})",
        "",
        f"Spent ${summary['spent_usd']:.4f} of ${summary['cap_usd']:.2f} cap (batch prices). "
        f"Efforts: {summary['efforts']}. Max tokens per batch: {summary['max_tokens_used']}.",
        "",
        "## Detection by fault x severity (rate [Wilson 95%] n)",
        "",
        head,
        sep,
    ]
    strata = sorted(
        {s for m in models for s in tiers[m]["per_stratum"]},
        key=lambda s: (s.split("/")[0], SEVERITY_ORDER.get(s.split("/")[1], 9)),
    )
    for s in strata:
        lines.append(
            "| "
            + " | ".join([s, *[_cell(tiers[m]["per_stratum"].get(s, {})) for m in models]])
            + " |"
        )
    lines += ["", "## Pooled", "", head, sep]
    for label, getter in (
        *(
            (f"fault {f}", lambda t, f=f: t["per_fault"].get(f, {}))
            for f in sorted({f for m in models for f in tiers[m]["per_fault"]})
        ),
        *(
            (f"severity {s}", lambda t, s=s: t["per_severity"][s])
            for s in ("mild", "moderate", "gross")
        ),
        ("all faults", lambda t: t["faults_overall"]),
        ("clean control (planted slot)", lambda t: t["controls"]["clean_control"]),
        ("star_injected control", lambda t: t["controls"]["star_control"]),
    ):
        lines.append("| " + " | ".join([label, *[_cell(getter(tiers[m])) for m in models]]) + " |")

    def row(label: str, fn: Callable[[dict], str]) -> str:
        return "| " + " | ".join([label, *[fn(tiers[m]) for m in models]]) + " |"

    def fmt(x: float | None, spec: str = ".3f") -> str:
        return "-" if x is None else format(x, spec)

    lines += [
        "",
        "## Controls, confidence and cost",
        "",
        head.replace("stratum", "metric"),
        sep,
        row(
            "clean ctrl p vs chance",
            lambda t: fmt(t["controls"]["clean_control"]["p_vs_chance_two_sided"]),
        ),
        row(
            "mean conf, clean ctrl",
            lambda t: fmt(t["controls"]["clean_control"]["mean_confidence"], ".2f"),
        ),
        row("mean conf, fault hits", lambda t: fmt(t["mean_confidence_fault_hit"], ".2f")),
        row("all faults p > chance", lambda t: fmt(t["faults_overall"]["p_above_chance"], ".2g")),
        row("outcomes", lambda t: ", ".join(f"{k} {v}" for k, v in sorted(t["outcomes"].items()))),
        row("trials sent", lambda t: str(t["trials_sent"])),
        row(
            "pick counts 1-4 (chi2 p)",
            lambda t: f"{t['pick_counts']} ({fmt(t['pick_positions']['p'], '.2g')})",
        ),
        row("cost USD", lambda t: fmt(t["cost_usd"], ".4f")),
        row("cost per trial USD", lambda t: fmt(t["cost_per_trial_usd"], ".5f")),
        row(
            "output tokens mean/max",
            lambda t: f"{fmt(t['output_tokens_mean'], '.0f')}/{t['output_tokens_max']}",
        ),
        row(
            "detections above chance per $",
            lambda t: fmt(t["detections_above_chance_per_usd"], ".1f"),
        ),
    ]
    lines += ["", "## Confidence operating points (TPR on faults / any-flag rate on clean)", ""]
    lines += [head.replace("stratum", "conf >="), sep]
    for c in CONF_THRESHOLDS:
        lines.append(
            row(
                str(c),
                lambda t, c=c: (
                    f"{fmt(t['thresholds'][str(c)]['tpr']['rate'], '.2f')} / "
                    f"{fmt(t['thresholds'][str(c)]['fpr']['rate'], '.2f')}"
                ),
            )
        )
    lines += [
        "",
        "## Paired fault trials (McNemar exact)",
        "",
        "| pair | n | A only | B only | p |",
        "|---|---|---|---|---|",
    ]
    for pair, p in summary["paired"].items():
        a, b = pair.split("|")
        lines.append(
            f"| {_short(a)} vs {_short(b)} | {p['n']} | {p['a_only']} | {p['b_only']} | "
            f"{fmt(p['mcnemar_exact_p'], '.3g')} |"
        )
    pol = summary["policies"]
    if pol:
        # Below this a policy mostly declines to judge, which is trivially cheap and quiet.
        frontier = pareto([p for p in pol if p["detect"] >= MIN_POLICY_DETECT])
        lines += [
            "",
            "## Policies on the cost/detection frontier",
            "",
            "| policy | detect | clean false alarm | escalated | $ per grid |",
            "|---|---|---|---|---|",
        ]
        for p in frontier:
            lines.append(
                f"| {p['policy']} | {p['detect']:.2f} | {fmt(p['clean_false_alarm'], '.2f')} | "
                f"{fmt(p.get('escalated_fraction'), '.2f')} | {p['cost_per_grid']:.5f} |"
            )
    lines += ["", "## Recommendation", "", *(f"- {x}" for x in summary["recommendation"])]
    return "\n".join(lines) + "\n"


def pareto(policies: Sequence[dict]) -> list[dict]:
    """Policies no other policy beats on cost, detection and false alarm at once."""

    def fa(p: dict) -> float:
        return 1.0 if p["clean_false_alarm"] is None else p["clean_false_alarm"]

    keep = [
        p
        for p in policies
        if not any(
            q is not p
            and q["cost_per_grid"] <= p["cost_per_grid"]
            and q["detect"] >= p["detect"]
            and fa(q) <= fa(p)
            and (q["cost_per_grid"], -q["detect"], fa(q))
            != (p["cost_per_grid"], -p["detect"], fa(p))
            for q in policies
        )
    ]
    return sorted(keep, key=lambda p: p["cost_per_grid"])


# --------------------------------------------------------------------------- CLI


def _load_plan(out_dir: Path) -> tuple[list[SweepTrial], dict]:
    raw = json.loads((out_dir / "plan.json").read_text())
    trials = [SweepTrial(**{**t, "image_ids": tuple(t["image_ids"])}) for t in raw["trials"]]
    return trials, raw


def cmd_plan(args: argparse.Namespace) -> None:
    cfg = vj.load_config()
    check_prices(cfg)
    items = load_items(args.cal_dir, args.include_render_bases)
    items, excluded_bases = screen_bases(items, args.cal_dir)
    arrays, object_ids, holdout, dropped = comparison_pool()
    trials = plan_trials(items, object_ids, holdout, seed=cfg.seed, n_max=args.n_max)
    check_trials(trials, object_ids)
    args.out.mkdir(parents=True, exist_ok=True)
    plan_path = args.out / "plan.json"
    body = {
        "k": K,
        "seed": cfg.seed,
        "cal_dir": str(args.cal_dir),
        "include_render_bases": args.include_render_bases,
        "pool_size": len(arrays),
        "pool_dropped": dropped,
        "planted_bases_excluded": excluded_bases,
        "strata": dict(Counter(t.stratum for t in trials)),
        "trials": [asdict(t) for t in trials],
    }
    if plan_path.exists():
        old = json.loads(plan_path.read_text())
        if old["trials"] != json.loads(json.dumps(body["trials"])):
            raise SystemExit(f"{plan_path} exists with different trials; results would not pair")
    plan_path.write_text(json.dumps(body, indent=1))
    print(f"Plan: {len(trials)} trials in {len(body['strata'])} strata, pool {len(arrays)} reals")
    print(f"First 31 strata: {Counter(t.stratum for t in trials[:31])}")


def cmd_run(args: argparse.Namespace) -> None:
    cfg = vj.load_config()
    check_prices(cfg)
    trials, raw = _load_plan(args.out)
    sel = trials[: args.upto]
    arrays, object_ids, _, _ = comparison_pool()
    check_trials(sel, object_ids)
    images = build_images(sel, Path(raw["cal_dir"]), arrays)
    client = vj.make_client()
    try:
        ledger = run_sweep(
            client,
            args.out,
            sel,
            images,
            cfg,
            upto=args.upto,
            max_tokens=args.max_tokens or cfg.max_tokens,
            chunk=args.chunk,
            cap=args.cap,
            models=args.models,
        )
    except CapExceeded as exc:
        print(f"\n!!! {exc}\n", file=sys.stderr)
        raise SystemExit(2) from exc
    print(f"Spent ${ledger.spent:.4f} of ${args.cap:.2f}")


def cmd_estimate(args: argparse.Namespace) -> None:
    trials, _ = _load_plan(args.out)
    ledger = Ledger.load(args.out / "ledger.json", args.cap)
    results = load_results(args.out / "results.jsonl")
    per_trial, out_max = {}, {}
    for m in args.models:
        rows = [r for (mm, _), r in results.items() if mm == m]
        good = [r for r in rows if r["outcome"] == "ok"]
        if not rows or len(good) < 0.5 * len(rows):
            raise SystemExit(f"{m}: {len(good)}/{len(rows)} ok; fix the pilot before extrapolating")
        per_trial[m] = float(np.mean([r["cost_usd"] for r in rows]))
        out_max[m] = max(r["usage"]["output_tokens"] for r in good)
    paired = sum(per_trial.values())
    done = min(len({t for (mm, t) in results if mm == m}) for m in args.models)
    left = args.cap - ledger.spent - ledger.reserved
    n_more = int(left * (1 - args.margin) / paired) if paired else 0
    for m in args.models:
        print(f"  {m}: ${per_trial[m]:.5f}/trial, max output {out_max[m]} tokens")
    suggested = int(math.ceil(2 * max(out_max.values()) / 1000) * 1000)
    print(
        f"Paired trial ${paired:.4f}; spent ${ledger.spent:.4f}; {left:.3f} left. With "
        f"{args.margin:.0%} margin: {n_more} more -> --upto {min(done + n_more, len(trials))} "
        f"(plan has {len(trials)}). Suggested --max-tokens {suggested}"
    )


def cmd_report(args: argparse.Namespace) -> None:
    cfg = vj.load_config()
    trials, _ = _load_plan(args.out)
    ledger = Ledger.load(args.out / "ledger.json", args.cap)
    results = load_results(args.out / "results.jsonl")
    summary = score(trials, results, args.models)
    summary.update(
        spent_usd=ledger.spent,
        cap_usd=args.cap,
        efforts={_short(m): cfg.models[m].effort for m in args.models},
        max_tokens_used=sorted({b["max_tokens"] for b in ledger.batches}),
        batches=[{k: b[k] for k in ("batch_id", "model", "max_tokens")} for b in ledger.batches],
    )
    summary["recommendation"] = recommend(summary, args.models)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    md = markdown(summary, args.models)
    (args.out / "table.md").write_text(md)
    print(md)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    parser.add_argument("--cap", type=float, default=CAP_USD)
    parser.add_argument("--models", nargs="+", default=list(TIERS))
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--cal-dir", type=Path, default=CAL_DIR)
    p.add_argument("--include-render-bases", action="store_true")
    p.add_argument("--n-max", type=int, default=None)
    p.set_defaults(fn=cmd_plan)
    p = sub.add_parser("run")
    p.add_argument("--upto", type=int, required=True, help="bring every tier to the first N")
    p.add_argument("--max-tokens", type=int)
    p.add_argument("--chunk", type=int, default=40, help="max trials per tier per batch round")
    p.set_defaults(fn=cmd_run)
    p = sub.add_parser("estimate")
    p.add_argument("--margin", type=float, default=0.25)
    p.set_defaults(fn=cmd_estimate)
    sub.add_parser("report").set_defaults(fn=cmd_report)
    args = parser.parse_args(argv)
    if unknown := set(args.models) - set(TIERS):
        raise SystemExit(f"Unknown models {sorted(unknown)}")
    args.fn(args)


if __name__ == "__main__":
    main()
