#!/usr/bin/env python3
"""Calibrate the high-resolution critic on planted faults, and ask whether resolution alone helps.

    critic_calibration.py plan                     # items, references, answer key; no network
    critic_calibration.py critic --models claude-sonnet-5-5 --upto 6       # pilot
    critic_calibration.py estimate                 # per-critique cost by tier, from the pilot
    critic_calibration.py critic --models claude-haiku-5-5 claude-sonnet-5-5 --upto 140
    critic_calibration.py blind-x4 --models claude-haiku-5-5 claude-sonnet-5-5 --per-stratum 6
    critic_calibration.py examples --render        # re-render 3 S2 spirals (GPU lock, 60 frames)
    critic_calibration.py examples --models claude-sonnet-5-5 claude-opus-5-5
    critic_calibration.py report                   # summary.json + table.md

Items are judge_sweep/v1 trials (calibration_faults/v1, real bases only, HOLDOUT refused, render
bases left out) that already have an ok blind verdict on every tier, so every critique pairs with
three blind verdicts on the same planted image. Faults are taken per stratum in the sweep plan's
seeded order; clean and star_injected controls are taken in larger numbers because they are what
recall is compared against. References are DEV reals from the sweep's screened comparison pool,
matched on GZ2 category, then size (petroRad_r) and brightness (modelMag_r); a base's own object
never appears among its references.

A planted fault counts as found when the issue list holds its category (critic.FAULT_CATEGORIES,
strict: the direction must match). The comparator is the rate at which the same category is
reported on clean controls (star_oversharp: on star_injected controls), so a critic that lists
everything gains nothing.

`blind-x4` re-runs sweep trials through the blind judge's own request (visual_judge.request_params,
same prompt, schema, effort) with only the pixels changed: each 256 px stamp nearest-neighbour
upsampled to 1024 px. It pairs with the sweep's 256 px verdicts on the same trials (McNemar).

One ledger with a hard cap (configs/visual_judge.yaml critic.calibration_cap_usd) covers the
critic, blind-x4 and the S2 example critiques. Outputs (gitignored) go to
datasets/splat_realism_bench/critic/calibration_v1/.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tools.realism_loop import critic as cr  # noqa: E402
from tools.realism_loop import judge_sweep as js  # noqa: E402
from tools.realism_loop import visual_judge as vj  # noqa: E402

OUT_DIR = cr.CRITIC_DIR / "calibration_v1"
SWEEP_DIR = js.OUT_DIR
SWEEP_TIERS = js.TIERS
#: GZ2 bench category -> rubric morphology, so the critic is told what kind of galaxy to expect.
CATEGORY_MORPHOLOGY = {
    "spirals": "spiral_grand_design",
    "barred": "barred",
    "flocculent": "flocculent",
    "ellipticals": "elliptical",
    "edge_on": "edge_on",
    "irregulars": "irregular",
    "mergers": "merger",
}
#: The strata blind-x4 re-runs: every fault no tier saw at 256 px, mild noise texture (blatant
#: to a person, at chance for the judge), and clean controls.
BLIND_X4_STRATA_FAULTS = (
    "colour_bluer",
    "colour_redder",
    "psf_soft",
    "splat_blobs",
    "star_oversharp",
    "stars_missing",
)
BLIND_X4_EXTRA = ("noise_texture/mild", "clean/none")
STAMP_NOTE = (
    "SDSS DR17 gri survey stamp, 0.396 arcsec/px, 256 x 256 px (101 arcsec), displayed with the "
    "survey's Lupton asinh stretch; the whole frame at 4x and crops at 12x nearest-neighbour, so "
    "each square block is one detector pixel."
)
REF_NOTE = (
    "real SDSS DR17 galaxy, same pixel scale, size and stretch as the render stamp; whole frame "
    "at 3x, crop at 12x nearest-neighbour."
)
BLIND_X4_PLANNED = frozenset(
    {f"{f}/{s}" for f in BLIND_X4_STRATA_FAULTS for s in ("mild", "moderate", "gross")}
    | set(BLIND_X4_EXTRA)
)


# --------------------------------------------------------------------------- items


@dataclass(frozen=True)
class CalItem:
    trial_id: str  # the judge sweep trial, for pairing with its blind verdicts
    kind: str  # fault | clean_control | star_control
    fault: str
    severity: str
    item_id: str
    base_object_id: str
    category: str  # the base's GZ2 bench category
    references: tuple[str, ...]  # pool uids

    @property
    def stratum(self) -> str:
        return f"{self.fault}/{self.severity}"


def sweep_ok_trials(
    trials: Sequence[js.SweepTrial], results: dict[tuple[str, str], dict]
) -> list[js.SweepTrial]:
    return [
        t
        for t in trials
        if all(results.get((m, t.trial_id), {}).get("outcome") == "ok" for m in SWEEP_TIERS)
    ]


def select_trials(
    trials: Sequence[js.SweepTrial],
    *,
    per_stratum: int,
    n_clean: int,
    n_star: int,
) -> list[js.SweepTrial]:
    """Quota per stratum in plan order, then interleaved so every prefix stays balanced: round r
    holds each stratum's r-th trial, so a pilot (--upto) is a smaller version of the full run."""
    quota = {"clean_control": n_clean, "star_control": n_star}
    by_stratum: dict[str, list[js.SweepTrial]] = {}
    for t in trials:
        cap = quota.get(t.kind, per_stratum)
        bucket = by_stratum.setdefault(t.stratum, [])
        if len(bucket) < cap:
            bucket.append(t)
    rounds = max((len(b) for b in by_stratum.values()), default=0)
    out = []
    for r in range(rounds):
        for s in sorted(by_stratum):
            if r < len(by_stratum[s]):
                out.append(by_stratum[s][r])
    return out


def subset(
    items: Sequence[CalItem], *, n_clean: int, n_star: int, fault_rounds: int
) -> list[CalItem]:
    """Controls first, then the first `fault_rounds` items of every fault stratum: a smaller tier
    still gets enough controls to compare recall against (a plan prefix would give it ~1 per
    round)."""
    seen: Counter[str] = Counter()
    out = []
    for it in items:
        cap = {"clean_control": n_clean, "star_control": n_star}.get(it.kind, fault_rounds)
        if seen[it.stratum] < cap:
            seen[it.stratum] += 1
            out.append(it)
    return out


def pool_meta(manifest_path: Path = vj.MANIFEST_PATH) -> dict[str, dict]:
    """uid -> category, object_id, petroRad_r, modelMag_r for DEV SDSS entries."""
    raw = json.loads(manifest_path.read_text())
    return {
        e["uid"]: {
            "category": e["category"],
            "object_id": str(e["object_id"]),
            "petroRad_r": e.get("petroRad_r"),
            "modelMag_r": e.get("modelMag_r"),
        }
        for e in raw["entries"]
        if e["split"] == "DEV" and e["survey"] == js.SURVEY_ID
    }


def match_references(
    base: dict, pool: dict[str, dict], n: int, exclude_objects: set[str]
) -> list[str]:
    """Same GZ2 category first, then nearest in log size and magnitude; never the base itself."""

    def distance(m: dict) -> float:
        d = 0.0
        if base.get("petroRad_r") and m.get("petroRad_r"):
            d += abs(math.log(m["petroRad_r"] / base["petroRad_r"])) / 0.3
        if base.get("modelMag_r") is not None and m.get("modelMag_r") is not None:
            d += abs(m["modelMag_r"] - base["modelMag_r"])
        return d

    candidates = [
        (m["category"] != base.get("category"), distance(m), uid)
        for uid, m in pool.items()
        if m["object_id"] not in exclude_objects
    ]
    return [uid for *_, uid in sorted(candidates)[:n]]


def build_items(
    trials: Sequence[js.SweepTrial],
    cal_items: dict[str, dict],
    pool: dict[str, dict],
    holdout: frozenset[str],
    n_refs: int,
) -> list[CalItem]:
    out = []
    for t in trials:
        meta = cal_items[t.item_id]["base_meta"]
        base_obj = str(meta["object_id"])
        vj.assert_no_holdout([base_obj, meta["uid"]], holdout, f"Item {t.item_id}")
        refs = match_references(meta, pool, n_refs, {base_obj} | set(holdout))
        out.append(
            CalItem(
                t.trial_id,
                t.kind,
                t.fault,
                t.severity,
                t.item_id,
                base_obj,
                str(meta.get("category", "")),
                tuple(refs),
            )
        )
    return out


def check_items(items: Sequence[CalItem], pool: dict[str, dict], holdout: frozenset[str]) -> None:
    """The leak rules, asserted on the finished plan rather than trusted from its builder."""
    for it in items:
        objs = [pool[u]["object_id"] for u in it.references]
        if it.base_object_id in objs:
            raise AssertionError(f"{it.trial_id}: the planted base is among its references")
        if hit := (set(objs) | set(it.references) | {it.base_object_id}) & holdout:
            raise AssertionError(f"{it.trial_id}: HOLDOUT ids {sorted(hit)}")
        if len(set(objs)) != len(objs):
            raise AssertionError(f"{it.trial_id}: duplicate references")


# --------------------------------------------------------------------------- requests


def critic_frames(
    chw: np.ndarray, refs: Sequence[np.ndarray], ccfg: vj.CriticConfig, rubrics: cr.Rubrics
) -> tuple[cr.Frame, list[cr.Frame]]:
    render = cr.Frame(
        "R",
        cr.stretch(chw),
        STAMP_NOTE,
        crops=rubrics.elements["survey_stamp"].crops,
        whole_px=ccfg.whole_px,
        crop_px=ccfg.crop_px,
    )
    references = [
        cr.Frame(
            "ABCD"[i],
            cr.stretch(ref),
            REF_NOTE,
            crops=("sky_edge",),
            whole_px=ccfg.reference_px,
            crop_px=ccfg.crop_px,
        )
        for i, ref in enumerate(refs)
    ]
    return render, references


def critic_request(
    item: CalItem,
    model: str,
    chw: np.ndarray,
    refs: Sequence[np.ndarray],
    ccfg: vj.CriticConfig,
    rubrics: cr.Rubrics,
    max_tokens: int,
) -> tuple[cr.Request, dict[str, Any]]:
    render, references = critic_frames(chw, refs, ccfg, rubrics)
    brief = cr.Brief("survey_stamp", "sdss", CATEGORY_MORPHOLOGY.get(item.category))
    content = cr.user_content(cr.brief_text(brief, rubrics), [render], references)
    params = cr.request_params(content, model, ccfg.effort[model], max_tokens)
    windows = {v.source: asdict(v.window) for v in render.views() if v.window is not None}
    return cr.Request(f"critic-{_short(model)}-{item.trial_id}", model, params), {
        "windows": windows,
        "missing_crops": list(dict.fromkeys(render.missing)),
    }


def blind_x4_request(
    trial: js.SweepTrial, images_x4: dict[str, bytes], model: str, cfg: vj.JudgeConfig, mt: int
) -> cr.Request:
    """The sweep's request, byte for byte apart from the pixels."""
    params = vj.request_params(trial.as_vj(), images_x4, model, cfg.models[model], mt)
    return cr.Request(f"{cr.BLIND_PREFIX}{_short(model)}-{trial.trial_id}", model, params)


def _short(model: str) -> str:
    return model.removeprefix("claude-").removesuffix("-5-5")


def load_item_array(item_id: str, cal_dir: Path = js.CAL_DIR) -> np.ndarray:
    return np.load(cal_dir / "arrays" / f"{item_id}.npy").astype(np.float32)


# --------------------------------------------------------------------------- scoring


def _rate(hits: int, n: int) -> dict:
    lo, hi = vj.wilson_ci(hits, n)
    return {"hits": hits, "n": n, "rate": hits / n if n else None, "wilson95": [lo, hi]}


def _fisher_greater(a: int, n1: int, b: int, n2: int) -> float | None:
    from scipy.stats import fisher_exact

    if not n1 or not n2:
        return None
    return float(fisher_exact([[a, n1 - a], [b, n2 - b]], alternative="greater")[1])


def control_for(fault: str) -> str:
    return "star_control" if fault == "star_oversharp" else "clean_control"


def score_critic(
    items: Sequence[CalItem], results: dict, models: Sequence[str], plan: dict
) -> dict:
    out: dict[str, Any] = {}
    for m in models:
        ok = {
            it.trial_id: r
            for it in items
            if (r := results.get((m, f"critic-{_short(m)}-{it.trial_id}"))) and r["outcome"] == "ok"
        }
        sent = [r for it in items if (r := results.get((m, f"critic-{_short(m)}-{it.trial_id}")))]
        if not sent:
            continue
        by_kind: dict[str, list[CalItem]] = {}
        for it in items:
            if it.trial_id in ok:
                by_kind.setdefault(it.kind, []).append(it)
        controls = {}
        for kind in ("clean_control", "star_control"):
            its = by_kind.get(kind, [])
            cats = [cr.categories_found(ok[i.trial_id]) for i in its]
            cats_mod = [cr.categories_found(ok[i.trial_id], "moderate") for i in its]
            mapped = set().union(*cr.FAULT_CATEGORIES.values())
            controls[kind] = {
                "n": len(its),
                "per_fault_category": {
                    f: _rate(sum(bool(c & cats_f) for c in cats), len(its))
                    for f, cats_f in cr.FAULT_CATEGORIES.items()
                },
                "any_mapped_category": _rate(sum(bool(c & mapped) for c in cats), len(its)),
                "any_issue_moderate_plus": _rate(sum(bool(c) for c in cats_mod), len(its)),
                "any_issue": _rate(sum(bool(c) for c in cats), len(its)),
                "mean_issues": float(np.mean([len(ok[i.trial_id]["issues"]) for i in its]))
                if its
                else None,
                "mean_score": float(np.mean([ok[i.trial_id]["overall_score"] for i in its]))
                if its
                else None,
            }
        per_stratum, per_fault = {}, {}
        faults = by_kind.get("fault", [])
        for key, group in (
            *(
                (s, [i for i in faults if i.stratum == s])
                for s in sorted({i.stratum for i in faults})
            ),
        ):
            per_stratum[key] = _recall(group, ok)
        for f in sorted({i.fault for i in faults}):
            group = [i for i in faults if i.fault == f]
            rec = _recall(group, ok)
            ctrl = controls[control_for(f)]
            base = ctrl["per_fault_category"][f]
            rec["control_rate"] = base
            rec["p_recall_gt_control"] = _fisher_greater(
                rec["strict"]["hits"], rec["strict"]["n"], base["hits"], base["n"]
            )
            per_fault[f] = rec
        stars = [i for i in faults if i.fault == "star_oversharp"]
        star_split = {}
        for inside in (True, False):
            grp = [i for i in stars if _star_crop_on_site(i, plan) is inside]
            star_split["star_crop_on_injected_star" if inside else "star_crop_elsewhere"] = _recall(
                grp, ok
            )["strict"]
        costs = [r.get("cost_usd", 0.0) for r in sent]
        outs = [r["usage"]["output_tokens"] for r in sent if r.get("usage")]
        fault_scores = [ok[i.trial_id]["overall_score"] for i in faults]
        out[m] = {
            "outcomes": dict(Counter(r["outcome"] for r in sent)),
            "per_stratum": per_stratum,
            "per_fault": per_fault,
            "all_faults": _recall(faults, ok),
            "controls": controls,
            "star_oversharp_by_crop": star_split,
            "mean_score_faults": float(np.mean(fault_scores)) if fault_scores else None,
            "cost_usd": float(sum(costs)),
            "cost_per_critique_usd": float(np.mean(costs)) if costs else None,
            "output_tokens_mean": float(np.mean(outs)) if outs else None,
            "output_tokens_max": int(max(outs)) if outs else None,
            "category_counts_on_faults": dict(
                Counter(c for i in faults for c in cr.categories_found(ok[i.trial_id]))
            ),
            **extra_analyses(faults, by_kind.get("clean_control", []), ok),
        }
    return out


def extra_analyses(
    faults: Sequence[CalItem], cleans: Sequence[CalItem], ok: dict[str, dict]
) -> dict:
    """Added after the first results were read (exploratory, not pre-registered): the base rate
    of every category on real stamps, the family-level control rate, which categories each fault
    was filed under, and whether the overall score separates faults from clean controls."""
    n_clean = len(cleans)
    base = Counter(c for i in cleans for c in cr.categories_found(ok[i.trial_id]))
    family_ctrl = {
        f: _rate(sum(bool(cr.categories_found(ok[i.trial_id]) & fam) for i in cleans), n_clean)
        for f, fam in cr.FAULT_FAMILIES.items()
    }
    confusion = {
        f: dict(
            Counter(
                c for i in faults if i.fault == f for c in cr.categories_found(ok[i.trial_id])
            ).most_common(4)
        )
        for f in sorted({i.fault for i in faults})
    }
    scores = {"clean": [ok[i.trial_id]["overall_score"] for i in cleans]}
    for sev in ("mild", "moderate", "gross"):
        scores[sev] = [ok[i.trial_id]["overall_score"] for i in faults if i.severity == sev]
    return {
        "clean_base_rates": {c: k / n_clean for c, k in base.most_common()} if n_clean else {},
        "family_control_rate": family_ctrl,
        "confusion_top4": confusion,
        "score_by_severity": {
            k: {"n": len(v), "mean": float(np.mean(v)) if v else None} for k, v in scores.items()
        },
        "score_auc_gross_vs_clean": _auc(scores["gross"], scores["clean"]),
    }


def _auc(pos: Sequence[float], neg: Sequence[float]) -> float | None:
    """P(a gross fault scores lower than a clean control), ties half: 0.5 = no separation."""
    if not pos or not neg:
        return None
    wins = sum((p < q) + 0.5 * (p == q) for p in pos for q in neg)
    return wins / (len(pos) * len(neg))


def _recall(group: Sequence[CalItem], ok: dict[str, dict]) -> dict:
    strict = sum(
        bool(cr.categories_found(ok[i.trial_id]) & cr.FAULT_CATEGORIES[i.fault]) for i in group
    )
    strict_mod = sum(
        bool(cr.categories_found(ok[i.trial_id], "moderate") & cr.FAULT_CATEGORIES[i.fault])
        for i in group
    )
    family = sum(
        bool(cr.categories_found(ok[i.trial_id]) & cr.FAULT_FAMILIES[i.fault]) for i in group
    )
    n = len(group)
    return {
        "strict": _rate(strict, n),
        "strict_moderate_plus": _rate(strict_mod, n),
        "family": _rate(family, n),
    }


def _star_crop_on_site(item: CalItem, plan: dict) -> bool | None:
    site = plan["star_sites"].get(item.item_id)
    crops = plan["crops"].get(item.trial_id, {})
    # Recorded under the strategy's name, which was brightest_star before it was frozen as
    # sharpest_star (same algorithm, same windows).
    win = crops.get("sharpest_star", crops.get("brightest_star"))
    if site is None:
        return None
    if win is None:
        return False
    return cr.Window(**win).contains(*site)


def score_blind_pairs(
    trials: Sequence[js.SweepTrial],
    sweep: dict[tuple[str, str], dict],
    x4: dict[tuple[str, str], dict],
    models: Sequence[str],
) -> dict:
    """Paired 256 px vs 1024 px blind verdicts on the same trials (McNemar exact)."""
    from scipy.stats import binomtest

    out: dict[str, Any] = {}
    for m in models:
        rows = []
        for t in trials:
            a = sweep.get((m, t.trial_id))
            b = x4.get((m, f"blindx4-{_short(m)}-{t.trial_id}"))
            if a and b and a["outcome"] == "ok" and b["outcome"] == "ok":
                rows.append((t, a["pick"] == t.planted_position, b["pick"] == t.planted_position))
        if not rows:
            continue
        groups: dict[str, list] = {}
        for t, h256, h1024 in rows:
            groups.setdefault(t.stratum, []).append((h256, h1024))
            if t.kind == "clean_control":
                groups.setdefault("all clean", []).append((h256, h1024))
            elif t.stratum in BLIND_X4_PLANNED:
                groups.setdefault(f"fault {t.fault}", []).append((h256, h1024))
                groups.setdefault("all faults (pre-planned)", []).append((h256, h1024))
            else:
                groups.setdefault("positive control (post hoc)", []).append((h256, h1024))
        res = {}
        for k, pairs in groups.items():
            n = len(pairs)
            a_only = sum(x and not y for x, y in pairs)
            b_only = sum(y and not x for x, y in pairs)
            res[k] = {
                "px256": _rate(sum(x for x, _ in pairs), n),
                "px1024": _rate(sum(y for _, y in pairs), n),
                "only_256": a_only,
                "only_1024": b_only,
                "mcnemar_p": float(binomtest(a_only, a_only + b_only, 0.5).pvalue)
                if a_only + b_only
                else None,
            }
        costs = [
            r.get("cost_usd", 0.0)
            for (mm, cid), r in x4.items()
            if mm == m and cid.startswith("blindx4-")
        ]
        out[m] = {"groups": res, "cost_usd": float(sum(costs)), "n_sent": len(costs)}
    return out


def blind_vs_critic(
    items: Sequence[CalItem], sweep: dict, results: dict, models: Sequence[str]
) -> dict:
    """On the same planted images: blind 256 px hit rate (chance 0.25) beside critic recall."""
    out: dict[str, Any] = {}
    for m in models:
        rows = {}
        for f in sorted({i.fault for i in items if i.kind == "fault"}):
            grp = [
                i
                for i in items
                if i.fault == f
                and (r := results.get((m, f"critic-{_short(m)}-{i.trial_id}")))
                and r["outcome"] == "ok"
            ]
            if not grp:
                continue
            blind = sum(sweep[(m, i.trial_id)]["pick"] == _planted(i, sweep) for i in grp)
            critic = sum(
                bool(
                    cr.categories_found(results[(m, f"critic-{_short(m)}-{i.trial_id}")])
                    & cr.FAULT_CATEGORIES[f]
                )
                for i in grp
            )
            rows[f] = {"blind_256": _rate(blind, len(grp)), "critic": _rate(critic, len(grp))}
        out[m] = rows
    return out


def _planted(item: CalItem, sweep: dict) -> int:
    return sweep["__planted__"][item.trial_id]


# --------------------------------------------------------------------------- examples (S2)

EXAMPLE_CELL = "S2-spiral-isolated-sdss"
EXAMPLE_SOURCE = vj.BENCH_DIR / "loop_batches" / "s2_spiral_field_on"
EXAMPLE_DIR = OUT_DIR / "examples"
SETTLE_FRAMES = 60  # the renderer's default 3 reads an unsettled LOD hierarchy and starfield


def render_examples(n: int = 3) -> Path:
    """Re-render the first n targets of the S2 field-on loop batch exactly as loop.render does
    (same jobs), but with 60 settle frames, plus a native Mode A display frame in the SDSS
    palette per target; calibrate and forward-model the readbacks as loop.render does."""
    from tools.realism_loop import loop
    from tools.realism_loop.forward_model import apply_mode_b_forward_model

    src = json.loads((EXAMPLE_SOURCE / "manifest.json").read_text())
    oids = [uid.rsplit("_", 1)[1] for uid in src["targets"][:n]]
    rows = loop.dev_catalogue(oids)
    camera_ref = json.loads(loop.CHECKPOINTS.read_text())["checkpoints"]["S2"]["views"][0]["camera"]
    out = EXAMPLE_DIR
    (out / "readbacks").mkdir(parents=True, exist_ok=True)
    jobs = []
    for oid in oids:
        job = loop.build_job(
            oid, rows[oid], camera_ref, loop.RECIPES["spiral"], out / "readbacks" / f"{oid}.f32"
        )
        job["settleFrames"] = SETTLE_FRAMES
        jobs.append(job)
        display = {
            k: v
            for k, v in job.items()
            if k not in ("linearOutPath", "linearWidth", "linearHeight")
        }
        display.update(
            id=f"{oid}_display",
            surveyPreset="sdss_opt",
            obs={**job["obs"], "viewSurveyMode": "mode_a"},
            pngOutPath=str(out / "display" / f"{oid}.png"),
        )
        jobs.append(display)
    spec = {"viewportWidth": loop.RENDER_PX, "viewportHeight": loop.RENDER_PX, "jobs": jobs}
    (out / "jobs.json").write_text(json.dumps(spec, indent=1) + "\n")
    with loop.GpuLock(owner="critic examples render"):
        subprocess.run(
            ["node", str(loop.BATCH_RENDER), str(out / "jobs.json"), str(out / "report.json")],
            cwd=REPO_ROOT,
            check=True,
        )
    report = json.loads((out / "report.json").read_text())
    if not report.get("ok") or report.get("count") != len(jobs):
        raise RuntimeError(f"Batch render report is not ok: {out / 'report.json'}")
    (out / "mode_b").mkdir(exist_ok=True)
    records = []
    for oid in oids:
        frame = np.fromfile(out / "readbacks" / f"{oid}.f32", dtype="<f4")
        frame = frame.reshape(3, loop.RENDER_PX, loop.RENDER_PX)
        frame, cal = loop.calibrate(frame, rows[oid])
        np.save(out / "readbacks" / f"{oid}_cal.npy", frame)
        mode_b = apply_mode_b_forward_model(
            frame,
            loop.RENDER_PX_ARCSEC,
            js.SURVEY_ID,
            rng=vj._stable_seed(0, "detector", oid),
            registry_bands=loop.per_target_registry(rows[oid]["psfWidth_r"]),
        )
        np.save(out / "mode_b" / f"{oid}.npy", mode_b.astype(np.float32))
        records.append({"object_id": oid, "catalogue": rows[oid], **cal})
    (out / "manifest.json").write_text(
        json.dumps(
            {
                "settle_frames": SETTLE_FRAMES,
                "renderer_source": report.get("rendererSource"),
                "source_batch": str(EXAMPLE_SOURCE),
                "targets": records,
            },
            indent=1,
        )
        + "\n"
    )
    print(f"Rendered {len(oids)} examples into {out}")
    return out


def example_request(
    oid: str,
    model: str,
    ccfg: vj.CriticConfig,
    rubrics: cr.Rubrics,
    refs: Sequence[tuple[str, np.ndarray, bool]],
) -> cr.Request:
    """Survey stamp (R), its native pre-PSF readback over the same sky (N) and the native Mode A
    display frame in the SDSS palette (D), through critic.render_frames. References are (uid,
    pixels, is_conditioning_galaxy): the real galaxy whose catalogue row conditioned the render
    is told as such; the rest are matched DEV spirals."""
    frames = cr.render_frames(
        np.load(EXAMPLE_DIR / "mode_b" / f"{oid}.npy"),
        ccfg,
        # The S2 galaxies are small: arm and sky-edge crops coincide with the nucleus crop, so
        # the emptiest sky patch is added to show the noise at pixel level.
        [*rubrics.elements["survey_stamp"].crops, "background"],
        native=np.load(EXAMPLE_DIR / "readbacks" / f"{oid}_cal.npy"),
        display=cr.decode_png((EXAMPLE_DIR / "display" / f"{oid}.png").read_bytes()),
    )
    ref_frames = cr.reference_stamp_frames(
        [
            (
                chw,
                "This is the real galaxy whose catalogue parameters conditioned the render."
                if own
                else "A matched DEV spiral.",
            )
            for _, chw, own in refs
        ],
        ccfg,
    )
    brief = cr.Brief("survey_stamp", "sdss", "spiral_grand_design")
    content = cr.user_content(cr.brief_text(brief, rubrics), frames, ref_frames)
    params = cr.request_params(content, model, ccfg.effort[model], ccfg.max_tokens)
    return cr.Request(f"example-{_short(model)}-{oid}", model, params)


# --------------------------------------------------------------------------- report


def _cell(g: dict | None) -> str:
    if not g or not g["n"]:
        return "-"
    lo, hi = g["wilson95"]
    return f"{g['rate']:.2f} [{lo:.2f},{hi:.2f}] n={g['n']}"


def markdown(summary: dict) -> str:
    crit, models = summary["critic"], list(summary["critic"])
    head = "| " + " | ".join(["measure", *[_short(m) for m in models]]) + " |"
    sep = "|" + "---|" * (len(models) + 1)
    lines = [
        "# High-resolution critic: planted-fault calibration",
        "",
        f"Spent ${summary['spent_usd']:.4f} of ${summary['cap_usd']:.2f} cap (batch prices). "
        "Hit = the issue list names the planted fault's category (strict, direction must match).",
        "",
        "## Recall by fault (strict [Wilson 95%] n) vs the same category on controls",
        "",
        "| fault | "
        + " | ".join(f"{_short(m)} recall | {_short(m)} control | {_short(m)} p" for m in models)
        + " |",
        "|" + "---|" * (1 + 3 * len(models)),
    ]
    faults = sorted({f for m in models for f in crit[m]["per_fault"]})
    for f in faults:
        cells = []
        for m in models:
            g = crit[m]["per_fault"].get(f)
            p = g.get("p_recall_gt_control") if g else None
            cells += [
                _cell(g["strict"]) if g else "-",
                _cell(g["control_rate"]) if g else "-",
                "-" if p is None else f"{p:.2g}",
            ]
        lines.append(f"| {f} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## Recall by fault x severity (strict)",
        "",
        head.replace("| measure |", "| stratum |"),
        sep,
    ]
    strata = sorted(
        {s for m in models for s in crit[m]["per_stratum"]},
        key=lambda s: (s.split("/")[0], js.SEVERITY_ORDER.get(s.split("/")[1], 9)),
    )
    for s in strata:
        lines.append(
            f"| {s} | "
            + " | ".join(_cell(crit[m]["per_stratum"].get(s, {}).get("strict")) for m in models)
            + " |"
        )
    lines += ["", "## Lenient (family) and moderate+ recall, pooled", "", head, sep]
    for label, key in (
        ("strict", "strict"),
        ("strict, moderate+", "strict_moderate_plus"),
        ("family", "family"),
    ):
        lines.append(
            f"| all faults, {label} | "
            + " | ".join(_cell(crit[m]["all_faults"][key]) for m in models)
            + " |"
        )
    lines += ["", "## Controls", "", head, sep]
    for kind in ("clean_control", "star_control"):
        for label, key in (
            ("any mapped fault category", "any_mapped_category"),
            ("any issue", "any_issue"),
            ("any moderate+ issue", "any_issue_moderate_plus"),
        ):
            lines.append(
                f"| {kind}: {label} | "
                + " | ".join(_cell(crit[m]["controls"][kind][key]) for m in models)
                + " |"
            )
        lines.append(
            f"| {kind}: mean issues / mean score | "
            + " | ".join(
                f"{_fmt(crit[m]['controls'][kind]['mean_issues'])} / "
                f"{_fmt(crit[m]['controls'][kind]['mean_score'])}"
                for m in models
            )
            + " |"
        )
    lines.append(
        "| faults: mean score | "
        + " | ".join(_fmt(crit[m]["mean_score_faults"]) for m in models)
        + " |"
    )
    lines += [
        "",
        "## star_oversharp recall split by whether the star crop hit the injected star",
        "",
        head,
        sep,
    ]
    for key in ("star_crop_on_injected_star", "star_crop_elsewhere"):
        lines.append(
            f"| {key} | "
            + " | ".join(_cell(crit[m]["star_oversharp_by_crop"][key]) for m in models)
            + " |"
        )
    lines += [
        "",
        "## Exploratory (added after first results): base rates, family controls, confusion, "
        "score separation",
        "",
        "Family recall vs the family's rate on clean controls:",
        "",
        head.replace("| measure |", "| fault |"),
        sep,
    ]
    for f in faults:
        lines.append(
            f"| {f} | "
            + " | ".join(
                f"{_cell(crit[m]['per_fault'].get(f, {}).get('family'))} vs "
                f"{_fmt(crit[m]['family_control_rate'][f]['rate'])}"
                for m in models
            )
            + " |"
        )
    lines += [
        "",
        "Overall score by severity (mean; AUC gross-vs-clean, 0.5 = none):",
        "",
        head,
        sep,
    ]
    for k in ("clean", "mild", "moderate", "gross"):
        lines.append(
            f"| {k} | "
            + " | ".join(
                f"{_fmt(crit[m]['score_by_severity'][k]['mean'])} "
                f"(n={crit[m]['score_by_severity'][k]['n']})"
                for m in models
            )
            + " |"
        )
    lines.append(
        "| AUC gross < clean | "
        + " | ".join(_fmt(crit[m]["score_auc_gross_vs_clean"]) for m in models)
        + " |"
    )
    for m in models:
        top = ", ".join(f"{c} {r:.2f}" for c, r in list(crit[m]["clean_base_rates"].items())[:10])
        lines += ["", f"{_short(m)} base rate of each category on clean real stamps: {top}"]
    lines += ["", "What each fault was filed under (top 4 categories, counts):", ""]
    for m in models:
        for f, cats in crit[m]["confusion_top4"].items():
            lines.append(f"- {_short(m)} {f}: {cats}")
    lines += ["", "## Cost", "", head, sep]
    lines.append("| outcomes | " + " | ".join(str(crit[m]["outcomes"]) for m in models) + " |")
    lines.append("| cost USD | " + " | ".join(f"{crit[m]['cost_usd']:.4f}" for m in models) + " |")
    lines.append(
        "| per critique USD | "
        + " | ".join(f"{crit[m]['cost_per_critique_usd']:.5f}" for m in models)
        + " |"
    )
    lines.append(
        "| output tokens mean/max | "
        + " | ".join(
            f"{_fmt(crit[m]['output_tokens_mean'], '.0f')}/{crit[m]['output_tokens_max']}"
            for m in models
        )
        + " |"
    )
    bvc = summary.get("blind_vs_critic", {})
    if bvc:
        lines += [
            "",
            "## Same planted images: blind odd-one-out at 256 px (chance 0.25) vs critic recall",
            "",
            "| fault | "
            + " | ".join(f"{_short(m)} blind | {_short(m)} critic" for m in bvc)
            + " |",
            "|" + "---|" * (1 + 2 * len(bvc)),
        ]
        for f in faults:
            lines.append(
                f"| {f} | "
                + " | ".join(
                    f"{_cell(bvc[m].get(f, {}).get('blind_256'))} | "
                    f"{_cell(bvc[m].get(f, {}).get('critic'))}"
                    for m in bvc
                )
                + " |"
            )
    bx = summary.get("blind_x4", {})
    if bx:
        lines += [
            "",
            "## Does resolution alone help the blind judge? Same trials, 256 px vs 1024 px (NN x4)",
            "",
            "| group | model | 256 px | 1024 px | only 256 | only 1024 | McNemar p |",
            "|---|---|---|---|---|---|---|",
        ]
        for m, body in bx.items():
            for g in sorted(body["groups"], key=lambda k: (not k.startswith(("all", "fault")), k)):
                r = body["groups"][g]
                lines.append(
                    f"| {g} | {_short(m)} | {_cell(r['px256'])} | {_cell(r['px1024'])} | "
                    f"{r['only_256']} | {r['only_1024']} | {_fmt(r['mcnemar_p'], '.3g')} |"
                )
            lines.append(
                f"| cost | {_short(m)} | ${body['cost_usd']:.4f} for {body['n_sent']} grids "
                "| | | | |"
            )
    ex = summary.get("examples", {})
    if ex:
        lines += ["", "## Example critiques of current S2 spiral renders (60 settle frames)", ""]
        for key, rec in ex.items():
            lines += [f"### {key}", "", cr.format_critique(rec), ""]
    return "\n".join(lines) + "\n"


def _fmt(x: float | None, spec: str = ".2f") -> str:
    return "-" if x is None else format(x, spec)


# --------------------------------------------------------------------------- CLI


def _load_sweep() -> tuple[list[js.SweepTrial], dict[tuple[str, str], dict]]:
    trials, _ = js._load_plan(SWEEP_DIR)
    return trials, js.load_results(SWEEP_DIR / "results.jsonl")


def _load_plan(out: Path) -> tuple[list[CalItem], dict]:
    raw = json.loads((out / "plan.json").read_text())
    items = [CalItem(**{**i, "references": tuple(i["references"])}) for i in raw["items"]]
    return items, raw


def cmd_plan(args: argparse.Namespace) -> None:
    ccfg = cr.critic_config()
    trials, sweep = _load_sweep()
    ok = sweep_ok_trials(trials, sweep)
    chosen = select_trials(
        ok, per_stratum=args.per_stratum, n_clean=args.n_clean, n_star=args.n_star
    )
    cal_items = {
        it["id"]: it for it in json.loads((js.CAL_DIR / "manifest.json").read_text())["items"]
    }
    arrays, object_ids, holdout, _ = js.comparison_pool()
    meta = pool_meta()
    pool = {uid: meta[uid] for uid in arrays}
    items = build_items(chosen, cal_items, pool, holdout, ccfg.n_references)
    check_items(items, pool, holdout)
    star_sites = {
        it.item_id: cal_items[it.item_id]["parameters"]["site_yx"]
        for it in items
        if "site_yx" in cal_items[it.item_id].get("parameters", {})
    }
    args.out.mkdir(parents=True, exist_ok=True)
    body = {
        "sweep_plan": str(SWEEP_DIR / "plan.json"),
        "per_stratum": args.per_stratum,
        "n_clean": args.n_clean,
        "n_star": args.n_star,
        "fault_categories": {k: sorted(v) for k, v in cr.FAULT_CATEGORIES.items()},
        "strata": dict(Counter(i.stratum for i in items)),
        "items": [asdict(i) for i in items],
        "star_sites": star_sites,
        "crops": {},
    }
    path = args.out / "plan.json"
    if path.exists():
        old = json.loads(path.read_text())
        if old["items"] != json.loads(json.dumps(body["items"])):
            raise SystemExit(f"{path} exists with different items; results would not pair")
        body["crops"] = old.get("crops", {})
    path.write_text(json.dumps(body, indent=1))
    print(f"Plan: {len(items)} items; {body['strata']}")


def _client_and_ledger(out: Path, cap: float) -> tuple[Any, js.Ledger]:
    return vj.make_client(), js.Ledger.load(out / "ledger.json", cap)


def cmd_critic(args: argparse.Namespace) -> None:
    cfg = vj.load_config()
    ccfg = cr.critic_config(cfg)
    rubrics = cr.load_rubrics(cfg=ccfg)
    items, raw = _load_plan(args.out)
    sel = (
        subset(items, n_clean=args.n_clean, n_star=args.n_star, fault_rounds=args.fault_rounds)
        if args.fault_rounds is not None
        else items[: args.upto]
    )
    print(f"Critic on {len(sel)} items: {dict(Counter(i.kind for i in sel))}")
    arrays, _, holdout, _ = js.comparison_pool()
    pool = {uid: m for uid, m in pool_meta().items() if uid in arrays}
    check_items(sel, pool, holdout)
    requests = []
    for model in args.models:
        for it in sel:
            req, info = critic_request(
                it,
                model,
                load_item_array(it.item_id),
                [arrays[u] for u in it.references],
                ccfg,
                rubrics,
                args.max_tokens or ccfg.max_tokens,
            )
            requests.append(req)
            raw["crops"][it.trial_id] = info["windows"]
    (args.out / "plan.json").write_text(json.dumps(raw, indent=1))
    _run(requests, cfg, args, ccfg.calibration_cap_usd)


def cmd_blind_x4(args: argparse.Namespace) -> None:
    cfg = vj.load_config()
    ccfg = cr.critic_config(cfg)
    trials, sweep = _load_sweep()
    ok = sweep_ok_trials(trials, sweep)
    wanted = set(BLIND_X4_PLANNED)
    if args.strata:
        # Post hoc: the positive control (strata the judge sees at 256 px), added after the
        # pre-planned strata came back at or below chance, to show the x4 arm can detect at all.
        wanted = set(args.strata)
    n = args.per_stratum or len(ok)  # 0: every eligible trial
    chosen = select_trials(
        [t for t in ok if t.stratum in wanted], per_stratum=n, n_clean=n, n_star=0
    )
    arrays, object_ids, _, _ = js.comparison_pool()
    js.check_trials(chosen, object_ids)
    images = js.build_images(chosen, js.CAL_DIR, arrays)
    images_x4 = {k: cr.png_bytes(cr.fit(cr.decode_png(v), 1024)) for k, v in images.items()}
    requests = [
        blind_x4_request(t, images_x4, m, cfg, args.max_tokens or 3000)
        for m in args.models
        for t in chosen
    ]
    # The union over invocations (tiers may run different sizes); scoring pairs per tier anyway.
    path = args.out / "blind_x4_trials.json"
    before = set(json.loads(path.read_text())) if path.exists() else set()
    path.write_text(json.dumps(sorted(before | {t.trial_id for t in chosen})))
    print(f"blind-x4: {len(chosen)} trials x {len(args.models)} tiers")
    _run(requests, cfg, args, ccfg.calibration_cap_usd)


def cmd_examples(args: argparse.Namespace) -> None:
    if args.render:
        render_examples(args.n)
        return
    cfg = vj.load_config()
    ccfg = cr.critic_config(cfg)
    rubrics = cr.load_rubrics(cfg=ccfg)
    manifest = json.loads((EXAMPLE_DIR / "manifest.json").read_text())
    oids = [t["object_id"] for t in manifest["targets"]][: args.n]
    arrays, object_ids, holdout, _ = js.comparison_pool()
    meta = pool_meta()
    requests = []
    for oid in oids:
        uid = f"sdss_spirals_{oid}"
        own = {uid: arrays[uid]} if uid in arrays else {}
        vj.assert_no_holdout([oid], holdout, "Example target")
        others = match_references(
            {**meta.get(uid, {}), "category": "spirals"},
            {u: m for u, m in meta.items() if u in arrays},
            1,
            {oid} | set(holdout),
        )
        refs = [(u, chw, True) for u, chw in own.items()]
        refs += [(u, arrays[u], False) for u in others]
        for model in args.models:
            requests.append(example_request(oid, model, ccfg, rubrics, refs))
    _run(requests, cfg, args, ccfg.calibration_cap_usd)


def _run(requests, cfg, args, cap) -> None:
    if args.dry_run:
        sizes = Counter((r.model, cr.n_images(r.params)) for r in requests)
        print(f"Dry run: {len(requests)} requests by (model, images): {dict(sizes)}")
        return
    client, ledger = _client_and_ledger(args.out, cap)
    try:
        cr.run_batches(client, ledger, requests, cfg, args.out / "results.jsonl", chunk=args.chunk)
    except js.CapExceeded as exc:
        print(f"\n!!! {exc}\n", file=sys.stderr)
        raise SystemExit(2) from exc
    print(f"Spent ${ledger.spent:.4f} of ${cap:.2f}")


def cmd_estimate(args: argparse.Namespace) -> None:
    ccfg = cr.critic_config()
    results = cr.load_results(args.out / "results.jsonl")
    ledger = js.Ledger.load(args.out / "ledger.json", ccfg.calibration_cap_usd)
    by: dict[tuple[str, str], list[dict]] = {}
    for (m, cid), r in results.items():
        by.setdefault((m, cid.split("-")[0]), []).append(r)
    for (m, kind), rows in sorted(by.items()):
        good = [r for r in rows if r["outcome"] == "ok"]
        outs = [r["usage"]["output_tokens"] for r in good]
        ins = [r["usage"]["input_tokens"] for r in good]
        print(
            f"  {kind:8s} {m}: n={len(rows)} ok={len(good)} "
            f"${np.mean([r.get('cost_usd', 0) for r in rows]):.5f}/req, "
            f"input {np.mean(ins) if ins else 0:.0f}, "
            f"output mean {np.mean(outs) if outs else 0:.0f} "
            f"max {max(outs) if outs else 0}"
        )
    print(f"Spent ${ledger.spent:.4f} of ${ledger.cap:.2f}; reserved ${ledger.reserved:.4f}")


def cmd_report(args: argparse.Namespace) -> None:
    ccfg = cr.critic_config()
    items, raw = _load_plan(args.out)
    results = cr.load_results(args.out / "results.jsonl")
    ledger = js.Ledger.load(args.out / "ledger.json", ccfg.calibration_cap_usd)
    models = [
        m
        for m in (ccfg.reference_model, *ccfg.models)
        if any(k[0] == m and k[1].startswith("critic-") for k in results)
    ]
    trials, sweep = _load_sweep()
    sweep["__planted__"] = {t.trial_id: t.planted_position for t in trials}  # type: ignore[assignment]
    summary: dict[str, Any] = {
        "spent_usd": ledger.spent,
        "cap_usd": ledger.cap,
        "fault_categories": {k: sorted(v) for k, v in cr.FAULT_CATEGORIES.items()},
        "critic": score_critic(items, results, models, raw),
        "blind_vs_critic": blind_vs_critic(items, sweep, results, models),
    }
    x4_path = args.out / "blind_x4_trials.json"
    if x4_path.exists():
        ids = set(json.loads(x4_path.read_text()))
        x4_trials = [t for t in trials if t.trial_id in ids]
        x4_models = sorted({m for (m, cid) in results if cid.startswith("blindx4-")})
        summary["blind_x4"] = score_blind_pairs(x4_trials, sweep, results, x4_models)
    summary["examples"] = {
        f"{_short(m)} / {cid.rsplit('-', 1)[1]}": r
        for (m, cid), r in sorted(results.items())
        if cid.startswith("example-")
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    md = markdown(summary)
    (args.out / "table.md").write_text(md)
    print(md)


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--per-stratum", type=int, default=4)
    p.add_argument("--n-clean", type=int, default=30)
    p.add_argument("--n-star", type=int, default=14)
    p.set_defaults(fn=cmd_plan)
    for name, fn in (
        ("critic", cmd_critic),
        ("blind-x4", cmd_blind_x4),
        ("examples", cmd_examples),
    ):
        p = sub.add_parser(name)
        p.add_argument("--models", nargs="+", default=None)
        p.add_argument("--max-tokens", type=int, default=None)
        p.add_argument("--chunk", type=int, default=40)
        p.add_argument("--dry-run", action="store_true")
        if name == "critic":
            p.add_argument("--upto", type=int, default=None)
            p.add_argument("--fault-rounds", type=int, default=None, help="controls-first subset")
            p.add_argument("--n-clean", type=int, default=20)
            p.add_argument("--n-star", type=int, default=10)
        if name == "blind-x4":
            p.add_argument("--per-stratum", type=int, default=0, help="0: every eligible trial")
            p.add_argument("--strata", nargs="*", default=None, help="override (post hoc)")
        if name == "examples":
            p.add_argument("--render", action="store_true")
            p.add_argument("--n", type=int, default=3)
        p.set_defaults(fn=fn)
    sub.add_parser("estimate").set_defaults(fn=cmd_estimate)
    sub.add_parser("report").set_defaults(fn=cmd_report)
    args = ap.parse_args(argv)
    if getattr(args, "models", "unset") is None:
        ccfg = cr.critic_config()
        args.models = (
            list(ccfg.models)
            if args.cmd != "blind-x4"
            else ["claude-haiku-5-5", "claude-sonnet-5-5"]
        )
    args.out.mkdir(parents=True, exist_ok=True)
    args.fn(args)


if __name__ == "__main__":
    main()
