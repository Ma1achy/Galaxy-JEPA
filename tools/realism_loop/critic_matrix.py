#!/usr/bin/env python3
"""The critique matrix: rotate the high-resolution critic over element x instrument x morphology
x scale, so successive critiques probe different things.

    critic_matrix.py cells                         # every valid cell and the coverage so far
    critic_matrix.py sample --n 20                 # draw under-covered cells into a round
    critic_matrix.py render --round r001           # render the round (GPU lock, 60 frames)
    critic_matrix.py critique --round r001 --models claude-sonnet-5-5 --opus-first 5
    critic_matrix.py report                        # coverage table + issues per element

A cell's rubric, instrument palette, band expectation, morphology and scale all come from
configs/critic_rubrics.yaml; the band follows from the instrument preset. Valid cells respect
each element's morphology/instrument/scale lists (a bar needs a barred galaxy, spikes need a
space telescope). The sampler is greedy on coverage: each pick minimises how often its axis
values (element, instrument, band, morphology, scale) and the cell itself have been critiqued,
ties broken by a seeded shuffle, so the critic's attention spreads before it repeats.

Renders are the renderer's own display frames (webgpu_batch_render.mjs pngOutPath, 1024^2
viewport, 60 settle frames), under the shared GPU lock: whole-galaxy cells use the instrument's
survey preview (viewSurveyMode), regional and close-up cells the native Mode A view with the
instrument's telescope optics. Real references come from references_hires/manifest.json when an
image matches the instrument and element; otherwise from SDSS DEV reals of the morphology (told
to the critic as a structure-only reference when the instrument differs); otherwise none, and
the rubric stands alone.

Spend has its own ledger and hard cap (critic.matrix_cap_usd). Outputs (gitignored) go to
datasets/splat_realism_bench/critic/matrix_v1/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tools.realism_loop import critic as cr  # noqa: E402
from tools.realism_loop import judge_sweep as js  # noqa: E402
from tools.realism_loop import visual_judge as vj  # noqa: E402

OUT_DIR = cr.CRITIC_DIR / "matrix_v1"
HIRES_DIR = vj.BENCH_DIR / "references_hires"
CHECKPOINTS = REPO_ROOT / "configs" / "realism_checkpoints_s1_s6.json"
FRAME_PX = 1024
SETTLE_FRAMES = 60  # the renderer's default 3 reads an unsettled LOD hierarchy and starfield
AXES = ("element", "instrument", "band", "morphology", "scale")
#: Rubric morphology -> GZ2 bench categories for the SDSS fallback references.
MORPHOLOGY_CATEGORIES = {
    "spiral_grand_design": ("spirals",),
    "flocculent": ("flocculent",),
    "barred": ("barred",),
    "elliptical": ("ellipticals",),
    "lenticular": ("ellipticals", "ringed"),
    "irregular": ("irregulars",),
    "edge_on": ("edge_on",),
    "merger": ("mergers", "shells_streams"),
}
#: reference_library.py's tags -> rubric ids. Empty means known but deliberately unused (unWISE
#: has no renderer preset; star/blank fields and nebulae are not galaxy morphologies); a tag in
#: neither is an error so a new library vocabulary cannot silently drop references.
HIRES_TAGS: dict[str, dict[str, tuple[str, ...]]] = {
    "instrument": {
        "sdss": ("sdss",),
        "legacy_dr10": ("decals",),
        "legacy_dr9_north": ("decals",),
        "unwise": (),
        "galex": ("galex",),
        "hst_acs": ("hst_acs",),
        "hst_wfc3_uvis": ("hst_acs",),
        "jwst_nircam": ("jwst_nircam", "phangs_jwst"),
        "jwst_miri": ("jwst_miri", "phangs_jwst"),
        "euclid_vis": ("euclid",),
        "euclid_nisp": ("euclid",),
    },
    "elements": {
        "hii_regions": ("hii_regions",),
        "dust_lanes": ("dust_lanes",),
        "diffraction_spikes": ("diffraction_spikes", "star_closeup"),
        "field_stars": ("field_population", "star_closeup"),
        "nucleus": ("nucleus_bulge",),
        "bar": ("bar",),
        "spiral_arms": ("spiral_arms",),
        "tidal_features": ("tidal_features",),
        "sky_noise": ("sky_noise",),
        "artefacts": ("survey_artefacts",),
        "edge_on": (),
        "outer_disc": ("outer_disc",),
    },
    "morphology": {
        "grand_design_spiral": ("spiral_grand_design",),
        "flocculent_spiral": ("flocculent",),
        "barred_spiral": ("barred",),
        "elliptical": ("elliptical",),
        "lenticular": ("lenticular",),
        "irregular": ("irregular",),
        "edge_on": ("edge_on",),
        "merger": ("merger",),
        "star_field": (),
        "blank_field": (),
        "nebula": (),
    },
}
_SDSS_OBJID = re.compile(r"\d{17,19}")
#: What the renderer cannot do today, listed rather than patched (webgpu_batch_render.mjs and
#: web/src belong to other agents).
CAPABILITY_GAPS = (
    "No DECaLS/Legacy grz survey preset: decals cells use the sdss_opt palette under the decals "
    "survey preview (viewSurveyMode), so palette critiques of DECaLS judge the SDSS palette.",
    "No radio, X-ray or far-IR presets (bands marked supported: false in critic_rubrics.yaml).",
    "No separate Euclid VIS-only / NISP-only or HST ACS-only presets: euclid_ero and "
    "hst_true_halpha are fixed three-channel mixes.",
    "Mode A telescopeOptics has no Euclid pupil ('off'|'hst'|'jwst'|'roman'); euclid cells use "
    "jwst optics plus the euclid_6vane spikeMode from the preset.",
    "The batch script cannot aim the camera at a placed star; star close-ups use the lone-star "
    "subject (subjectMode: star) instead of zooming onto a field star.",
    "pngOutPath screenshots the canvas after setObs({}); there is no linear readback of the "
    "display frame, so display critiques cannot be flux-calibrated.",
)


HARNESS_CAVEATS = (
    "Euclid cells run Mode A with jwst telescopeOptics (no Euclid pupil exists), so 'JWST "
    "6+2/hexagonal spike pattern on a Euclid star' is this harness's choice, not a renderer bug.",
    "Regional (S3) and close-up (S4) cells zoom 4.6x/18x into the galaxy; 'no bar visible' or "
    "'flat nucleus plateau' there can be the camera sitting inside the structure. Compare the "
    "whole-scale cell of the same preset before acting.",
    "Every cell was critiqued twice. v1 (untagged) had no hires library, put the morphology in "
    "lone-star briefs and used a star crop that missed saturated stars; v2 fixed all three and is "
    "the one reported (v1 stays in results.jsonl). Lone-star cells (subjectMode: star) carry no "
    "galaxy.",
    "v2 uses references_hires (another agent's library, translated via HIRES_TAGS) where it "
    "covers the cell's instrument and element, else SDSS DEV fallback or the rubric alone. "
    "Library images without a composite are shown in false colour, and their pixel scale and "
    "field differ from the render's.",
)


@dataclass(frozen=True)
class Cell:
    element: str
    instrument: str
    band: str
    morphology: str
    scale: str

    @property
    def cell_id(self) -> str:
        return "-".join(asdict(self)[a] for a in AXES)


def valid_cells(rubrics: cr.Rubrics) -> list[Cell]:
    cells = []
    for name, el in rubrics.elements.items():
        if not el.matrix:
            continue
        for inst in el.instruments or list(rubrics.instruments):
            band = rubrics.instruments[inst].band
            for morph in el.morphologies or list(rubrics.morphologies):
                for scale in el.scales or list(rubrics.scales):
                    cells.append(Cell(name, inst, band, morph, scale))
    return cells


# --------------------------------------------------------------------------- coverage


def load_coverage(out: Path) -> list[dict]:
    path = out / "coverage.json"
    return json.loads(path.read_text())["critiqued"] if path.exists() else []


def sample_cells(
    cells: Sequence[Cell],
    done: Sequence[dict],
    n: int,
    seed: int,
    weights: dict[str, dict[str, float]] | None = None,
) -> list[Cell]:
    """Greedy coverage balancing. Cost of a cell = sum over axes of how often its value has been
    critiqued (marginal counts, each weighted by its axis's number of values, so repeating one of
    13 elements costs more than one of 3 scales) + 3 x each pair of axis values (so one element
    is not always seen
    through one instrument) + 100 x the cell itself; picks update the counts as they go, so one
    round already spreads over every axis. `weights[axis][value]` divides that value's marginal
    cost, so a value weighted 2 is visited about twice as often as its peers (single galaxies and
    their parts are favoured over full scenes by the owner's standing preference)."""
    rng = np.random.default_rng(vj._stable_seed(seed, "critic-matrix", len(done)))
    order = [cells[i] for i in rng.permutation(len(cells))]
    marg = {a: Counter(d[a] for d in done) for a in AXES}
    pairs = [(a, b) for i, a in enumerate(AXES) for b in AXES[i + 1 :]]
    pair = Counter((a, b, d[a], d[b]) for d in done for a, b in pairs)
    per_cell = Counter("-".join(d[a] for a in AXES) for d in done)

    n_values = {a: len({getattr(c, a) for c in cells}) for a in AXES}
    w = weights or {}

    def weight(a: str, v: str) -> float:
        return w.get(a, {}).get(v, 1.0)

    def cost(c: Cell) -> float:
        return (
            sum(n_values[a] * marg[a][getattr(c, a)] / weight(a, getattr(c, a)) for a in AXES)
            + 3 * sum(pair[(a, b, getattr(c, a), getattr(c, b))] for a, b in pairs)
            + 100 * per_cell[c.cell_id]
            # Every element once per round before any repeats: elements restricted to one scale
            # (field population, sky noise) must not lose out to well-spread scale counts.
            + 1000 * marg["element"][c.element]
        )

    picks: list[Cell] = []
    for _ in range(min(n, len(cells))):
        best = min((c for c in order if c not in picks), key=cost)
        picks.append(best)
        for a in AXES:
            marg[a][getattr(best, a)] += 1
        for a, b in pairs:
            pair[(a, b, getattr(best, a), getattr(best, b))] += 1
        per_cell[best.cell_id] += 1
    return picks


# --------------------------------------------------------------------------- rendering


def build_job(cell: Cell, rubrics: cr.Rubrics, out_png: Path, checkpoints: dict) -> dict:
    el = rubrics.elements[cell.element]
    inst = rubrics.instruments[cell.instrument]
    morph = rubrics.morphologies[cell.morphology]
    scale = rubrics.scales[cell.scale]
    scene = el.scene_by_scale.get(cell.scale, el.scene)
    camera = {
        **checkpoints[scale.checkpoint]["views"][0]["camera"],
        "width": FRAME_PX,
        "height": FRAME_PX,
        **scale.camera,
        **morph.camera,
    }
    if "panGal" in camera:
        camera["panGal"] = [v * morph.pan_factor for v in camera["panGal"]]
    camera.update({**el.scene.camera, **scene.camera})
    obs = {
        "enableDeepField": True,
        "deepFieldDensity": 0.35,
        "enableMilkyWayStars": True,
        "viewSurveyMode": inst.view if scale.survey_view else "mode_a",
        **({} if scale.survey_view else {"telescopeOptics": inst.optics}),
        **el.scene.obs,
        **scene.obs,
    }
    return {
        "id": cell.cell_id,
        "preset": morph.preset,
        "surveyPreset": inst.survey_preset,
        "params": {
            "seed": vj._stable_seed("critic-matrix", cell.morphology) % 100000,
            **el.scene.params,
            **scene.params,
        },
        "obs": obs,
        "camera": camera,
        "pngOutPath": str(out_png),
        "settleFrames": SETTLE_FRAMES,
        "echoState": True,
    }


def render_round(round_dir: Path, rubrics: cr.Rubrics) -> None:
    from tools.realism_loop import loop

    cells = [Cell(**c) for c in json.loads((round_dir / "cells.json").read_text())]
    checkpoints = json.loads(CHECKPOINTS.read_text())["checkpoints"]
    jobs = [
        build_job(c, rubrics, round_dir / "frames" / f"{c.cell_id}.png", checkpoints) for c in cells
    ]
    spec = {"viewportWidth": FRAME_PX, "viewportHeight": FRAME_PX, "jobs": jobs}
    (round_dir / "jobs.json").write_text(json.dumps(spec, indent=1) + "\n")
    with loop.GpuLock(owner=f"critic matrix render {round_dir.name}"):
        subprocess.run(
            [
                "node",
                str(loop.BATCH_RENDER),
                str(round_dir / "jobs.json"),
                str(round_dir / "report.json"),
            ],
            cwd=REPO_ROOT,
            check=True,
        )
    report = json.loads((round_dir / "report.json").read_text())
    if not report.get("ok") or report.get("count") != len(jobs):
        raise RuntimeError(f"Batch render report is not ok: {round_dir / 'report.json'}")
    print(f"Rendered {len(jobs)} cells into {round_dir / 'frames'}")


# --------------------------------------------------------------------------- references


def _hires_tags(im: dict, rubrics: cr.Rubrics, manifest_path: Path) -> dict[str, set[str]]:
    """One manifest row in rubric vocabulary; an unmapped library tag raises."""
    raw = {
        "instrument": [im.get("instrument")],
        "elements": im.get("elements") or [],
        "morphology": [im["morphology"]] if im.get("morphology") else [],
    }
    unknown = sorted(str(v) for axis, vs in raw.items() for v in vs if v not in HIRES_TAGS[axis])
    if unknown:
        raise ValueError(
            f"{manifest_path}: image {im.get('id')} uses {unknown}, which HIRES_TAGS in "
            "critic_matrix.py does not map to critic_rubrics.yaml ids; map them there"
        )
    tags = {axis: {t for v in vs for t in HIRES_TAGS[axis][v]} for axis, vs in raw.items()}
    known = (set(rubrics.instruments), set(rubrics.elements), set(rubrics.morphologies))
    if stale := sorted(t for ts, ok in zip(tags.values(), known, strict=True) for t in ts - ok):
        raise ValueError(f"HIRES_TAGS maps to {stale}, which critic_rubrics.yaml does not define")
    return tags


def hires_references(
    cell: Cell,
    n: int,
    rubrics: cr.Rubrics,
    holdout: frozenset[str],
    manifest_path: Path = HIRES_DIR / "manifest.json",
) -> list[dict]:
    """Archive images for the same instrument showing the element; same morphology first.

    Every row is translated through HIRES_TAGS, and any SDSS object id in a row's id, target or
    path is checked against the bench HOLDOUT (its cutouts sit beside the DEV ones)."""
    if not manifest_path.exists() or n == 0:
        return []
    images = json.loads(manifest_path.read_text())["images"]
    ids = [
        m
        for im in images
        for field in ("id", "target", "path")
        for m in _SDSS_OBJID.findall(str(im.get(field) or ""))
    ]
    vj.assert_no_holdout(ids, holdout, f"{manifest_path}")
    hits = []
    for im in images:
        tags = _hires_tags(im, rubrics, manifest_path)
        if cell.instrument in tags["instrument"] and cell.element in tags["elements"]:
            hits.append((cell.morphology not in tags["morphology"], str(im.get("id")), im))
    return [im for *_, im in sorted(hits, key=lambda h: h[:2])][:n]


def hires_rgb(im: dict, base: Path) -> tuple[np.ndarray, str]:
    """Display RGB for a manifest row and how it was made. The library's own composite if it has
    one; SDSS cutouts through the survey stretch the renders use; anything else through a
    per-image asinh with bands ordered blue to red (red channel = reddest band)."""
    from PIL import Image

    if im.get("composite_path"):
        return np.asarray(Image.open(base / im["composite_path"]).convert("RGB")), (
            "the library's colour composite"
        )
    chw = np.load(base / im["path"]).astype(np.float32)
    if im.get("instrument") == "sdss":
        return cr.stretch(chw), "survey Lupton stretch"
    chw = np.nan_to_num(chw - np.nanmedian(chw, axis=(1, 2), keepdims=True))
    scale = max(float(np.percentile(chw, 99.7)), 1e-12)
    x = np.clip(np.arcsinh(10 * chw / scale) / np.arcsinh(10), 0, 1)
    rgb = {1: (0, 0, 0), 2: (1, None, 0)}.get(len(x), (len(x) - 1, len(x) // 2, 0))
    chans = [x.mean(0) if c is None else x[c] for c in rgb]
    return (np.stack(chans, -1) * 255).astype(np.uint8), (
        "a per-image asinh stretch of the archive pixels, reddest band in red (false colour: "
        "use it for structure, PSF and noise, not palette)"
    )


def reference_frames(
    cell: Cell,
    rubrics: cr.Rubrics,
    ccfg: vj.CriticConfig,
    sdss_pool: tuple[dict[str, np.ndarray], dict[str, str]] | None,
    manifest_path: Path = HIRES_DIR / "manifest.json",
    holdout: frozenset[str] | None = None,
) -> tuple[list[cr.Frame], str]:
    """Up to n_references real frames and which source they came from."""
    el = rubrics.elements[cell.element]
    crops = el.crops[:1]
    if holdout is None:
        holdout = bench_holdout()
    hires = hires_references(cell, ccfg.n_references, rubrics, holdout, manifest_path)
    if hires:
        frames = []
        for i, im in enumerate(hires):
            rgb, how = hires_rgb(im, manifest_path.parent)
            frames.append(
                cr.Frame(
                    "ABCD"[i],
                    rgb,
                    f"real {im.get('instrument')} archive image ({im.get('id')}, "
                    f"{im.get('pixel_scale_arcsec')} arcsec/px, bands {im.get('bands')}, "
                    f"{im.get('morphology')}; {im.get('licence')}); shown via {how}. Its pixel "
                    "scale and field differ from the render's: compare look, not size.",
                    crops=crops,
                    whole_px=ccfg.reference_px,
                    crop_px=ccfg.crop_px,
                )
            )
        return frames, "references_hires"
    if sdss_pool is None or ccfg.n_references == 0:
        return [], "rubric only"
    arrays, categories = sdss_pool
    want = MORPHOLOGY_CATEGORIES.get(cell.morphology, ())
    uids = sorted(u for u in arrays if categories.get(u) in want)
    if not uids:
        return [], "rubric only"
    rng = np.random.default_rng(vj._stable_seed("critic-matrix-refs", cell.cell_id))
    chosen = [uids[i] for i in rng.permutation(len(uids))[: ccfg.n_references]]
    caveat = (
        ""
        if cell.instrument == "sdss"
        else " Different instrument from the render: use it for galaxy structure only, not for "
        "palette, resolution, PSF or noise."
    )
    frames = [
        cr.Frame(
            "ABCD"[i],
            cr.stretch(arrays[u]),
            "real SDSS DR17 gri stamp, 0.396 arcsec/px, 256 px, survey Lupton stretch; whole at "
            f"3x, crop at 12x nearest-neighbour.{caveat}",
            crops=crops,
            whole_px=ccfg.reference_px,
            crop_px=ccfg.crop_px,
        )
        for i, u in enumerate(chosen)
    ]
    return frames, "sdss_dev_fallback"


def bench_holdout() -> frozenset[str]:
    return vj.holdout_ids(json.loads(vj.MANIFEST_PATH.read_text()))


def sdss_pool() -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """The judge sweep's screened DEV pool (HOLDOUT refused, padded and glitched stamps dropped)."""
    from tools.realism_loop import critic_calibration as cc

    arrays, _, _, _ = js.comparison_pool()
    meta = cc.pool_meta()
    return arrays, {u: meta[u]["category"] for u in arrays}


def render_note(cell: Cell, rubrics: cr.Rubrics) -> str:
    inst = rubrics.instruments[cell.instrument]
    scale = rubrics.scales[cell.scale]
    view = (
        f"the renderer's {inst.view} survey preview (its forward model of that survey: PSF, "
        "pixel sampling and noise applied for display)"
        if scale.survey_view
        else f"the renderer's native Mode A display with {inst.optics} telescope optics (clean, "
        "idealised; detector noise is not simulated here, so do not report its absence)"
    )
    return (
        f"{FRAME_PX} x {FRAME_PX} px display frame of a "
        f"{rubrics.morphologies[cell.morphology].label}"
        f" in the {inst.survey_preset} palette, {scale.label} framing; {view}. Whole frame at 1x, "
        "crops nearest-neighbour upsampled."
    )


def critique_request(
    cell: Cell,
    frame_png: Path,
    model: str,
    rubrics: cr.Rubrics,
    ccfg: vj.CriticConfig,
    refs: list[cr.Frame],
    ref_source: str,
    tag: str = "",
) -> cr.Request:
    rgb = cr.decode_png(frame_png.read_bytes())
    render = cr.Frame(
        "R",
        rgb,
        render_note(cell, rubrics),
        crops=rubrics.elements[cell.element].crops,
        whole_px=ccfg.whole_px,
        crop_px=ccfg.crop_px,
    )
    extra = (
        "No real reference matched this instrument and element; judge against the rubric and "
        "your knowledge of real data."
        if ref_source == "rubric only"
        else ""
    )
    # A lone-star cell has no galaxy, so naming a morphology would only invite "the merger is
    # missing"; the brief says so instead.
    morphology = None if lone_star(cell, rubrics) else cell.morphology
    if morphology is None:
        extra = (
            extra + " The frame is the renderer's lone-star subject: no galaxy is "
            "intended; judge the star and the field."
        ).strip()
    brief = cr.Brief(cell.element, cell.instrument, morphology, cell.scale)
    content = cr.user_content(cr.brief_text(brief, rubrics, extra), [render], refs)
    params = cr.request_params(content, model, ccfg.effort[model], ccfg.max_tokens)
    return cr.Request(custom_id(model, cell, tag), model, params)


def lone_star(cell: Cell, rubrics: cr.Rubrics) -> bool:
    el = rubrics.elements[cell.element]
    return el.scene_by_scale.get(cell.scale, el.scene).params.get("subjectMode") == "star"


def custom_id(model: str, cell: Cell, tag: str = "") -> str:
    """Batch custom ids are capped at 64 characters; coverage.json maps them back to cells. A
    tag makes a re-critique of the same cell a new request rather than an already-claimed one."""
    digest = hashlib.sha1(f"{cell.cell_id}{tag}".encode()).hexdigest()[:16]
    return f"matrix-{model.removeprefix('claude-').removesuffix('-5-5')}-{digest}"


# --------------------------------------------------------------------------- report

SEVERITY_RANK = {s: i for i, s in enumerate(cr.SEVERITIES)}


def report(out: Path, rubrics: cr.Rubrics) -> str:
    results = cr.load_results(out / "results.jsonl")
    # A re-critique (tagged) supersedes the earlier one for the same cell and model.
    latest: dict[tuple[str, str], dict] = {}
    for d in load_coverage(out):
        latest[(d["cell_id"], d["model"])] = d
    coverage = list(latest.values())
    ledger = js.Ledger.load(out / "ledger.json", cr.critic_config().matrix_cap_usd)
    lines = [
        "# Critique matrix",
        "",
        f"Spent ${ledger.spent:.4f} of ${ledger.cap:.2f} cap (batch prices). "
        f"{len(valid_cells(rubrics))} valid cells; {len({d['cell_id'] for d in coverage})} "
        "critiqued.",
        "",
        "## Coverage",
        "",
        "| cell | element | instrument | band | morphology | scale | model | refs | score | issues "
        "(sev+) | top issue |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    by_element: dict[str, list[tuple[dict, dict]]] = {}
    for d in coverage:
        r = results.get((d["model"], d["custom_id"]))
        if not r:
            continue
        ok = r.get("outcome") == "ok"
        issues = sorted(r.get("issues", []), key=lambda i: -SEVERITY_RANK[i["severity"]])
        top = (
            f"{issues[0]['severity']} {issues[0]['category']}: {issues[0]['what'][:110]}"
            if issues
            else ("none" if ok else r.get("outcome"))
        )
        n_sev = sum(i["severity"] != "minor" for i in issues)
        lines.append(
            f"| {d['round']} | {d['element']} | {d['instrument']} | {d['band']} | "
            f"{d['morphology']} | {d['scale']} | {d['model'].removeprefix('claude-')} | "
            f"{d['ref_source']} | "
            f"{r['overall_score']:.1f} | {len(issues)} ({n_sev}) | {top} |"
            if ok
            else f"| {d['round']} | {d['element']} | {d['instrument']} | {d['band']} | "
            f"{d['morphology']} | {d['scale']} | {d['model']} | {d['ref_source']} | - | - | {top} |"
        )
        for it in issues:
            by_element.setdefault(d["element"], []).append((d, it))
    lines += ["", "## Axis coverage (distinct cells)", ""]
    distinct = {d["cell_id"]: d for d in coverage}.values()
    for a in AXES:
        counts = Counter(d[a] for d in distinct)
        lines.append(f"- {a}: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    lines += ["", "## Most actionable issues per element (severe/moderate first)", ""]
    for element, rows in sorted(by_element.items()):
        rows.sort(key=lambda x: -SEVERITY_RANK[x[1]["severity"]])
        lines.append(f"### {element}")
        for d, it in rows[:4]:
            lines.append(
                f"- **{it['severity']} {it['category']}** [{d['instrument']}/{d['morphology']}/"
                f"{d['scale']}, {d['model'].removeprefix('claude-').removesuffix('-5-5')}]: "
                f"{it['what']} _Cause:_ {it['likely_cause']} _Knob:_ {it['subsystem']} / "
                f"{it['knob']}"
            )
        lines.append("")
    subs = Counter(
        it["subsystem"]
        for rows in by_element.values()
        for _, it in rows
        if it["severity"] != "minor"
    )
    lines += [
        "## Subsystems named by moderate+ issues",
        "",
        ", ".join(f"{k} {v}" for k, v in subs.most_common()),
        "",
        "## Harness caveats (issues that are the critique set-up, not the renderer)",
        "",
        *(f"- {c}" for c in HARNESS_CAVEATS),
        "",
        "## Renderer capability gaps (listed, not patched)",
        "",
        *(f"- {g}" for g in CAPABILITY_GAPS),
    ]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- CLI


def cmd_cells(args: argparse.Namespace) -> None:
    rubrics = cr.load_rubrics()
    cells = valid_cells(rubrics)
    done = load_coverage(args.out)
    print(f"{len(cells)} valid cells; {len(done)} critiques recorded")
    for a in AXES:
        vals = Counter(getattr(c, a) for c in cells)
        seen = Counter(d[a] for d in done)
        print(f"  {a}: " + ", ".join(f"{k} {seen[k]}/{v}" for k, v in sorted(vals.items())))


def cmd_sample(args: argparse.Namespace) -> None:
    rubrics = cr.load_rubrics()
    cfg = vj.load_config()
    # One critique per cell for coverage, however many tiers or re-critiques it had.
    done = list({d["cell_id"]: d for d in load_coverage(args.out)}.values())
    # Cells already drawn into earlier rounds count as covered, critiqued or not.
    drawn = [
        {**c, "cell_id": Cell(**c).cell_id}
        for p in sorted(args.out.glob("r*/cells.json"))
        for c in json.loads(p.read_text())
    ]
    seen = {d["cell_id"] for d in done}
    picks = sample_cells(
        valid_cells(rubrics),
        done + [d for d in drawn if d["cell_id"] not in seen],
        args.n,
        cfg.seed,
        weights={
            "scale": {k: v.weight for k, v in rubrics.scales.items()},
            "morphology": {k: v.weight for k, v in rubrics.morphologies.items()},
        },
    )
    n_round = len(list(args.out.glob("r*/cells.json"))) + 1
    round_dir = args.out / f"r{n_round:03d}"
    round_dir.mkdir(parents=True)
    (round_dir / "cells.json").write_text(json.dumps([asdict(c) for c in picks], indent=1))
    print(f"Round {round_dir.name}: {len(picks)} cells")
    for c in picks:
        print(f"  {c.cell_id}")


def cmd_render(args: argparse.Namespace) -> None:
    render_round(args.out / args.round, cr.load_rubrics())


def cmd_critique(args: argparse.Namespace) -> None:
    cfg = vj.load_config()
    ccfg = cr.critic_config(cfg)
    rubrics = cr.load_rubrics(cfg=ccfg)
    round_dir = args.out / args.round
    cells = [Cell(**c) for c in json.loads((round_dir / "cells.json").read_text())]
    if args.cells:
        cells = [c for c in cells if c.cell_id in set(args.cells)]
    pool, holdout = sdss_pool(), bench_holdout()
    requests, meta = [], []
    for i, cell in enumerate(cells):
        refs, source = reference_frames(cell, rubrics, ccfg, pool, holdout=holdout)
        models = list(args.models) + (["claude-opus-5-5"] if i < args.opus_first else [])
        for m in dict.fromkeys(models):
            req = critique_request(
                cell,
                round_dir / "frames" / f"{cell.cell_id}.png",
                m,
                rubrics,
                ccfg,
                refs,
                source,
                args.tag,
            )
            requests.append(req)
            meta.append(
                {
                    **asdict(cell),
                    "cell_id": cell.cell_id,
                    "round": args.round,
                    "model": m,
                    "custom_id": req.custom_id,
                    "ref_source": source,
                    "tag": args.tag,
                }
            )
    if args.dry_run:
        print(
            f"Dry run: {len(requests)} requests; "
            f"images {Counter(cr.n_images(r.params) for r in requests)}"
        )
        return
    client, ledger = vj.make_client(), js.Ledger.load(args.out / "ledger.json", ccfg.matrix_cap_usd)
    try:
        cr.run_batches(
            client,
            ledger,
            requests,
            cfg,
            args.out / "results.jsonl",
            chunk=args.chunk,
        )
    except js.CapExceeded as exc:
        print(f"\n!!! {exc}\n", file=sys.stderr)
        raise SystemExit(2) from exc
    finally:
        results = cr.load_results(args.out / "results.jsonl")
        done = load_coverage(args.out)
        have = {d["custom_id"] for d in done}
        done += [
            m
            for m in meta
            if (m["model"], m["custom_id"]) in results and m["custom_id"] not in have
        ]
        (args.out / "coverage.json").write_text(json.dumps({"critiqued": done}, indent=1))
    print(f"Spent ${ledger.spent:.4f} of ${ledger.cap:.2f}")


def cmd_report(args: argparse.Namespace) -> None:
    md = report(args.out, cr.load_rubrics())
    (args.out / "table.md").write_text(md)
    print(md)


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("cells").set_defaults(fn=cmd_cells)
    p = sub.add_parser("sample")
    p.add_argument("--n", type=int, default=20)
    p.set_defaults(fn=cmd_sample)
    p = sub.add_parser("render")
    p.add_argument("--round", required=True)
    p.set_defaults(fn=cmd_render)
    p = sub.add_parser("critique")
    p.add_argument("--round", required=True)
    p.add_argument("--models", nargs="+", default=["claude-sonnet-5-5"])
    p.add_argument("--opus-first", type=int, default=0, help="also send the first N cells to Opus")
    p.add_argument("--cells", nargs="*", default=None, help="only these cell ids")
    p.add_argument("--tag", default="", help="re-critique: a new id for an already-run cell")
    p.add_argument("--chunk", type=int, default=40)
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(fn=cmd_critique)
    sub.add_parser("report").set_defaults(fn=cmd_report)
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    args.fn(args)


if __name__ == "__main__":
    main()
