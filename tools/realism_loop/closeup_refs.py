#!/usr/bin/env python3
"""Real reference crops at the render's physical scale, for the critique matrix's close-ups.

    closeup_refs.py distances --nedd NED30.5.1-D-17.1.2-20200415.csv   # print the distance block
    closeup_refs.py coverage                     # which close-up cells have matched references
    closeup_refs.py sheet --round-dir DIR --png OUT   # render crops beside their real crops

A regional or close-up render frame spans a fixed physical width: the renderer draws 303.75 px
per disc scale length h_R at zoom 1 on a 1024 px frame (baseScale256 75.9375 x 4), and its only
size convention is "1 h_R ~ 3.5 kpc" (web/src/rosse-core/camera.ts). So an S4 close-up (zoom 18)
spans ~0.66 kpc and an S3 regional crop (zoom 4.6) ~2.6 kpc. That is nominal: no preset carries
its own physical size, and the 35-38 degree inclination foreshortens one axis by ~0.8.

A matched reference is a square of a real image spanning that same width at the target's distance
(configs/reference_crops.yaml: NED-D medians with their methods), centred where the element is
(a hand placement from that file, else the critic's own crop finder on the display pixels). The
critic is shown it with its central crop at the render crop's fraction, so the render's 256 px
crop and the reference's crop cover the same kpc. A field with fewer than min_field_px real pixels
across is not used (a 16 px Legacy crop blown up to 768 only says "the render is too sharp"); a
field larger than the image is clamped to it and the note says by how much.

The cell's own instrument comes first; otherwise the best-resolved instrument in the same band,
then (optical <-> near-IR only) the other of those two, each labelled a different-instrument
fallback (structure and scale only). UV and mid-IR cells never borrow another band.
Only manifest rows whose element tags are the library's curated ones (reference_library
ELEMENT_TAGS, matching the manifest) can be element references: default tags are not looked at.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tools.realism_loop import critic as cr  # noqa: E402
from tools.realism_loop import critic_matrix as cm  # noqa: E402
from tools.realism_loop import visual_judge as vj  # noqa: E402

CROPS_CONFIG = REPO_ROOT / "configs" / "reference_crops.yaml"
ARCSEC_PER_RAD = 206264.806
LOCATE_PX = 1024  # crop finders run on a copy binned to at most this long edge
#: Scales whose frame is a part of the galaxy, so a reference must match its physical width.
MATCHED_SCALES = ("regional", "closeup")
#: Elements whose subject is a point source, the sky or the detector: physical width is
#: meaningless, so they keep critic_matrix's own references.
UNMATCHED_ELEMENTS = frozenset(
    {"star_closeup", "diffraction_spikes", "field_population", "sky_noise", "survey_artefacts"}
)
#: The one band pair a different-band fallback may cross (dust lanes still differ: the note says
#: to compare structure and scale only).
BRIDGED_BANDS = ("optical", "near_ir")
#: Fallback order among instruments, finest resolution first.
TIER = ("hst_acs", "jwst_nircam", "euclid", "phangs_jwst", "jwst_miri", "roman", "decals", "sdss")
#: NED-D methods precise to ~10%; a target with none of these keeps its secondary median, marked.
PRIMARY_METHODS = frozenset(
    {"TRGB", "Cepheids", "SBF", "PNLF", "GCLF", "RR Lyrae", "CMD", "Masers", "Eclipsing Binary"}
)


class CropsConfig(cr._Strict):
    kpc_per_scale_length: float
    px_per_scale_length_zoom1: float  # on a FRAME_PX frame
    min_field_px: int
    distance_source: str
    distances: dict[str, dict]  # target key -> {mpc, ned_name, methods, n, quality}
    target_of: dict[str, str] = {}  # image-id prefix -> target key, where they differ
    boxes: dict[str, dict[str, list[int]]] = {}  # image id -> element -> [y, x] display px
    drops: dict[str, dict[str, str]] = {}  # image id -> element (or "all") -> reason


def load_config(path: Path = CROPS_CONFIG) -> CropsConfig:
    return CropsConfig.model_validate(yaml.safe_load(path.read_text()))


# --------------------------------------------------------------------------- geometry


def frame_kpc(cell: cm.Cell, rubrics: cr.Rubrics, checkpoints: dict, cfg: CropsConfig) -> float:
    """Physical width of the render frame under the renderer's nominal h_R."""
    zoom = cm.build_job(cell, rubrics, Path("unused.png"), checkpoints)["camera"]["zoom"]
    return cm.FRAME_PX / (cfg.px_per_scale_length_zoom1 * zoom) * cfg.kpc_per_scale_length


def kpc_per_px(distance_mpc: float, pixel_scale_arcsec: float) -> float:
    return distance_mpc * 1e3 * pixel_scale_arcsec / ARCSEC_PER_RAD


def target_key(image_id: str, cfg: CropsConfig) -> str:
    prefix = image_id.split("_")[0]
    return cfg.target_of.get(prefix, prefix)


# --------------------------------------------------------------------------- display pixels


_DISPLAY: dict[tuple[str, str], tuple[np.ndarray, str]] = {}
_LOCATED: dict[tuple[str, str, str], tuple[tuple[int, int] | None, str]] = {}


def display_rgb(im: dict, base: Path) -> tuple[np.ndarray, str]:
    """North-up display pixels. The library's composites are north-up; its float arrays are
    stored FITS-order (row 0 = south), so array-derived displays are flipped to match."""
    key = (str(base), str(im["id"]))
    if key not in _DISPLAY:
        rgb, how = cm.hires_rgb(im, base)
        _DISPLAY[key] = (
            (rgb, how) if im.get("composite_path") else (np.ascontiguousarray(rgb[::-1]), how)
        )
    return _DISPLAY[key]


# --------------------------------------------------------------------------- candidate rows


def trusted(im: dict, element_tags: dict[str, tuple[str, ...]], library_tags: set[str]) -> bool:
    """The row shows the element by eye: one of `library_tags` is in its curated tags and in the
    manifest's (a manifest built before the curation still carries morphology defaults, which
    nobody looked at). Other tags may disagree; they say nothing about this element."""
    curated = set(element_tags.get(str(im.get("id")), ()))
    return bool(curated & library_tags & set(im.get("elements") or []))


def library_tags_for(element: str) -> set[str]:
    return {t for t, ours in cm.HIRES_TAGS["elements"].items() if element in ours}


@dataclass
class Match:
    image_id: str
    instrument: str  # library instrument
    rubric_instrument: str
    target: str
    morphology: str | None
    distance_mpc: float
    distance_quality: str
    pixel_scale_arcsec: float
    field_kpc: float
    field_px: int  # real px across the matched field (after any clamp)
    clamped: float  # requested / shown width; 1.0 when the image held the whole field
    centre: tuple[int, int]  # display px (y, x)
    locator: str
    fallback: str  # "" for the cell's own instrument
    flipped: bool
    stretch: str
    other_morphology: str = ""  # the render's morphology when the reference's differs


def candidates(
    cell: cm.Cell,
    rubrics: cr.Rubrics,
    images: Sequence[dict],
    cfg: CropsConfig,
    element_tags: dict[str, tuple[str, ...]],
    manifest_path: Path,
    field_kpc: float,
) -> tuple[list[tuple[tuple, dict, str, str]], Counter]:
    """Rows that could show the element, best first, and why the rest could not. Best = own
    instrument, then same band, primary-method distance, same morphology, more real pixels across
    the field (up to 1024), finer instrument tier."""
    out, skipped = [], Counter()
    band = rubrics.instruments[cell.instrument].band
    library_tags = library_tags_for(cell.element)
    for im in images:
        tags = cm._hires_tags(im, rubrics, manifest_path)
        if cell.element not in tags["elements"]:
            continue
        if not tags["instrument"]:
            skipped["no renderer preset for the instrument"] += 1
            continue
        if not trusted(im, element_tags, library_tags):
            skipped["element tags not curated"] += 1
            continue
        drop = cfg.drops.get(str(im["id"]), {})
        if cell.element in drop or "all" in drop:
            skipped["dropped in reference_crops.yaml"] += 1
            continue
        if target_key(str(im["id"]), cfg) not in cfg.distances:
            skipped["no distance"] += 1
            continue
        own = cell.instrument in tags["instrument"]
        inst = cell.instrument if own else min(tags["instrument"], key=_tier)
        inst_band = rubrics.instruments[inst].band
        same_band = inst_band == band
        # Across bands only optical <-> near-IR: UV and mid-IR structure (young stars only, dust
        # glowing) differs too much from what an optical image shows for one to stand in.
        if not own and not same_band and {band, inst_band} != set(BRIDGED_BANDS):
            skipped["other band"] += 1
            continue
        fallback = (
            ""
            if own
            else (
                f"different instrument ({inst}, same {band} band)"
                if same_band
                else f"different instrument and band ({inst}, {inst_band})"
            )
        )
        dist = cfg.distances[target_key(str(im["id"]), cfg)]
        want_px = field_kpc / kpc_per_px(float(dist["mpc"]), float(im["pixel_scale_arcsec"]))
        key = (
            not own,
            not same_band,
            dist.get("quality") != "primary-method",
            cell.morphology not in tags["morphology"],
            -min(want_px, 1024.0),
            _tier(inst),
        )
        out.append((key, im, inst, fallback))
    out.sort(key=lambda c: (c[0], str(c[1]["id"])))
    return out, skipped


def _tier(inst: str) -> int:
    return TIER.index(inst) if inst in TIER else len(TIER)


def locate(
    rgb: np.ndarray, image_id: str, element: str, strategy: str, cfg: CropsConfig
) -> tuple[tuple[int, int] | None, str]:
    if box := cfg.boxes.get(image_id, {}).get(element):
        return (int(box[0]), int(box[1])), "hand placement (reference_crops.yaml)"
    key = (image_id, strategy, f"{rgb.shape}")
    if key not in _LOCATED:
        # The finders' ring and box scans are slow on 4k mosaics; place on a binned copy.
        f = max(1, -(-max(rgb.shape[:2]) // LOCATE_PX))
        h, w = (rgb.shape[0] // f) * f, (rgb.shape[1] // f) * f
        small = rgb[:h, :w].reshape(h // f, f, w // f, f, 3).mean((1, 3)).astype(np.uint8)
        win = cr.find_crop(small, strategy)
        _LOCATED[key] = (
            (None, f"crop finder '{strategy}' found nothing")
            if win is None
            else (
                ((win.y0 + win.size // 2) * f + f // 2, (win.x0 + win.size // 2) * f + f // 2),
                f"the critic's '{strategy}' finder",
            )
        )
    return _LOCATED[key]


def square(rgb: np.ndarray, centre: tuple[int, int], side: int) -> np.ndarray:
    h, w = rgb.shape[:2]
    side = min(side, h, w)
    y0 = int(np.clip(centre[0] - side // 2, 0, h - side))
    x0 = int(np.clip(centre[1] - side // 2, 0, w - side))
    return rgb[y0 : y0 + side, x0 : x0 + side]


def matched_references(
    cell: cm.Cell,
    rubrics: cr.Rubrics,
    checkpoints: dict,
    n: int,
    cfg: CropsConfig,
    manifest_path: Path = cm.HIRES_DIR / "manifest.json",
    holdout: frozenset[str] | None = None,
    element_tags: dict[str, tuple[str, ...]] | None = None,
) -> tuple[list[tuple[Match, np.ndarray]], dict]:
    """Up to n physically matched crops, and a record of what was tried."""
    images = json.loads(manifest_path.read_text())["images"]
    vj.assert_no_holdout(
        [
            m
            for im in images
            for f in ("id", "target", "path")
            for m in cm._SDSS_OBJID.findall(str(im.get(f) or ""))
        ],
        cm.bench_holdout() if holdout is None else holdout,
        str(manifest_path),
    )
    if element_tags is None:
        from tools.realism_loop import reference_library as rl

        element_tags = rl.ELEMENT_TAGS
    field_kpc = frame_kpc(cell, rubrics, checkpoints, cfg)
    strategy = rubrics.elements[cell.element].crops[0]
    cands, skipped = candidates(cell, rubrics, images, cfg, element_tags, manifest_path, field_kpc)
    picked: list[tuple[Match, np.ndarray]] = []
    tried: list[dict] = []
    used_targets: set[str] = set()
    for key, im, inst, fallback in cands:
        if len(picked) == n:
            break
        tkey = target_key(str(im["id"]), cfg)
        dist = cfg.distances[tkey]
        scale = float(im["pixel_scale_arcsec"])
        want_px = field_kpc / kpc_per_px(float(dist["mpc"]), scale)
        row = {"id": im["id"], "instrument": inst, "want_px": round(want_px, 1)}
        if want_px < cfg.min_field_px:
            tried.append({**row, "why": f"unresolved: {want_px:.0f} px < {cfg.min_field_px}"})
            continue
        # One crop per galaxy: a second view of the same target adds nothing.
        if tkey in used_targets:
            continue
        rgb, how = display_rgb(im, manifest_path.parent)
        centre, locator = locate(rgb, str(im["id"]), cell.element, strategy, cfg)
        if centre is None:
            tried.append({**row, "why": locator})
            continue
        crop = square(rgb, centre, round(want_px))
        shown = crop.shape[0]
        used_targets.add(tkey)
        picked.append(
            (
                Match(
                    str(im["id"]),
                    str(im["instrument"]),
                    inst,
                    str(im.get("target")),
                    im.get("morphology"),
                    float(dist["mpc"]),
                    str(dist.get("quality", "")),
                    scale,
                    round(field_kpc, 4),
                    shown,
                    round(want_px / shown, 3) if shown < round(want_px) else 1.0,
                    centre,
                    locator,
                    fallback,
                    not im.get("composite_path"),
                    how,
                    cell.morphology if key[3] else "",
                ),
                crop,
            )
        )
        tried.append({**row, "why": "used"})
    return picked, {
        "field_kpc": round(field_kpc, 4),
        "candidates": len(cands),
        "skipped": dict(skipped),
        "tried": tried,
    }


def reference_frame(name: str, m: Match, crop: np.ndarray, strategy: str, ccfg) -> cr.Frame:
    side = crop.shape[0]
    frac = cr.CROP_FRACTION.get(strategy, cr.DEFAULT_CROP_FRACTION)
    # The render's crop is `frac` of the wanted field, which a clamped image is narrower than.
    win = min(side, round(side * m.clamped * frac))
    window = cr.Window((side - win) // 2, (side - win) // 2, win)
    morph = (
        f" Its galaxy type differs from the render's ({m.other_morphology}): compare the "
        "element's texture and scale, not the galaxy's overall form."
        if m.other_morphology
        else ""
    )
    clamp = (
        ""
        if m.clamped <= 1.001
        else f" The image is smaller than that field: it shows only 1/{m.clamped:.1f} of the "
        "render's width, so its features look larger than they would at the render's scale."
    )
    fallback = (
        f" Fallback: {m.fallback}, because the cell's own instrument has no image resolving "
        "this scale. Compare structure and physical size only, not palette, PSF or noise."
        if m.fallback
        else ""
    )
    note = (
        f"real {m.instrument} image of {m.target}, a {m.morphology or 'unclassified'} galaxy "
        f"({m.image_id}; {m.pixel_scale_arcsec} "
        f"arcsec/px; distance {m.distance_mpc:g} Mpc, NED-D {m.distance_quality} median), cut "
        f"to the render frame's physical width: {m.field_kpc / max(1.0, m.clamped):.2f} kpc "
        f"across in {m.field_px} real px, centred by {m.locator}; shown via {m.stretch}. The "
        "render's width assumes the renderer's nominal 1 disc scale length = 3.5 kpc, and its "
        "inclined view foreshortens one axis, so the match is good to tens of per cent, not "
        f"exact. Its crop spans {frac:.0%} of the render's field width, the same physical size "
        f"as the render's crop.{clamp}{morph}{fallback}"
    )
    return cr.Frame(
        name,
        crop,
        note,
        crops=(strategy,),
        whole_px=ccfg.reference_px,
        crop_px=ccfg.crop_px,
        windows={strategy: window},
    )


# --------------------------------------------------------------------------- distances


def nedd_distances(nedd_csv: Path, names: dict[str, str]) -> dict[str, dict]:
    """Median NED-D distance per target: primary methods where any exist, else every method
    (marked secondary). `names` maps target keys to NED-D's preferred object names."""

    def norm(s: str) -> str:
        return "".join(s.upper().split())

    want = {norm(v): k for k, v in names.items()}
    rows: dict[str, list[tuple[float, str]]] = defaultdict(list)
    with nedd_csv.open(newline="") as f:
        for r in csv.reader(f):
            if len(r) > 8 and r[0] != "FRN" and r[6] and norm(r[3]) in want:
                rows[want[norm(r[3])]].append((float(r[6]), r[7]))
    out = {}
    for key, rs in sorted(rows.items()):
        primary = [r for r in rs if r[1] in PRIMARY_METHODS]
        use = primary or rs
        methods = Counter(m for _, m in use).most_common(3)
        out[key] = {
            "mpc": round(statistics.median(d for d, _ in use), 2),
            "ned_name": names[key],
            "n": len(use),
            "methods": ", ".join(f"{m} {c}" for m, c in methods),
            "quality": "primary-method" if primary else "secondary-only",
        }
    return out


# --------------------------------------------------------------------------- coverage


def gap_cause(rec: dict) -> str:
    """Why a cell found no matched reference, in the terms the library would act on."""
    if not rec["candidates"] and not rec["skipped"]:
        return "no library image is tagged with this element"
    if any("unresolved" in t["why"] for t in rec["tried"]):
        return (
            "tagged images exist but none resolves the field (need finer pixels or nearer targets)"
        )
    return "tagged images exist but none is usable: " + ", ".join(
        f"{k} {v}" for k, v in sorted(rec["skipped"].items())
    )


def coverage(rubrics: cr.Rubrics, cfg: CropsConfig, manifest_path: Path) -> tuple[str, list[str]]:
    """Every matched close-up/regional cell: which references, from where. And the gaps, keyed
    by element, band and scale with their cause."""
    checkpoints = json.loads(cm.CHECKPOINTS.read_text())["checkpoints"]
    holdout = cm.bench_holdout()
    lines = [
        "| element | instrument | morphology | scale | field kpc | matched | fallback | tried |",
        "|---|---|---|---|---|---|---|---|",
    ]
    gaps: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    by_element: dict[str, Counter] = defaultdict(Counter)
    for c in cm.valid_cells(rubrics):
        if c.scale not in MATCHED_SCALES or c.element in UNMATCHED_ELEMENTS:
            continue
        picked, rec = matched_references(c, rubrics, checkpoints, 2, cfg, manifest_path, holdout)
        own = sum(not m.fallback for m, _ in picked)
        by_element[c.element]["own" if own else ("fallback" if picked else "none")] += 1
        if not picked:
            gaps[(c.element, c.band, c.scale)].add(gap_cause(rec))
        kinds = sorted({m.fallback.split(" (")[0] for m, _ in picked if m.fallback})
        lines.append(
            f"| {c.element} | {c.instrument} | {c.morphology} | {c.scale} | {rec['field_kpc']:.2f} "
            f"| {', '.join(m.image_id for m, _ in picked) or '-'} | {'; '.join(kinds) or '-'}"
            f" | {len(rec['tried'])} tried, skipped {rec['skipped'] or '-'} |"
        )
    summary = [
        f"- {e}: " + ", ".join(f"{k} {v}" for k, v in sorted(cnt.items()))
        for e, cnt in sorted(by_element.items())
    ]
    gap_list = [
        f"{e} / {band} / {s}: {'; '.join(sorted(causes))}"
        for (e, band, s), causes in sorted(gaps.items())
    ]
    ccfg = cr.critic_config()
    for mode, tag in cm.ARTEFACT_TAGS.items():
        cell = cm.Cell("survey_artefacts", "sdss", "optical", "spiral_grand_design", "closeup")
        frames, prov = cm.artefact_references(cell, mode, ccfg, holdout, manifest_path)
        if not frames:
            rows = "; ".join(f"{k}: {v}" for k, v in prov["rows"].items()) or "none tagged"
            gap_list.append(f"survey_artefacts / {mode}: no usable {tag} image ({rows})")
    return "\n".join(
        ["## Cells per element (own / fallback / none)", "", *summary, "", "## Cells", "", *lines]
    ), gap_list


def contact_sheet(round_dir: Path, out_png: Path, tile: int = 256, per_page: int = 6) -> list[Path]:
    """Each cell of a round: the render whole and its first crop, then each reference's matched
    field and its central crop (or the artefact references' whole frames). Paged, so a page
    stays legible when viewed whole."""
    from PIL import Image, ImageDraw

    rubrics, ccfg = cr.load_rubrics(), cr.critic_config()
    checkpoints = json.loads(cm.CHECKPOINTS.read_text())["checkpoints"]
    holdout = cm.bench_holdout()
    cells = [cm.Cell(**c) for c in json.loads((round_dir / "cells.json").read_text())]
    rows: list[list[tuple[np.ndarray, str]]] = []
    for cell in cells:
        png = round_dir / "frames" / f"{cell.cell_id}.png"
        refs, source, _, windows, _ = cm.cell_references(
            cell, png, rubrics, ccfg, None, holdout, checkpoints
        )
        render = cr.Frame("R", cr.decode_png(png.read_bytes()), "", windows=windows)
        render.crops = list(windows) if windows else rubrics.elements[cell.element].crops[:1]
        row = []
        for frame in (render, *refs):
            for v, what in zip(frame.views()[:2], ("whole", "crop"), strict=False):
                label = frame.note.split(" (")[0][:40] if frame is not render else ""
                row.append((cr.decode_png(v.png), f"{frame.name} {what} {label}"))
        rows.append([(row[0][0], f"{cell.cell_id} [{source}]"), *row[1:]])
    out = []
    for p in range(0, len(rows), per_page):
        page = rows[p : p + per_page]
        width = max(len(r) for r in page) * tile
        sheet = Image.new("RGB", (width, len(page) * (tile + 14)), "white")
        draw = ImageDraw.Draw(sheet)
        for i, row in enumerate(page):
            y = i * (tile + 14)
            draw.text((2, y), row[0][1], fill=(0, 0, 0))
            for j, (rgb, label) in enumerate(row):
                sheet.paste(Image.fromarray(rgb).resize((tile, tile)), (j * tile, y + 14))
                if j:
                    draw.text((j * tile + 2, y + 16), label, fill=(255, 255, 0))
        path = out_png.with_name(f"{out_png.stem}_p{p // per_page + 1}{out_png.suffix}")
        path.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(path)
        out.append(path)
    return out


def cmd_sheet(args: argparse.Namespace) -> None:
    for path in contact_sheet(args.round_dir, args.png):
        print(path)


def cmd_distances(args: argparse.Namespace) -> None:
    cfg = yaml.safe_load(CROPS_CONFIG.read_text())
    names = {k: v["ned_name"] for k, v in cfg["distances"].items()}
    print(yaml.safe_dump({"distances": nedd_distances(args.nedd, names)}, sort_keys=True))


def cmd_coverage(args: argparse.Namespace) -> None:
    table, gaps = coverage(cr.load_rubrics(), load_config(), args.manifest)
    text = table + "\n\n## Gaps for the library\n\n" + "\n".join(f"- {g}" for g in gaps) + "\n"
    if args.write:
        args.write.write_text(text)
    print(text)


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("distances")
    p.add_argument("--nedd", type=Path, required=True, help="NED-D CSV (ned.ipac.caltech.edu)")
    p.set_defaults(fn=cmd_distances)
    p = sub.add_parser("coverage")
    p.add_argument("--manifest", type=Path, default=cm.HIRES_DIR / "manifest.json")
    p.add_argument("--write", type=Path, default=None)
    p.set_defaults(fn=cmd_coverage)
    p = sub.add_parser("sheet")
    p.add_argument("--round-dir", type=Path, required=True)
    p.add_argument("--png", type=Path, required=True)
    p.set_defaults(fn=cmd_sheet)
    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
