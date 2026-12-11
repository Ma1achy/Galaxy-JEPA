"""Planted-fault calibration set: each fault is deterministic, graded and on target.

Synthetic data only: an exponential disc convolved with a Gaussian SDSS-like PSF, white sky
noise at SDSS sigma, two field stars, and an optional red absorbing lane.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parents[1] / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from realism_loop import fault_inject as fi  # noqa: E402

SKY = np.array([0.0007, 0.0011, 0.0018])
SIGMA = np.array([0.016, 0.026, 0.044])
PSF_FWHM_ARCSEC = 1.32


def _gauss(yy: np.ndarray, xx: np.ndarray, y0: float, x0: float, s: float) -> np.ndarray:
    g = np.exp(-((yy - y0) ** 2 + (xx - x0) ** 2) / (2 * s * s))
    return g / g.sum()


def synthetic_base(seed: int = 0, lane: bool = False) -> np.ndarray:
    from scipy.ndimage import gaussian_filter

    rng = np.random.default_rng(seed)
    n = fi.STAMP_PX
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float64)
    c = (n - 1) / 2
    th = math.radians(30)
    u = (xx - c) * math.cos(th) + (yy - c) * math.sin(th)
    v = -(xx - c) * math.sin(th) + (yy - c) * math.cos(th)
    rad = np.hypot(u, v / 0.6)
    disc = np.exp(-rad / 7.0)
    disc /= disc.sum()
    colours = np.array([10 ** (0.4 * -0.7), 1.0, 10 ** (0.4 * 0.35)])  # g - r 0.7, r - i 0.35
    flux_r = 400.0
    psf_sigma = PSF_FWHM_ARCSEC / fi.FWHM_PER_SIGMA / fi.PIXEL_SCALE
    out = np.empty((3, n, n))
    for b in range(3):
        img = disc * flux_r * colours[b]
        if lane:
            img = img * np.where((v > 2.0) & (v < 6.0), (0.45, 0.6, 0.7)[b], 1.0)
        img = gaussian_filter(img, psf_sigma)
        for y0, x0, f in ((40.3, 52.6, 60.0), (205.7, 190.2, 30.0)):
            img += _gauss(yy, xx, y0, x0, psf_sigma) * f * (0.8, 1.0, 1.1)[b]
        out[b] = img + SKY[b] + rng.standard_normal((n, n)) * SIGMA[b]
    return out.astype(np.float32)


@pytest.fixture(scope="module")
def base() -> np.ndarray:
    return synthetic_base()


@pytest.fixture(scope="module")
def decomp(base: np.ndarray) -> fi.Decomposition:
    return fi.decompose(base)


@pytest.fixture(scope="module")
def planted(base: np.ndarray, decomp: fi.Decomposition) -> dict[tuple[str, str], fi.Planted]:
    r50 = fi.measure(base, decomp)["r50_px"]
    out = {}
    for fault in fi.DEFAULT_FAULTS:
        if fault == "stars_missing":
            continue
        for sev in fi.SEVERITIES:
            try:
                out[(fault, sev)] = fi.plant_fault(base, decomp, fault, sev, 1234, r50)
            except fi.FaultNotApplicableError:
                continue
    # On this base the 0.8" and 0.5" sharpening rungs are past the reachable floor: the only gap.
    wanted = {(f, v) for f in fi.DEFAULT_FAULTS if f != "stars_missing" for v in fi.SEVERITIES}
    assert wanted - set(out) == {("psf_sharp", "moderate"), ("psf_sharp", "gross")}
    return out


def _effect(base: np.ndarray, d: fi.Decomposition, fault: str, p: fi.Planted) -> dict:
    ref = fi.measure(base, d, p.exclude)
    return fi.compare(ref, fi.measure(p.chw, d, p.exclude), fault, p.params)


def test_decomposition_finds_galaxy_stars_and_noise(decomp: fi.Decomposition) -> None:
    np.testing.assert_allclose(decomp.sky, SKY, atol=0.3 * SIGMA.max())
    np.testing.assert_allclose(decomp.sigma, SIGMA, rtol=0.05)
    assert len(decomp.stars) == 2
    assert decomp.psf_source.startswith("field_stars")
    assert decomp.psf_fwhm_arcsec[1] == pytest.approx(PSF_FWHM_ARCSEC, rel=0.08)
    assert abs(decomp.centroid[0] - 127.5) < 1 and abs(decomp.centroid[1] - 127.5) < 1


@pytest.mark.parametrize("fault", [*fi.FAULT_TYPES, "star_control"])
def test_each_fault_is_deterministic(
    base: np.ndarray, decomp: fi.Decomposition, fault: str
) -> None:
    r50 = fi.measure(base, decomp)["r50_px"]
    if fault == "star_control":
        a, b = (fi.plant_matched_star(base, decomp, 99) for _ in range(2))
    else:
        lane_base = synthetic_base(seed=3, lane=True)
        img = lane_base if fault == "dust_removed" else base
        d = fi.decompose(lane_base) if fault == "dust_removed" else decomp
        sev = {"stars_missing": "gross", "psf_sharp": "mild"}.get(fault, "moderate")
        a, b = (fi.plant_fault(img, d, fault, sev, 99, r50) for _ in range(2))
    np.testing.assert_array_equal(a.chw, b.chw)
    assert a.chw.dtype == np.float32 and a.chw.shape == base.shape


def test_faults_leave_off_target_properties_within_tolerance(
    base: np.ndarray, decomp: fi.Decomposition, planted: dict
) -> None:
    bad = {
        k: e["off_target_violations"]
        for k, p in planted.items()
        if (e := _effect(base, decomp, k[0], p))["off_target_violations"]
    }
    assert not bad


@pytest.mark.parametrize("fault", ["compactness", "splat_blobs", "psf_soft", "psf_sharp"])
def test_flux_conserving_faults_conserve_flux(
    base: np.ndarray, decomp: fi.Decomposition, planted: dict, fault: str
) -> None:
    for sev in fi.SEVERITIES:
        if (fault, sev) in planted:
            ratios = _effect(base, decomp, fault, planted[(fault, sev)])["flux_ratio"]
            np.testing.assert_allclose(ratios, 1.0, atol=0.01)


def test_colour_hits_target_and_touches_only_g(
    base: np.ndarray, decomp: fi.Decomposition, planted: dict
) -> None:
    for direction in ("colour_bluer", "colour_redder"):
        for sev in fi.SEVERITIES:
            p = planted[(direction, sev)]
            eff = _effect(base, decomp, direction, p)
            assert eff["delta_g_minus_r"] == pytest.approx(
                p.params["delta_g_minus_r_mag"], abs=0.003
            )
            np.testing.assert_array_equal(p.chw[1:], base[1:])
    # Field stars are not recoloured.
    p = planted[("colour_redder", "gross")]
    sy, sx = decomp.stars[0]["peak_px"]
    assert p.chw[0, sy, sx] == base[0, sy, sx]


def _ladder(base, decomp, planted, fault, key):
    return [
        _effect(base, decomp, fault, planted[(fault, s)])[key]
        for s in fi.SEVERITIES
        if (fault, s) in planted
    ]


def _separated(values: list[float], margin: float, decreasing: bool = False) -> bool:
    steps = np.diff(values) * (-1 if decreasing else 1)
    return bool(np.all(steps > margin))


def test_severity_ladders_are_monotone_and_on_target(
    base: np.ndarray, decomp: fi.Decomposition, planted: dict
) -> None:
    r50 = _ladder(base, decomp, planted, "compactness", "r50_ratio")
    np.testing.assert_allclose(r50, [0.85, 0.70, 0.50], atol=0.03)

    soft = _ladder(base, decomp, planted, "psf_soft", "star_fwhm_arcsec")
    assert _separated(soft, 0.3)
    np.testing.assert_allclose(soft, [1.7, 2.2, 3.0], rtol=0.10)

    sharp = _ladder(base, decomp, planted, "psf_sharp", "star_fwhm_arcsec")
    base_fwhm = fi.measure(base, decomp)["star_fwhm_arcsec"]
    assert _separated([base_fwhm, *sharp], 0.15, decreasing=True)
    assert sharp[0] == pytest.approx(1.1, abs=0.05)
    assert planted[("psf_sharp", "mild")].params["target_reachable"]

    sky = [e[1] for e in _ladder(base, decomp, planted, "noise_clean", "sky_sigma_ratio")]
    np.testing.assert_allclose(sky, [0.70, 0.40, 0.10], atol=0.03)

    length = [e[1] for e in _ladder(base, decomp, planted, "noise_texture", "acf_length_px")]
    np.testing.assert_allclose(length, [1.0, 2.0, 4.0], rtol=0.2)

    blobs = [planted[("splat_blobs", s)].extra["fractional_rms_measured"] for s in fi.SEVERITIES]
    assert blobs[0] < blobs[1] < blobs[2]
    np.testing.assert_allclose(blobs, [0.02, 0.05, 0.10], rtol=0.25)

    stars = [
        planted[("star_oversharp", s)].extra["injected_star_fwhm_arcsec"] for s in fi.SEVERITIES
    ]
    targets = [f * decomp.psf_fwhm_arcsec[1] for f in (0.75, 0.55, 0.35)]
    np.testing.assert_allclose(stars, targets, rtol=0.05)
    assert _separated(stars, 0.15, decreasing=True)


def test_noise_texture_keeps_sigma(
    base: np.ndarray, decomp: fi.Decomposition, planted: dict
) -> None:
    for sev in fi.SEVERITIES:
        ratios = _effect(base, decomp, "noise_texture", planted[("noise_texture", sev)])[
            "sky_sigma_ratio"
        ]
        np.testing.assert_allclose(ratios, 1.0, atol=0.02)


def test_stars_missing_removes_faintest_first(base: np.ndarray, decomp: fi.Decomposition) -> None:
    r50 = fi.measure(base, decomp)["r50_px"]
    removed = []
    with pytest.raises(fi.FaultNotApplicableError, match="same as the rung below"):
        fi.plant_fault(base, decomp, "stars_missing", "moderate", 7, r50)
    for sev in ("mild", "gross"):
        p = fi.plant_fault(base, decomp, "stars_missing", sev, 7, r50)
        removed.append(p.params["n_stars_removed"])
        assert p.extra["removed_star_residual_peak_snr"] < 5.0
        assert not fi.compare(fi.measure(base, decomp), fi.measure(p.chw, decomp), "stars_missing")[
            "off_target_violations"
        ]
    assert removed == [1, 2]


def test_star_control_matches_base_psf(base: np.ndarray, decomp: fi.Decomposition) -> None:
    p = fi.plant_matched_star(base, decomp, 5)
    assert p.extra["injected_star_fwhm_arcsec"] == pytest.approx(
        decomp.psf_fwhm_arcsec[1], rel=0.03
    )
    sharp = fi.plant_fault(base, decomp, "star_oversharp", "gross", 5, 10.0)
    assert sharp.params["site_yx"] == p.params["site_yx"]


def test_dust_fill_is_graded_on_a_lane() -> None:
    lane_base = synthetic_base(seed=3, lane=True)
    d = fi.decompose(lane_base)
    r50 = fi.measure(lane_base, d)["r50_px"]
    fills = [
        fi.plant_fault(lane_base, d, "dust_removed", s, 1, r50).extra[
            "lane_deficit_filled_fraction"
        ]
        for s in fi.SEVERITIES
    ]
    assert 0 < fills[0] < fills[1] < fills[2]


def test_zero_filled_base_is_refused() -> None:
    arr = synthetic_base(seed=4)
    arr[:, :, :40] = 0.0
    with pytest.raises(ValueError, match="exactly zero"):
        fi.decompose(arr)


# --------------------------------------------------------------------------- HOLDOUT + build


def _bench(tmp_path: Path) -> tuple[Path, Path]:
    bench = tmp_path / "bench"
    (bench / "cutouts_f32").mkdir(parents=True)
    entries = []
    for i, (split, cat) in enumerate(
        [("DEV", "spirals"), ("DEV", "ellipticals"), ("HOLDOUT", "spirals"), ("DEV", "spirals")]
    ):
        oid = str(1237600000000000000 + i)
        uid = f"sdss_{cat}_{oid}"
        rel = f"cutouts_f32/{uid}.npy"
        if split == "DEV":
            np.save(bench / rel, synthetic_base(seed=10 + i))
        entries.append(
            {
                "uid": uid,
                "object_id": oid,
                "category": cat,
                "survey": "sdss_dr17",
                "pixel_scale_arcsec": 0.396,
                "split": split,
                "npy_path": rel,
                "petroRad_r": 10.0,
                "modelMag_r": 16.0,
                "specz": 0.03,
            }
        )
    manifest = bench / "manifest.json"
    manifest.write_text(json.dumps({"entries": entries}))
    return bench, manifest


def test_holdout_bases_are_refused(tmp_path: Path) -> None:
    bench, manifest = _bench(tmp_path)
    dev, holdout = fi.load_dev_entries(manifest)
    assert all(e["split"] == "DEV" for e in dev)
    holdout_uid = "sdss_spirals_1237600000000000002"
    assert holdout_uid in holdout and "1237600000000000002" in holdout
    with pytest.raises(fi.HoldoutRefusedError):
        fi.select_real_bases(dev, 1, 0, holdout, base_ids=[holdout_uid])
    with pytest.raises(fi.HoldoutRefusedError):
        fi.select_real_bases(dev, 1, 0, holdout, base_ids=["1237600000000000002"])
    raw = json.loads(manifest.read_text())["entries"]
    with pytest.raises(fi.HoldoutRefusedError):
        fi.load_real_base(next(e for e in raw if e["split"] == "HOLDOUT"), bench)
    renders = tmp_path / "renders"
    renders.mkdir()
    np.save(renders / "1237600000000000002.npy", synthetic_base(seed=1))
    with pytest.raises(fi.HoldoutRefusedError):
        fi.load_render_bases([renders], holdout)
    # Selection never yields a HOLDOUT entry.
    assert all(e["split"] == "DEV" for e in fi.select_real_bases(dev, 3, 0, holdout))


def test_empty_render_dir_fails_loudly(tmp_path: Path) -> None:
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError):
        fi.load_render_bases([tmp_path / "empty"], frozenset())


def test_build_is_seeded_and_deterministic(tmp_path: Path) -> None:
    bench, manifest = _bench(tmp_path)
    renders = tmp_path / "renders"
    renders.mkdir()
    np.save(renders / "toy_render.npy", synthetic_base(seed=21))
    kwargs = dict(
        n_bases=2,
        seed=5,
        render_dirs=[renders],
        faults=("colour_bluer", "noise_texture"),
        manifest_path=manifest,
        bench_dir=bench,
    )
    m1 = fi.build(tmp_path / "out1", **kwargs)
    m2 = fi.build(tmp_path / "out2", **kwargs)
    assert m1["n_bases"] == {"real": 2, "render": 1}
    ids = [it["id"] for it in m1["items"]]
    assert ids == [it["id"] for it in m2["items"]] and len(set(ids)) == len(ids)
    for it in m1["items"]:
        a = np.load(tmp_path / "out1" / it["array_path"])
        np.testing.assert_array_equal(a, np.load(tmp_path / "out2" / it["array_path"]))
        assert it["base_kind"] in ("real", "render")
        assert "HOLDOUT" not in json.dumps(it["base_meta"])
    kinds = {(it["fault_type"], it["severity"]) for it in m1["items"]}
    assert ("clean", "none") in kinds and ("colour_bluer", "gross") in kinds
    assert json.loads((tmp_path / "out1" / "manifest.json").read_text())["seed"] == 5
    with pytest.raises(FileExistsError):
        fi.build(tmp_path / "out1", **kwargs)


def test_cli_rejects_contradictory_render_flags(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        fi.main(
            ["build", "--no-renders", "--render-dir", str(tmp_path), "--out", str(tmp_path / "o")]
        )
