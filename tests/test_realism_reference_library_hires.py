"""Offline tests for the hi-res real reference library builder (no network: fetches are mocked)."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parents[1] / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from realism_loop import reference_library as rl  # noqa: E402


def _spec(eid: str, ra: float = 10.0, dec: float = 10.0) -> rl.Spec:
    return rl.Spec(
        eid,
        "fake",
        "legacy_dr10",
        eid,
        ra,
        dec,
        "elliptical",
        ("nucleus",),
        64,
        0.262,
        ("g", "r", "z"),
    )


def _guard(ra: float = 100.0, dec: float = -50.0, fov_deg: float = 0.03) -> rl.HoldoutGuard:
    half = np.array([fov_deg * 3600 * np.sqrt(2) / 2])
    return rl.HoldoutGuard(["holdout_x"], np.array([ra]), np.array([dec]), half)


class CountingFetcher:
    def __init__(self, fail_ids: set[str] = frozenset()):
        self.calls: list[str] = []
        self.fail_ids = set(fail_ids)

    def __call__(self, spec: rl.Spec, http) -> rl.Fetched:
        self.calls.append(spec.id)
        if spec.id in self.fail_ids:
            raise rl.FetchError("simulated outage")
        data = np.random.default_rng(0).normal(1.0, 0.1, (3, 64, 64)).astype(np.float32)
        if spec.id.startswith("junk"):
            data[:, :40] = np.nan
        return rl.Fetched(
            data,
            spec.bands,
            0.262,
            "nanomaggies per pixel",
            "https://example/x",
            "legacy",
            b"\xff\xd8jpeg",
            ".jpg",
        )


def _build(tmp_path, specs, fetcher, guard=None):
    return rl.build(
        tmp_path,
        specs=specs,
        guard=guard or _guard(),
        http=object(),
        fetchers={"fake": fetcher},
        include_sdss=False,
        log=lambda _: None,
    )


def test_second_build_makes_no_fetches_and_manifest_shape_is_exact(tmp_path):
    specs = [_spec("a"), _spec("b", 20.0)]
    fetcher = CountingFetcher()
    _build(tmp_path, specs, fetcher)
    assert fetcher.calls == ["a", "b"]
    _build(tmp_path, specs, fetcher)
    assert fetcher.calls == ["a", "b"]

    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert list(manifest) == ["images"]
    for row in manifest["images"]:
        assert tuple(row) == rl.MANIFEST_KEYS
        arr = np.load(tmp_path / row["path"])
        assert arr.dtype == np.float32 and arr.shape == (3, 64, 64)
        assert (tmp_path / row["composite_path"]).read_bytes().startswith(b"\xff\xd8")


def test_failed_entry_is_retried_and_the_rest_kept(tmp_path):
    specs = [_spec("a"), _spec("b", 20.0)]
    _build(tmp_path, specs, CountingFetcher(fail_ids={"b"}))
    assert rl.load_record(tmp_path, "b")["status"] == "failed"
    assert [r["id"] for r in json.loads((tmp_path / "manifest.json").read_text())["images"]] == [
        "a"
    ]

    resumed = CountingFetcher()
    _build(tmp_path, specs, resumed)
    assert resumed.calls == ["b"]
    assert len(json.loads((tmp_path / "manifest.json").read_text())["images"]) == 2


def test_mostly_nan_cutout_is_rejected_and_not_refetched(tmp_path):
    fetcher = CountingFetcher()
    _build(tmp_path, [_spec("junk")], fetcher)
    assert rl.load_record(tmp_path, "junk")["status"] == "rejected"
    assert not (tmp_path / "data" / "junk.npy").exists()
    _build(tmp_path, [_spec("junk")], fetcher)
    assert fetcher.calls == ["junk"]


def test_holdout_guard_blocks_overlapping_footprints(tmp_path):
    guard = _guard(ra=10.0, dec=10.0)
    near = _spec("near", 10.0 + 150 / 3600, 10.0)  # 150" away: inside the 120" margin + footprints
    far = _spec("far", 10.0 + 0.2, 10.0)
    assert guard.conflicts(near) == ["holdout_x"]
    assert guard.conflicts(far) == []
    fetcher = CountingFetcher()
    out = _build(tmp_path, [near, far], fetcher, guard)
    assert fetcher.calls == ["far"]
    assert "near" in out["blocked"]


def test_real_target_table_avoids_bench_holdout():
    if not rl.BENCH_MANIFEST.exists():
        pytest.skip("bench manifest not present")
    guard = rl.HoldoutGuard.from_manifest()
    m101 = rl.Spec(
        "m101",
        "legacy",
        "legacy_dr10",
        "M101",
        210.8023,
        54.3489,
        "grand_design_spiral",
        (),
        512,
        1.0,
    )
    assert guard.conflicts(m101)
    assert {s.id: guard.conflicts(s) for s in rl.build_specs() if guard.conflicts(s)} == {}


def test_manifest_rejects_unknown_tags(tmp_path):
    bad = rl.Spec(
        "bad", "fake", "legacy_dr10", "x", 1.0, 1.0, "elliptical", ("sparkles",), 64, 0.262
    )
    with pytest.raises(ValueError, match="unknown tags"):
        _build(tmp_path, [bad], CountingFetcher())


def _fits_bytes(data: np.ndarray) -> bytes:
    from astropy.io import fits

    hdul = fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(data.astype(">f4"), name="SCI")])
    h = hdul[1].header
    h.update(
        CTYPE1="RA---TAN",
        CTYPE2="DEC--TAN",
        CRVAL1=10.0,
        CRVAL2=10.0,
        CRPIX1=50.0,
        CRPIX2=40.0,
        CDELT1=-1e-5,
        CDELT2=1e-5,
    )
    buf = io.BytesIO()
    hdul.writeto(buf)
    return buf.getvalue()


class RangeServer:
    """Serves byte ranges of an in-memory file the way Apache does (multipart for >1 range)."""

    def __init__(self, blob: bytes):
        self.blob = blob
        self.requests = 0

    def get(self, url, *, headers=None, params=None, max_bytes=0, retries=0):
        self.requests += 1
        spans = [tuple(map(int, s.split("-"))) for s in headers["Range"][6:].split(",")]
        spans = [(a, min(b, len(self.blob) - 1)) for a, b in spans]
        if len(spans) == 1:
            a, b = spans[0]
            return rl.Response(
                206, {"Content-Range": f"bytes {a}-{b}/{len(self.blob)}"}, self.blob[a : b + 1]
            )
        body = b""
        for a, b in spans:
            body += (
                f"\r\n--BND\r\nContent-Type: application/fits\r\n"
                f"Content-Range: bytes {a}-{b}/{len(self.blob)}\r\n\r\n"
            ).encode()
            body += self.blob[a : b + 1]
        body += b"\r\n--BND--\r\n"
        return rl.Response(206, {"Content-Type": "multipart/byteranges; boundary=BND"}, body)


def test_multirange_cutout_matches_local_slice():
    data = np.arange(80 * 100, dtype=np.float32).reshape(80, 100)
    server = RangeServer(_fits_bytes(data))
    box, header = rl.remote_reference_band(server, "mem://x", 10.0, 10.0, 16)
    # CRPIX (50, 40) is 0-based (49, 39): the 16 px box starts at x=41, y=31.
    np.testing.assert_array_equal(box, data[31:47, 41:57])
    assert header["NAXIS1"] == 16
    edge, _ = rl.remote_reference_band(
        server, "mem://x", 10.0 + 45 * 1e-5 / np.cos(np.radians(10)), 10.0, 16
    )
    assert np.isnan(edge).any() and np.isfinite(edge).any()


def test_stretch_preview_is_rgb_uint8():
    chw = np.random.default_rng(1).normal(0, 1, (4, 32, 32)).astype(np.float32)
    rgb = rl.stretch_rgb(chw)
    assert rgb.shape == (32, 32, 3) and rgb.dtype == np.uint8
    assert rl.stretch_rgb(chw[:1]).shape == (32, 32, 3)


def test_built_library_rows_are_loadable_and_consistent():
    manifest_path = rl.OUT_DIR / "manifest.json"
    if not manifest_path.exists():
        pytest.skip("reference library not built here")
    rows = json.loads(manifest_path.read_text())["images"]
    assert len({r["id"] for r in rows}) == len(rows)
    for row in rows:
        assert tuple(row) == rl.MANIFEST_KEYS
        arr = np.load(rl.OUT_DIR / row["path"], mmap_mode="r")
        assert arr.dtype == np.float32 and arr.ndim == 3, row["id"]
        assert arr.shape[0] == len(row["bands"]), row["id"]
        if row["composite_path"]:
            assert (rl.OUT_DIR / row["composite_path"]).exists(), row["id"]
        assert set(row["elements"]) <= set(rl.ELEMENTS) and row["instrument"] in rl.INSTRUMENTS
