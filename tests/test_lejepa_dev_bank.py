"""DEV bank admission checks on small files without opening astronomical data."""

import json

import pytest

from galaxy_jepa.data.splits import assignment_unit
from tools.realism_loop.lejepa_dev_bank import inputs, sha256


@pytest.fixture
def dev_bank_paths(tmp_path):
    obj = next(
        value for value in map(str, range(100, 200))
        if assignment_unit(value, 0, salt="probe") < 0.70
        and assignment_unit(value, 1729, salt="s0_splats_gz2") < 0.50
    )
    frozen = tmp_path / "frozen.json"
    frozen.write_text(json.dumps({
        "min_dev_holdout_separation_arcsec": 120,
        "entries": [{"object_id": "9", "ra": 0, "dec": 0}],
    }))
    native = tmp_path / "native.fits"
    native.write_bytes(b"fixture observed bytes")
    synthetic = tmp_path / "render"
    synthetic.mkdir()
    render = synthetic / f"{obj}.fits"
    render.write_bytes(b"fixture synthetic bytes")
    cohort = tmp_path / "cohort.json"
    cohort.write_text(json.dumps({
        "splat_frozen_manifest_sha256": sha256(frozen),
        "entries": [{
            "object_id": obj, "split": "DEV", "probe_split": "train", "ra": 15, "dec": 0,
            "native_path": "native.fits", "native_sha256": sha256(native),
        }],
    }))
    forward = tmp_path / "forward.json"
    forward.write_text(json.dumps([{"id": obj, "mode_b_sha256": sha256(render)}]))
    return cohort, frozen, synthetic, forward, obj


@pytest.mark.unit
def test_admission_requires_the_forward_product_digest(dev_bank_paths):
    cohort, frozen, synthetic, forward, obj = dev_bank_paths
    assert inputs(cohort, frozen, synthetic, forward)[0] == [obj]
    (synthetic / f"{obj}.fits").write_bytes(b"different")
    with pytest.raises(ValueError, match="differs"):
        inputs(cohort, frozen, synthetic, forward)


@pytest.mark.unit
def test_admission_recomputes_separation_and_rejects_native_path_escape(dev_bank_paths):
    cohort, frozen, synthetic, forward, _ = dev_bank_paths
    data = json.loads(cohort.read_text())
    data["entries"][0].update(ra=0.003, frozen_nearest_centre_arcsec=900.0)
    cohort.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="DEV split"):
        inputs(cohort, frozen, synthetic, forward)

    data["entries"][0].update(ra=15, native_path="../private.fits")
    cohort.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="outside"):
        inputs(cohort, frozen, synthetic, forward)
