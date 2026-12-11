from hashlib import sha256
import json

import numpy as np
import pytest

from tools.realism_loop.verify_native_capture import verify_pair


def capture(root, tag, signed_zero=False, declared_pressure=(), crop_origin=17):
    root.mkdir()
    frame = {
        "tag": tag,
        "shape": [3, 32, 32],
        "activeSlots": 2,
        "pressure": list(declared_pressure),
        "crop": {"x": crop_origin, "y": 17, "width": 2, "height": 2},
    }
    for name in ("macroHash", "baseHash", "residualHash", "obsHash", "weightsHash", "lutHash"):
        frame[name] = "same pinned input"

    def write(name, artifact, digest, words):
        data = np.asarray(words, dtype="<u4").tobytes()
        (root / name).write_bytes(data)
        frame[artifact] = name
        frame[digest] = sha256(data).hexdigest()

    # Four 16-pixel tiles. Native count two, effective cap one, cursor two in tile zero.
    write("census.u32", "censusFile", "metaHash",
          [2, 0, 0, 0, 0, 0, 0, 0, 8193, 0, 0, 0, 2, 0, 0, 0, 0, 1, 1, 1])
    write("raster.f32", "file", "rasterSha256", np.zeros((3, 32, 32)))
    values = np.zeros((2, 2, 4), dtype=np.uint32)
    if signed_zero:
        values[0, 0, 2] = 0x80000000
    write("fg.f32", "emissionFile", "emissionHash", values)
    (root / "result.json").write_text(json.dumps({
        "size": 32, "runnerComplete": True, "errors": [], "frames": [frame],
    }))
    return root


def test_signed_zero_differs_and_mask_applies_to_crop(tmp_path):
    left = capture(tmp_path / "left", "off", declared_pressure=[0])
    right = capture(tmp_path / "right", "repeat", signed_zero=True, declared_pressure=[0])
    result = verify_pair(left, "off", right, "repeat")
    assert result["excluded_tiles"] == [0]
    assert result["buffers"]["raster"]["words_compared"] == 2304
    assert result["buffers"]["foreground"] == {"words_compared": 16, "changed_words": 1}
    assert not result["exact_replay"]
    excluded_crop = verify_pair(left, "off", right, "repeat", extra_tiles=[3])
    assert excluded_crop["buffers"]["foreground"]["words_compared"] == 0
    assert not excluded_crop["exact_replay"]


def test_census_has_priority_over_declared_pressure(tmp_path):
    left = capture(tmp_path / "left", "off", declared_pressure=[0])
    right = capture(tmp_path / "right", "repeat")
    with pytest.raises(ValueError, match="Declared pressure differs"):
        verify_pair(left, "off", right, "repeat")
    (right / "census.u32").write_bytes(bytes(80))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_pair(left, "off", right, "repeat")


def test_distinct_transport_crop_is_rejected(tmp_path):
    left = capture(tmp_path / "left", "off", declared_pressure=[0])
    right = capture(tmp_path / "right", "repeat", declared_pressure=[0], crop_origin=18)
    with pytest.raises(ValueError, match="crop differs"):
        verify_pair(left, "off", right, "repeat")


@pytest.mark.parametrize(("word", "match"), [
    (0x7fc00000, "Non-finite Float32 artifact"),
    (0x7f800000, "Non-finite Float32 artifact"),
])
def test_exact_nonfinite_words_do_not_pass(tmp_path, word, match):
    root = capture(tmp_path / "capture", "off", declared_pressure=[0])
    raw = np.full(16, word, dtype="<u4").tobytes()
    (root / "fg.f32").write_bytes(raw)
    config = root / "result.json"
    manifest = json.loads(config.read_text())
    manifest["frames"][0]["emissionHash"] = sha256(raw).hexdigest()
    config.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match=match):
        verify_pair(root, "off", root, "off")


def test_optional_sideband_can_be_required(tmp_path):
    root = capture(tmp_path / "capture", "off", declared_pressure=[0])
    with pytest.raises(ValueError, match="Missing buffer.*transmission"):
        verify_pair(root, "off", root, "off", required_buffers=["transmission"])
