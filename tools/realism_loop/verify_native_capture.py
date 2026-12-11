"""Verify exact native raster and transport replay outside declared pressure tiles."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


BUFFERS = {
    "raster": ("file", "rasterSha256"),
    "foreground": ("emissionFile", "emissionHash"),
    "transmission": ("transmissionFile", "transmissionHash"),
}
FIXED_INPUT_HASHES = (
    "macroHash", "baseHash", "residualHash", "obsHash", "weightsHash", "lutHash",
)


def read_words(root, frame, filename, digest, expected_words):
    name = frame[filename]
    if Path(name).name != name:
        raise ValueError(f"Expected an artifact directly in the capture directory: {name}")
    expected_bytes = 4 * expected_words
    with (root / name).open("rb") as stream:
        raw = stream.read(expected_bytes + 1)
    if len(raw) != expected_bytes:
        raise ValueError(f"Wrong artifact size: {name}")
    if sha256(raw).hexdigest() != frame[digest]:
        raise ValueError(f"SHA-256 mismatch: {name}")
    return np.frombuffer(raw, dtype="<u4")


def load_capture(root):
    manifest = json.loads((root / "result.json").read_text())
    size = manifest["size"]
    if (type(size) is not int or size < 16 or size % 16
            or manifest.get("runnerComplete") is not True
            or manifest.get("fatal") or manifest["errors"]):
        raise ValueError(f"Incomplete, failed, or unsupported capture: {root}")
    frames = {frame["tag"]: frame for frame in manifest["frames"]}
    if len(frames) != len(manifest["frames"]):
        raise ValueError(f"Duplicate frame tags: {root}")
    return size, manifest.get("bands"), frames


def census(root, frame, size):
    tiles = (size // 16) ** 2
    words = read_words(root, frame, "censusFile", "metaHash", tiles * 5)
    raw_counts = words[:2 * tiles].reshape(-1, 2).sum(axis=1, dtype=np.uint64)
    packed = words[2 * tiles:3 * tiles]
    cursors = words[3 * tiles:4 * tiles]
    offsets = words[4 * tiles:].astype(np.uint64)
    capacity = packed & 0x1fff
    if (
        not np.array_equal(packed >> 13, np.minimum(capacity, cursors))
        or np.any(cursors > raw_counts)
        or np.any(raw_counts > frame["activeSlots"])
        or np.any(capacity > raw_counts)
        or np.any(capacity > 4096)
        or np.any((capacity == 0) & (cursors != 0))
        or offsets[0] != 0
        or np.any((offsets + capacity)[:-1] > offsets[1:])
    ):
        raise ValueError(f"Inconsistent native census: {frame['censusFile']}")
    pressure = np.flatnonzero(cursors > capacity).tolist()
    if any(type(tile) is not int for tile in frame["pressure"]) or frame["pressure"] != pressure:
        raise ValueError(f"Declared pressure differs from native census: {frame['censusFile']}")
    return words, pressure


def crop_slices(frame, size):
    crop = frame.get("crop", {"x": 0, "y": 0, "width": size, "height": size})
    x, y, width, height = (crop[k] for k in ("x", "y", "width", "height"))
    if (any(type(v) is not int for v in (x, y, width, height))
            or min(x, y) < 0 or min(width, height) < 1
            or x + width > size or y + height > size):
        raise ValueError(f"Out-of-bounds transport readback crop: {crop}")
    return slice(y, y + height), slice(x, x + width)


def verify_pair(left_root, left_tag, right_root, right_tag, extra_tiles=(), required_buffers=()):
    """Compare matching captured states. Additional exclusions come from the fixed protocol."""
    size, bands, left_frames = load_capture(left_root)
    right_size, right_bands, right_frames = load_capture(right_root)
    left, right = left_frames[left_tag], right_frames[right_tag]
    if (size != right_size or bands != right_bands
            or left["shape"] != [3, size, size] or right["shape"] != left["shape"]):
        raise ValueError("Capture raster dimensions or ordered bands differ")
    left_census, left_pressure = census(left_root, left, size)
    right_census, right_pressure = census(right_root, right, size)
    excluded = sorted(set(left_pressure) | set(right_pressure) | set(extra_tiles))
    tiles_per_row = size // 16
    coverage = np.ones((size, size), dtype=bool)
    for tile in excluded:
        if type(tile) is not int or not 0 <= tile < tiles_per_row**2:
            raise ValueError(f"Out-of-bounds pressure tile: {tile}")
        y, x = divmod(tile, tiles_per_row)
        coverage[16 * y:16 * (y + 1), 16 * x:16 * (x + 1)] = False
    if not coverage.any():
        raise ValueError("Pressure exclusion masks the full frame")

    buffers = {}
    for kind, (name, digest) in BUFFERS.items():
        if (name in left) != (name in right) or (kind in required_buffers and name not in left):
            raise ValueError(f"Missing buffer for one capture: {kind}")
        if name not in left:
            continue
        if kind == "raster":
            mask = coverage
            layout = (3, size, size)
        else:
            region = crop_slices(left, size)
            if region != crop_slices(right, size):
                raise ValueError("Transport readback crop differs")
            mask = coverage[region]
            layout = (*mask.shape, 4)
        count = int(np.prod(layout))
        before = read_words(left_root, left, name, digest, count).reshape(layout)
        after = read_words(right_root, right, name, digest, count).reshape(layout)
        if not np.isfinite(before.view("<f4")).all() or not np.isfinite(after.view("<f4")).all():
            raise ValueError(f"Non-finite Float32 artifact: {kind}")
        if kind != "raster":
            before, after = before.transpose(2, 0, 1), after.transpose(2, 0, 1)
        before, after = before[:, mask], after[:, mask]
        buffers[kind] = {
            "words_compared": int(before.size),
            "changed_words": int(np.count_nonzero(before != after)),
        }
    inputs_match = all(left[k] == right[k] for k in FIXED_INPUT_HASHES)
    census_match = bool(np.array_equal(left_census, right_census))
    return {
        "excluded_tiles": excluded,
        "inputs_match": inputs_match,
        "census_match": census_match,
        "buffers": buffers,
        "exact_replay": inputs_match and census_match and "raster" in buffers
        and all(row["words_compared"] and row["changed_words"] == 0 for row in buffers.values()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left_capture", type=Path)
    parser.add_argument("left_tag")
    parser.add_argument("right_capture", type=Path)
    parser.add_argument("right_tag")
    parser.add_argument("--exclude-tile", action="append", type=int, default=[])
    parser.add_argument("--require-buffer", action="append", choices=tuple(BUFFERS), default=[])
    args = parser.parse_args()
    try:
        report = verify_pair(
            args.left_capture, args.left_tag, args.right_capture, args.right_tag,
            args.exclude_tile, args.require_buffer,
        )
    except (KeyError, OSError, TypeError, ValueError) as exc:
        parser.exit(2, f"Invalid capture: {exc}\n")
    print(json.dumps(report, indent=2))
    return 0 if report["exact_replay"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
