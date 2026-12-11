"""Bound the two witnessed peaks' own radial correction on archived S6 support."""
import json
from pathlib import Path
import sys

import numpy as np

from localize import MODE2_AREA, mode2_foreground, signed_curvature
from screen import CASES, H, W, load, mask_for_triplet, require, resident, verify_repeat
from source_witness import geometry
from verify import budget


def bound(frame, slot, keep):
    record = resident(frame, slot)
    if record is None:
        require(not (frame["sorted"][1::2] == slot).any(), "Sorted point missing projection")
        return np.zeros(3), np.zeros(3), 0
    packed, residual, projected = record
    require(projected[19] & 7 == 4 and projected[11] == 0, "Wrong point ABI")
    require(((packed[3] >> 12) & 3) == 2 and (packed[3] & (2 << 14)) == 0,
            "Point outside candidate provenance or foreground scope")
    require(frame["gpu-obs"][62] == 2 and frame["gpu-obs"].view("<f4")[48] > .5,
            "Frame outside Mode 2 pinhole scope")
    position = (packed[:3].view("<f4") + residual[:3].view("<f4")).astype(float)
    depth, camera = geometry(position, frame["gpu-obs"].view("<f4").astype(float))
    factor = depth**2 / np.dot(camera, camera)
    values = projected.view("<f4").astype(float)
    yy, xx = np.indices((H, W))
    q = ((xx + .5 - values[0])**2 + (yy + .5 - values[1])**2) * values[2]
    hit = (q <= values[3]) & keep
    offsets = np.cumsum(np.r_[0, frame["retained"]]).astype(int)
    ordered = frame["sorted"].reshape(-1, 2)
    touched = np.unique((yy[hit] // 16) * (W // 16) + xx[hit] // 16)
    require((frame["counts"][touched].sum(axis=1) == budget(*frame["counts"][touched].T)).all(),
            "Point footprint unexpectedly uses single-tile quota compensation")
    for tile in touched:
        require(slot in ordered[offsets[tile]:offsets[tile + 1], 1], "Point not retained in a footprint tile")
    v = q[hit]
    envelope = 1.32 * np.exp(-.75 * v) + .0432 * np.exp(-.18 * v)
    intrinsic = values[16:19, None] * envelope * (float(MODE2_AREA) * (1.0 - factor))
    terminal = frame["transmission"][:3, hit].view("<f4")
    guaranteed = terminal.max(axis=0) >= .0015
    low = (intrinsic * terminal * guaranteed * (1.0 - 1e-5)).sum(axis=1)
    high = (intrinsic * (1.0 + 1e-5)).sum(axis=1)
    return low, high, int(hit.sum())


def triplet(frames, centre):
    keep = mask_for_triplet(frames, centre)
    verify_repeat(frames, centre, keep)
    observed = float(signed_curvature(mode2_foreground(frames, centre, "observer"))[keep].sum())
    delta = np.zeros(2)
    terms = []
    for slot, _, _, _ in CASES:
        for pose, multiplier in ((centre - 1, -1), (centre, 2), (centre + 1, -1)):
            low, high, pixels = bound(frames["observer", pose], slot, keep)
            interval = sorted([multiplier * low.sum(), multiplier * high.sum()])
            delta += interval
            terms.append(dict(slot=slot, pose=pose, pixels=pixels, correction=interval))
    return dict(centre=centre, observed_strict_signed_raster_curvature=observed,
                two_point_correction_interval=delta.tolist(),
                two_point_counterfactual_curvature=(observed + delta).tolist(), terms=terms)


if __name__ == "__main__":
    frames, manifest, _, _ = load(Path(sys.argv[1]), "archive")
    print(json.dumps(dict(manifest_sha256=manifest, windows=[
        triplet(frames, centre) for _, centre, _, _ in CASES]), indent=2))
