"""Offline exact-cap stratified omission witness for EXP-0289."""
from __future__ import annotations

import argparse
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np

DRAW_COUNT = 8192
SLOTS = (1 << 19) - 1
SEED = 4038
PHASE_TAG = np.uint64(0x41938B288C3EC371)
PRIORITY_TAG = np.uint64(0x91A4723866256323)
UINT64 = 1 << 64


def mix64(value):
    """SplitMix64 permutation, wrapping at 64 bits."""
    with np.errstate(over="ignore"):
        value = np.asarray(value, dtype=np.uint64) + np.uint64(0x9E3779B97F4A7C15)
        value = (value ^ (value >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        value = (value ^ (value >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return value ^ (value >> np.uint64(31))


def phase_for(seeds, tile, size):
    key = (np.asarray(seeds, dtype=np.uint64) << np.uint64(16)) | np.uint64(tile)
    limit = np.uint64(UINT64 % size)
    phase = mix64(key ^ PHASE_TAG)
    while np.any(phase < limit):
        rejected = phase < limit
        phase[rejected] = mix64(phase[rejected])
    return (phase % np.uint64(size)).astype(np.int64)


def allocate_quotas(counts, losses, phase):
    """Each phase selects an exact evenly spaced integer lattice of loss positions."""
    counts = np.asarray(counts, dtype=np.int64)
    phase = np.atleast_1d(phase)
    size = int(counts.sum())
    if np.any(counts < 0) or not 0 <= losses <= size or np.any((phase < 0) | (phase >= size)):
        raise ValueError("Counts, cap or phase is outside the eligible population")
    positions = (phase[:, None] + np.arange(losses) * size) // max(losses, 1)
    strata = np.searchsorted(counts.cumsum(), positions, side="right")
    return (strata[:, :, None] == np.arange(len(counts))).sum(axis=1)


def select_omissions(slots, strata, capacity, tile, seeds):
    slots = np.asarray(slots)
    strata = np.asarray(strata)
    size = len(slots)
    if not 0 <= capacity <= size or len(np.unique(slots)) != size or np.any((slots < 0) | (slots > SLOTS)):
        raise ValueError("Invalid capacity, slot or duplicate slot")
    if len(strata) != size or np.any((strata < 0) | (strata >= 8)):
        raise ValueError("Invalid population strata")
    seeds = np.atleast_1d(np.asarray(seeds, dtype=np.uint64))
    if not 0 <= tile < 65536 or np.any(seeds >= 1 << 32):
        raise ValueError("Tile or seed cannot be encoded into the selection key")
    losses = size - capacity
    if losses == 0:
        return np.empty((len(seeds), 0), dtype=np.int64)
    groups = [np.flatnonzero(strata == i) for i in range(8)]
    quotas = allocate_quotas([len(group) for group in groups], losses, phase_for(seeds, tile, size))
    chosen = np.empty((len(seeds), losses), dtype=np.int64)
    starts = np.cumsum(quotas, axis=1) - quotas
    for group_index, group in enumerate(groups):
        counts = quotas[:, group_index]
        rows = np.flatnonzero(counts)
        if not len(rows):
            continue
        max_count = int(counts.max())
        keys = ((seeds[rows, None] << np.uint64(19)) | slots[group].astype(np.uint64)) ^ PRIORITY_TAG
        priority = mix64(keys)
        highest = np.argpartition(priority, len(group) - max_count, axis=1)[:, -max_count:]
        order = np.argsort(np.take_along_axis(priority, highest, axis=1), axis=1)[:, ::-1]
        ranked = group[np.take_along_axis(highest, order, axis=1)]
        for rank in range(max_count):
            keep = counts[rows] > rank
            winning_rows = rows[keep]
            chosen[winning_rows, starts[winning_rows, group_index] + rank] = ranked[keep, rank]
    return chosen


def verified_payload(root, spec, dtype="<u4", hash_field="sha256"):
    value = (root / spec["file"]).read_bytes()
    if sha256(value).hexdigest() != spec[hash_field] or len(value) != spec.get("bytes", len(value)):
        raise ValueError(f"Archived bytes failed their manifest: {spec['file']}")
    return np.frombuffer(value, dtype=dtype)


def membership(tile, data, eligible):
    start, count = map(int, data[2 * tile : 2 * tile + 2])
    words = data[start : start + count]
    if len(words) != count or np.any(words[1:] <= words[:-1]):
        raise ValueError("Native stream failed length or ascending packed depth+slot")
    eligible_lookup = {int(word): index for index, word in enumerate(eligible)}
    keep = {eligible_lookup[int(word)] for word in words}
    return count, sorted(set(range(len(eligible))) - keep)


def summarize(omissions, single, quartiles, quantities):
    counts = single[omissions].sum(axis=1)
    qtl = quartiles[omissions]
    cdf = np.array([(qtl <= q).mean(axis=1) for q in range(3)]).T
    cdf_population = np.array([(quartiles <= q).mean() for q in range(3)])
    result = {
        "draws": len(omissions),
        "unique_omission_sets": len({tuple(sorted(row)) for row in omissions}),
        "unique_omitted_slots": int(np.unique(omissions).size),
        "omission_frequency_max": int(np.bincount(omissions.ravel()).max()),
        "single_mean_n": float(counts.mean()),
        "single_mean_stderr": float(np.std(counts) / np.sqrt(len(counts))),
        "single_count_histogram": np.bincount(counts, minlength=omissions.shape[1] + 1).tolist(),
        "q16_cdf_points": [16384, 32768, 49152],
        "q16_population_cdf": cdf_population.tolist(),
        "q16_mean_cdf": cdf.mean(axis=0).tolist(),
        "q16_cdf_rmse": float(np.sqrt(np.mean((cdf - cdf_population) ** 2))),
    }
    for name, values in quantities.items():
        means = values[omissions].mean(axis=1, dtype=np.float64)
        result[name] = {
            "population": float(values.mean()),
            "omissions_mean": float(means.mean()),
            "draw_std": float(np.std(means)),
            "mean_stderr": float(np.std(means) / np.sqrt(len(means))),
        }
    return result


def native_recovery(path, stock_images, fixture, report):
    saved = json.loads((path / "recovery-sensitivity.json").read_text())
    fresh = json.loads((path / "capture-recovery/result.json").read_text())
    assert fresh["repeatExact"] and not fresh["errors"]
    stages = {row["stage"]: row for row in fresh["stages"]}
    anchor = stages["ordinary-before"]
    for key in ("params", "camera", "obs", "state", "counts", "nativeWords", "liveFrames"):
        assert all(row[key] == anchor[key] for row in stages.values())
    for kind in ("macroHash", "residualHash"):
        assert fresh["externalState"][kind] == anchor["state"][kind] == fixture[kind]
    assert fresh["externalState"]["metadataHash"] == fixture["metadata"]["sha256"]
    images = {stage: verified_payload(path / "capture-recovery", row, "<f4", "rasterSha256")
              .reshape(row["shape"]).astype(np.float64) for stage, row in stages.items()}
    assert all(np.all(np.isfinite(image)) for image in images.values())
    assert np.array_equal(images["selected"], images["selected-repeat"])
    selected = [stages[stage]["witness"] for stage in ("selected", "selected-repeat")]
    negative = stages["observation-mismatch"]["witness"]
    assert len({w["fullHashes"][1] for w in selected}) == 1
    for witness in [*selected, negative]:
        scope = witness["scope"]
        assert scope["passed"] and scope["fullWords"] == 33554432
        assert scope["outsideDifferences"] == scope["wrongSelected"] == scope["revertedDifferences"] == 0
        assert witness["fullHashes"][0] == witness["fullHashes"][2]
    assert all(w["gate"] == [0, 11393] for w in selected)
    assert negative["gate"] == [64, 11393] and len(set(negative["fullHashes"])) == 1

    candidate = images["selected"]
    output = {}
    for stage in ("ordinary-before", "ordinary-after", "observation-mismatch"):
        base = images[stage]
        delta = candidate - base
        norm = (np.abs(base) + np.abs(candidate)).sum(axis=(1, 2)) / 2
        changed = np.any((delta != 0).reshape(3, 28, 16, 28, 16), axis=(0, 2, 4))
        row = {
            "relative_l1": (np.abs(delta).sum(axis=(1, 2)) / norm).tolist(),
            "relative_flux": (delta.sum(axis=(1, 2)) / norm).tolist(),
            "changed_tiles": np.flatnonzero(changed.ravel()).tolist(),
        }
        counterpart = saved["candidate_vs_current_ordinary"][stage]
        assert row["changed_tiles"] == counterpart["changed_tiles"] == [41, 71, 713]
        for name in ("relative_l1", "relative_flux"):
            np.testing.assert_allclose(row[name], counterpart[name], rtol=1e-12, atol=0)
        output[stage] = row
    assert len(stock_images) == 11
    stock_pair_l1 = []
    for a, b in combinations(stock_images, 2):
        denominator = (np.abs(a) + np.abs(b)).sum(axis=(1, 2)) / 2
        stock_pair_l1.append(np.abs(a-b).sum(axis=(1, 2)) / denominator)
    stock_max = np.max(stock_pair_l1, axis=0)
    np.testing.assert_allclose(stock_max, saved["reference_a_a"]["relative_l1"]["max"],
                               rtol=1e-12, atol=0)
    report["prior_native_recovery"] = {
        "bands": saved["bands"],
        "selected_raster_sha256": stages["selected"]["rasterSha256"],
        "selected_arenas_sha256": selected[0]["fullHashes"][1],
        "previous_candidate_only": output,
        "stock_max_pair_l1_from_verified_bytes": stock_max.tolist(),
        "stock_recalculated_pair_count": len(stock_pair_l1),
    }


def evaluate(eligible_dir, stock_dir, native_dir, prior):
    fixture, = json.loads((eligible_dir / "manifest.json").read_text())["captures"]
    exchange = verified_payload(eligible_dir, fixture["records"]).reshape(-1, 2)
    bounds = verified_payload(eligible_dir, fixture["bounds"]).reshape(-1, 4)
    meta = verified_payload(eligible_dir, fixture["metadata"])
    stock_manifest = json.loads((stock_dir / "capture.json").read_text())
    stock = []
    stock_images = []
    for group in stock_manifest["captures"]:
        if group["scene"] != "antennae_merger":
            continue
        for sample in group["samples"]:
            if sample["time"] != 0:
                continue
            assert sample["macroHash"] == fixture["macroHash"]
            assert sample["residualHash"] == fixture["residualHash"]
            assert sample["pressure"]["metadataHash"] == fixture["metadata"]["sha256"]
            stock.append((group["variant"] + "/" + sample["id"],
                          verified_payload(stock_dir, sample["membership"])))
            stock_images.append(verified_payload(stock_dir, sample, "<f4")
                                .reshape(sample["shape"]).astype(np.float64))
    stock.append(("EXP-0269/ordinary", verified_payload(eligible_dir, fixture["survivors"])))
    stock_images.append(verified_payload(eligible_dir, fixture["raster"], "<f4")
                        .reshape(stock_images[0].shape).astype(np.float64))
    assert len(stock) == 11
    seeds = np.random.default_rng(28901).integers(0, 1 << 32, DRAW_COUNT, dtype=np.uint64)
    uniform_rng = np.random.default_rng(28902)
    report = {"seed_ladder_sha256": sha256(seeds.astype("<u8").tobytes()).hexdigest(),
              "seed_ladder_unique": int(np.unique(seeds).size), "stock_labels": [name for name, _ in stock],
              "unique_stock_full": len({sha256(item.tobytes()).hexdigest() for _, item in stock}),
              "tiles": {}, "tile_pairs": {}}
    pairs = {}
    layout = fixture["layout"]
    n_tiles = layout["height"] * layout["width"]
    observed_count = 0
    total_cap = 0
    prior_tiles = {row["tile"]: row for row in prior["tiles"]}
    for desc in fixture["descriptors"]:
        tile, size, cap, first = (desc[key] for key in ("tile", "cursor", "capacity", "first"))
        losses = size - cap
        assert desc["first"] == observed_count
        observed_count += size
        total_cap += cap
        assert meta[3 * n_tiles + tile] == size and meta[2 * n_tiles + tile] & 8191 == cap
        words, attributes = exchange[first : first + size].T
        slots = words & SLOTS
        assert np.all(slots < layout["activeSlots"])
        assert np.unique(slots).size == size
        single = (attributes >> 16) == 1
        q16 = attributes & 65535
        quartiles = q16 >> 14
        strata = 4 * single.astype(np.uint32) + quartiles
        depth = words >> 19
        packed = bounds[slots]
        assert np.all(depth <= 8190) and np.array_equal(depth, packed[:, 2] & 8191)
        assert np.array_equal(attributes, ((packed[:, 2] >> 13) & 65535) | (((packed[:, 3] & 3) - 1) << 16))
        assert np.all((packed[:, 3] & 3) >= 1) and np.all((packed[:, 3] & 3) <= 2)
        left = np.maximum((packed[:, 0] & 65535).astype(np.int64) - 32768, 0)
        top = np.maximum((packed[:, 0] >> 16).astype(np.int64) - 32768, 0)
        right = np.minimum((packed[:, 1] & 65535).astype(np.int64) - 32768, layout["width"] * 16 - 1)
        bottom = np.minimum((packed[:, 1] >> 16).astype(np.int64) - 32768, layout["height"] * 16 - 1)
        quantities = {"q16": q16, "depth": depth, "bbox_area": (right-left+1) * (bottom-top+1),
                      "camera_star_proxy": slots >= 46331}
        ordinary = [membership(tile, payload, words) for _, payload in stock]
        assert all(current_cap == cap and len(missing) == losses for current_cap, missing in ordinary)
        omissions = np.vstack([select_omissions(slots, strata, cap, tile, batch)
                               for batch in np.array_split(seeds, 64)])
        inverse = np.random.default_rng(28903).permutation(size)
        shuffled = select_omissions(slots[inverse], strata[inverse], cap, tile, seeds[:256])
        assert np.array_equal(np.sort(slots[omissions[:256]], axis=1),
                              np.sort(slots[inverse][shuffled], axis=1))
        assert np.all(np.diff(np.sort(omissions, axis=1), axis=1) > 0)
        assert omissions.shape == (DRAW_COUNT, losses)
        variants = {
            "stock": np.array([missing for _, missing in ordinary]),
            "incoming_prefix": np.arange(cap, size)[None, :],
            "balanced": omissions,
            "uniform": np.array([uniform_rng.choice(size, losses, replace=False) for _ in seeds]),
            "balanced4038": select_omissions(slots, strata, cap, tile, SEED),
        }
        native_winners = np.sort(np.delete(words, variants["balanced4038"][0]))
        assert len(native_winners) == cap and np.all(np.diff(native_winners) > 0)
        summaries = {key: summarize(o, single, quartiles, quantities) for key, o in variants.items()}
        balanced = summaries["balanced"]
        expected_single = float(losses * single.mean())
        assert summaries["stock"]["single_mean_n"] == prior_tiles[tile]["stock"]["native_single"]["mean_count"]
        assert np.isclose(summaries["stock"]["q16"]["omissions_mean"], prior_tiles[tile]["stock"]["q16"]["mean"])
        counts = single[omissions].sum(axis=1)
        gates = {
            "single_draw_floor_or_ceil": bool(np.all((counts == np.floor(expected_single)) |
                                                   (counts == np.ceil(expected_single)))),
            "single_mean_close": abs(balanced["single_mean_n"] - expected_single) <=
                4 * balanced["single_mean_stderr"] + 0.01,
            "q16_mean_close": abs(balanced["q16"]["population"] - balanced["q16"]["omissions_mean"]) <=
                4 * balanced["q16"]["mean_stderr"] + 500,
            "cdf_vs_uniform": balanced["q16_cdf_rmse"] <= summaries["uniform"]["q16_cdf_rmse"] + 0.01,
        }
        report["tiles"][tile] = {
            "eligible": size, "cap": cap, "omissions": losses, "strata_counts": np.bincount(strata, minlength=8).tolist(),
            "exploratory_fixed_sorted_prefix": {
                "depth_then_slot": summarize(np.argsort(words)[None, cap:], single, quartiles, quantities),
                "q16_then_slot": summarize(np.lexsort((slots, q16))[None, cap:], single, quartiles, quantities),
            },
            "expected_single": expected_single, "gates": gates, "summaries": summaries,
            "balanced4038_omitted_words": [[int(words[index]), int(attributes[index])]
                                           for index in variants["balanced4038"][0]],
            "balanced4038_winners_sha256": sha256(native_winners.astype("<u4").tobytes()).hexdigest(),
            "archived_pcg": {"single_omission_mean": prior_tiles[tile]["candidate_salts"]["native_single"]["mean_count"],
                             "q16_omission_mean": prior_tiles[tile]["candidate_salts"]["q16"]["mean"]},
        }
        pairs[tile] = (slots, {variant: slots[index] for variant, index in variants.items()})
    assert observed_count == len(exchange) and total_cap == 11393
    for a, b in combinations(pairs, 2):
        shared = {"eligible": len(np.intersect1d(pairs[a][0], pairs[b][0]))}
        for variant in pairs[a][1]:
            overlap = np.array([len(set(x) & set(y)) for x, y in zip(pairs[a][1][variant], pairs[b][1][variant])])
            shared[variant] = {"mean": float(overlap.mean()), "nonzero": int(np.count_nonzero(overlap)),
                               "draws": len(overlap)}
        report["tile_pairs"][f"{a}/{b}"] = shared
    native_recovery(native_dir, stock_images, fixture, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("eligible", type=Path)
    parser.add_argument("stock", type=Path)
    parser.add_argument("native", type=Path)
    parser.add_argument("prior_distributions", type=Path)
    args = parser.parse_args()
    report = evaluate(args.eligible, args.stock, args.native, json.loads(args.prior_distributions.read_text()))
    print(json.dumps(report, indent=2, allow_nan=False))
    return int(not all(value for row in report["tiles"].values() for value in row["gates"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
