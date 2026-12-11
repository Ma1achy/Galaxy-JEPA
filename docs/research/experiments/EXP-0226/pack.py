"""Byte-exact compact selector exchange for the pinned clean-stock identity model."""
from hashlib import sha256
import json
from operator import index
from pathlib import Path
import sys

import numpy as np


SLOT_BITS = 19
SLOT_MASK = (1 << SLOT_BITS) - 1
RANK_MASK = (1 << 16) - 1
MAX_DEPTH = 8190
RANK_POOL_MASK = (1 << 17) - 1


def require(valid, reason):
    if not bool(valid):
        raise ValueError(reason)


def require_u32_columns(values, columns):
    require(values.ndim == 2 and values.shape[1] == columns and values.dtype == np.dtype("<u4"),
            "expected little-endian unsigned record columns")


def checked_quota(target, singles):
    target, singles = index(target), index(singles)
    require(0 <= singles <= target, "invalid selection quota")
    return target - singles, singles


def pack(records):
    """Use the canonical clean depth/index word plus rank and pool."""
    require_u32_columns(records, 5)
    depth, slot, rank, pool, sample_id = records.T
    require(np.all(depth <= MAX_DEPTH), "unsupported depth")
    require(np.all(slot <= SLOT_MASK), "unsupported slot")
    require(np.all(rank <= RANK_MASK), "unsupported rank")
    require(np.all(pool <= 1), "unsupported pool")
    require(np.array_equal(slot, sample_id), "sample identity differs from slot")
    return np.column_stack(((depth << SLOT_BITS) | slot, rank | (pool << 16)))


def unpack(words):
    require_u32_columns(words, 2)
    key, ranking = words.T
    depth = key >> SLOT_BITS
    slot = key & SLOT_MASK
    require(np.all(depth <= MAX_DEPTH), "invalid packed depth")
    require(np.all(ranking <= RANK_POOL_MASK), "nonzero reserved bits")
    return np.column_stack((depth, slot, ranking & RANK_MASK, ranking >> 16, slot))


def select(records, target, singles):
    depth, slot, rank, pool, sample = records.T
    require(len(np.unique(slot)) == len(slot), "duplicate physical slot")
    ordered = np.lexsort((slot, sample, rank))
    by_pool = [ordered[pool[ordered] == q] for q in (0,1)]
    limits = checked_quota(target, singles)
    require(all(len(group) >= n for group,n in zip(by_pool,limits)), "selection underfilled")
    selected = np.concatenate([group[:n] for group,n in zip(by_pool,limits)])
    return np.sort((depth[selected] << SLOT_BITS) | slot[selected])


def select_packed(words, target, singles):
    unpack(words)  # Validate the storage contract before comparison.
    physical, ordering = words.T
    slot = physical & SLOT_MASK
    require(len(np.unique(slot)) == len(slot), "duplicate packed slot")
    results = []
    for pool, count in enumerate(checked_quota(target, singles)):
        keep = ordering >> 16 == pool
        available = physical[keep]
        rank = ordering[keep] & RANK_MASK
        require(len(available) >= count, "packed selection underfilled")
        order = np.lexsort((available & SLOT_MASK, rank))
        results.append(available[order[:count]])
    return np.sort(np.concatenate(results))


def fail_expected(function, value):
    try:
        function(value)
    except ValueError as exc:
        return str(exc)
    raise AssertionError("malformed word was accepted")


def stock_words(data):
    depth, slot = data.T
    return (depth << SLOT_BITS) | slot


def replay(source, budgets, expected):
    plan = json.loads((source/"plan.json").read_text())
    inputs = {}
    outputs = {}

    def checked(path):
        value = path.read_bytes()
        assert sha256(value).hexdigest() == expected[path.name], path.name
        return value

    checked(source/"plan.json")
    meta = json.loads(checked(source/"manifest.json"))
    for run in ("a","b"):
        inputs[run] = np.frombuffer(checked(source/"output"/f"{run}-eligible.bin"),dtype="<u4").reshape(-1,4)
        outputs[run] = np.frombuffer(checked(source/"output"/f"{run}-repairedLists.bin"),dtype="<u4").reshape(-1,2)
    rng = np.random.default_rng(22706)
    cases = []
    for run in ("a", "b"):
        first = out = 0
        for tile, logged in zip(plan["target"],meta["cases"][run]["tiles"],strict=True):
            n, cap = tile["cursor"],tile["cap"]
            retained = tile["retained"]
            rows = inputs[run][first:first+n]
            original = outputs[run][out:out+retained]
            first += n
            out += retained
            records = np.column_stack((rows,rows[:,1]))
            words = pack(records)
            assert np.array_equal(unpack(words),records)
            assert len(np.unique(records[:,1])) == n
            if tile["pressure"]:
                expected_words = stock_words(original)
                assert np.array_equal(select(records,cap,0),expected_words)
                orders = [np.arange(n),np.arange(n)[::-1],rng.permutation(n),rng.permutation(n)]
                for order in orders:
                    assert np.array_equal(select_packed(words[order],cap,0),expected_words)
            else:
                assert logged["selectorTelemetry"] == [0,0,0,0]
                assert np.array_equal(np.sort(words[:,0]),stock_words(original))
            cases.append((run,tile["id"],tile["pressure"],n))
        assert first == len(inputs[run]) and out == len(outputs[run])

    ties = np.array([[5,17,23,0,17],[5,13,23,0,13],[8,6,23,0,6],
                     [5,22,0,1,22],[5,8,0,1,8],[MAX_DEPTH,SLOT_MASK,RANK_MASK,1,SLOT_MASK]],
                    dtype=np.uint32)
    packed = pack(ties)
    np.testing.assert_array_equal(ties,unpack(packed))
    mixed = select(ties,4,2)
    np.testing.assert_array_equal(mixed,
                                 np.sort(np.array([5<<19|13, 8<<19|6, 5<<19|8, 5<<19|22],dtype=np.uint32)))
    for order in range(40):
        expected_mixed = select_packed(packed[rng.permutation(len(packed))],4,2)
        np.testing.assert_array_equal(mixed,expected_mixed)
    invalid = []
    for column,rejected in enumerate((MAX_DEPTH+1,SLOT_MASK+1,RANK_MASK+1,2,SLOT_MASK+1)):
        malformed = ties.copy()
        malformed[0,column] = rejected
        invalid.append(fail_expected(pack,malformed))
    for lane, rejected in enumerate(((MAX_DEPTH+1) << SLOT_BITS,1<<17)):
        malformed = packed.copy()
        malformed[0,lane] = rejected
        invalid.append(fail_expected(unpack,malformed))
    duplicated = packed.copy()
    duplicated[-1] = packed[0]
    invalid.append(fail_expected(lambda rows:select_packed(rows,4,2),duplicated))
    invalid.append(fail_expected(pack,ties.astype(np.int64)))
    invalid.append(fail_expected(unpack,packed.astype(np.int64)))
    for resolution in (select, select_packed):
        content = ties if resolution is select else packed
        for target, singles in ((-1,0),(4,-1),(2,3)):
            invalid.append(fail_expected(lambda rows:resolution(rows,target,singles),content))
    estimates = []
    for row in json.loads(checked(budgets))["workload"]:
        previous = row["sparseScratchBytes"]
        current = previous - 12*row["eligibleRecords"]
        estimates.append(dict(case=row["case"],stage=row["stage"],
                              records=row["eligibleRecords"],original_bytes=previous,compact_bytes=current))
    return dict(capture_records_checked=sum(row[3] for row in cases),
                captured_pressure_tiles=sum(row[2] for row in cases),
                byte_exact_captured_selections=sum(row[2] for row in cases)*4,
                untouched_capture_controls=sum(not row[2] for row in cases),
                mixed_order_controls=40,explicit_rejections=invalid,scratch_estimates=estimates)


if __name__ == "__main__":
    source,budget,registry = map(Path,sys.argv[1:])
    expected = {name:digest for digest,name in (row.split() for row in registry.read_text().splitlines())}
    print(json.dumps(replay(source,budget,expected),indent=2))
