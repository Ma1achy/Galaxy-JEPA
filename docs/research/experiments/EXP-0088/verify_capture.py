"""Independently compare recorded WebGPU tile outputs with ranked Python tuples."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import struct


def words_digest(words):
    return sha256(struct.pack(f"<{len(words)}I", *words)).hexdigest()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("fixtures", type=Path)
    parser.add_argument("capture", type=Path)
    args = parser.parse_args()
    raw = json.loads(args.capture.read_text())
    fixtures = json.loads(args.fixtures.read_text())
    assert raw["fixturesSha256"] == sha256(args.fixtures.read_bytes()).hexdigest()
    assert not (raw["failures"] or raw["diagnostics"])
    groups = {item["seed"]: item for item in fixtures}
    output = []
    for row in raw["tests"]:
        scene = groups[row["schedule"]]
        i, case = next((i, case) for i, case in enumerate(scene["cases"]) if case["name"] == row["case"])
        start, count, cursor, cap, raw_multi, raw_single, offset, _ = scene["descriptors"][i*8:(i+1)*8]
        assert (cursor, cap, count, offset) == (row["cursor"], row["cap"], row["eligible"], case["offset"])
        original = scene["stock"][offset:offset + cap]
        assert row["initial"] == original
        assert case["status"] == row["telemetry"][0]
        if case["status"] != 1:
            assert row["output"] == original
        else:
            records = list(zip(*(scene["records"][5*start+j:5*(start+count):5] for j in range(5)), strict=True))
            eligible = [sorted(r for r in records if r[3] == group) for group in (0, 1)]
            want_multi = min(raw_multi, cap - min(raw_single, 1024, cap // 2))
            want_single = min(raw_single, cap - want_multi, 1024)
            take_single = min(len(eligible[1]), max(want_single, cap - len(eligible[0])))
            chosen = eligible[0][:cap - take_single] + eligible[1][:take_single]
            assert len(chosen) == cap == len({record[2] for record in chosen})
            expected = sorted((min(r[4], 8190) << 19) | r[2] for r in chosen)
            assert row["output"] == expected
        output.append({
            "case":row["case"], "schedule":row["schedule"], "cap":cap,
            "cursor":cursor, "telemetry":row["telemetry"], "shape":row["shape"],
            "stock_sha256_le_u32":words_digest(original), "output_sha256_le_u32":words_digest(row["output"]),
        })
    print(json.dumps({
        "fixtures_sha256":raw["fixturesSha256"], "shader_sha256":raw["shaderSha256"],
        "browser":raw["browser"], "adapter":raw["adapter"],
        "status_counts":dict(sorted(Counter(row["telemetry"][0] for row in output).items())),
        "tests":output,
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
