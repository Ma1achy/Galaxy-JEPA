"""Summarize the original native receipt and complete signed-source analysis."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    raw_receipt = (args.run / "capture/result.json").read_bytes()
    raw_analysis = (args.run / "analysis.json").read_bytes()
    receipt = json.loads(raw_receipt)
    analysis = json.loads(raw_analysis)
    contexts = {entry["side"]: entry["checks"] for entry in receipt["contexts"]}
    if (
        not receipt["runnerComplete"] or receipt["errors"] or not analysis["accepted"]
        or set(contexts) != {448, 1344}
        or not all(c["paired"] and c["canary"] for c in contexts.values())
    ):
        raise ValueError("Incomplete exact native observer evidence")
    regions = analysis["regions"]
    if len(analysis["footprints"]) != 12 or sum(v["footprints"] for v in regions.values()) != 12:
        raise ValueError("Missing registered footprints")
    print(json.dumps({
        "schema_version": 1,
        "receipt_sha256": hashlib.sha256(raw_receipt).hexdigest(),
        "analysis_sha256": hashlib.sha256(raw_analysis).hexdigest(),
        "fixture": analysis["fixture"],
        "bands": analysis["bands"],
        "browser": receipt["browser"],
        "readback": analysis["readback"],
        "exact_terminal_words": {row["side"]: 8 * row["rays"] for row in receipt["sizes"]},
        "contexts": contexts,
        "max_aggregate_closure_residual": max(
            abs(v) for r in regions.values() for v in r["closure_difference"]
        ),
        "regions": regions,
        "interpretation": analysis["interpretation"],
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
