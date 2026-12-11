from pathlib import Path
import json
import statistics

parity = json.loads(Path("frame-manifest.json").read_text())
replay = json.loads(Path("timestamp-manifest.json").read_text())
assert len(replay["cases"]) == 6 and not replay["errors"]
report = {}
for name, row in replay["cases"].items():
    for field in ["accepted", "acceptedRecordShas", "capsSha", "history"]:
        assert parity["cases"][name][field] == row[field]
    assert row["stockHashes"] == row["restored"]
    times = row["timestamps"]
    assert len(times) == 12 and sum(x["stockFirst"] for x in times) == 6
    def summarize(field):
        ms = [sample[field] / 1e6 for sample in times]
        return dict(median=statistics.median(ms), minimum=min(ms), maximum=max(ms))
    report[name] = dict(stages_ms=summarize("stages"), stock_sort_raster_ms=summarize("stockSortAndRaster"))
print(json.dumps(report, indent=2))
