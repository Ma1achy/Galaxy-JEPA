import json
import math
from pathlib import Path


def rows(name):
    return {row["id"]: row for line in Path(f"{name}.cpu.jsonl").open() if (row := json.loads(line))}


def fit_slope(xs, ys):
    x_mean, y_mean = sum(xs) / len(xs), sum(ys) / len(ys)
    return sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys, strict=True)) / sum(
        (x - x_mean) ** 2 for x in xs
    )


def pitch_deg(slope):
    return math.degrees(math.atan(1 / abs(slope)))


def signed_angle(x):
    return math.atan2(math.sin(x), math.cos(x))


control, zero, segments = map(rows, ("control", "zero", "segments"))
assert control == zero
assert control.keys() == segments.keys()
report = {"zero_exact_cases": len(control), "held_exact_cases": 0, "active": {}}
for id, baseline in control.items():
    candidate = segments[id]
    if not baseline["active"]:
        assert candidate == baseline, id
        report["held_exact_cases"] += 1
        continue
    for key in ("macro", "base"):
        assert candidate[key]["counts"] == baseline[key]["counts"], (id, key)
        assert candidate[key]["seed"] == baseline[key]["seed"], (id, key)
    assert candidate["resolvedBudget"] == baseline["resolvedBudget"], id
    for key in ("branches", "spurs"):
        assert [row[:-1] for row in candidate[key]] == [row[:-1] for row in baseline[key]], (id, key)
        assert max(abs(row[-1]) for row in candidate[key]) < 1e-12, (id, key)

    radii = baseline["sampleRadii"]
    assert candidate["sampleRadii"] == radii
    log_r = list(map(math.log, radii))
    main = slice(0, 601)
    stats = []
    for n, (old, new, window) in enumerate(zip(baseline["samples"], candidate["samples"], candidate["segments"], strict=True)):
        start, end = window["startLogR"], window["startLogR"] + window["logWidth"]
        assert start >= math.log(max(radii[-4], radii[-3], 0.74)) - 1e-12 and end <= math.log(2.4) + 1e-12
        phase_max = angle_residual = offset_residual = 0
        for lr, old_point, new_point in zip(log_r, old, new, strict=True):
            old_phi, old_slope, _, old_offset = old_point
            new_phi, new_slope, tangent, new_offset = new_point
            if lr <= start or lr >= end:
                assert old_phi == new_phi and old_offset == new_offset and tangent == 0, (id, n, lr)
            else:
                phase_max = max(phase_max, abs(new_phi - old_phi))
                angle_residual = max(angle_residual, abs(tangent - (math.atan(new_slope) - math.atan(old_slope))))
                offset_residual = max(offset_residual, abs((new_offset - new_phi) - (old_offset - old_phi)))
                assert new_slope * old_slope > 0, (id, n, lr)
        assert 0.08 < phase_max <= 0.1200001
        assert angle_residual < 1e-7
        assert offset_residual < 1e-12
        old_pitch = [pitch_deg(p[1]) for p in old[main]]
        new_pitch = [pitch_deg(p[1]) for p in new[main]]
        base_mean = pitch_deg(fit_slope(log_r[main], [p[0] for p in old[main]]))
        new_mean = pitch_deg(fit_slope(log_r[main], [p[0] for p in new[main]]))
        assert abs(new_mean - base_mean) < 1.0
        stats.append({
            "arm": n, "log_radius_window": [start, end],
            "baseline_pitch_deg": [min(old_pitch), max(old_pitch)],
            "candidate_pitch_deg": [min(new_pitch), max(new_pitch)],
            "baseline_candidate_global_pitch_deg": [base_mean, new_mean],
            "max_phase_shift_deg": math.degrees(phase_max),
            "tangent_finite_difference_max_error_rad": angle_residual,
        })
    a0, a1 = baseline["samples"]
    b0, b1 = candidate["samples"]
    shift = [abs(signed_angle((y[0] - x[0]) - (b[0] - a[0]))) for a, b, x, y in zip(a0, a1, b0, b1, strict=True)]
    flux = {
        key: (cand + candidate["base"]["flux"][key]) / (base + baseline["base"]["flux"][key]) - 1
        for (key, cand), (_, base) in zip(candidate["macro"]["flux"].items(), baseline["macro"]["flux"].items(), strict=True)
    }
    assert max(map(abs, flux.values())) < 0.002
    report["active"][id] = {
        "arms": stats, "max_differential_arm_separation_change_deg": math.degrees(max(shift)),
        "macro_and_base_ordered_seed_exact": True,
        "macro_counts_by_archetype": candidate["macro"]["counts"],
        "base_counts_by_archetype": candidate["base"]["counts"],
        "dynamic_counts": {a["pose"]: [a["count"], b["count"]] for a, b in zip(baseline["dynamic"], candidate["dynamic"], strict=True)},
        "intrinsic_no_dust_attenuation_macro_plus_base_fractional_change": flux,
        "estimated_absorbed_bolometric_change": candidate["absorbed"] / baseline["absorbed"] - 1,
        "emitted_ir_bolometric_change": candidate["emittedIr"] / baseline["emittedIr"] - 1,
    }
print(json.dumps(report, indent=2))
