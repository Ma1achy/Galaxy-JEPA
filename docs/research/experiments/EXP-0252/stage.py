from pathlib import Path

root = Path(__file__).parent
for arm in ("stock", "gate-only", "candidate"):
    path = root / arm / "src/photometric/sim/merger-sim.ts"
    source = path.read_text()
    if arm == "candidate":
        source = source.replace("  nSnapsFuture: number;\n  coreSnaps", "  nSnapsFuture: number;\n  snapSteps: number[];\n  coreSnaps", 1)
        source = source.replace("    nSnapsFuture,\n    coreSnaps,", "    nSnapsFuture,\n    snapSteps,\n    coreSnaps,", 1)
        start = source.index("  const n1 = sim.nSnapsChosen;", source.index("export function evaluateDynamicalMerger"))
        end = source.index("  const b0 = 1.0 - alpha;", start)
        source = source[:start] + """  const chosen = sim.nSnapsChosen - 1;
  const last = chosen + sim.nSnapsFuture;
  const atChosen = sim.snapSteps[chosen]!;
  const total = sim.snapSteps[last]!;
  const time = Number.isNaN(mTime) ? MERGER_DEFAULT_MTIME : mTime;
  const step = time <= MERGER_DEFAULT_MTIME
    ? clamp(time / MERGER_DEFAULT_MTIME, 0.0, 1.0) * atChosen
    : atChosen + (total - atChosen) * clamp(
      (time - MERGER_DEFAULT_MTIME) / (MERGER_MAX_MTIME - MERGER_DEFAULT_MTIME), 0.0, 1.0,
    );

  let lower = 0;
  let upper = last;
  while (upper - lower > 1) {
    const mid = Math.floor((lower + upper) / 2);
    if (sim.snapSteps[mid]! <= step) lower = mid;
    else upper = mid;
  }
  const s0 = lower;
  const s1 = upper;
  const alpha = (step - sim.snapSteps[s0]!) / (sim.snapSteps[s1]! - sim.snapSteps[s0]!);

""" + source[end:]
    elif arm == "gate-only":
        source = source.replace("mTime < MERGER_DEFAULT_MTIME - 1e-3", "mTime < MERGER_DEFAULT_MTIME", 1)
        source = source.replace("mTime > MERGER_DEFAULT_MTIME + 1e-3", "mTime > MERGER_DEFAULT_MTIME", 1)
    if arm != "candidate":
        # Observer-only field on the private simulation cache. It never enters renderer output.
        source = source.replace("  nSnapsFuture: number;\n  coreSnaps", "  nSnapsFuture: number;\n  snapSteps: number[];\n  coreSnaps", 1)
        source = source.replace("    nSnapsFuture,\n    coreSnaps,", "    nSnapsFuture,\n    snapSteps,\n    coreSnaps,", 1)
    source += "\nexport { buildMergerSim as inspectPlaybackFixture };\n"
    path.write_text(source)
