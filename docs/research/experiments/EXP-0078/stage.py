"""Instrument an isolated web source copy without editing the live worktree."""
from pathlib import Path


def replace(path, old, new):
    source = path.read_text()
    assert source.count(old) == 1, (path, old)
    path.write_text(source.replace(old, new))


base = Path("web/src/photometric/subsystems")
writer = base / "writer.ts"
replace(writer, "export interface EmitPrimitiveArgs {", """export const emittedRecords: EmitPrimitiveArgs[] = [];
export interface EmitPrimitiveArgs {
  auditHub?: number;
""")
replace(writer, "    const idx = this.count++;", "    const idx = this.count++;\n    if (!a.isDustEmission && !a.isForegroundStar) emittedRecords.push(a);")
hii = base / "hii-nebulae.ts"
replace(hii, "  let wMaxSum = 0.0;", "  let wMaxSum = 0.0;\n  const auditHubs = new Map<number, number>();")
replace(hii, "const hub = sampleSfComplexHub(ctx, u1)!;", "const hub = sampleSfComplexHub(ctx, u1)!;\n          auditHubs.set(i, ctx.sfComplexes.indexOf(hub));")
replace(hii, "      seedId: 50000 + (scratch[o + 12] ?? i),", "      seedId: 50000 + (scratch[o + 12] ?? i),\n      auditHub: auditHubs.get(i),")
ob = base / "star-clusters.ts"
replace(ob, "    const scratch = ensureObScratch(budgets.nObMax);", "    const scratch = ensureObScratch(budgets.nObMax);\n    const auditHubs = new Map<number, number>();")
replace(ob, "const hub = sampleSfComplexHub(ctx, u1)!;", "const hub = sampleSfComplexHub(ctx, u1)!;\n            auditHubs.set(i, ctx.sfComplexes.indexOf(hub));")
replace(ob, "        seedId: 80000 + i,", "        seedId: 80000 + i,\n        auditHub: auditHubs.get(i),")
