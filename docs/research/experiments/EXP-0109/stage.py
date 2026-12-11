"""Add private parent telemetry to the archived renderer without writing packed words."""
from pathlib import Path
import sys

source = Path(sys.argv[1]) / 'web/src/photometric/subsystems/camera-starfield.ts'
code = source.read_text()

def replace_once(old, new):
    global code
    assert code.count(old) == 1, old
    code = code.replace(old, new)

replace_once('  private readonly nearbyAnchorScratch:',
             '''  public auditOwners = new Int32Array(0);
  private readonly auditBlockOwners = new WeakMap<Float32Array, Int32Array>();
  private readonly nearbyAnchorScratch:''')
replace_once('    const writer = new SplatBufferWriter(totalCap);',
             '''    const writer = new SplatBufferWriter(totalCap);
    const owners = new Int32Array(totalCap).fill(-1);''')
replace_once('      const anc = nearby[aIdx]!;',
             '''      const anc = nearby[aIdx]!;
      const auditOwner = ctx.anchors.indexOf(anc);
      if (auditOwner < 0) throw new Error('Unregistered source anchor');''')
base_lum = "const lum = physCeil * (rAnc / (1.0 + rAnc));"
if base_lum not in code:
    base_lum = "const lum = Math.min(levelLumScale * lumMult * 1.35, physCeil);"
replace_once(base_lum + "\n        writer.emit({",
             base_lum + "\n        owners[writer.count] = auditOwner;\n        writer.emit({")
replace_once('''          const compAge = Math.min(10.0, age + (anc.kind === 0 ? 0.05 : 0.65 * (1.0 - qRatio)));
          writer.emit({''',
             '''          const compAge = Math.min(10.0, age + (anc.kind === 0 ? 0.05 : 0.65 * (1.0 - qRatio)));
          owners[writer.count] = auditOwner;
          writer.emit({''')
replace_once('    this.insertCache(key53, block);',
             '''    this.auditBlockOwners.set(block, owners.subarray(0, writer.count));
    this.insertCache(key53, block);''')
replace_once('    let fadingIn = false;',
             '''    let fadingIn = false;
    this.auditOwners = new Int32Array(maxDynamicSlots).fill(-1);''')
replace_once('          const countToCopy = Math.min(nPrims, slotCap - written);',
             '''          const countToCopy = Math.min(nPrims, slotCap - written);
          const ownerBlock = this.auditBlockOwners.get(block);
          if (!ownerBlock) throw new Error('No provenance for nonempty cell');
          this.auditOwners.set(ownerBlock.subarray(0, countToCopy), written);''')
source.write_text(code)
