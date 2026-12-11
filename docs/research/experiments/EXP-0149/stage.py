"""Add a private sidecar of point placement draws with no sampling changes."""
from hashlib import sha256
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
archive = Path(sys.argv[1])
for line in (root / 'control-source.sha256').read_text().splitlines():
    expected, rel = line.split()
    assert sha256((archive / rel).read_bytes()).hexdigest() == expected, rel
    assert sha256((root / 'probe' / rel).read_bytes()).hexdigest() == expected, rel
path = root / 'probe/web/src/photometric/subsystems/camera-starfield.ts'
source = path.read_text()
a = source.index('  setModel(\n')
b = source.index('    this.baseStarCount = writer.count;',a)
f = source[a:b]
pairs = [
    ('    let wSum = 0;', '''    let wSum = 0;
    const audit = new Float64Array(nStars * 14);'''),
    ('      let comp: number = SplatComponent.DISC;', '''      let comp: number = SplatComponent.DISC;
      let auditBranch = 0, auditHub = -1, auditArm = -1, auditClock = NaN;
      let auditNominal = NaN, auditDrawn = NaN, auditTargetPhase = NaN;
      let auditEnhancement = NaN;'''),
    ('          let usedHubPos = false;', '''          let usedHubPos = false;
          auditBranch = 1;'''),
    ('              usedHubPos = true;', '''              usedHubPos = true;
              auditBranch = 2;
              auditHub = ctx.sfComplexes.indexOf(hub);
              auditClock = tMyr;
              auditNominal = phiHub;
              auditDrawn = phiHubPt;'''),
    ('              inArm = aPos > 0.05;', '''              inArm = aPos > 0.05;
              auditBranch = 3;
              auditArm = armK;
              auditClock = tMyr;
              auditNominal = phiArm - g1 * scatter;
              auditDrawn = phiArm;
              auditTargetPhase = phaseTarget;'''),
    ('            comp = SplatComponent.BAR;', '''            comp = SplatComponent.BAR;
            auditBranch = 4;'''),
    ('          w = sampleStarPowerLawLf(u32ToF01(h2 ^ h6), age) * (1.0 + 0.35 * aBlend * (inArm ? 1 : 0)) * barGap;',
     '''          w = sampleStarPowerLawLf(u32ToF01(h2 ^ h6), age) * (1.0 + 0.35 * aBlend * (inArm ? 1 : 0)) * barGap;
          auditEnhancement = (1.0 + 0.35 * aBlend * (inArm ? 1 : 0)) * barGap;'''),
    ('      scratch[o + 7] = i;', '''      scratch[o + 7] = i;
      audit.set([i, auditBranch, auditHub, auditArm, auditClock, auditNominal, auditDrawn,
        auditTargetPhase, u32ToF01(h2 ^ h6), auditEnhancement, x, y, age, w],i*14);'''),
    ('    this.baseStarsBuf = writer.buf.subarray(', '''    (globalThis as typeof globalThis & { __exp0149?: Float64Array }).__exp0149 = audit;
    this.baseStarsBuf = writer.buf.subarray('''),
]
for old,new in pairs:
    assert f.count(old)==1, old
    f=f.replace(old,new)
path.write_text(source[:a]+f+source[b:])
