from pathlib import Path
import sys

source = Path(sys.argv[1])
out = Path(sys.argv[2])
text = source.read_text()
def replace(before, after):
    global text
    assert text.count(before) == 1, before
    text = text.replace(before, after)

signature = 'export function evalSpiralResponse('
helper = '''function spiralRidgeAngularSigma(ctx: GalaxyStructureContext, r: number): number {
  const radialFlare = Math.pow(Math.min(Math.max(r, 0.32), 3.1), 0.45);
  return Math.max(((0.15 + 0.42 * ctx.params.armWidth) * radialFlare) / Math.max(ctx.armsEff * 0.5, 1), 0.045);
}

'''
replace('''/**
 * Evaluate spiral arm ridge response in [0, 1] and tangent direction at (R, phi).
 */
''',helper+'''/**
 * Evaluate spiral arm ridge response in [0, 1] and tangent direction at (R, phi).
 */
''')
replace('''  // Radial arm-width flaring (sigma_arm ~ r^0.45) so arms broaden naturally into outer disc instead of constant-width tubes!
  const radialFlare = Math.pow(Math.min(Math.max(r, 0.32), 3.1), 0.45);
  const sigPhi = Math.max(((0.15 + 0.42 * ctx.params.armWidth) * radialFlare) / Math.max(m * 0.5, 1), 0.045);''',
'''  const sigPhi = spiralRidgeAngularSigma(ctx, r);''')
replace('''      const kinG = evalSpiralKinematics(ctxObj, r1);''','''      // A parent-level rotation preserves child radii and mutual distances.
      // Width is an experimental fraction of the already-defined gas ridge.
      let gmaPhase = 0;
      if (hubMode === 0) {
        const phaseDraw = boxMullerF32(
          Math.max(randF32(seed, STREAM_PHOTO_VARIATION, gId, 5), 1e-6),
          randF32(seed, STREAM_PHOTO_VARIATION, gId, 6),
        );
        gmaPhase = SCALE_LITERAL * spiralRidgeAngularSigma(ctxObj, r1) * Math.min(Math.max(phaseDraw, -2.0), 2.0);
      }
      const kinG = evalSpiralKinematics(ctxObj, r1);'''.replace('SCALE_LITERAL',str(float(sys.argv[3]))))
replace('''phi2 = spiralArmAngleAtR(ctxObj, armIdx, r2Cyl, kin2.dustPhaseRad) + sPerp2 / Math.max(r2Cyl, 0.18);''','''phi2 = spiralArmAngleAtR(ctxObj, armIdx, r2Cyl, kin2.dustPhaseRad) + sPerp2 / Math.max(r2Cyl, 0.18) + gmaPhase;''')
replace('''phi3 = spiralArmAngleAtR(ctxObj, armIdx, r3, kin3.dustPhaseRad) + (sPerp2 + sPerp3) / Math.max(r3, 0.18);''','''phi3 = spiralArmAngleAtR(ctxObj, armIdx, r3, kin3.dustPhaseRad) + (sPerp2 + sPerp3) / Math.max(r3, 0.18) + gmaPhase;''')
out.write_text(text)
