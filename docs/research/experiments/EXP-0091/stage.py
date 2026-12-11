"""Apply the private optional donor sidecar to prototype/, leaving stock/ alone."""
from pathlib import Path


def replace(path, old, new, *, last=False):
    source = path.read_text()
    if last:
        i = source.rindex(old)
        source = source[:i] + new + source[i + len(old):]
    else:
        assert source.count(old) == 1, (path, old)
        source = source.replace(old, new)
    path.write_text(source)


photo = Path("prototype/src/photometric")
cluster = photo / "subsystems/star-clusters.ts"
replace(cluster, "export interface StarClusterBudgets {", """export interface ObRootDonorId {
  readonly family: 'ob-root';
  /** Caller-owned revision of a canonical physical scene, independent of camera and LOD. */
  readonly sceneRevision: string;
  readonly modelSeed: number;
  readonly candidateIndex: number;
}

export interface ObRootDonor {
  readonly id: ObRootDonorId;
  /** Macro record slot in this generation, for a local join only. */
  readonly macroIndex: number;
  readonly positionHr: readonly [number, number, number];
  /** SSP population age in log10(year) at this scene snapshot, before binary16 packing. */
  readonly logAgeYr: number;
  readonly logZSolar: number;
  readonly luminosity1e6LsunR: number;
}

export interface ObRootDonorCapture {
  readonly sceneRevision: string;
  readonly records: ObRootDonor[];
}

export interface StarClusterBudgets {""")
replace(cluster, "  budgets: StarClusterBudgets,\n", "  budgets: StarClusterBudgets,\n  donorCapture?: ObRootDonorCapture,\n")
replace(cluster, "      writer.emit({\n        x: rx,", "      const macroIndex = writer.emit({\n        x: rx,", last=True)
replace(cluster, """        seedId: 80000 + i,
      });""", """        seedId: 80000 + i,
      });
      if (donorCapture && macroIndex >= 0) {
        donorCapture.records.push({
          id: { family: 'ob-root', sceneRevision: donorCapture.sceneRevision, modelSeed: seed, candidateIndex: i },
          macroIndex,
          positionHr: [rx, ry, rz],
          logAgeYr: rAge,
          logZSolar: rLogZ,
          luminosity1e6LsunR: lum,
        });
      }""")
proc = photo / "procedural.ts"
replace(proc, "import { emitStarClustersSubsystem } from './subsystems/star-clusters';", """import {
  emitStarClustersSubsystem,
  type ObRootDonor,
  type ObRootDonorCapture,
} from './subsystems/star-clusters';""")
replace(proc, "export interface GeneratedSplatBuffers {", """export interface ProceduralGenerationOptions {
  /** Opt-in for canonical, camera-independent source catalogue generation. */
  readonly obRootDonorSceneRevision?: string;
}

export interface GeneratedSplatBuffers {
  readonly obRootDonors?: readonly ObRootDonor[];""")
replace(proc, "export function generateProceduralSplats(params: ProceduralGalaxyParams): GeneratedSplatBuffers {", """export function generateProceduralSplats(
  params: ProceduralGalaxyParams,
  options?: ProceduralGenerationOptions,
): GeneratedSplatBuffers {
  const sceneRevision = options?.obRootDonorSceneRevision;
  if (sceneRevision !== undefined && sceneRevision.trim() === '') {
    throw new Error('OB root donor capture requires a nonempty canonical scene revision');
  }
  const donorCapture: ObRootDonorCapture | undefined = sceneRevision === undefined
    ? undefined
    : { sceneRevision, records: [] };""")
replace(proc, """    return {
      splats: writer.buf.subarray""", """    return {
      ...(donorCapture ? { obRootDonors: donorCapture.records } : {}),
      splats: writer.buf.subarray""")
replace(proc, "      exactBudgetMode,\n    });", "      exactBudgetMode,\n    }, donorCapture);")
replace(proc, """  return {
    splats,
    residuals,""", """  return {
    ...(donorCapture ? { obRootDonors: donorCapture.records } : {}),
    splats,
    residuals,""")
