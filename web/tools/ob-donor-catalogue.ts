/** Offline canonical scene recipe and source-only catalogue. No renderer import. */
import { createHash } from 'node:crypto';
import { SCENARIO_BY_ID } from '../src/photometric/presets';
import { generateProceduralSplats } from '../src/photometric/procedural';
import { tierBudgets } from '../src/photometric/subsystems/galaxy-field';
import type { ObRootDonor } from '../src/photometric/subsystems/star-clusters';
import type { ProceduralGalaxyParams, QualityTierId } from '../src/photometric/types';

// Bump the generator contract when source-affecting model or identity semantics
// changes even if the canonical request and its normalized numbers are unchanged.
const RECIPE_VERSION = 'rosse.ob-root-catalogue/1';
const GENERATOR_SEMANTICS = 'rosse.procedural-ob-optical-allocation/tracked-v1';
const SUPPORTED_PRESETS = ['spiral', 'barred', 'flocculent'] as const;
type SupportedPresetId = typeof SUPPORTED_PRESETS[number];

type CanonicalEdits = Pick<ProceduralGalaxyParams,
  'seed' | 'intrinsicLum1e6LsunR' | 'knots' | 'dust' |
  'enableHiiNebulae' | 'enableStarClusters' | 'enableCameraStars'
>;

export interface OfflineDonorRequest {
  readonly presetId: SupportedPresetId;
  readonly model?: Readonly<Partial<CanonicalEdits>>;
  readonly sourceBudget?: QualityTierId;
}

export interface CanonicalDonorCatalogue {
  readonly canonicalSceneKey: string;
  readonly recipeVersion: typeof RECIPE_VERSION;
  readonly generatorSemantics: typeof GENERATOR_SEMANTICS;
  readonly canonicalPresetId: string;
  readonly canonicalParams: Readonly<ProceduralGalaxyParams>;
  readonly donors: readonly ObRootDonor[];
}

function plainObject(value: unknown): Record<string, unknown> {
  if (typeof value !== 'object' || value === null || Object.getPrototypeOf(value) !== Object.prototype) {
    throw new Error('Expected a plain canonical recipe object');
  }
  const descriptors = Object.getOwnPropertyDescriptors(value);
  for (const key of Reflect.ownKeys(value)) {
    if (typeof key !== 'string' || !descriptors[key]?.enumerable || !('value' in descriptors[key]!)) {
      throw new Error('Canonical recipe fields must be enumerable string-keyed data properties');
    }
  }
  return value as Record<string, unknown>;
}

function numberIn(value: unknown, name: string, min: number, max: number) {
  if (typeof value !== 'number' || !Number.isFinite(value) || value < min || value > max) {
    throw new Error('Invalid numeric canonical model edit: ' + name);
  }
  return value === 0 ? 0 : value;
}

function sceneEdits(value: unknown): Partial<CanonicalEdits> {
  if (value === undefined) return {};
  const edits: Partial<CanonicalEdits> = {};
  for (const [key, data] of Object.entries(plainObject(value))) {
    switch (key) {
      case 'seed': {
        const seed = numberIn(data, key, 0, 0xffffffff);
        if (!Number.isInteger(seed)) throw new Error('Canonical seed must be an integer');
        edits.seed = seed;
        break;
      }
      case 'intrinsicLum1e6LsunR': {
        const lr = numberIn(data, key, 0, 3.4028234663852886e38);
        if (lr === 0) throw new Error('Canonical stellar luminosity must be positive');
        edits.intrinsicLum1e6LsunR = lr;
        break;
      }
      case 'knots':
        edits[key] = numberIn(data, key, 0, 1);
        break;
      case 'dust':
        edits[key] = numberIn(data, key, 0, 1.6);
        break;
      case 'enableHiiNebulae':
      case 'enableStarClusters':
      case 'enableCameraStars':
        if (typeof data !== 'boolean') throw new Error('Expected boolean model toggle: ' + key);
        edits[key] = data;
        break;
      default:
        throw new Error('Unsupported canonical model edit: ' + key);
    }
  }
  return edits;
}

function fullTier(value: unknown): QualityTierId {
  if (value !== 'laptop_32k' && value !== 'desktop_96k' && value !== 'ultra_180k') {
    throw new Error('Canonical source budget must be a full registered tier');
  }
  return value;
}

function canonicalByteInput(params: ProceduralGalaxyParams) {
  // ProceduralGalaxyParams is a flat scalar record. Pass this same normalized
  // object to the generator so the hashed bytes describe the executed inputs.
  const fields = Object.entries(params).filter(([, value]) => value !== undefined);
  fields.sort(([a], [b]) => a < b ? -1 : a > b ? 1 : 0);
  for (const field of fields) {
    const value = field[1];
    if (typeof value === 'number' && Number.isFinite(value)) {
      if (value === 0) field[1] = 0;
    } else if (typeof value !== 'string' && typeof value !== 'boolean') {
      throw new Error('Unsupported generator input: ' + field[0]);
    }
  }
  return Object.fromEntries(fields) as ProceduralGalaxyParams;
}

export function buildCanonicalObDonorCatalogue(request: OfflineDonorRequest): CanonicalDonorCatalogue {
  const recipe = plainObject(request);
  for (const key of Object.keys(recipe)) {
    if (key !== 'presetId' && key !== 'model' && key !== 'sourceBudget') {
      throw new Error('Unsupported offline donor recipe field: ' + key);
    }
  }
  const id = recipe.presetId;
  if (typeof id !== 'string') throw new Error('A canonical preset ID is required');
  const preset = SCENARIO_BY_ID.get(id);
  if (!preset || !SUPPORTED_PRESETS.some(candidate => candidate === id) || preset.params.mergerActive) {
    throw new Error('Unsupported deterministic non-merger preset: ' + id);
  }
  const edited = { ...preset.params, ...sceneEdits(recipe.model) };
  const tier = fullTier(recipe.sourceBudget === undefined
    ? preset.params.qualityTier ?? 'desktop_96k'
    : recipe.sourceBudget);
  const budget = tierBudgets(tier, false);
  const canonicalParams = Object.freeze(canonicalByteInput({
    ...edited,
    enableCameraStars: edited.enableCameraStars ?? true,
    enableHiiNebulae: edited.enableHiiNebulae ?? true,
    enableStarClusters: edited.enableStarClusters ?? true,
    qualityTier: tier,
    nStellar: budget.nStellarMacro,
    nDustEmit: edited.dust > 0.01 ? budget.nDustMacro : 0,
  }));
  // This flag belongs to the viewer and is unused by the macro donor allocation.
  const { photometricLit: _photometricLit, ...identityParams } = canonicalParams;
  const digest = createHash('sha256')
    .update(JSON.stringify([RECIPE_VERSION, GENERATOR_SEMANTICS, preset.id, identityParams]))
    .digest('hex');
  const canonicalSceneKey = RECIPE_VERSION + ':' + digest;
  const scene = generateProceduralSplats(canonicalParams, { obRootDonorSceneRevision: canonicalSceneKey });
  if (!scene.obRootDonors) throw new Error('Canonical OB donor capture is unavailable');
  return { canonicalSceneKey, recipeVersion: RECIPE_VERSION, generatorSemantics: GENERATOR_SEMANTICS,
    canonicalPresetId: preset.id, canonicalParams, donors: scene.obRootDonors };
}
