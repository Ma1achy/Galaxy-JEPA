/**
 * Background Web Worker for zero-hitch SpaceEngine-style velocity-ahead octree streaming.
 * Generates upcoming L1..L15 deterministic star/dust/nebula octree cells off the main thread
 * along the camera's 3D velocity vector and transfers raw Float32Array buffers zero-copy (`Transferable`).
 */

import type { CameraState } from '../rosse-core/camera';
import type { GalaxyStructureContext } from './subsystems/galaxy-field';
import { CameraStarfieldRefiner, type PrefetchedStarfieldCell } from './subsystems/camera-starfield';

export type LodWorkerRequest =
  | {
      type: 'setContext';
      modelKey: string;
      ctx: GalaxyStructureContext;
      trackYoungAnchors?: boolean;
    }
  | {
      type: 'prefetch';
      modelKey: string;
      poses: CameraState[];
      knownKeys: number[];
      maxNewCells?: number;
    };

export interface LodWorkerResponse {
  type: 'prefetchedCells';
  modelKey: string;
  entries: PrefetchedStarfieldCell[];
}

let trackYoungAnchors = false;
let workerRefiner = new CameraStarfieldRefiner();

self.onmessage = (ev: MessageEvent<LodWorkerRequest>): void => {
  const msg = ev.data;
  if (!msg) return;

  if (msg.type === 'setContext') {
    const requested = msg.trackYoungAnchors === true;
    if (requested !== trackYoungAnchors) {
      trackYoungAnchors = requested;
      workerRefiner = new CameraStarfieldRefiner(trackYoungAnchors);
    }
    workerRefiner.setWorkerContext(msg.modelKey, msg.ctx);
    return;
  }

  if (msg.type === 'prefetch') {
    if (msg.modelKey !== workerRefiner.getModelKey()) return;
    const known = new Set<number>(msg.knownKeys);
    const entries = workerRefiner.generatePrefetchCellsForPoses(
      msg.poses,
      known,
      msg.maxNewCells ?? 36,
    );
    if (entries.length > 0) {
      const resp: LodWorkerResponse = {
        type: 'prefetchedCells',
        modelKey: msg.modelKey,
        entries,
      };
      const transfer = entries.flatMap(e => e.sourceAnchors ? [e.buffer, e.sourceAnchors] : [e.buffer]);
      (self as unknown as { postMessage: (m: LodWorkerResponse, t: Transferable[]) => void }).postMessage(
        resp,
        transfer,
      );
    }
  }
};
