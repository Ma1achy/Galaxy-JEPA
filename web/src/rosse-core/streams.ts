/**
 * Upstream provenance: Ma1achy/Rosse main @ b06d21d6f0b946285b2f0af657aa45530b617ca8
 *
 * Bidirectional port-back invariant: Rosse ink streams 0..63 are permanently frozen/reserved.
 * All photometric 3DGS, dust-volume, LOD, and specials streams start at >= 64.
 */

export const ROSSE_RESERVED_STREAM_LIMIT = 64;

export const PhotoStream = {
  stellar: 64,
  dust: 65,
  knots: 66,
  lod: 67,
  specials: 68,
} as const;

export type PhotoStreamName = keyof typeof PhotoStream;
