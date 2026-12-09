/**
 * Upstream provenance: Ma1achy/Rosse main @ b06d21d6f0b946285b2f0af657aa45530b617ca8
 *
 * Bidirectional port-back invariant: Rosse ink streams 0..63 are permanently reserved.
 * All photometric 3DGS, dust-volume, hierarchy, variation, noise, and foreground-star
 * streams start at >= 64.
 */

export const ROSSE_RESERVED_STREAM_LIMIT = 64;

export const STREAM_PHOTO_STELLAR = 64;
export const STREAM_PHOTO_DUST = 65;
export const STREAM_PHOTO_KNOTS = 66;
export const STREAM_PHOTO_LOD = 67;
export const STREAM_PHOTO_VARIATION = 68;
export const STREAM_PHOTO_NOISE = 69;
export const STREAM_PHOTO_FGSTARS = 70;

export const PhotoStream = {
  stellar: STREAM_PHOTO_STELLAR,
  dust: STREAM_PHOTO_DUST,
  knots: STREAM_PHOTO_KNOTS,
  lod: STREAM_PHOTO_LOD,
  variation: STREAM_PHOTO_VARIATION,
  noise: STREAM_PHOTO_NOISE,
  fgstars: STREAM_PHOTO_FGSTARS,
} as const;

export type PhotoStreamName = keyof typeof PhotoStream;
