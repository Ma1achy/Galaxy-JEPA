/**
 * Upstream provenance: Ma1achy/Rosse main @ b06d21d6f0b946285b2f0af657aa45530b617ca8
 * Exact 3D camera transform matching Rosse `camera.wgsl` (`rot_fwd` + PA roll) and
 * Python `galaxy_jepa.splats.structs.CameraView`.
 */

export interface CameraState {
  inclDeg: number;
  azDeg: number;
  paDeg: number;
  winding: number; // +1 or -1
  zoom: number;
  width: number;
  height: number;
  baseScale256: number;
  persp: number; // 0 = orthographic Telescope Zoom, > 0 = 3D Fly-Through 1/d_cam
}

export function defaultCamera(width = 512, height = 512): CameraState {
  return {
    inclDeg: 45,
    azDeg: 20,
    paDeg: 15,
    winding: 1,
    zoom: 1,
    width,
    height,
    baseScale256: 36,
    persp: 0,
  };
}

/** 3x3 row-major camera rotation matrix matching Python CameraView.rotation_matrix(). */
export function cameraRotationMatrix(cam: CameraState): Float32Array {
  const inc = (cam.inclDeg * Math.PI) / 180;
  const az = (cam.azDeg * Math.PI) / 180;
  const pa = (cam.paDeg * Math.PI) / 180;
  const ci = Math.cos(inc);
  const si = Math.sin(inc);
  const ca = Math.cos(az);
  const sa = Math.sin(az);
  const cp = Math.cos(pa);
  const sp = Math.sin(pa);
  const w = cam.winding >= 0 ? 1 : -1;

  // r_fwd rows
  const f00 = w * ca;
  const f01 = -sa;
  const f02 = 0;
  const f10 = w * sa * ci;
  const f11 = ca * ci;
  const f12 = -si;
  const f20 = w * sa * si;
  const f21 = ca * si;
  const f22 = ci;

  // r_pa @ r_fwd
  return new Float32Array([
    cp * f00 - sp * f10,
    cp * f01 - sp * f11,
    cp * f02 - sp * f12,
    sp * f00 + cp * f10,
    sp * f01 + cp * f11,
    sp * f02 + cp * f12,
    f20,
    f21,
    f22,
  ]);
}

export function cameraScalePx(cam: CameraState): number {
  return cam.baseScale256 * (cam.width / 256) * cam.zoom;
}
