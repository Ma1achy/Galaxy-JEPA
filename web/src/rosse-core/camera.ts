/**
 * Upstream provenance: Ma1achy/Rosse main @ b06d21d6f0b946285b2f0af657aa45530b617ca8
 * Dual-mode 3D camera supporting:
 * 1. Orbit Mode (`mode = 'orbit'`): Rosse-compatible telescope / weak-perspective orbit + pan + zoom
 *    matching Python `galaxy_jepa.splats.structs.CameraView` bit-for-bit.
 * 2. 6-DOF Fly Mode (`mode = 'fly'`): Gimbal-lock-free quaternion pinhole camera with WASD planar/view
 *    translation, Space (up) / Shift (down), Q/E roll, mouse-look pitch/yaw, and scroll-wheel speed.
 */

export type CameraControlMode = 'orbit' | 'fly';

export interface CameraState {
  inclDeg: number;
  azDeg: number;
  paDeg: number;
  winding: number; // +1 or -1
  zoom: number;
  width: number;
  height: number;
  baseScale256: number;
  persp: number; // Orbit mode: 0 = orthographic, > 0 = weak perspective 1/d_cam
  panGal: [number, number, number];
  /** Active camera control & projection mode ('orbit' by default). */
  mode?: CameraControlMode;
  /** 6-DOF Fly Mode eye position in 3D galaxy disc scale lengths (h_R). */
  flyPos?: [number, number, number];
  /** 6-DOF Fly Mode orientation quaternion [x, y, z, w] whose transpose rows form R_cam. */
  flyQuat?: [number, number, number, number];
  /** Pinhole vertical field-of-view in degrees for Fly Mode (default 55°). */
  fovYDeg?: number;
  /** Fly translation speed in h_R / second (scroll wheel scales multiplicatively). */
  flySpeed?: number;
  /** Pinhole near-plane clip distance in h_R (default 0.015). */
  nearClip?: number;
  /** Explicit Q/E roll bank angle in radians for horizon-stabilized Fly Mode (0 = level horizon). */
  flyBankRad?: number;
  /** If true, uses unconstrained zero-G spacecraft local pitch/yaw instead of horizon-stabilized look. */
  freeZeroGFly?: boolean;
  /** If true (default), zooming past 12x in Orbit smoothly couples 3D weak perspective for interior feel. */
  autoPersp?: boolean;
}

export interface FlyInputState {
  forward: number; // W (+1) / S (-1)
  right: number; // D (+1) / A (-1)
  up: number; // Space (+1) / Shift (-1)
  roll: number; // E (+1) / Q (-1)
  yawDeltaRad: number; // mouse dx
  pitchDeltaRad: number; // mouse dy
}

export function defaultCamera(width = 512, height = 512): CameraState {
  return {
    inclDeg: 45,
    azDeg: 20,
    paDeg: 0,
    winding: 1,
    zoom: 1,
    width,
    height,
    baseScale256: 36,
    persp: 0,
    panGal: [0, 0, 0],
    mode: 'orbit',
    flyPos: [0, -5.2, 4.2],
    flyQuat: [0, 0, 0, 1],
    fovYDeg: 55,
    flySpeed: 1.8,
    nearClip: 0.015,
    flyBankRad: 0,
    freeZeroGFly: false,
    autoPersp: true,
  };
}

function quatNormalize(q: [number, number, number, number]): [number, number, number, number] {
  const n = Math.max(Math.hypot(q[0], q[1], q[2], q[3]), 1e-12);
  return [q[0] / n, q[1] / n, q[2] / n, q[3] / n];
}

/** Convert unit quaternion [x, y, z, w] directly to row-major 3x3 R_cam. */
function quatToRowMajorCam(qIn: [number, number, number, number]): Float32Array {
  const [x, y, z, w] = quatNormalize(qIn);
  const xx = x * x;
  const yy = y * y;
  const zz = z * z;
  const xy = x * y;
  const xz = x * z;
  const yz = y * z;
  const wx = w * x;
  const wy = w * y;
  const wz = w * z;
  return new Float32Array([
    1 - 2 * (yy + zz),
    2 * (xy - wz),
    2 * (xz + wy),
    2 * (xy + wz),
    1 - 2 * (xx + zz),
    2 * (yz - wx),
    2 * (xz - wy),
    2 * (yz + wx),
    1 - 2 * (xx + yy),
  ]);
}

/** Extract unit quaternion [x, y, z, w] from a proper SO(3) row-major 3x3 matrix (det = +1). */
export function mat3ToQuat(m: Float32Array): [number, number, number, number] {
  const m00 = m[0] ?? 1;
  const m01 = m[1] ?? 0;
  const m02 = m[2] ?? 0;
  const m10 = m[3] ?? 0;
  const m11 = m[4] ?? 1;
  const m12 = m[5] ?? 0;
  const m20 = m[6] ?? 0;
  const m21 = m[7] ?? 0;
  const m22 = m[8] ?? 1;
  const tr = m00 + m11 + m22;

  let qx = 0;
  let qy = 0;
  let qz = 0;
  let qw = 1;
  if (tr > 0) {
    const s = Math.sqrt(tr + 1.0) * 2;
    qw = 0.25 * s;
    qx = (m21 - m12) / s;
    qy = (m02 - m20) / s;
    qz = (m10 - m01) / s;
  } else if (m00 > m11 && m00 > m22) {
    const s = Math.sqrt(1.0 + m00 - m11 - m22) * 2;
    qw = (m21 - m12) / s;
    qx = 0.25 * s;
    qy = (m01 + m10) / s;
    qz = (m02 + m20) / s;
  } else if (m11 > m22) {
    const s = Math.sqrt(1.0 + m11 - m00 - m22) * 2;
    qw = (m02 - m20) / s;
    qx = (m01 + m10) / s;
    qy = 0.25 * s;
    qz = (m12 + m21) / s;
  } else {
    const s = Math.sqrt(1.0 + m22 - m00 - m11) * 2;
    qw = (m10 - m01) / s;
    qx = (m02 + m20) / s;
    qy = (m12 + m21) / s;
    qz = 0.25 * s;
  }
  return quatNormalize([qx, qy, qz, qw]);
}

/** Orbit-only 3x3 rotation matrix matching Python CameraView.rotation_matrix(). */
export function orbitRotationMatrix(cam: CameraState): Float32Array {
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

  const f00 = w * ca;
  const f01 = -sa;
  const f02 = 0;
  const f10 = w * sa * ci;
  const f11 = ca * ci;
  const f12 = -si;
  const f20 = w * sa * si;
  const f21 = ca * si;
  const f22 = ci;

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

/** Active 3x3 row-major camera rotation matrix (Orbit or 6-DOF Fly). */
export function cameraRotationMatrix(cam: CameraState): Float32Array {
  if (cam.mode === 'fly' && cam.flyQuat) {
    return quatToRowMajorCam(cam.flyQuat);
  }
  return orbitRotationMatrix(cam);
}

export function cameraScalePx(cam: CameraState): number {
  return cam.baseScale256 * (Math.min(cam.width, cam.height) / 256) * cam.zoom;
}

export function cameraFocalPx(cam: CameraState): number {
  const fovRad = (Math.min(Math.max(cam.fovYDeg ?? 55, 20), 115) * Math.PI) / 180;
  return (0.5 * cam.height) / Math.tan(0.5 * fovRad);
}

/** Reference origin subtracted before multiplying by R_cam (`panGal` in Orbit, `flyPos` in Fly). */
export function cameraRefOrigin(cam: CameraState): [number, number, number] {
  if (cam.mode === 'fly' && cam.flyPos) {
    return cam.flyPos;
  }
  return cam.panGal;
}

/** Seamlessly transition Orbit -> 6-DOF Fly without jumping the apparent galaxy size or orientation. */
export function enterFlyFromOrbit(cam: CameraState): void {
  const rOrbit = orbitRotationMatrix({ ...cam, winding: 1 });
  // Ensure proper SO(3) determinant (+1) for quaternion extraction
  cam.winding = 1;
  const focalPx = cameraFocalPx(cam);
  const scalePx = Math.max(cameraScalePx(cam), 1e-3);
  const dEye = focalPx / scalePx;
  const backX = rOrbit[6] ?? 0;
  const backY = rOrbit[7] ?? 0;
  const backZ = rOrbit[8] ?? 1;
  cam.flyPos = [
    (cam.panGal[0] ?? 0) + dEye * backX,
    (cam.panGal[1] ?? 0) + dEye * backY,
    (cam.panGal[2] ?? 0) + dEye * backZ,
  ];
  cam.flyQuat = mat3ToQuat(rOrbit);
  // Extract exact horizon bank angle around forward (-back) so Horizon-Stabilized Fly starts with 0.000 deg jump!
  const fx = -backX;
  const fy = -backY;
  const fz = -backZ;
  const horizLen = Math.hypot(fx, fy);
  if (horizLen > 1e-4) {
    // Right-handed SO(3) horizon frame: r0 = normalize(Z_world x f) = (-fy, fx, 0) / horizLen; d0 = r0 x f
    const r0x = -fy / horizLen;
    const r0y = fx / horizLen;
    const d0x = r0y * fz;
    const d0y = -r0x * fz;
    const d0z = r0x * fy - r0y * fx;
    const rx = rOrbit[0] ?? 1;
    const ry = rOrbit[1] ?? 0;
    const rz = rOrbit[2] ?? 0;
    const cosB = rx * r0x + ry * r0y;
    const sinB = rx * d0x + ry * d0y + rz * d0z;
    cam.flyBankRad = Math.atan2(sinB, cosB);
  } else {
    cam.flyBankRad = (-cam.paDeg * Math.PI) / 180;
  }
  cam.nearClip = cam.nearClip ?? 0.015;
  cam.flySpeed = cam.flySpeed ?? 1.8;
  cam.fovYDeg = cam.fovYDeg ?? 55;
  cam.mode = 'fly';
}

/** Transition 6-DOF Fly -> Orbit around the nearest 3D look-ray point without snapping away when inside the galaxy. */
export function enterOrbitFromFly(cam: CameraState): void {
  const r = cameraRotationMatrix(cam);
  const eye = cam.flyPos ?? [0, -5, 4];
  const fwdX = -(r[6] ?? 0);
  const fwdY = -(r[7] ?? 0);
  const fwdZ = -(r[8] ?? -1);
  // Project galaxy origin onto camera look ray; if inside the galaxy, keep a local focal distance instead of snapping to 6.0!
  const tClosest = -(eye[0] * fwdX + eye[1] * fwdY + eye[2] * fwdZ);
  const rEye = Math.hypot(eye[0], eye[1], eye[2]);
  const fallbackD = Math.min(Math.max(rEye * 0.45, 0.08), 6.0);
  const dEye = Math.min(Math.max(tClosest > 0.04 ? tClosest : fallbackD, 0.04), 35.0);
  cam.panGal = [eye[0] + dEye * fwdX, eye[1] + dEye * fwdY, eye[2] + dEye * fwdZ];

  const backX = r[6] ?? 0;
  const backY = r[7] ?? 0;
  const backZ = Math.min(Math.max(r[8] ?? 1, -1), 1);
  const inclRad = Math.acos(backZ);
  cam.inclDeg = Number(Math.min(Math.max((inclRad * 180) / Math.PI, 0), 180).toFixed(3));
  if (Math.hypot(backX, backY) > 1e-4) {
    cam.azDeg = Number(((Math.atan2(backX, backY) * 180) / Math.PI).toFixed(3));
  }
  cam.paDeg = Number((((-(cam.flyBankRad ?? 0) * 180) / Math.PI) % 360).toFixed(2));
  const focalPx = cameraFocalPx(cam);
  const basePx = cam.baseScale256 * (Math.min(cam.width, cam.height) / 256);
  cam.zoom = Number(Math.min(Math.max(focalPx / Math.max(dEye * basePx, 1e-4), 0.08), 4096.0).toFixed(4));
  cam.mode = 'orbit';
}

/**
 * Smooth, zero-stiction screen-aligned arcball orbit drag.
 * Unrotates (dxPx, dyPx) by `-paDeg` so horizontal/vertical mouse drags always match screen axes
 * regardless of position angle, and avoids integer rounding so slow drags never stick.
 */
export function orbitDragScreenDelta(cam: CameraState, dxPx: number, dyPx: number): void {
  const paRad = (cam.paDeg * Math.PI) / 180;
  const cp = Math.cos(paRad);
  const sp = Math.sin(paRad);
  const u = cp * dxPx + sp * dyPx;
  const v = -sp * dxPx + cp * dyPx;
  const w = cam.winding >= 0 ? 1 : -1;

  // Near-side galaxy surface follows the user's cursor right (+u) and down (+v) smoothly across 0..180 deg
  const nextAz = (((cam.azDeg - u * 0.36 * w) % 360) + 540) % 360 - 180;
  const nextIncl = Math.min(Math.max(cam.inclDeg - v * 0.32, 0.0), 180.0);
  cam.azDeg = Number(nextAz.toFixed(4));
  cam.inclDeg = Number(nextIncl.toFixed(4));
}

/**
 * Exact 1:1 pixel-locked 3D camera-plane pan (`panGal -= (dx/s) * camRight + (dy/s) * camDown`).
 */
export function panOrbitScreenDelta(cam: CameraState, dxPx: number, dyPx: number): void {
  const r = cameraRotationMatrix(cam);
  const invScale = 1.0 / Math.max(cameraScalePx(cam), 1e-4);
  const ux = dxPx * invScale;
  const uy = dyPx * invScale;
  cam.panGal = [
    (cam.panGal[0] ?? 0) - ux * (r[0] ?? 1) - uy * (r[3] ?? 0),
    (cam.panGal[1] ?? 0) - ux * (r[1] ?? 0) - uy * (r[4] ?? 1),
    (cam.panGal[2] ?? 0) - ux * (r[2] ?? 0) - uy * (r[5] ?? 0),
  ];
}

/**
 * Intersect a screen pixel `(px, py)` with the 3D galaxy density peak along the view ray
 * (works cleanly at all inclinations including 82..98 deg razor edge-on, warps, and mergers!).
 */
export function screenPointToGalaxyTarget3D(
  cam: CameraState,
  px: number,
  py: number,
): [number, number, number] {
  const r = cameraRotationMatrix(cam);
  const s = Math.max(cameraScalePx(cam), 1e-4);
  const vx = (px - 0.5 * cam.width) / s;
  const vy = (py - 0.5 * cam.height) / s;
  const ox = (cam.panGal[0] ?? 0) + vx * (r[0] ?? 1) + vy * (r[3] ?? 0);
  const oy = (cam.panGal[1] ?? 0) + vx * (r[1] ?? 0) + vy * (r[4] ?? 1);
  const oz = (cam.panGal[2] ?? 0) + vx * (r[2] ?? 0) + vy * (r[5] ?? 0);
  const bx = r[6] ?? 0;
  const by = r[7] ?? 0;
  const bz = r[8] ?? 1;

  // Sample 25 points along the ray around closest approach to galaxy origin to find highest 3D disc+bulge weight
  const t0 = -(ox * bx + oy * by + oz * bz);
  let bestT = t0;
  let bestScore = -1;
  for (let k = -12; k <= 12; k++) {
    const t = t0 + k * 0.22;
    const gx = ox + t * bx;
    const gy = oy + t * by;
    const gz = oz + t * bz;
    const rCyl = Math.hypot(gx, gy);
    const r3 = Math.hypot(rCyl, gz);
    const discW = Math.exp(-rCyl * 0.85) * Math.exp(-Math.abs(gz) / 0.085);
    const bulgeW = 0.65 * Math.exp(-2.2 * Math.pow(Math.max(r3, 0.02), 0.5));
    const score = discW + bulgeW;
    if (score > bestScore) {
      bestScore = score;
      bestT = t;
    }
  }
  const tClamped = Math.min(Math.max(bestT, -14.0), 14.0);
  return [ox + tClamped * bx, oy + tClamped * by, oz + tClamped * bz];
}

/**
 * Cursor-anchored multi-decade Orbit wheel zoom (0.08x .. 4,096x) so zooming into a spiral arm,
 * star cluster, or nebula keeps the feature under the mouse cursor stationary on screen.
 */
export function zoomOrbitAtScreenPoint(
  cam: CameraState,
  factor: number,
  px: number,
  py: number,
): void {
  const prevZoom = Math.max(cam.zoom, 0.08);
  const nextZoom = Number(Math.min(Math.max(prevZoom * factor, 0.08), 4096.0).toFixed(4));
  if (Math.abs(nextZoom - prevZoom) < 1e-6) return;

  const r = cameraRotationMatrix(cam);
  const sPrev = Math.max(cameraScalePx(cam), 1e-4);
  const dx = px - 0.5 * cam.width;
  const dy = py - 0.5 * cam.height;
  cam.zoom = nextZoom;
  const sNext = Math.max(cameraScalePx(cam), 1e-4);
  const k = 1.0 / sPrev - 1.0 / sNext;
  cam.panGal = [
    (cam.panGal[0] ?? 0) + dx * k * (r[0] ?? 1) + dy * k * (r[3] ?? 0),
    (cam.panGal[1] ?? 0) + dx * k * (r[1] ?? 0) + dy * k * (r[4] ?? 1),
    (cam.panGal[2] ?? 0) + dx * k * (r[2] ?? 0) + dy * k * (r[5] ?? 0),
  ];
}

/**
 * Advance 6-DOF Fly camera by `dtSec` under WASD + Space/Shift + Q/E Roll + Mouse-Look.
 * Fixes horizontal yaw sign (+dx -> look right) and defaults to Horizon-Stabilized look
 * (zero uncommanded roll drift on circular mouse motion, with explicit Q/E roll banking).
 */
export function stepFlyCamera(cam: CameraState, input: FlyInputState, dtSec: number): boolean {
  if (cam.mode !== 'fly') return false;
  const dt = Math.min(Math.max(dtSec, 0), 0.1);
  const r = cameraRotationMatrix(cam);

  // Local camera axes in galaxy space:
  // row 0 = right (+X_scr), row 1 = down (+Y_scr -> up = -row 1), row 2 = back (+z_view -> fwd = -row 2)
  let rx = r[0] ?? 1;
  let ry = r[1] ?? 0;
  let rz = r[2] ?? 0;
  let dx = r[3] ?? 0;
  let dy = r[4] ?? 1;
  let dz = r[5] ?? 0;
  let bx = r[6] ?? 0;
  let by = r[7] ?? 0;
  let bz = r[8] ?? 1;

  let moved = false;
  const rollAngle = input.roll * 1.85 * dt; // Q (-1) = CCW, E (+1) = CW
  const yaw = input.yawDeltaRad; // +dx = look RIGHT
  const pitch = input.pitchDeltaRad; // +dy = look DOWN, -dy = look UP

  if (Math.abs(yaw) > 1e-7 || Math.abs(pitch) > 1e-7 || Math.abs(rollAngle) > 1e-7) {
    moved = true;

    if (!cam.freeZeroGFly) {
      // --- Horizon-Stabilized FPS / SpaceEngine Mode (zero circular-mouse roll drift!) ---
      let fx = -bx;
      let fy = -by;
      let fz = -bz;
      let bank = (cam.flyBankRad ?? 0) + rollAngle;
      if (bank > Math.PI) bank -= 2 * Math.PI;
      if (bank < -Math.PI) bank += 2 * Math.PI;
      cam.flyBankRad = bank;

      // Apply mouse displacement in current banked screen axes (dx > 0 -> +right, dy > 0 -> +down),
      // then reconstruct clean horizon-level frame + explicit bank angle!
      if (Math.abs(yaw) > 1e-7) {
        const cy = Math.cos(yaw);
        const sy = Math.sin(yaw);
        // Rotate around banked up axis (-d) or world Z when near level so horizontal drag moves strictly right on screen
        const nfx = cy * fx + sy * rx;
        const nfy = cy * fy + sy * ry;
        const nfz = cy * fz + sy * rz;
        const fn = Math.max(Math.hypot(nfx, nfy, nfz), 1e-9);
        fx = nfx / fn;
        fy = nfy / fn;
        fz = nfz / fn;
      }
      if (Math.abs(pitch) > 1e-7) {
        // Re-orthogonalize current right-handed horizon frame (r0 = Z_world x f, d0 = r0 x f) before pitching
        let r0x = -fy;
        let r0y = fx;
        const r0z = 0;
        let r0n = Math.hypot(r0x, r0y);
        if (r0n < 1e-5) {
          r0x = 1;
          r0y = 0;
          r0n = 1;
        }
        r0x /= r0n;
        r0y /= r0n;
        const d0x = r0y * fz;
        const d0y = -r0x * fz;
        const d0z = r0x * fy - r0y * fx;
        const cb = Math.cos(bank);
        const sb = Math.sin(bank);
        const curDx = -sb * r0x + cb * d0x;
        const curDy = -sb * r0y + cb * d0y;
        const curDz = -sb * r0z + cb * d0z;

        const cp = Math.cos(pitch);
        const sp = Math.sin(pitch);
        let nfx = cp * fx + sp * curDx;
        let nfy = cp * fy + sp * curDy;
        let nfz = cp * fz + sp * curDz;
        const fn = Math.max(Math.hypot(nfx, nfy, nfz), 1e-9);
        nfx /= fn;
        nfy /= fn;
        nfz /= fn;
        // Clamp zenith/nadir within 89.3 deg of world +/-Z so horizon never flips involuntarily
        const maxZ = Math.sin((89.3 * Math.PI) / 180);
        if (Math.abs(nfz) <= maxZ || Math.abs(nfz) < Math.abs(fz)) {
          fx = nfx;
          fy = nfy;
          fz = nfz;
        }
      }

      // Build exact zero-drift right-handed SO(3) horizon frame (r0 = normalize(Z_world x f), d0 = r0 x f) + explicit Q/E bank
      let r0x = -fy;
      let r0y = fx;
      let r0n = Math.hypot(r0x, r0y);
      if (r0n < 1e-5) {
        r0x = 1;
        r0y = 0;
        r0n = 1;
      }
      r0x /= r0n;
      r0y /= r0n;
      const d0x = r0y * fz;
      const d0y = -r0x * fz;
      const d0z = r0x * fy - r0y * fx;
      const cb = Math.cos(bank);
      const sb = Math.sin(bank);
      rx = cb * r0x + sb * d0x;
      ry = cb * r0y + sb * d0y;
      rz = sb * d0z;
      dx = -sb * r0x + cb * d0x;
      dy = -sb * r0y + cb * d0y;
      dz = cb * d0z;
      bx = -fx;
      by = -fy;
      bz = -fz;
    } else {
      // --- Unconstrained 6-DOF Zero-G Spacecraft Mode (fixed +yaw -> look right!) ---
      if (Math.abs(yaw) > 1e-7) {
        const cy = Math.cos(yaw);
        const sy = Math.sin(yaw);
        const nrx = cy * rx + sy * bx;
        const nry = cy * ry + sy * by;
        const nrz = cy * rz + sy * bz;
        bx = -sy * rx + cy * bx;
        by = -sy * ry + cy * by;
        bz = -sy * rz + cy * bz;
        rx = nrx;
        ry = nry;
        rz = nrz;
      }
      if (Math.abs(pitch) > 1e-7) {
        const cp = Math.cos(pitch);
        const sp = Math.sin(pitch);
        const ndx = cp * dx + sp * bx;
        const ndy = cp * dy + sp * by;
        const ndz = cp * dz + sp * bz;
        bx = -sp * dx + cp * bx;
        by = -sp * dy + cp * by;
        bz = -sp * dz + cp * bz;
        dx = ndx;
        dy = ndy;
        dz = ndz;
      }
      if (Math.abs(rollAngle) > 1e-7) {
        const cr = Math.cos(rollAngle);
        const sr = Math.sin(rollAngle);
        const nrx = cr * rx + sr * dx;
        const nry = cr * ry + sr * dy;
        const nrz = cr * rz + sr * dz;
        dx = -sr * rx + cr * dx;
        dy = -sr * ry + cr * dy;
        dz = -sr * rz + cr * dz;
        rx = nrx;
        ry = nry;
        rz = nrz;
      }

      const rn = Math.max(Math.hypot(rx, ry, rz), 1e-9);
      rx /= rn;
      ry /= rn;
      rz /= rn;
      const dotRD = rx * dx + ry * dy + rz * dz;
      dx -= dotRD * rx;
      dy -= dotRD * ry;
      dz -= dotRD * rz;
      const dn = Math.max(Math.hypot(dx, dy, dz), 1e-9);
      dx /= dn;
      dy /= dn;
      dz /= dn;
      bx = ry * dz - rz * dy;
      by = rz * dx - rx * dz;
      bz = rx * dy - ry * dx;
    }

    cam.flyQuat = mat3ToQuat(new Float32Array([rx, ry, rz, dx, dy, dz, bx, by, bz]));
  }

  // Translation: W/S along forward (-back), D/A along right, Space (+up = -down) / Shift (-up = +down)
  const fIn = input.forward;
  const rIn = input.right;
  const uIn = input.up;
  if (Math.abs(fIn) > 1e-5 || Math.abs(rIn) > 1e-5 || Math.abs(uIn) > 1e-5) {
    moved = true;
    let vx = fIn * -bx + rIn * rx + uIn * -dx;
    let vy = fIn * -by + rIn * ry + uIn * -dy;
    let vz = fIn * -bz + rIn * rz + uIn * -dz;
    const vn = Math.hypot(vx, vy, vz);
    if (vn > 1.0) {
      vx /= vn;
      vy /= vn;
      vz /= vn;
    }
    const pos = cam.flyPos ?? [0, -5, 4];
    // Proximity-adaptive speed damping inside thin disc / dense core so deep cluster exploration stays silky smooth!
    const distDisc = Math.hypot(Math.max(Math.hypot(pos[0], pos[1]) - 2.6, 0), pos[2] * 3.2);
    const proxFactor = Math.min(Math.max(0.18 + 0.42 * distDisc, 0.18), 1.35);
    const step = (cam.flySpeed ?? 1.8) * proxFactor * dt;
    cam.flyPos = [pos[0] + vx * step, pos[1] + vy * step, pos[2] + vz * step];
  }
  return moved;
}

/** Project a 3D galaxy-frame point to 2D screen [sx, sy, depthInFront, zView] (null if behind pinhole). */
export function projectPoint3DToScreen(
  cam: CameraState,
  x: number,
  y: number,
  z: number,
): [number, number, number, number] | null {
  const r = cameraRotationMatrix(cam);
  const orig = cameraRefOrigin(cam);
  const dx = x - orig[0];
  const dy = y - orig[1];
  const dz = z - orig[2];
  const xv = (r[0] ?? 1) * dx + (r[1] ?? 0) * dy + (r[2] ?? 0) * dz;
  const yv = (r[3] ?? 0) * dx + (r[4] ?? 1) * dy + (r[5] ?? 0) * dz;
  const zv = (r[6] ?? 0) * dx + (r[7] ?? 0) * dy + (r[8] ?? 1) * dz;

  const cx = 0.5 * cam.width;
  const cy = 0.5 * cam.height;
  if (cam.mode === 'fly') {
    const depth = -zv;
    const near = Math.max(cam.nearClip ?? 0.035, 0.02);
    if (depth <= near) return null;
    const sEff = cameraFocalPx(cam) / depth;
    return [cx + xv * sEff, cy + yv * sEff, depth, zv];
  }
  const perspAbs = Math.abs(cam.persp);
  const kp = perspAbs === 0 ? 1 : 1 / Math.max(1 - zv * perspAbs, 0.25);
  const sEff = cameraScalePx(cam) * kp;
  return [cx + xv * sEff, cy + yv * sEff, 10 - zv, zv];
}

/**
 * Shared per-view camera-depth slab bounds [s0, s4, dzSlab, invDzSlab].
 * Matches Python `compute_shared_view_depth_slabs(camera, bounds_xy, bounds_z)` in Orbit Mode,
 * and clamps `s0 <= -nearClip` in 6-DOF Fly Mode so all 4 slabs lie in front of the lens.
 */
export function computeSharedViewDepthSlabs(
  cam: CameraState,
  boundsXy = 4.5,
  boundsZ = 0.6,
): [number, number, number, number] {
  const r = cameraRotationMatrix(cam);
  const r20 = r[6] ?? 0;
  const r21 = r[7] ?? 0;
  const r22 = r[8] ?? 1;
  const orig = cameraRefOrigin(cam);
  const px = orig[0] ?? 0;
  const py = orig[1] ?? 0;
  const pz = orig[2] ?? 0;

  let zMax = -Infinity;
  let zMin = Infinity;
  for (const sx of [-1, 1]) {
    for (const sy of [-1, 1]) {
      for (const sz of [-1, 1]) {
        const dx = sx * boundsXy - px;
        const dy = sy * boundsXy - py;
        const dz = sz * boundsZ - pz;
        const zv = r20 * dx + r21 * dy + r22 * dz;
        if (zv > zMax) zMax = zv;
        if (zv < zMin) zMin = zv;
      }
    }
  }
  let s0 = zMax + 1e-3;
  let s4 = zMin - 1e-3;
  if (cam.mode === 'fly') {
    const nearZ = -Math.max(cam.nearClip ?? 0.035, 0.02);
    s0 = Math.min(s0, nearZ);
    if (s4 >= s0 - 0.05) {
      s4 = s0 - 1.0;
    }
  }
  const span = Math.max(s0 - s4, 1e-3);
  const dzSlab = span / 4;
  return [s0, s4, dzSlab, 1 / dzSlab];
}
