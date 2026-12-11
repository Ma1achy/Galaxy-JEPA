import { describe, expect, it } from 'vitest';
import { defaultCamera, projectPoint3DToScreen, resolveCameraGeometry } from '../../src/rosse-core/camera';

describe('camera geometry policy', () => {
  it('matches the orbit scale on the pivot plane while resolving foreground depth in native geometry', () => {
    const orbit = { ...defaultCamera(272, 272), inclDeg: 0, azDeg: 0, zoom: 16 };
    const literal = resolveCameraGeometry(orbit, 'literal');
    const native = resolveCameraGeometry(orbit, 'native');
    expect(literal).toBe(orbit);
    expect(native.mode).toBe('fly');
    const control = projectPoint3DToScreen(literal, .03, 0, 0)!;
    expect(projectPoint3DToScreen(native, .03, 0, 0)![0]).toBeCloseTo(control[0], 4);

    const nearZ = native.flyPos![2] / 2;
    const near = projectPoint3DToScreen(native, .03, 0, nearZ)!;
    expect(near[0] - 136).toBeCloseTo(2 * (control[0] - 136), 4);
    expect(projectPoint3DToScreen(native, 0, 0, native.flyPos![2] + .2)).toBeNull();
  });

  it('honours explicitly chosen orthographic and weak perspective geometry', () => {
    const ortho = { ...defaultCamera(), autoPersp: false };
    const weak = { ...defaultCamera(), persp: .05 };
    expect(resolveCameraGeometry(ortho, 'native')).toBe(ortho);
    expect(resolveCameraGeometry(weak, 'native')).toBe(weak);
  });
});
