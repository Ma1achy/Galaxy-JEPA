"""Unit & invariant tests for canonical splat structs, pcg4d RNG, and flux bijection."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from galaxy_jepa.data.transforms import AsinhStretch, Normalise
from galaxy_jepa.splats.structs import (
    PRETRAIN_V2_ASINH_Q,
    PRETRAIN_V2_MEAN,
    PRETRAIN_V2_STD,
    PROJECTED_SPLAT_2D_BYTES,
    PROJECTED_SPLAT_2D_DTYPE,
    RADIATIVE_SPLAT_3D_BYTES,
    RADIATIVE_SPLAT_3D_DTYPE,
    SPLAT_RESIDUAL_BYTES,
    SPLAT_RESIDUAL_DTYPE,
    CameraView,
    RadiativeSplat3D,
    SplatArchetype,
    SplatComponent,
    SplatEmitterFamily,
    SplatProvenance,
    SplatResidual,
    compute_shared_view_depth_slabs,
    erf_approx_f32,
    nmgy_to_stamps_f16,
    pack_f16x4_into_f32x2,
    pack_population_word,
    pack_splat_flags,
    pcg4d,
    pcg4d_vec,
    rand_f32,
    rand_f32_vec,
    stamps_f16_to_nmgy,
    unpack_f32x2_to_f16x4,
    unpack_population_word,
)


@pytest.mark.unit
@pytest.mark.invariant
def test_wgsl_struct_byte_sizes() -> None:
    assert RADIATIVE_SPLAT_3D_DTYPE.itemsize == RADIATIVE_SPLAT_3D_BYTES == 64
    assert SPLAT_RESIDUAL_DTYPE.itemsize == SPLAT_RESIDUAL_BYTES == 64
    assert PROJECTED_SPLAT_2D_DTYPE.itemsize == PROJECTED_SPLAT_2D_BYTES == 64


@pytest.mark.unit
@pytest.mark.invariant
def test_shared_erf_polynomial_and_view_slabs() -> None:
    x = torch.linspace(-5.0, 5.0, 201, dtype=torch.float32)
    approx = erf_approx_f32(x)
    exact = torch.erf(x)
    torch.testing.assert_close(approx, exact, atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(erf_approx_f32(-x), -approx, atol=1e-7, rtol=1e-7)

    cam = CameraView(incl_deg=75.0, az_deg=30.0)
    s0, s4, dz, inv_dz = compute_shared_view_depth_slabs(cam, bounds_xy=4.5, bounds_z=0.6)
    assert s0 > s4
    assert dz == pytest.approx((s0 - s4) / 4.0)
    assert dz * inv_dz == pytest.approx(1.0)


@pytest.mark.unit
def test_population_word_roundtrip() -> None:
    w = pack_population_word(
        cls_id=2,
        component=SplatComponent.CLUMP,
        provenance=SplatProvenance.PROCEDURAL_SUB_PSF_LOD,
        flags=1,
    )
    cls_id, comp, prov, flags = unpack_population_word(w)
    assert cls_id == 2
    assert comp == SplatComponent.CLUMP
    assert prov == SplatProvenance.PROCEDURAL_SUB_PSF_LOD
    assert flags == 1


@pytest.mark.unit
def test_f16x4_spectral_pack_roundtrip() -> None:
    arr = np.array([[0.25, -0.5, 1.0, -1.25], [0.0, 0.125, -0.75, 0.5]], dtype=np.float32)
    packed = pack_f16x4_into_f32x2(arr)
    assert packed.shape == (2, 2)
    assert packed.dtype == np.float32
    unpacked = unpack_f32x2_to_f16x4(packed)
    np.testing.assert_allclose(unpacked, arr, atol=1e-3)


@pytest.mark.unit
def test_pcg4d_scalar_matches_vectorised() -> None:
    indices = np.array([0, 1, 7, 42, 9999], dtype=np.uint32)
    vx, vy, vz, vw = pcg4d_vec(seed=7, stream=64, indices=indices, draw=3)
    vu = rand_f32_vec(seed=7, stream=64, indices=indices, draw=3)
    for k, idx in enumerate(indices.tolist()):
        sx, sy, sz, sw = pcg4d(7, 64, idx, 3)
        assert (int(vx[k]), int(vy[k]), int(vz[k]), int(vw[k])) == (sx, sy, sz, sw)
        assert float(vu[k]) == pytest.approx(rand_f32(7, 64, idx, 3), abs=0.0)
        assert 0.0 <= float(vu[k]) < 1.0


@pytest.mark.unit
@pytest.mark.invariant
def test_stamps_f16_nmgy_bijection_matches_pipeline() -> None:
    flux = torch.tensor(
        [[[0.0, 0.05, 1.5], [10.0, 100.0, 94767.0]]] * 3,
        dtype=torch.float64,
    )  # (3, 2, 3)
    norm_t = nmgy_to_stamps_f16(flux)
    recovered = stamps_f16_to_nmgy(norm_t)
    torch.testing.assert_close(recovered, flux, rtol=1e-6, atol=1e-6)

    # Exact match against data/transforms.py AsinhStretch + Normalise
    stretch = AsinhStretch(q=PRETRAIN_V2_ASINH_Q, flux_scale=(1.0, 1.0, 1.0))
    norm = Normalise(mean=PRETRAIN_V2_MEAN, std=PRETRAIN_V2_STD)
    expected = norm(stretch(flux.numpy()))
    np.testing.assert_allclose(norm_t.numpy(), expected, rtol=1e-12, atol=1e-12)


@pytest.mark.unit
def test_camera_rotation_orthonormal() -> None:
    for winding in (1.0, -1.0):
        cam = CameraView(incl_deg=63.0, az_deg=112.0, pa_deg=37.0, winding=winding)
        r = cam.rotation_matrix(dtype=torch.float64)
        eye = torch.eye(3, dtype=torch.float64)
        torch.testing.assert_close(r @ r.T, eye, atol=1e-12, rtol=1e-12)
        assert abs(float(torch.det(r).item())) == pytest.approx(1.0, abs=1e-12)


@pytest.mark.unit
def test_splat_and_residual_binary_packing() -> None:
    sp = RadiativeSplat3D(
        pos=torch.zeros((4, 3)),
        scale=torch.ones((4, 3)) * 0.1,
        quat=torch.tensor([[0.0, 0.0, 0.0, 1.0]] * 4),
        log_amp=torch.ones((4,)),
        u_spec=torch.zeros((4, 4)),
        dust_or_neb=torch.zeros((4,)),
        cls_id=torch.zeros((4,), dtype=torch.int64),
        component=torch.full((4,), int(SplatComponent.DISC), dtype=torch.int64),
        provenance=torch.zeros((4,), dtype=torch.int64),
        parent_id=torch.arange(4, dtype=torch.int64),
        flags=torch.zeros((4,), dtype=torch.int64),
    )
    raw = sp.to_binary()
    assert raw.nbytes == 4 * 64
    res = SplatResidual.zeros_like(sp)
    raw_res = res.to_binary()
    assert raw_res.nbytes == 4 * 64
    assert np.all(raw_res["dpos_da"] == 0.0)


@pytest.mark.unit
def test_abi_v2_layout_and_cross_language_vector() -> None:
    dtype = RADIATIVE_SPLAT_3D_DTYPE
    assert dtype.names == (
        "pos",
        "meta",
        "scale",
        "dust_or_neb",
        "quat",
        "log_amp",
        "spec01",
        "spec23",
        "seed_id",
    )
    assert [dtype.fields[key][1] for key in dtype.names] == [0, 12, 16, 28, 32, 48, 52, 56, 60]
    for key in ("meta", "spec01", "spec23", "seed_id"):
        assert dtype[key].str == "<u4"
    # This witness is shared with the Rosse writer tests, with every metadata bit set.
    expected = bytes.fromhex(
        "0000803f 00000040 00004040 ffffffff"
        "00008040 0000a040 0000c040 0000e040"
        "00000000 00000000 00000000 0000803f"
        "00000042 003c00c0 00420044 0100807f"
    )
    sp = RadiativeSplat3D.from_binary(expected)
    assert sp.pos.tolist() == [[1, 2, 3]]
    assert sp.scale.tolist() == [[4, 5, 6]]
    assert sp.dust_or_neb.item() == 7
    assert sp.quat.tolist() == [[0, 0, 0, 1]]
    assert sp.log_amp.item() == 32
    assert sp.u_spec.tolist() == [[1, -2, 3, 4]]
    assert sp.parent_id.item() == 0x7F800001
    assert sp.cls_id.item() == 255
    assert sp.component.item() == 15
    assert sp.provenance.item() == 3
    assert sp.flags.item() == 0x3FFFF
    assert sp.to_binary().tobytes() == expected


@pytest.mark.unit
def test_abi_v2_metadata_and_integer_carriers() -> None:
    words = np.zeros((26, 16), dtype="<u4")
    records = words[1:-1]
    carriers = [0x80000000, 0x7F800001, 0xFF802342, 0xFFFFFFFF]
    for i, row in enumerate(records):
        flags = pack_splat_flags(
            is_dust_emission=bool(i & 1),
            is_foreground_star=bool(i & 2),
            is_dust_extinction=bool(i & 4),
            hierarchy_level=i % 8,
            archetype=i % 8,
            emitter_family=i % 8,
            frame_id=(0, 1, 63)[i // 8],
        )
        row[3] = pack_population_word(
            i, SplatComponent(i % len(SplatComponent)), SplatProvenance(i % 4), flags
        )
        row[13:16] = [carriers[(i + j) % 4] for j in range(3)]
    sp = RadiativeSplat3D.from_binary(records.view(np.uint8))
    assert sp.frame_id.tolist() == [0] * 8 + [1] * 8 + [63] * 8
    assert (
        sp.emitter_family.tolist()
        == sp.hierarchy_level.tolist()
        == sp.archetype.tolist()
        == list(range(8)) * 3
    )
    assert sp.is_dust_emission.tolist() == [bool(i & 1) for i in range(24)]
    assert sp.is_foreground_star.tolist() == [bool(i & 2) for i in range(24)]
    assert sp.is_dust_extinction.tolist() == [bool(i & 4) for i in range(24)]
    assert sp.to_binary().tobytes() == records.tobytes()
    for arch in SplatArchetype:
        for family in SplatEmitterFamily:
            assert (
                pack_splat_flags(archetype=arch, emitter_family=family) == arch << 6 | family << 9
            )
    assert pack_splat_flags(is_dust_emission=True) == 513
    with pytest.raises(ValueError, match="Invalid integer"):
        sp.parent_id[0] = 1 << 32
        sp.to_binary()
    with pytest.raises(ValueError):
        RadiativeSplat3D.from_binary(records.tobytes()[:-1])
    for kwargs in (
        {"frame_id": 64},
        {"hierarchy_level": 8},
        {"emitter_family": -1},
        {"archetype": 8},
    ):
        with pytest.raises(ValueError):
            pack_splat_flags(**kwargs)
