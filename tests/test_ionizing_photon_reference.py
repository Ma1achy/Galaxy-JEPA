import numpy as np
import pytest

from tools.realism_loop.ionizing_photon_reference import trace_ionizing_photons


def test_partition_birth_absorption_diffuse_absorption_and_escape():
    source_rate = 7e49
    gas_depth = np.array([[.2, 0], [0, .4]])
    dust_depth = np.array([[0, .3], [.1, 0]])
    weights = np.array([.25, .75])
    result = trace_ionizing_photons(
        source_rate, weights, gas_depth, dust_depth,
        birth_gas_fraction=.6, birth_dust_fraction=.1,
    )
    incident = .3 * weights
    expected_gas = [[incident[0] * (1 - np.exp(-.2)), 0], [0, incident[1] * (np.exp(-.1) - np.exp(-.5))]]
    expected_dust = [[0, incident[0] * (np.exp(-.2) - np.exp(-.5))], [incident[1] * (1 - np.exp(-.1)), 0]]
    np.testing.assert_allclose(result.diffuse_gas / source_rate, expected_gas, atol=1e-15)
    np.testing.assert_allclose(result.diffuse_dust / source_rate, expected_dust, atol=1e-15)
    np.testing.assert_allclose(result.escaped / source_rate, incident * np.exp(-.5), atol=1e-15)
    assert result.birth_gas / source_rate == pytest.approx(.6)
    assert result.birth_dust / source_rate == pytest.approx(.1)
    accounted = result.birth_gas + result.birth_dust + result.diffuse_gas.sum() + result.diffuse_dust.sum() + result.escaped.sum()
    assert accounted / source_rate == pytest.approx(1, abs=1e-15)


def test_subdividing_a_uniform_mixed_column_preserves_its_budget():
    depths = np.array([[.3], [0], [30.]])
    weights = np.full(3, 1 / 3)
    unsplit = trace_ionizing_photons(
        1, weights, depths, depths * 3, birth_gas_fraction=0, birth_dust_fraction=0,
    )
    split = trace_ionizing_photons(
        1, weights, np.repeat(depths / 16, 16, axis=1), np.repeat(depths * 3 / 16, 16, axis=1),
        birth_gas_fraction=0, birth_dust_fraction=0,
    )
    for channel in ('diffuse_gas', 'diffuse_dust'):
        np.testing.assert_allclose(getattr(unsplit, channel).sum(axis=1), getattr(split, channel).sum(axis=1))
    np.testing.assert_allclose(unsplit.escaped, split.escaped)
    assert split.escaped[1] == weights[1]


def test_birth_and_ray_normalizations_are_explicit():
    with pytest.raises(ValueError, match="absorption fractions"):
        trace_ionizing_photons(1, [1], [[0]], [[0]], birth_gas_fraction=.7, birth_dust_fraction=.5)
    with pytest.raises(ValueError, match="Ray weights"):
        trace_ionizing_photons(1, [.5], [[1]], [[0]], birth_gas_fraction=0, birth_dust_fraction=0)


def test_tiny_concurrent_absorption_and_full_birth_trapping():
    thin = trace_ionizing_photons(
        1, [1], [[1e-18]], [[3e-18]], birth_gas_fraction=0, birth_dust_fraction=0,
    )
    np.testing.assert_allclose(thin.diffuse_gas, [[1e-18]], rtol=1e-14, atol=0)
    np.testing.assert_allclose(thin.diffuse_dust, [[3e-18]], rtol=1e-14, atol=0)
    trapped = trace_ionizing_photons(
        1, [1], [[1]], [[1]], birth_gas_fraction=.75, birth_dust_fraction=.25,
    )
    assert trapped.birth_gas + trapped.birth_dust == 1
    assert trapped.diffuse_gas.sum() + trapped.diffuse_dust.sum() + trapped.escaped.sum() == 0


@pytest.mark.parametrize("gas,dust", [([[1e308]], [[1e308]]), ([[1e308, 1e308]], [[0, 0]])])
def test_unrepresentable_cumulative_depth_is_rejected_without_fp_side_effects(gas, dust):
    with np.errstate(over='raise'), pytest.raises(ValueError, match="Combined optical depth"):
        trace_ionizing_photons(1, [1], gas, dust, birth_gas_fraction=0, birth_dust_fraction=0)


def test_strict_fp_mode_preserves_absorption_in_an_opaque_layer():
    with np.errstate(all="raise"):
        result = trace_ionizing_photons(
            1, [1], [[750, 0]], [[250, 1]], birth_gas_fraction=0, birth_dust_fraction=0,
        )
    np.testing.assert_array_equal(result.diffuse_gas, [[.75, 0]])
    np.testing.assert_array_equal(result.diffuse_dust, [[.25, 0]])
    np.testing.assert_array_equal(result.escaped, [0])


def test_invalid_individual_weights_fail_before_sum_can_overflow():
    with np.errstate(all="raise"), pytest.raises(ValueError, match="Ray weights"):
        trace_ionizing_photons(
            1, [1e308, 1e308], [[0], [0]], [[0], [0]], birth_gas_fraction=0, birth_dust_fraction=0,
        )
