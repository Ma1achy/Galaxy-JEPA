"""Unit tests for Phase 2 readout pooling & baseline helpers (exp_pooling_baselines.py)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "artifacts") not in sys.path:
    sys.path.insert(0, str(REPO / "artifacts"))

import exp_pooling_baselines as epb  # noqa: E402


def test_galaxy_token_mask_sky_isolation_and_fallback() -> None:
    """Galaxy-masked pooling must be invariant to arbitrary perturbations on sky tokens."""
    # Small galaxy (petroRad = 4.0 arcsec -> half-width ~25 px at k=2.5) covers only central tokens
    m_small = epb.galaxy_token_mask(4.0, k=2.5)
    assert m_small.shape == (256,) and m_small.dtype == np.bool_
    assert 4 <= int(m_small.sum()) < 64

    # Tiny/degenerate petroRad falls back cleanly without producing an all-False mask
    m_tiny = epb.galaxy_token_mask(0.01, k=0.1)
    assert m_tiny.any()
    m_nan = epb.galaxy_token_mask(float("nan"), k=2.5)
    assert m_nan.any()

    # Perturbing sky tokens by +1e4 MUST leave galaxy-masked pooled output bit-identical
    torch.manual_seed(0)
    tok = torch.randn(2, 256, 16)
    mask = torch.from_numpy(np.stack([m_small, m_small]))
    tok_corrupt = tok.clone()
    tok_corrupt[:, ~m_small, :] += 1e4
    p_clean = epb.pool_tokens_masked(tok, mask)
    p_corrupt = epb.pool_tokens_masked(tok_corrupt, mask)
    assert torch.allclose(p_clean, p_corrupt, atol=1e-6)
    # Whereas unweighted mean changes massively
    assert not torch.allclose(tok.mean(dim=1), tok_corrupt.mean(dim=1), atol=1.0)


def test_attentive_probe_zero_init_equals_exact_mean_pooling() -> None:
    """At Q = 0, MultiHeadAttentiveProbe must reduce identically to unweighted token mean."""
    torch.manual_seed(1)
    probe = epb.MultiHeadAttentiveProbe(n_heads=5, dim=12)
    with torch.no_grad():
        probe.W.normal_()
        probe.b.normal_()
    tok = torch.randn(8, 32, 12)
    out = probe(tok)
    expected = tok.mean(dim=1) @ probe.W.T + probe.b
    assert torch.allclose(out, expected, atol=1e-6)


def test_linear_and_ridge_probes_strict_train_test_isolation() -> None:
    """Poisoning held-out test features must not alter scores on clean held-out examples."""
    rng = np.random.default_rng(42)
    x_tr = rng.normal(size=(200, 8))
    y_bin = (x_tr[:, 0] + 0.5 * x_tr[:, 1] > 0).astype(int)
    y_reg = 2.0 * x_tr[:, 0] - x_tr[:, 1] + 0.1 * rng.normal(size=200)

    x_te = rng.normal(size=(50, 8))
    x_te_poison = x_te.copy()
    x_te_poison[25:] = 1e6

    s1 = epb.fit_logistic_probe(x_tr, y_bin, x_te)
    s2 = epb.fit_logistic_probe(x_tr, y_bin, x_te_poison)
    assert np.allclose(s1[:25], s2[:25], atol=1e-12)

    p1, a1 = epb.fit_ridge_probe(x_tr, y_reg, x_te)
    p2, a2 = epb.fit_ridge_probe(x_tr, y_reg, x_te_poison)
    assert a1 == pytest.approx(a2)
    assert np.allclose(p1[:25], p2[:25], atol=1e-12)
