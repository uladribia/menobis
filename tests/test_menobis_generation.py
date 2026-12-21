"""Tests for generation samplers."""

import numpy as np
import pytest

from menobis.models.fitting import _fit_strength_poisson as fit_strength_poisson
from menobis.models.generation import (
    _sample_strength_multinomial as sample_strength_multinomial,
)
from menobis.models.generation import (
    _sample_strength_poisson as sample_strength_poisson,
)


def _xy(n: int, total: int):
    s = np.full(n, total // n, dtype=np.float64)
    r = fit_strength_poisson(s, s)
    return r.x, r.y


def test_poisson_positive_weights() -> None:
    x, y = _xy(10, 1000)
    sample = sample_strength_poisson(x, y, seed=42)
    assert sample.num_edges > 0
    assert np.all(sample.occ_num > 0)


def test_poisson_reproducible() -> None:
    x, y = _xy(10, 1000)
    a = sample_strength_poisson(x, y, seed=7)
    b = sample_strength_poisson(x, y, seed=7)
    np.testing.assert_array_equal(a.source, b.source)
    np.testing.assert_array_equal(b.occ_num, b.occ_num)


def test_multinomial_preserves_total() -> None:
    x, y = _xy(10, 1000)
    sample = sample_strength_multinomial(x, y, total_events=1000, seed=42)
    assert sample.total_events == 1000


def test_multinomial_reproducible() -> None:
    x, y = _xy(10, 1000)
    a = sample_strength_multinomial(x, y, total_events=1000, seed=7)
    b = sample_strength_multinomial(x, y, total_events=1000, seed=7)
    np.testing.assert_array_equal(a.source, b.source)
    np.testing.assert_array_equal(a.target, b.target)
    np.testing.assert_array_equal(a.occ_num, b.occ_num)


def test_multinomial_loopless_cancellation_witness() -> None:
    """Row masses must use exclusive sums, never ``y_total - y_i``.

    With x = [1, 0], y = [1e20, 1] and loops forbidden, the row-0 mass
    is y[1] = 1 while f64 ``y_total - y[0]`` collapses to 0; all mass
    must land on the single allowed cell (0, 1).
    """
    x = np.array([1.0, 0.0])
    y = np.array([1e20, 1.0])
    sample = sample_strength_multinomial(
        x, y, total_events=100, self_loops=False, seed=7
    )
    assert sample.total_events == 100
    np.testing.assert_array_equal(sample.source, [0])
    np.testing.assert_array_equal(sample.target, [1])
    np.testing.assert_array_equal(sample.occ_num, [100])


def test_multinomial_zero_mass_contract() -> None:
    """All-zero rates: T = 0 is a typed empty table, T > 0 is an error."""
    x = np.zeros(3)
    y = np.zeros(3)
    empty = sample_strength_multinomial(x, y, total_events=0, seed=7)
    assert len(empty.source) == 0
    with pytest.raises(ValueError, match="rate mass"):
        sample_strength_multinomial(x, y, total_events=1, seed=7)


def test_multinomial_single_node_loopless() -> None:
    """N = 1 without self-loops has no admissible cell."""
    x = np.array([1.0])
    y = np.array([1.0])
    empty = sample_strength_multinomial(x, y, total_events=0, seed=7)
    assert len(empty.source) == 0
    with pytest.raises(ValueError, match="rate mass"):
        sample_strength_multinomial(x, y, total_events=5, self_loops=False, seed=7)
    # With self-loops the single diagonal cell is admissible and takes all
    # the mass.
    sample = sample_strength_multinomial(x, y, total_events=5, seed=7)
    np.testing.assert_array_equal(sample.source, [0])
    np.testing.assert_array_equal(sample.target, [0])
    np.testing.assert_array_equal(sample.occ_num, [5])


def test_multinomial_input_contract() -> None:
    """Shape, sign and range contracts fail with actionable errors."""
    x, y = _xy(4, 100)
    with pytest.raises(ValueError, match="same length"):
        sample_strength_multinomial(x, y[:-1], total_events=10, seed=7)
    with pytest.raises(ValueError, match="finite"):
        sample_strength_multinomial(
            np.array([1.0, np.inf]), y[:2], total_events=10, seed=7
        )
    with pytest.raises(ValueError, match="negative"):
        sample_strength_multinomial(
            np.array([1.0, -1.0]), y[:2], total_events=10, seed=7
        )
    with pytest.raises(ValueError, match="u64"):
        sample_strength_multinomial(x, y, total_events=2**64, seed=7)

    # Only one allowed positive destination: all events land there.
    x_one = np.array([1.0, 1.0])
    y_one = np.array([1.0, 0.0])
    sample = sample_strength_multinomial(x_one, y_one, total_events=7, seed=7)
    assert sample.total_events == 7
    np.testing.assert_array_equal(sample.target, [0, 0])


def test_no_self_loops() -> None:
    x, y = _xy(10, 1000)
    sample = sample_strength_poisson(x, y, self_loops=False, seed=42)
    assert np.all(sample.source != sample.target)


def test_poisson_mean_approaches_expected() -> None:
    x, y = _xy(5, 500)
    total = np.zeros((5, 5))
    for seed in range(50):
        s = sample_strength_poisson(x, y, seed=seed)
        for i, j, w in zip(s.source, s.target, s.occ_num, strict=True):
            total[i, j] += w
    np.testing.assert_allclose(total / 50, np.outer(x, y), rtol=0.35)


@pytest.mark.heavy
def test_multinomial_cell_moments() -> None:
    """Statistical moments of the two-level multinomial (plan task 7b).

    A small feasible fit with at least two moderate-probability cells;
    20,000 independent seeded draws. Checks the sample mean of X_a
    against ``T * p_a``, the sample mean of ``(X_a - T p_a)^2`` against
    ``T p_a (1 - p_a)``, and the sample mean of
    ``(X_a - T p_a)(X_b - T p_b)`` against ``-T p_a p_b``.

    Tolerance: six estimated standard errors of the transformed sample
    mean (normal approximation, seed grid 0..19999) plus 1e-10 numerical
    slack. Deterministic cells (probability zero) are checked exactly.
    """
    import dataclasses

    n = 4
    s = np.full(n, 30.0)
    fit = fit_strength_poisson(s, s)
    # Zero one rate to create an exactly deterministic (forbidden) cell.
    fit = dataclasses.replace(fit, x=np.concatenate([[0.0], fit.x[1:]]))
    x, y = fit.x, fit.y

    # Analytic joint probabilities p_ij = x_i * y_j / Z with loops allowed.
    p = np.outer(x, y)
    z = p.sum()
    p = p / z
    total = 120

    cells = [(0, 0), (1, 2)]  # moderate probabilities
    draws = 20000
    xs = {cell: np.zeros(draws) for cell in cells}
    for seed in range(draws):
        sample = sample_strength_multinomial(x, y, total_events=total, seed=seed)
        counts = {}
        for src, tgt, occ in zip(
            sample.source, sample.target, sample.occ_num, strict=True
        ):
            counts[(int(src), int(tgt))] = int(occ)
        for cell in cells:
            xs[cell][seed] = counts.get(cell, 0)

    pa = p[cells[0]]
    pb = p[cells[1]]
    xa = xs[cells[0]]
    xb = xs[cells[1]]

    tpa = total * pa
    mean_xa = xa.mean()
    se_mean = np.sqrt(total * pa * (1.0 - pa) / draws)
    assert abs(mean_xa - tpa) < 6.0 * se_mean + 1e-10

    mean_sq = ((xa - tpa) ** 2).mean()
    expected_sq = total * pa * (1.0 - pa)
    # Sample mean of a chi-square(1)-scaled quantity: sd ~ sqrt(2) * var.
    se_sq = np.sqrt(2.0 * expected_sq**2 / draws)
    assert abs(mean_sq - expected_sq) < 6.0 * se_sq + 1e-10

    cross = ((xa - tpa) * (xb - total * pb)).mean()
    expected_cross = -total * pa * pb
    se_cross = np.sqrt(
        (total * pa * (1 - pa)) * (total * pb * (1 - pb)) / draws
    )
    assert abs(cross - expected_cross) < 6.0 * se_cross + 1e-10

    # Deterministic cells: zero-probability cells never appear.
    zero_cells = [(i, j) for i in range(n) for j in range(n) if p[i, j] <= 0]
    assert zero_cells, "fixture must contain deterministic cells"
    for seed in range(50):
        sample = sample_strength_multinomial(x, y, total_events=total, seed=seed)
        for src, tgt in zip(sample.source, sample.target, strict=True):
            assert p[int(src), int(tgt)] > 0, "zero-probability cell appeared"
