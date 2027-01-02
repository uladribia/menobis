"""Reconstruct B moments and check exact support through public routes."""

import numpy as np
import pytest

from menobis.data.frames import EdgeTable
from menobis.models.types import StrengthFit
from menobis.routing import (
    Constraint,
    ModelFamily,
    filter_model,
    fit_model,
    sample_model,
)

B = ModelFamily.B
S = Constraint.STRENGTH


@pytest.mark.parametrize("m", [1, 3])
def test_cascade(m: int) -> None:
    """The first full row and column force all other cells."""
    fit = fit_model(
        family=B,
        constraint=S,
        layers=m,
        strength_out=np.array([2.0, 3.0, 1.0]) * m,
        strength_in=np.array([1.0, 2.0, 3.0]) * m,
    )
    assert isinstance(fit, StrengthFit)
    assert fit.converged and fit.iterations == 0
    for seed in [0, 1, 7]:
        edges = sample_model(family=B, constraint=S, fit=fit, seed=seed)
        assert set(zip(edges.source, edges.target, strict=True)) == {
            (0, 1),
            (0, 2),
            (1, 0),
            (1, 1),
            (1, 2),
            (2, 2),
        }
        assert np.all(edges.occ_num == m)
        result = filter_model(edges, family=B, constraint=S, fit=fit)
        np.testing.assert_equal(result.compatible.expected, np.full(6, m))
        np.testing.assert_equal(result.compatible.occupation, np.ones(6))


def test_mixed_boundary() -> None:
    """Row 0 is full, row 2 is empty. Row 1 has interior probabilities."""
    fit = fit_model(
        family=B,
        constraint=S,
        layers=2,
        strength_out=np.array([6.0, 3.0, 0.0]),
        strength_in=np.array([2.5, 3.0, 3.5]),
    )
    assert fit.converged
    edges = EdgeTable(
        source=np.array([0, 1, 1, 1]),
        target=np.array([0, 0, 1, 2]),
        occ_num=np.array([2, 1, 1, 1]),
    )
    result = filter_model(edges, family=B, constraint=S, fit=fit, detect_absent=True)
    np.testing.assert_allclose(result.compatible.expected, [2, 0.5, 1, 1.5], atol=1e-8)
    assert set(
        zip(
            result.absent_lower.edges.source,
            result.absent_lower.edges.target,
            strict=True,
        )
    ) == {(0, 1), (0, 2)}


def test_impossible_after_peeling() -> None:
    with pytest.raises(ValueError, match="infeasible"):
        fit_model(
            family=B,
            constraint=S,
            strength_out=np.array([3.0, 1.0, 0.0]),
            strength_in=np.array([0.0, 2.0, 2.0]),
        )


def test_observation_above_layer_cap() -> None:
    edges = EdgeTable(
        source=np.array([0, 1, 2]),
        target=np.array([1, 2, 0]),
        occ_num=np.array([2, 3, 1]),
    )
    with pytest.raises(ValueError, match="layers"):
        filter_model(edges, family=B, constraint=S)
    result = filter_model(edges, family=B, constraint=S, layers=3)
    assert (result.compatible.expected > 1).any()


def test_forced_leaf_preserves_fractional_probability() -> None:
    """Removing a full row without loops leaves a tree of free pairs."""
    fit = fit_model(
        family=B,
        constraint=S,
        layers=3,
        self_loops=False,
        strength_out=np.array([6.0, 2.0, 1.0]),
        strength_in=np.array([2.0, 4.0, 3.0]),
    )
    assert isinstance(fit, StrengthFit)
    assert fit.converged and fit.iterations == 0
    observed = EdgeTable(
        source=np.array([0, 0, 1, 2]),
        target=np.array([1, 2, 0, 1]),
        occ_num=np.array([3, 3, 2, 1]),
    )
    result = filter_model(observed, family=B, constraint=S, fit=fit)
    np.testing.assert_allclose(result.compatible.expected, [3, 3, 2, 1])
    np.testing.assert_allclose(result.compatible.occupation, [1, 1, 26 / 27, 19 / 27])
    for seed in range(8):
        draw = sample_model(family=B, constraint=S, fit=fit, seed=seed)
        assert not np.any(draw.source == draw.target)
        assert not np.any((draw.source == 2) & (draw.target == 0))


@pytest.mark.parametrize("weight", [1, 3])
def test_degree_events_support(weight: int) -> None:
    fit = fit_model(
        family=B,
        constraint=Constraint.DEGREE_EVENTS,
        layers=3,
        self_loops=False,
        degree_out=np.array([2.0, 1.0, 1.0]),
        degree_in=np.array([1.0, 2.0, 1.0]),
        total_events=4 * weight,
    )
    assert fit.converged
    draw = sample_model(family=B, constraint=Constraint.DEGREE_EVENTS, fit=fit)
    assert set(zip(draw.source, draw.target, strict=True)) == {
        (0, 1),
        (0, 2),
        (1, 0),
        (2, 1),
    }
    assert np.all(draw.occ_num == weight)
    result = filter_model(draw, family=B, constraint=Constraint.DEGREE_EVENTS, fit=fit)
    np.testing.assert_allclose(result.compatible.expected, np.full(4, weight))


@pytest.mark.heavy
@pytest.mark.parametrize("n", [3, 10, 50, 100])
@pytest.mark.parametrize("layers", [1, 3, 100])
@pytest.mark.parametrize("loops", [True, False])
@pytest.mark.parametrize("shift", [-5, 0, 5])
@pytest.mark.parametrize("peel", [False, True])
def test_original_margins(
    n: int, layers: int, loops: bool, shift: int, peel: bool
) -> None:
    """Check all margins independently at low, medium and high density."""
    rng = np.random.default_rng(18 + shift // 5)
    a, b = rng.uniform(-2, 2, (2, n))
    expected = layers / (1 + np.exp(-a[:, None] - b - shift))
    if peel:
        expected[0, :] = layers
        expected[-1, :] = 0
    if not loops:
        np.fill_diagonal(expected, 0)
    so, si = expected.sum(1), expected.sum(0)
    fit = fit_model(
        family=B,
        constraint=S,
        strength_out=so,
        strength_in=si,
        layers=layers,
        self_loops=loops,
        tolerance=1e-8,
        max_iterations=500,
    )
    assert isinstance(fit, StrengthFit) and fit.converged
    xy = fit.x[:, None] * fit.y
    recovered = layers * xy / (1 + xy)
    # Replay removals backwards so earlier endpoints take precedence.
    for _step, index, p in sorted(
        ((k, i, p) for i, (k, p) in enumerate(fit.boundary) if k), reverse=True
    ):
        if index < n:
            recovered[index, :] = layers * p
        else:
            recovered[:, index - n] = layers * p
    if not loops:
        np.fill_diagonal(recovered, 0)
    np.testing.assert_allclose(recovered.sum(1), so, atol=1e-8, rtol=0)
    np.testing.assert_allclose(recovered.sum(0), si, atol=1e-8, rtol=0)
