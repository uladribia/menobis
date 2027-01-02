"""Small fibers with exactly known support and deterministic occupations."""

from typing import Any, cast

import numpy as np
import pytest

from menobis.models import Constraint, Ensemble, ModelFamily
from menobis.routing import sample_model_detailed


def _sample(family, layers, constraint, **kwargs: object):
    return sample_model_detailed(
        ensemble=Ensemble.MICROCANONICAL,
        family=family,
        layers=layers,
        constraint=constraint,
        self_loops=False,
        **cast("dict[str, Any]", kwargs),
    )


def test_triangle_moves_and_matches_binary_chain():
    """Only the two oriented 3-cycles are feasible. Rectangles cannot move."""
    ones = np.ones(3, dtype=np.uint64)
    s = {"strength_out": ones, "strength_in": ones}
    k = {"degree_out": ones, "degree_in": ones}
    orientations = set()
    for seed in range(16):
        for constraint, inputs in (
            (Constraint.DEGREE_EVENTS, {**k, "total_events": 3}),
            (Constraint.STRENGTH, s),
            (Constraint.STRENGTH_EDGES, {**s, "target_edges": 3}),
            (Constraint.STRENGTH_DEGREE, {**s, **k}),
        ):
            result = _sample(ModelFamily.B, 1, constraint, seed=seed, **inputs)
            edges = result.edges
            assert np.all(edges.occ_num == 1)
            support = tuple(edges.target[np.argsort(edges.source)])
            (stage,) = result.diagnostics.stages
            assert stage.kernel == "binary_support"
            assert stage.proposals == stage.held + stage.accepted
            assert stage.support_changes == stage.accepted
            if constraint is Constraint.DEGREE_EVENTS:
                expected = support
                orientations.add(support)
            else:
                assert support == expected
    assert orientations == {(1, 2, 0), (2, 0, 1)}


@pytest.mark.parametrize(
    ("family", "layers", "count"),
    [(ModelFamily.ME, 1, 1), (ModelFamily.W, 2, 1), (ModelFamily.B, 3, 3)],
)
@pytest.mark.parametrize("with_degrees", [False, True])
def test_reduction_after_freezing(family, layers, count, with_degrees):
    """The full table is interior. Only the residual has constant counts."""
    out = np.array([count + 2, count, count], dtype=np.uint64)
    inp = np.array([count, count + 2, count], dtype=np.uint64)
    args = {"target_edges": 4}
    constraint = Constraint.STRENGTH_EDGES
    if with_degrees:
        args = {"degree_out": np.array([2, 1, 1]), "degree_in": np.array([1, 2, 1])}
        constraint = Constraint.STRENGTH_DEGREE
    result = _sample(
        family,
        layers,
        constraint,
        strength_out=out,
        strength_in=inp,
        known_source=np.array([0, 1]),
        known_target=np.array([1, 2]),
        known_occnum=np.array([2, 0]),
        **args,
    )
    edges = result.edges
    assert result.diagnostics.stages[0].kernel == "binary_support"
    assert set(zip(edges.source, edges.target, edges.occ_num, strict=True)) == {
        (0, 1, 2),
        (0, 2, count),
        (1, 0, count),
        (2, 1, count),
    }


def test_saturation_requires_divisible_margins():
    """T = M E forces each strength to be a multiple of M."""
    margins = np.array([1, 2, 3], dtype=np.uint64)
    with pytest.raises(ValueError):
        _sample(
            ModelFamily.B,
            3,
            Constraint.STRENGTH_EDGES,
            strength_out=margins,
            strength_in=margins,
            target_edges=2,
        )


def test_separate_support_and_allocation_counters():
    degrees = np.ones(4, dtype=np.uint64)
    result = _sample(
        ModelFamily.ME,
        1,
        Constraint.DEGREE_EVENTS,
        degree_out=degrees,
        degree_in=degrees,
        total_events=8,
        burn_in_sweeps=2,
        sweeps_per_sample=1,
    )
    diag = result.diagnostics
    assert [s.kernel for s in diag.stages] == ["binary_support", "pair_gibbs"]
    assert diag.proposals == 24
    assert diag.accepted == sum(s.accepted for s in diag.stages)
    direct = _sample(
        ModelFamily.W,
        1,
        Constraint.EDGES_EVENTS,
        node_count=4,
        total_events=8,
        target_edges=4,
    )
    assert direct.diagnostics.stages == ()
    assert direct.diagnostics.proposals is None
