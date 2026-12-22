"""E2E frozen-pair sampling pipeline tests.

Pipeline per the testing policy: generate a dense synthetic network,
derive the hard constraints, freeze a small set of its actual edges,
sample the microcanonical (E,T) and DEGREE_EVENTS ensembles with the
frozen pairs, and verify that the sampled network reproduces the full
original constraints (including the frozen occupations) exactly.

Tolerance: the frozen-pair constraints are hard, so the recovery is
exact (no stochastic tolerance needed).
"""

import numpy as np
import pytest

from menobis.models.spec import Constraint, Ensemble, ModelFamily
from menobis.routing import sample_model
from menobis.utilities.synthetic import (
    derive_synthetic_constraints,
    generate_pa_geographic_network,
)

SELF_LOOPS = False


@pytest.fixture(scope="module")
def network():
    return generate_pa_geographic_network(
        25, average_degree=5.0, events_per_edge=8.0, self_loops=SELF_LOOPS, seed=7
    )


@pytest.fixture(scope="module")
def constraints(network):
    return derive_synthetic_constraints(network)


@pytest.fixture(scope="module")
def frozen(network):
    """Freeze the three highest-occupation edges of the witness network."""
    edges = network.edges
    top = np.argsort(edges.occ_num)[-3:]
    return (
        edges.source[top].astype(np.uint64),
        edges.target[top].astype(np.uint64),
        edges.occ_num[top].astype(np.uint64),
    )


def _assert_frozen_reproduced(sample, frozen) -> None:
    src, tgt, occ = frozen
    keys = {(int(s), int(t)): int(o) for s, t, o in zip(src, tgt, occ, strict=True)}
    sampled_keys = {
        (int(s), int(t)): int(o)
        for s, t, o in zip(sample.source, sample.target, sample.occ_num, strict=True)
    }
    for key, value in keys.items():
        assert sampled_keys.get(key) == value, f"frozen pair {key} missing or altered"


def test_edges_events_frozen_pairs_recovers_constraints(
    network, constraints, frozen
) -> None:
    """(E,T) with frozen pairs reproduces E, T and the frozen occupations."""
    total_events = int(network.edges.total_events)
    total_edges = int(network.edges.num_edges)
    sample = sample_model(
        ensemble=Ensemble.MICROCANONICAL,
        family=ModelFamily.ME,
        constraint=Constraint.EDGES_EVENTS,
        node_count=25,
        total_events=total_events,
        target_edges=total_edges,
        self_loops=SELF_LOOPS,
        known_source=frozen[0],
        known_target=frozen[1],
        known_occnum=frozen[2],
        seed=11,
    )
    assert int(sample.occ_num.sum()) == total_events
    assert sample.num_edges == total_edges
    _assert_frozen_reproduced(sample, frozen)
    # No duplicate coordinates and strictly positive occupations.
    keys = np.column_stack([sample.source, sample.target])
    assert len(np.unique(keys, axis=0)) == len(keys)
    assert np.all(sample.occ_num > 0)


def test_degree_events_frozen_pairs_recovers_constraints(
    network, constraints, frozen
) -> None:
    """DEGREE_EVENTS with frozen pairs reproduces degrees, T and freezes."""
    degree_out = constraints.degree_out
    degree_in = constraints.degree_in
    total_events = int(network.edges.total_events)
    sample = sample_model(
        ensemble=Ensemble.MICROCANONICAL,
        family=ModelFamily.ME,
        constraint=Constraint.DEGREE_EVENTS,
        degree_out=degree_out,
        degree_in=degree_in,
        total_events=total_events,
        self_loops=SELF_LOOPS,
        known_source=frozen[0],
        known_target=frozen[1],
        known_occnum=frozen[2],
        seed=13,
    )
    assert int(sample.occ_num.sum()) == total_events
    _assert_frozen_reproduced(sample, frozen)
    observed_out = np.bincount(
        sample.source.astype(np.int64),
        weights=(sample.occ_num > 0).astype(np.float64),
        minlength=25,
    ).astype(np.int64)
    observed_in = np.bincount(
        sample.target.astype(np.int64),
        weights=(sample.occ_num > 0).astype(np.float64),
        minlength=25,
    ).astype(np.int64)
    np.testing.assert_array_equal(observed_out, np.asarray(degree_out, dtype=np.int64))
    np.testing.assert_array_equal(observed_in, np.asarray(degree_in, dtype=np.int64))


def test_strength_frozen_pairs_recovers_constraints(
    network, constraints, frozen
) -> None:
    """Fixed-strength MCMC with frozen pairs reproduces the full strengths."""
    sample = sample_model(
        ensemble=Ensemble.MICROCANONICAL,
        family=ModelFamily.ME,
        constraint=Constraint.STRENGTH,
        strength_out=constraints.strength_out,
        strength_in=constraints.strength_in,
        self_loops=SELF_LOOPS,
        known_source=frozen[0],
        known_target=frozen[1],
        known_occnum=frozen[2],
        seed=17,
        burn_in_sweeps=50,
        sweeps_per_sample=10,
    )
    observed_out = np.bincount(
        sample.source.astype(np.int64),
        weights=sample.occ_num.astype(np.float64),
        minlength=25,
    )
    observed_in = np.bincount(
        sample.target.astype(np.int64),
        weights=sample.occ_num.astype(np.float64),
        minlength=25,
    )
    np.testing.assert_allclose(
        observed_out,
        np.asarray(constraints.strength_out, dtype=np.float64),
        rtol=0,
        atol=0,
    )
    np.testing.assert_allclose(
        observed_in,
        np.asarray(constraints.strength_in, dtype=np.float64),
        rtol=0,
        atol=0,
    )
    _assert_frozen_reproduced(sample, frozen)


def test_strength_cost_full_scale_diagnostics(network, constraints, frozen) -> None:
    """Cost diagnostics are published on the full (observed) scale.

    expected_cost = expected_residual_cost + fixed_cost exactly, and
    cost_residual = |expected_cost - observed_cost|; the observed cost
    and the fit counters keep their existing semantics (fit-only).
    """
    from menobis.routing import sample_model_detailed

    coord_x = network.x
    coord_y = network.y

    # Observed total cost from the witness network under Euclidean cost.
    dist = np.hypot(
        coord_x[:, None] - coord_x[None, :],
        coord_y[:, None] - coord_y[None, :],
    )
    observed_total_cost = float(
        sum(
            float(o) * dist[int(s), int(t)]
            for s, t, o in zip(
                network.edges.source,
                network.edges.target,
                network.edges.occ_num,
                strict=True,
            )
        )
    )

    result = sample_model_detailed(
        ensemble=Ensemble.MICROCANONICAL,
        family=ModelFamily.ME,
        constraint=Constraint.STRENGTH_COST,
        strength_out=constraints.strength_out,
        strength_in=constraints.strength_in,
        coord_x=coord_x,
        coord_y=coord_y,
        target_cost=observed_total_cost,
        self_loops=SELF_LOOPS,
        known_source=frozen[0],
        known_target=frozen[1],
        known_occnum=frozen[2],
        seed=19,
        # A honest SE criterion needs enough estimation samples; the
        # defaults are tight for a single draw.
        estimation_sweeps=200,
        samples_per_iteration=20,
        relative_cost_tolerance=0.01,
    )
    diagnostics = result.diagnostics
    assert diagnostics is not None
    assert diagnostics.gamma is not None
    expected_residual = diagnostics.expected_residual_cost
    fixed_cost = diagnostics.fixed_cost
    expected_full = diagnostics.expected_cost
    observed_cost = diagnostics.observed_cost
    se = diagnostics.expected_cost_standard_error
    assert expected_residual is not None
    assert fixed_cost is not None
    assert expected_full is not None
    assert observed_cost is not None
    assert se is not None
    # Full-scale decomposition is exact by construction.
    assert expected_full == expected_residual + fixed_cost
    assert diagnostics.cost_residual is not None
    assert diagnostics.cost_residual == abs(expected_full - observed_cost)
    assert observed_cost == pytest.approx(observed_total_cost)
    assert fixed_cost >= 0.0
    assert se >= 0.0
    assert diagnostics.converged
    # Fit counters are labeled fit-only and nonnegative.
    proposals = diagnostics.proposals
    accepted = diagnostics.accepted
    assert proposals is not None and proposals >= 0
    assert accepted is not None and accepted >= 0
    # The sampled network preserves the strengths exactly (hard constraint).
    observed_out = np.bincount(
        result.edges.source.astype(np.int64),
        weights=result.edges.occ_num.astype(np.float64),
        minlength=25,
    )
    np.testing.assert_allclose(
        observed_out,
        np.asarray(constraints.strength_out, dtype=np.float64),
        rtol=0,
        atol=0,
    )


def test_partial_fixed_arrays_rejected(constraints) -> None:
    """Known arrays must be supplied together or not at all."""
    with pytest.raises(ValueError, match="together"):
        sample_model(
            ensemble=Ensemble.MICROCANONICAL,
            family=ModelFamily.ME,
            constraint=Constraint.EDGES_EVENTS,
            node_count=25,
            total_events=100,
            target_edges=20,
            self_loops=SELF_LOOPS,
            known_source=np.array([0], dtype=np.uint64),
            known_target=None,
            known_occnum=np.array([1], dtype=np.uint64),
            seed=1,
        )


def test_positive_frozen_loop_rejected() -> None:
    """A positive frozen occupation on a forbidden diagonal is invalid."""
    with pytest.raises(ValueError, match="forbidden loop"):
        sample_model(
            ensemble=Ensemble.MICROCANONICAL,
            family=ModelFamily.ME,
            constraint=Constraint.EDGES_EVENTS,
            node_count=3,
            total_events=5,
            target_edges=3,
            self_loops=False,
            known_source=np.array([1], dtype=np.uint64),
            known_target=np.array([1], dtype=np.uint64),
            known_occnum=np.array([2], dtype=np.uint64),
            seed=1,
        )


def test_simple_and_detailed_calls_match_same_seed(network, constraints) -> None:
    """sample_model and sample_model_detailed agree exactly on one seed."""
    from menobis.routing import sample_model_detailed

    sample = sample_model(
        ensemble=Ensemble.MICROCANONICAL,
        family=ModelFamily.ME,
        constraint=Constraint.STRENGTH,
        strength_out=constraints.strength_out,
        strength_in=constraints.strength_in,
        self_loops=SELF_LOOPS,
        seed=23,
    )
    detailed = sample_model_detailed(
        ensemble=Ensemble.MICROCANONICAL,
        family=ModelFamily.ME,
        constraint=Constraint.STRENGTH,
        strength_out=constraints.strength_out,
        strength_in=constraints.strength_in,
        self_loops=SELF_LOOPS,
        seed=23,
    )
    np.testing.assert_array_equal(sample.source, detailed.edges.source)
    np.testing.assert_array_equal(sample.target, detailed.edges.target)
    np.testing.assert_array_equal(sample.occ_num, detailed.edges.occ_num)
