"""Cross-check packed and full Newton systems on the same PA witnesses."""

from dataclasses import replace

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from benchmarks.cli import PCG_MODES, _run_one_cell
from menobis.utilities.synthetic import (
    derive_synthetic_constraints,
    generate_pa_geographic_network,
)


@pytest.mark.parametrize(
    ("family", "layers"), [("me", 1), ("b", 0), ("w", 1), ("w", 4)]
)
def test_residual_coordinates_and_counters(family, layers) -> None:
    """Derive the active dimension from free observations, independent of the fit."""
    seed = 7
    net = generate_pa_geographic_network(
        10, average_degree=4.0, events_per_edge=4.0, seed=seed, self_loops=False
    )
    c = derive_synthetic_constraints(net)
    layers = layers or c.binomial_layers
    edges = net.edges
    frozen = np.random.default_rng(seed).choice(
        len(edges), int(0.2 * len(edges)), replace=False
    )
    free = np.ones(len(edges), dtype=bool)
    free[frozen] = False
    active = 0
    for end in (edges.source, edges.target):
        for i in range(10):
            weights = edges.occ_num[free & (end == i)]
            if weights.size:
                active += 1
                if not np.all(weights == 1) and not (
                    family == "b" and np.all(weights == layers)
                ):
                    active += 1
    assert 0 < active < 40

    for mode in PCG_MODES:
        rows = _run_one_cell(
            family=family,
            constraint="strength-degree",
            layers=layers,
            regime="dense",
            kp_fraction=0.2,
            network=net,
            constraints_data=c,
            self_loops=False,
            seed=seed,
            filter_samples=0,
            alpha=0.05,
            track_memory=False,
            fit_only=False,
            tolerance=1e-7,
            pcg_mode=mode,
        )
        fit = rows[0]
        assert [r.stage for r in rows] == [
            "fit",
            "verify",
            "sample",
            "filter-observed",
            "filter-absent",
        ]
        assert all(r.status in ("ok", "boundary") for r in rows)
        assert fit.certified and fit.converged
        assert fit.joint_variables == 40
        assert fit.joint_active == (40 if mode == "full-diagonal" else active)
        assert fit.newton_steps is not None and fit.rejected_trials is not None
        assert fit.joint_evaluations == 1 + fit.newton_steps + fit.rejected_trials
        assert fit.hessian_products is not None
        assert fit.hessian_products >= fit.newton_steps > 0
        assert bool(fit.pcg_blocks) == (mode == "reduced-block")


def _check_draws(family, constraint, fit, net, c) -> None:
    """Check exact frozen counts and allow 5% sampling noise on mean totals."""
    from benchmarks.cli import _sample_case

    totals = []
    for seed in range(256):
        sample = _sample_case(family, constraint, fit, net, c, seed)
        assert not np.any(sample.source == sample.target)
        if getattr(fit, "fixed", ()):
            draws = dict(
                zip(
                    zip(sample.source, sample.target, strict=True),
                    sample.occ_num,
                    strict=True,
                )
            )
            assert all(draws.get((i, j), 0) == t for i, j, t in fit.fixed)
        totals.append(sample.total_events)
    assert np.mean(totals) == pytest.approx(c.total_events, rel=0.05)


@pytest.mark.parametrize("family", ["me", "b"])
@pytest.mark.parametrize("constraint", ["strength-edges", "strength-degree"])
def test_direct_newton_matches_free_mask(family: str, constraint: str) -> None:
    """An interior PA fit should use the same Newton steps with an empty mask."""
    from benchmarks.cli import _compute_precision, _fit_case
    from menobis import _menobis
    from menobis.models import Constraint, ModelFamily, PartialFitResult, fit_model

    net = generate_pa_geographic_network(
        10, average_degree=6.0, events_per_edge=8.0, seed=12, self_loops=False
    )
    c = derive_synthetic_constraints(net)
    layers = c.binomial_layers if family == "b" else 1
    fit, stats = _menobis._profile_joint(
        "reduced-block",
        lambda: _fit_case(
            family, constraint, net, c, self_loops=False, tolerance=1e-7, layers=layers
        ),
    )
    assert fit.converged and fit.iterations == stats["newton_steps"] > 0
    assert _compute_precision(fit, constraint, c, net, self_loops=False)["certified"]
    degree = constraint == "strength-degree"
    empty = fit_model(
        family=ModelFamily.ME if family == "me" else ModelFamily.B,
        constraint=Constraint.STRENGTH_DEGREE if degree else Constraint.STRENGTH_EDGES,
        strength_out=c.strength_out,
        strength_in=c.strength_in,
        degree_out=c.degree_out if degree else None,
        degree_in=c.degree_in if degree else None,
        target_edges=None if degree else c.total_edges,
        layers=layers,
        self_loops=False,
        tolerance=1e-7,
        known_source=np.empty(0, dtype=np.uint64),
        known_target=np.empty(0, dtype=np.uint64),
        known_occnum=np.empty(0),
    )
    assert isinstance(empty, PartialFitResult)
    assert empty.converged and empty.iterations == fit.iterations
    assert _compute_precision(empty, constraint, c, net, self_loops=False)["certified"]
    _check_draws(family, constraint, fit, net, c)


@pytest.mark.parametrize("layers", [1, 4])
def test_masked_w_strength_moments(layers: int) -> None:
    """Check each free margin at the solver tolerance of 1e-7, even near a pole."""
    from benchmarks.cli import _fit_case

    net = generate_pa_geographic_network(
        10, average_degree=6.0, events_per_edge=8.0, seed=12, self_loops=False
    )
    c = derive_synthetic_constraints(net)
    fit = _fit_case(
        "w",
        "strength",
        net,
        c,
        self_loops=False,
        tolerance=1e-7,
        layers=layers,
        known_fraction=0.2,
        seed=12,
    )
    assert fit.converged
    edges = net.edges
    selected = np.random.default_rng(12).choice(
        edges.num_edges, int(0.2 * edges.num_edges), replace=False
    )
    fixed = {(edges.source[t], edges.target[t]): edges.occ_num[t] for t in selected}
    assert {(i, j): t for i, j, t in fit.fixed} == fixed
    expected_out, expected_in = np.zeros((2, 10))
    remaining_out, remaining_in = c.strength_out.copy(), c.strength_in.copy()
    for (i, j), weight in fixed.items():
        remaining_out[i] -= weight
        remaining_in[j] -= weight
    for i, xi in enumerate(fit.x):
        free = np.array([i != j and (i, j) not in fixed for j in range(10)])
        q = xi * fit.y[free]
        assert np.all((q >= 0) & (q < 1))
        mean = layers * q / (1 - q)
        expected_out[i] = mean.sum()
        expected_in[free] += mean
    for expected, target in [
        (expected_out, remaining_out),
        (expected_in, remaining_in),
    ]:
        assert np.all(np.abs(expected - target) <= 1e-7 * np.maximum(1, target))
    _check_draws("w", "strength", fit, net, c)


@pytest.mark.parametrize(
    ("family", "layers"), [("me", 1), ("b", 1), ("w", 1), ("w", 4)]
)
@pytest.mark.parametrize(
    ("constraint", "fraction"),
    [
        ("strength-cost", 0.0),
        ("strength-cost", 0.2),
        ("strength", 0.0),
        ("degree-events", 0.0),
        ("edges-events", 0.0),
    ],
)
def test_newton_stages_on_dense_witness(
    family: str, layers: int, constraint: str, fraction: float
) -> None:
    """Check moments at 1e-7, then sample the recovered law with 5% noise."""
    from benchmarks.cli import _compute_precision, _fit_case

    net = generate_pa_geographic_network(
        10, average_degree=6.0, events_per_edge=8.0, seed=12, self_loops=False
    )
    c = derive_synthetic_constraints(net)
    fit = _fit_case(
        family,
        constraint,
        net,
        c,
        self_loops=False,
        tolerance=1e-7,
        layers=layers,
        known_fraction=fraction,
        seed=12,
    )
    assert fit.converged
    assert _compute_precision(fit, constraint, c, net, self_loops=False)["certified"]
    stages = fit.diagnostics.newton
    scalar = constraint in ("edges-events", "degree-events")
    count = int(constraint != "edges-events") + int(
        scalar and (family, layers) != ("w", 1)
    )
    assert len(stages) == count
    for stage in stages:
        assert stage.termination == "Converged"
        assert stage.residual <= 1e-7
        assert stage.min_domain_margin is None or stage.min_domain_margin > 0
    if constraint == "strength-cost" and family == "w":
        assert stages[0].min_domain_margin > 0
    _check_draws(family, constraint, fit, net, c)


@pytest.mark.parametrize(
    ("family", "layers"), [("me", 1), ("b", 1), ("w", 1), ("w", 4)]
)
def test_negative_spatial_multiplier(family: str, layers: int) -> None:
    """A permutation makes long trips more frequent. Certify the signed fit at 1e-7."""
    from benchmarks.cli import _compute_precision, _fit_case

    net = generate_pa_geographic_network(
        10, average_degree=6.0, events_per_edge=8.0, seed=12, self_loops=False
    )
    order = np.random.default_rng(1).permutation(10)
    net = replace(net, x=net.x[order], y=net.y[order])
    c = derive_synthetic_constraints(net)
    fit = _fit_case(
        family, "strength-cost", net, c, self_loops=False, tolerance=1e-8, layers=layers
    )
    assert fit.converged and fit.gamma < 0
    assert _compute_precision(fit, "strength-cost", c, net, self_loops=False)[
        "certified"
    ]
    _check_draws(family, "strength-cost", fit, net, c)


@settings(max_examples=80, derandomize=True, deadline=None)
@given(
    family=st.sampled_from(["poisson", "binomial", "negative_binomial"]),
    layers=st.integers(2, 100),
    fraction=st.floats(1e-9, 1 - 1e-9),
)
def test_conditional_derivative_inverse(
    family: str, layers: int, fraction: float
) -> None:
    """Check the scalar rate against the derivative of the positive partition."""
    from menobis import _menobis

    target = 1 + fraction * (layers - 1)
    q, ok, _ = _menobis.positive_rate(family, target, layers, 100)
    assert ok and q > 0
    if family == "poisson":
        mean = q / -np.expm1(-q)
    elif family == "binomial":
        mean = layers * q / (1 + q) / -np.expm1(-layers * np.log1p(q))
    else:
        assert q < 1
        mean = layers * q / (1 - q) / -np.expm1(layers * np.log1p(-q))
    assert mean == pytest.approx(target, rel=1e-10)
