"""Grand-canonical validation against analytic laws, including exact limits."""

from types import SimpleNamespace
from typing import TypedDict

import numpy as np
import pytest

from benchmarks.cli import _compute_precision
from menobis.models import Constraint, ModelFamily, fit_model, sample_model
from menobis.routing import filter_model
from menobis.utilities.synthetic import (
    derive_synthetic_constraints,
    generate_pa_geographic_network,
)


class _ModelOptions(TypedDict):
    """Model selection shared across fitting, sampling and filtering."""

    family: ModelFamily
    constraint: Constraint


def test_reference_moments() -> None:
    """One allowed partner per node makes all four references analytic."""
    one = np.ones(2)
    c = SimpleNamespace(
        strength_out=one,
        strength_in=one,
        degree_out=one / 2,
        degree_in=one / 2,
        total_edges=1,
        total_events=2,
    )
    cases = [
        (
            "strength",
            SimpleNamespace(family="negative_binomial", layers=3, x=one / 2, y=one / 2),
        ),
        (
            "strength",
            SimpleNamespace(
                family="binomial",
                layers=1,
                x=one * 0,
                y=one * 0,
                boundary=((1, 1.0), (2, 1.0), (3, 0.0), (4, 0.0)),
            ),
        ),
        ("degree-events", SimpleNamespace(family="geometric", x=one, y=one, q=0.5)),
        ("edges-events", SimpleNamespace(family="geometric", occupation=0.5, q=0.5)),
    ]
    for constraint, fit in cases:
        metric = _compute_precision(fit, constraint, c, None, self_loops=False)
        assert metric["max_scaled_error"] < 1e-12
        if constraint.endswith("events"):
            assert metric["event_count_err"] == 0
            assert metric["max_s_out_err"] is None
            fit.q = 0.0
            assert (
                _compute_precision(fit, constraint, c, None, self_loops=False)[
                    "event_count_err"
                ]
                == 1
            )


def test_pa_capacity() -> None:
    """The actual witness must be legal even if any pair is frozen."""
    net = generate_pa_geographic_network(
        1000,
        average_degree=3,
        events_per_edge=3,
        seed=10000,
    )
    c = derive_synthetic_constraints(net)
    assert c.binomial_layers >= np.max(net.edges.occ_num)
    assert np.all(c.strength_out <= c.binomial_layers * c.degree_out)


@pytest.mark.parametrize(
    "family,m,weight",
    [
        (ModelFamily.W, 1, 1),
        (ModelFamily.W, 4, 1),
        (ModelFamily.B, 3, 3),
        (ModelFamily.ME, 1, 1),
        (ModelFamily.B, 1, 1),
    ],
)
@pytest.mark.parametrize("constraint", list(Constraint)[2:])
def test_exact_positive_weight(
    family: ModelFamily, m: int, weight: int, constraint: Constraint
) -> None:
    """A four-cycle witnesses four occupied pairs of identical weight."""
    opts = _ModelOptions(family=family, constraint=constraint)
    fit = fit_model(
        **opts,
        layers=m,
        node_count=4,
        total_events=4 * weight,
        target_edges=4,
        strength_out=np.full(4, weight),
        strength_in=np.full(4, weight),
        degree_out=np.ones(4),
        degree_in=np.ones(4),
        self_loops=False,
    )
    assert fit.converged
    samples = [sample_model(**opts, fit=fit, seed=seed) for seed in range(5)]
    assert sum(map(len, samples)) > 0
    for sample in samples:
        assert np.all(sample.occ_num == weight)
        assert np.all(sample.source != sample.target)
    obs = max(samples, key=len)
    result = filter_model(obs, **opts, fit=fit, detect_absent=True)
    np.testing.assert_allclose(result.compatible.expected, weight / 3, atol=1e-7)
    np.testing.assert_allclose(result.compatible.occupation, 1 / 3, atol=1e-7)


def test_scalar_budget() -> None:
    fit = fit_model(
        family=ModelFamily.ME,
        constraint=Constraint.EDGES_EVENTS,
        node_count=5,
        target_edges=5,
        total_events=16,
        max_iterations=1,
    )
    assert not fit.converged


def test_mixed_binomial_faces() -> None:
    """B(2) at q=v=1, with unit row/col 0 and double row/col 1."""
    s = np.array([4 / 3, 2.0, 2 + 2 / 3])
    k = np.array([4 / 3, 1.0, 2 / 3 + 1 / 2 + 3 / 4])
    opts = _ModelOptions(family=ModelFamily.B, constraint=Constraint.STRENGTH_DEGREE)
    fit = fit_model(
        **opts, strength_out=s, strength_in=s, degree_out=k, degree_in=k, layers=2
    )
    assert fit.converged
    target = SimpleNamespace(strength_out=s, strength_in=s, degree_out=k, degree_in=k)
    assert _compute_precision(fit, "strength-degree", target, None, self_loops=True)[
        "certified"
    ]
    for seed in range(10):
        sample = sample_model(**opts, fit=fit, seed=seed)
        for a, b, t in zip(sample.source, sample.target, sample.occ_num, strict=True):
            if 0 in (a, b):
                assert t == 1
            if 1 in (a, b):
                assert t == 2


@pytest.mark.parametrize(
    "constraint",
    [
        Constraint.STRENGTH,
        Constraint.STRENGTH_COST,
        Constraint.STRENGTH_EDGES,
        Constraint.STRENGTH_DEGREE,
    ],
)
def test_multilayer_mask(constraint: Constraint) -> None:
    """Three fixed diagonal ones, unit free means and two free partners per row."""
    from menobis.models import PartialFitResult

    nodes = np.arange(3)
    s = np.full(3, 3.0)
    k = np.full(3, 2.0)
    coords = np.zeros(3)
    opts = _ModelOptions(family=ModelFamily.W, constraint=constraint)
    fit = fit_model(
        **opts,
        layers=4,
        strength_out=s,
        strength_in=s,
        degree_out=k,
        degree_in=k,
        target_edges=6,
        target_cost=0.0,
        coord_x=coords,
        coord_y=coords,
        known_source=nodes,
        known_target=nodes,
        known_occnum=np.ones(3),
    )
    assert isinstance(fit, PartialFitResult)
    assert fit.converged and fit.layers == 4 and fit.family == "negative_binomial"
    assert "_expanded" not in vars(fit)
    np.testing.assert_allclose(
        fit.intensity_block(1, 2).probability, np.ones(3), atol=1e-7
    )
    assert "_expanded" not in vars(fit)
    sample = sample_model(**opts, fit=fit)
    np.testing.assert_equal(sample.occ_num[sample.source == sample.target], np.ones(3))
    filter_model(sample, **opts, fit=fit)
    with pytest.raises(ValueError, match="layers"):
        sample_model(**opts, fit=fit, layers=1)
    with pytest.raises(ValueError, match="family"):
        filter_model(sample, family=ModelFamily.ME, constraint=constraint, fit=fit)


def test_disconnected_residual_and_excess_capacity() -> None:
    """The residual has two components with incompatible strengths."""
    opts = _ModelOptions(family=ModelFamily.B, constraint=Constraint.STRENGTH_DEGREE)
    with pytest.raises(ValueError, match="component"):
        fit_model(
            **opts,
            layers=4,
            strength_out=np.array([2.0, 3.0]),
            strength_in=np.array([3.0, 2.0]),
            degree_out=np.ones(2),
            degree_in=np.ones(2),
            known_source=np.array([0, 1]),
            known_target=np.array([1, 0]),
            known_occnum=np.zeros(2),
        )
    with pytest.raises(ValueError, match="infeasible"):
        fit_model(
            **opts,
            layers=2,
            strength_out=np.full(3, 3.0),
            strength_in=np.full(3, 3.0),
            degree_out=np.ones(3),
            degree_in=np.ones(3),
        )


@pytest.mark.parametrize("family", [ModelFamily.W, ModelFamily.B])
def test_multilayer_filter_inherits_fit(family: ModelFamily) -> None:
    """With a single partner the unconditional expectation must be two."""
    from menobis.data.frames import EdgeTable

    opts = _ModelOptions(family=family, constraint=Constraint.STRENGTH)
    fit = fit_model(
        **opts,
        strength_out=np.full(2, 2.0),
        strength_in=np.full(2, 2.0),
        self_loops=False,
        layers=4,
    )
    edges = EdgeTable(np.array([0]), np.array([1]), np.array([2]))
    result = filter_model(edges, **opts, fit=fit)
    np.testing.assert_allclose(result.compatible.expected, [2.0], atol=1e-7)
    with pytest.raises(ValueError, match="self_loops"):
        sample_model(**opts, fit=fit, self_loops=True)


@pytest.mark.parametrize(
    ("rate", "iters", "converged", "status"),
    [
        (0.5, 1, True, "moment_error"),
        (1.0, 10_000, False, "budget"),
        (0.5, 8, False, "numerical_failure"),
    ],
)
def test_uncertified_chain_stops(monkeypatch, rate, iters, converged, status) -> None:
    """A Poisson rate of one gives strength two with two allowed partners."""
    from benchmarks import cli

    fit = SimpleNamespace(
        family="poisson",
        x=np.full(3, rate),
        y=np.ones(3),
        iterations=iters,
        converged=converged,
    )
    s = np.full(3, 2.0)
    monkeypatch.setattr(cli, "fit_model", lambda **kwargs: fit)
    rows = cli._run_one_cell(
        family="me",
        constraint="strength",
        regime="dense",
        kp_fraction=0.0,
        network=None,
        constraints_data=SimpleNamespace(strength_out=s, strength_in=s),
        self_loops=False,
        seed=5,
        filter_samples=1,
        alpha=0.05,
        track_memory=False,
        fit_only=False,
        tolerance=1e-7,
    )
    assert [row.stage for row in rows] == ["fit", "verify"]
    assert rows[0].status == status
    assert rows[0].certified == (rate == 1.0)


def test_no_free_weight() -> None:
    """A fixed zero and two fixed counts leave no residual events."""
    opts = _ModelOptions(family=ModelFamily.W, constraint=Constraint.STRENGTH)
    fit = fit_model(
        **opts,
        layers=4,
        strength_out=np.array([2.0, 3.0]),
        strength_in=np.array([3.0, 2.0]),
        known_source=np.array([0, 0, 1]),
        known_target=np.array([0, 1, 0]),
        known_occnum=np.array([0, 2, 3]),
    )
    assert fit.converged
    sample = sample_model(**opts, fit=fit, seed=7)
    assert sorted(zip(sample.source, sample.target, sample.occ_num, strict=True)) == [
        (0, 1, 2),
        (1, 0, 3),
    ]
    assert "_expanded" not in vars(fit)


@pytest.mark.heavy
@pytest.mark.parametrize("loops", [False, True])
@pytest.mark.parametrize(
    ("family", "m", "empty", "mean"),
    [
        ("poisson", 1, np.exp(-0.25), 0.25),
        ("binomial", 8, 0.8**8, 1.6),
        ("geometric", 1, 0.75, 1 / 3),
        ("negative_binomial", 4, 0.75**4, 4 / 3),
    ],
)
def test_homogeneous_certificates_at_1000(loops, family, m, empty, mean) -> None:
    """Check all six certificates at q=1/4 using closed-form homogeneous laws."""
    n = 1000
    one = np.ones(n)
    slots = n if loops else n - 1
    net = SimpleNamespace(x=np.arange(n), y=np.zeros(n))
    fit = SimpleNamespace(
        family=family,
        layers=m,
        x=one / 2,
        y=one / 2,
        z=one / 2,
        w=one / 2,
        lam=0.25,
        occupation=0.2,
        q=0.25,
        gamma=0.0,
    )
    for constraint in Constraint:
        p = 1 - empty
        mu = mean
        if constraint in (Constraint.STRENGTH_EDGES, Constraint.STRENGTH_DEGREE):
            # Weight the positive part of the law by 1/4 and renormalize.
            factor = 1 / (4 * empty + p)
            p *= factor
            mu *= factor
        elif constraint in (Constraint.EDGES_EVENTS, Constraint.DEGREE_EVENTS):
            mu *= 0.2 / p
            p = 0.2
        # The sum of |i-j| over ordered pairs is n*(n*n-1)/3.
        targets = SimpleNamespace(
            strength_out=mu * one * slots,
            strength_in=mu * one * slots,
            degree_out=p * one * slots,
            degree_in=p * one * slots,
            total_events=mu * n * slots,
            total_edges=p * n * slots,
            total_cost=mu * n * (n * n - 1) / 3,
        )
        name = constraint.value.replace("_", "-")
        metrics = _compute_precision(fit, name, targets, net, self_loops=loops)
        assert metrics["certified"], (name, metrics)
