"""Grand-canonical validation against analytic laws, including exact limits."""

from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks.cli import _compute_precision
from menobis.models import Constraint, ModelFamily, fit_model, sample_model
from menobis.routing import filter_model
from menobis.utilities.synthetic import (
    derive_synthetic_constraints,
    generate_pa_geographic_network,
)


def test_reference_moments() -> None:
    """One allowed partner per node makes all four references analytic."""
    one = np.ones(2)
    c = SimpleNamespace(
        strength_out=one, strength_in=one, degree_out=one / 2,
        degree_in=one / 2, total_edges=1, total_events=2,
    )
    cases = [
        ("strength", dict(family="negative_binomial", layers=3, x=one/2, y=one/2)),
        ("strength", dict(family="binomial", layers=1, x=one*0, y=one*0,
                          boundary=((1, 1.), (2, 1.), (3, 0.), (4, 0.)))),
        ("degree-events", dict(family="geometric", x=one, y=one, q=.5)),
        ("edges-events", dict(family="geometric", occupation=.5, q=.5)),
    ]
    for constraint, fields in cases:
        fit = SimpleNamespace(**fields)
        metric = _compute_precision(fit, constraint, c, None, self_loops=False)
        assert metric["max_scaled_error"] < 1e-12
        if constraint.endswith("events"):
            assert metric["event_count_err"] == 0
            assert metric["max_s_out_err"] is None
            fit.q = 0.0
            assert _compute_precision(fit, constraint, c, None, self_loops=False)[
                "event_count_err"
            ] == 1


def test_pa_capacity() -> None:
    """The actual witness must be legal even if any pair is frozen."""
    net = generate_pa_geographic_network(
        1000, average_degree=3, events_per_edge=3, seed=10000,
    )
    c = derive_synthetic_constraints(net)
    assert c.binomial_layers >= net.edges.occ_num.max()
    assert np.all(c.strength_out <= c.binomial_layers * c.degree_out)


@pytest.mark.parametrize("family,m,weight", [
    (ModelFamily.W, 1, 1), (ModelFamily.W, 4, 1), (ModelFamily.B, 3, 3),
    (ModelFamily.ME, 1, 1), (ModelFamily.B, 1, 1),
])
@pytest.mark.parametrize("constraint", list(Constraint)[2:])
def test_exact_positive_weight(family, m, weight, constraint) -> None:
    """A four-cycle witnesses four occupied pairs of identical weight."""
    opts = dict(family=family, constraint=constraint)
    fit = fit_model(
        **opts, layers=m, node_count=4, total_events=4*weight, target_edges=4,
        strength_out=np.full(4, weight), strength_in=np.full(4, weight),
        degree_out=np.ones(4), degree_in=np.ones(4), self_loops=False,
    )
    assert fit.converged
    samples = [sample_model(**opts, fit=fit, seed=seed) for seed in range(5)]
    assert sum(map(len, samples)) > 0
    for sample in samples:
        assert np.all(sample.occ_num == weight)
        assert np.all(sample.source != sample.target)
    obs = max(samples, key=len)
    result = filter_model(obs, **opts, fit=fit, detect_absent=True)
    np.testing.assert_allclose(result.compatible.expected, weight/3, atol=1e-7)
    np.testing.assert_allclose(result.compatible.occupation, 1/3, atol=1e-7)


def test_scalar_budget() -> None:
    fit = fit_model(
        family=ModelFamily.ME, constraint=Constraint.EDGES_EVENTS,
        node_count=5, target_edges=5, total_events=16, max_iterations=1,
    )
    assert not fit.converged
