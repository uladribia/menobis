"""Grand-canonical solver certificates for analytic and synthetic targets."""

import warnings

import numpy as np
import pytest

from menobis.models import (
    Constraint,
    ModelFamily,
    StrengthDegreeFit,
    StrengthEdgesFit,
    fit_model,
)
from menobis.utilities.synthetic import (
    derive_synthetic_constraints,
    generate_pa_geographic_network,
)


@pytest.mark.parametrize(
    ("family", "layers"),
    [(ModelFamily.W, 1), (ModelFamily.W, 3), (ModelFamily.ME, 1), (ModelFamily.B, 4)],
)
@pytest.mark.parametrize(
    ("loops", "scenario"),
    [
        (False, None),
        (True, None),
        (False, (10, 0.4, 4, 7)),
        *[
            pytest.param(False, (n, d, e, seed), marks=pytest.mark.heavy)
            for n, d, e in [
                (10, 0.4, 4),
                (10, 0.8, 5),
                (25, 0.2, 8),
                (25, 0.6, 3),
                (50, 0.1, 3),
                (50, 0.75, 5),
                (100, 0.2, 5),
                (100, 0.5, 2),
            ]
            for seed in ((7, 42) if n <= 25 else (11, 23))
            if (n, d, e, seed) != (10, 0.4, 4, 7)
        ],
    ],
)
@pytest.mark.parametrize("degree", [False, True])
def test_joint_moments(
    family: ModelFamily,
    layers: int,
    loops: bool,
    scenario: tuple[int, float, int, int] | None,
    degree: bool,
) -> None:
    """Check original targets against the returned multipliers independently."""
    n = 10
    if scenario:
        n, density, events, seed = scenario
        if family == ModelFamily.B:
            layers = 256 if n <= 25 else 1024
        if family == ModelFamily.W and n > 25 and layers > 1:
            layers = 5

    def moments(x, y, z, w):
        # Independent row-wise probability calculation, without a pair matrix.
        so, si, ko, ki = np.zeros((4, len(x)))
        for i, xi in enumerate(x):
            q = xi * y
            if not loops:
                q[i] = 0.0
            assert np.all(q >= 0)
            if family == ModelFamily.W:
                assert np.all(q < 1)
                log_a = -layers * np.log1p(-q)
                first = layers * q / (1 - q)
            elif family == ModelFamily.ME:
                log_a = q
                first = q
            else:
                log_a = layers * np.log1p(q)
                first = layers * q / (1 + q)
            # Divide numerator and denominator by the unmodified partition.
            odds = z[i] * w
            support = -np.expm1(-log_a)
            denom = np.exp(-log_a) + odds * support
            mean = odds * first / denom
            p = odds * support / denom
            so[i], ko[i] = mean.sum(), p.sum()
            si += mean
            ki += p
        return so, si, ko, ki

    one = np.ones(n)
    if scenario:
        witness = generate_pa_geographic_network(
            n,
            average_degree=density * n,
            events_per_edge=events,
            seed=seed,
            self_loops=False,
        )
        constraints = derive_synthetic_constraints(witness)
        so, si = constraints.strength_out, constraints.strength_in
        ko, ki = constraints.degree_out, constraints.degree_in
    else:
        rng = np.random.default_rng(42)
        a, b = rng.uniform(0.1, 1.9, (2, n))
        c, d = rng.uniform(-1, 1, (2, n))
        z, w = (np.exp(c - 1), np.exp(d)) if degree else (one / np.e, one)
        so, si, ko, ki = moments(np.exp(-a), np.exp(-b), z, w)
    fit = fit_model(
        family=family,
        constraint=Constraint.STRENGTH_DEGREE if degree else Constraint.STRENGTH_EDGES,
        strength_out=so,
        strength_in=si,
        degree_out=ko if degree else None,
        degree_in=ki if degree else None,
        target_edges=None if degree else float(ko.sum()),
        layers=layers,
        self_loops=loops,
        tolerance=1e-7,
        max_iterations=500 if scenario else 100,
    )
    assert fit.converged
    if getattr(fit, "_compact", None) is not None:
        # A face changes the admissible positive weights. Check the original
        # margins with the independent oracle that knows those restrictions.
        from types import SimpleNamespace

        from benchmarks.certificates import certify

        targets = SimpleNamespace(
            strength_out=so,
            strength_in=si,
            degree_out=ko,
            degree_in=ki,
            total_edges=ko.sum(),
        )
        name = "strength-degree" if degree else "strength-edges"
        certificate = certify(fit, name, targets, None, self_loops=loops)
        assert certificate["max_scaled_error"] <= 1e-7
        return
    if degree:
        assert isinstance(fit, StrengthDegreeFit)
        zz, ww = fit.z, fit.w
    else:
        assert isinstance(fit, StrengthEdgesFit)
        zz, ww = one * fit.lam, one
    out, incoming, kout, kin = moments(fit.x, fit.y, zz, ww)

    def check(actual, expected):
        scaled = np.abs(np.asarray(actual) - np.asarray(expected)) / np.maximum(
            1.0, expected
        )
        assert np.max(scaled) <= 1e-7

    check([out, incoming], [so, si])
    if degree:
        check([kout, kin], [ko, ki])
    else:
        check(kout.sum(), ko.sum())


def test_matching_cost_alone_is_insufficient() -> None:
    """All allowed distances equal one, so even one IPF sweep matches cost."""
    # Witness 0->1:2, 0->2:1, 1->0:1, 1->2:1, 2->0:2.
    s = np.array([3.0, 2.0, 2.0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        fit = fit_model(
            family=ModelFamily.ME,
            constraint=Constraint.STRENGTH_COST,
            strength_out=s,
            strength_in=s,
            coord_x=np.array([0.0, 1.0, 0.5]),
            coord_y=np.array([0.0, 0.0, np.sqrt(0.75)]),
            target_cost=7.0,
            self_loops=False,
            tolerance=1e-8,
            max_iterations=1,
        )
    assert not fit.converged
