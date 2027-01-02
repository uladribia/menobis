"""Cross-check packed and full Newton systems on the same PA witnesses."""

import numpy as np
import pytest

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
