"""Saturated nodes force the entire support in this three-node example."""

import numpy as np
import pytest

from menobis.models import Constraint, ModelFamily, fit_model


@pytest.mark.parametrize(
    ("family", "layers"), [(ModelFamily.W, 1), (ModelFamily.ME, 1), (ModelFamily.B, 10)]
)
@pytest.mark.parametrize("feasible", [True, False])
def test_saturated_support(family: ModelFamily, layers: int, feasible: bool) -> None:
    """The unique support is 01, 02, 10, 21. Only node 1 sends to node 0."""

    # Witness weights 2, 3, 2, 3. Changing s_in[0] to 3 preserves the
    # grand total but contradicts the forced weight s_out[1] = 2.
    def solve():
        return fit_model(
            family=family,
            layers=layers,
            constraint=Constraint.STRENGTH_DEGREE,
            strength_out=np.array([5.0, 2.0, 3.0]),
            strength_in=np.array([2.0, 5.0, 3.0] if feasible else [3.0, 4.0, 3.0]),
            degree_out=np.array([2.0, 1.0, 1.0]),
            degree_in=np.array([1.0, 2.0, 1.0]),
            self_loops=False,
            tolerance=1e-6,
            max_iterations=100,
        )

    if not feasible:
        with pytest.warns(UserWarning, match="did not converge"):
            assert not solve().converged
        return
    fit = solve()
    assert fit.converged
    assert np.isfinite([fit.x, fit.y, fit.z, fit.w]).all()
    for i, j, weight in [
        (0, 1, 2),
        (0, 2, 3),
        (1, 0, 2),
        (2, 1, 3),
        (1, 2, 0),
        (2, 0, 0),
    ]:
        q = fit.x[i] * fit.y[j]
        v = fit.z[i] * fit.w[j]
        if family == ModelFamily.W:
            assert q < 1
            base, mean = 1 / (1 - q), q / (1 - q)
        elif family == ModelFamily.B:
            base, mean = (1 + q) ** layers, layers * q / (1 + q)
        else:
            base, mean = np.exp(q), q
        partition = 1 + v * (base - 1)
        assert 1 - 1 / partition == pytest.approx(float(weight > 0), abs=4e-6)
        assert v * base * mean / partition == pytest.approx(weight, abs=1e-5)
