"""Tests for the unified routing API (fit_model, sample_model, filter_model)."""

import numpy as np
import pytest

from menobis.routing import (
    Constraint,
    Ensemble,
    ModelFamily,
    UnsupportedModelCaseError,
    filter_model,
    fit_model,
    sample_model,
)


class TestFitModel:
    """Test fit_model dispatches correctly for all constraints."""

    def test_strength_me(self):
        s_out = np.array([10.0, 20.0, 30.0])
        s_in = np.array([15.0, 25.0, 20.0])
        fit = fit_model(
            family=ModelFamily.ME,
            constraint=Constraint.STRENGTH,
            strength_out=s_out,
            strength_in=s_in,
        )
        assert fit.converged

    def test_strength_binomial(self):
        s_out = np.array([3.0, 5.0, 4.0])
        s_in = np.array([4.0, 4.0, 4.0])
        fit = fit_model(
            family=ModelFamily.B,
            constraint=Constraint.STRENGTH,
            strength_out=s_out,
            strength_in=s_in,
            layers=3,
        )
        assert fit.converged

    def test_strength_edges_me(self):
        s_out = np.array([10.0, 20.0, 30.0])
        s_in = np.array([15.0, 25.0, 20.0])
        fit = fit_model(
            family=ModelFamily.ME,
            constraint=Constraint.STRENGTH_EDGES,
            strength_out=s_out,
            strength_in=s_in,
            target_edges=5.0,
        )
        assert fit.converged

    def test_strength_degree_me(self):
        s_out = np.array([10.0, 20.0, 30.0])
        s_in = np.array([15.0, 25.0, 20.0])
        k_out = np.array([1.5, 2.0, 2.5])
        k_in = np.array([2.0, 2.0, 2.0])
        fit = fit_model(
            family=ModelFamily.ME,
            constraint=Constraint.STRENGTH_DEGREE,
            strength_out=s_out,
            strength_in=s_in,
            degree_out=k_out,
            degree_in=k_in,
        )
        # May not converge at small N but should not crash
        assert fit is not None

    def test_degree_events_geometric(self):
        k_out = np.array([2.0, 1.0, 1.0])
        k_in = np.array([1.0, 2.0, 1.0])
        fit = fit_model(
            family=ModelFamily.W,
            constraint=Constraint.DEGREE_EVENTS,
            degree_out=k_out,
            degree_in=k_in,
            total_events=10,
        )
        assert fit.converged

    def test_microcanonical_raises(self):
        with pytest.raises(UnsupportedModelCaseError):
            fit_model(
                ensemble=Ensemble.MICROCANONICAL,
                family=ModelFamily.ME,
                constraint=Constraint.STRENGTH,
                strength_out=np.array([1.0]),
                strength_in=np.array([1.0]),
            )

    def test_missing_arrays_raises(self):
        with pytest.raises(ValueError):
            fit_model(family=ModelFamily.ME, constraint=Constraint.STRENGTH)


class TestSampleModel:
    """Test sample_model dispatches correctly."""

    def test_grand_canonical_strength_me(self):
        s_out = np.array([10.0, 20.0, 30.0])
        s_in = np.array([15.0, 25.0, 20.0])
        fit = fit_model(
            family=ModelFamily.ME,
            constraint=Constraint.STRENGTH,
            strength_out=s_out,
            strength_in=s_in,
        )
        edges = sample_model(
            family=ModelFamily.ME,
            constraint=Constraint.STRENGTH,
            fit=fit,
            seed=42,
        )
        assert len(edges.source) > 0

    def test_microcanonical_fixed_strength(self):
        s_out = np.array([5, 10, 5], dtype=np.uint64)
        s_in = np.array([8, 7, 5], dtype=np.uint64)
        edges = sample_model(
            ensemble=Ensemble.MICROCANONICAL,
            family=ModelFamily.ME,
            constraint=Constraint.STRENGTH,
            strength_out=s_out,
            strength_in=s_in,
            seed=1,
        )
        assert len(edges.source) > 0

    def test_canonical_multinomial(self):
        s_out = np.array([10.0, 20.0, 30.0])
        s_in = np.array([15.0, 25.0, 20.0])
        fit = fit_model(
            family=ModelFamily.ME,
            constraint=Constraint.STRENGTH,
            strength_out=s_out,
            strength_in=s_in,
        )
        edges = sample_model(
            ensemble=Ensemble.CANONICAL,
            family=ModelFamily.ME,
            constraint=Constraint.STRENGTH,
            fit=fit,
            total_events=60,
            seed=7,
        )
        assert edges.occ_num.sum() == 60

    def test_canonical_rejects_nonconverged_fit(self):
        """A non-converged StrengthFit must fail before any RNG use."""
        import dataclasses
        from typing import cast

        from menobis.models.types import StrengthFit

        s_out = np.array([10.0, 20.0, 30.0])
        s_in = np.array([15.0, 25.0, 20.0])
        fit = fit_model(
            family=ModelFamily.ME,
            constraint=Constraint.STRENGTH,
            strength_out=s_out,
            strength_in=s_in,
        )
        broken = dataclasses.replace(cast("StrengthFit", fit), converged=False)
        with pytest.raises(ValueError, match="converged"):
            sample_model(
                ensemble=Ensemble.CANONICAL,
                family=ModelFamily.ME,
                constraint=Constraint.STRENGTH,
                fit=broken,
                total_events=60,
                seed=7,
            )

    def test_canonical_rejects_nonpoisson_fit_family(self):
        """Only the Poisson (ME) strength fit feeds canonical sampling."""
        import dataclasses
        from typing import cast

        from menobis.models.types import StrengthFit

        s_out = np.array([10.0, 20.0, 30.0])
        s_in = np.array([15.0, 25.0, 20.0])
        fit = fit_model(
            family=ModelFamily.ME,
            constraint=Constraint.STRENGTH,
            strength_out=s_out,
            strength_in=s_in,
        )
        broken = dataclasses.replace(cast("StrengthFit", fit), family="binomial")
        with pytest.raises(UnsupportedModelCaseError, match="poisson"):
            sample_model(
                ensemble=Ensemble.CANONICAL,
                family=ModelFamily.ME,
                constraint=Constraint.STRENGTH,
                fit=broken,
                total_events=60,
                seed=7,
            )

    @pytest.mark.parametrize(
        ("total_events", "match"),
        [
            (-1, "nonnegative"),
            (1.5, "nonnegative integer"),
            (2**64, "u64"),
            (True, "integer"),
        ],
    )
    def test_canonical_rejects_invalid_total_events(self, total_events, match):
        """Hard-count validation must run before any integer coercion."""
        s_out = np.array([10.0, 20.0, 30.0])
        s_in = np.array([15.0, 25.0, 20.0])
        fit = fit_model(
            family=ModelFamily.ME,
            constraint=Constraint.STRENGTH,
            strength_out=s_out,
            strength_in=s_in,
        )
        with pytest.raises((ValueError, TypeError), match=match):
            sample_model(
                ensemble=Ensemble.CANONICAL,
                family=ModelFamily.ME,
                constraint=Constraint.STRENGTH,
                fit=fit,
                total_events=total_events,
                seed=7,
            )

    def test_canonical_integral_float_total_is_accepted(self):
        """Exactly integral floats used by the synthetic helper stay valid."""
        s_out = np.array([10.0, 20.0, 30.0])
        s_in = np.array([15.0, 25.0, 20.0])
        fit = fit_model(
            family=ModelFamily.ME,
            constraint=Constraint.STRENGTH,
            strength_out=s_out,
            strength_in=s_in,
        )
        edges = sample_model(
            ensemble=Ensemble.CANONICAL,
            family=ModelFamily.ME,
            constraint=Constraint.STRENGTH,
            fit=fit,
            total_events=60.0,
            seed=7,
        )
        assert edges.occ_num.sum() == 60


class TestFilterModel:
    """Test filter_model dispatches correctly."""

    def test_filter_strength_me(self):
        from menobis.data.frames import EdgeTable

        edges = EdgeTable(
            source=np.array([0, 1, 2]),
            target=np.array([1, 2, 0]),
            occ_num=np.array([5, 10, 3]),
        )
        result = filter_model(
            edges, family=ModelFamily.ME, constraint=Constraint.STRENGTH
        )
        assert result.upper is not None

    def test_filter_strength_binomial(self):
        from menobis.data.frames import EdgeTable

        edges = EdgeTable(
            source=np.array([0, 1, 2]),
            target=np.array([1, 2, 0]),
            occ_num=np.array([2, 3, 1]),
        )
        result = filter_model(
            edges, family=ModelFamily.B, constraint=Constraint.STRENGTH, layers=3
        )
        assert result.upper is not None

    def test_filter_requires_fit_for_cost(self):
        from menobis.data.frames import EdgeTable

        edges = EdgeTable(
            source=np.array([0, 1]),
            target=np.array([1, 0]),
            occ_num=np.array([5, 3]),
        )
        # STRENGTH_COST needs target_cost for fit_model, so auto-fit fails
        with pytest.raises(ValueError):
            filter_model(
                edges,
                family=ModelFamily.ME,
                constraint=Constraint.STRENGTH_COST,
            )


class TestCanonicalRejectedSelectors:
    """Canonical ensemble rejects event-count fits and samplers."""

    @pytest.mark.parametrize(
        "constraint", [Constraint.DEGREE_EVENTS, Constraint.EDGES_EVENTS]
    )
    def test_canonical_fit_rejects_event_constraints(self, constraint):
        s_out = np.array([10.0, 20.0, 30.0])
        s_in = np.array([15.0, 25.0, 20.0])
        with pytest.raises(UnsupportedModelCaseError, match="canonical"):
            fit_model(
                ensemble=Ensemble.CANONICAL,
                family=ModelFamily.ME,
                constraint=constraint,
                strength_out=s_out,
                strength_in=s_in,
            )

    def test_canonical_sample_rejects_non_strength(self):
        s_out = np.array([10.0, 20.0, 30.0])
        s_in = np.array([15.0, 25.0, 20.0])
        fit = fit_model(
            family=ModelFamily.ME,
            constraint=Constraint.STRENGTH,
            strength_out=s_out,
            strength_in=s_in,
        )
        with pytest.raises(UnsupportedModelCaseError, match="STRENGTH"):
            sample_model(
                ensemble=Ensemble.CANONICAL,
                family=ModelFamily.ME,
                constraint=Constraint.STRENGTH_EDGES,
                fit=fit,
                target_edges=5,
                seed=1,
            )

    def test_canonical_rejects_non_me_family(self):
        s_out = np.array([3.0, 5.0, 4.0])
        s_in = np.array([4.0, 4.0, 4.0])
        with pytest.raises(UnsupportedModelCaseError, match="family=ME"):
            fit_model(
                ensemble=Ensemble.CANONICAL,
                family=ModelFamily.B,
                constraint=Constraint.STRENGTH,
                strength_out=s_out,
                strength_in=s_in,
                layers=2,
            )
