"""Unified verb-based model router for MENoBiS workflows."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import is_dataclass, replace
from functools import partial, wraps
from typing import TYPE_CHECKING, Any, ParamSpec, cast

import numpy as np
from numpy.typing import NDArray

from menobis.models.spec import (
    Constraint,
    Ensemble,
    ModelFamily,
    UnsupportedModelCaseError,
    Verb,
)

if TYPE_CHECKING:
    from menobis.data.frames import EdgeTable
    from menobis.filtering.types import FilterResult
    from menobis.models.types import (
        FitResult,
        SamplingResult,
        StrengthCostDiagnostics,
        StrengthFit,
    )

from menobis.models.validation import (
    normalize_fixed_pairs as _normalize_fixed_pairs,
)
from menobis.models.validation import validate_hard_count as _validate_hard_count


def _fixed_pairs_or_none(
    known_source: NDArray[Any] | None,
    known_target: NDArray[Any] | None,
    known_occnum: NDArray[Any] | None,
    *,
    node_count: int,
    self_loops: bool,
    layers: int | None = None,
) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any]] | None:
    """Normalize frozen pairs when supplied, or ``None`` when absent.

    The three arrays are required together or not at all; partial
    supplies are an error, never a silent ignore.
    """
    if known_source is None and known_target is None and known_occnum is None:
        return None
    if known_source is None or known_target is None or known_occnum is None:
        msg = "known_source, known_target and known_occnum must be provided together"
        raise ValueError(msg)
    return _normalize_fixed_pairs(
        node_count,
        self_loops,
        known_source,
        known_target,
        known_occnum,
        layers=layers,
    )


def route_model(
    verb: Verb,
    *,
    ensemble: Ensemble = Ensemble.GRAND_CANONICAL,
    family: ModelFamily,
    constraint: Constraint,
    **kwargs: Any,  # noqa: ANN401 - unified verb router accepts verb-specific args.
) -> (
    FitResult
    | EdgeTable
    | FilterResult
    | tuple[EdgeTable, StrengthCostDiagnostics]
    | tuple[EdgeTable, str]
):
    """Route a model workflow by verb, ensemble, family, and constraint.

    The SAMPLE verb may additionally return
    ``(EdgeTable, StrengthCostDiagnostics)`` for the microcanonical
    STRENGTH_COST case.
    """
    match verb:
        case Verb.FIT:
            return _fit_model(
                ensemble=ensemble,
                family=family,
                constraint=constraint,
                **kwargs,
            )
        case Verb.SAMPLE:
            return _sample_model(
                ensemble=ensemble,
                family=family,
                constraint=constraint,
                **kwargs,
            )
        case Verb.FILTER:
            return _filter_model(
                ensemble=ensemble,
                family=family,
                constraint=constraint,
                **kwargs,
            )
        case _:
            msg = f"invalid verb: {verb!r}"
            raise UnsupportedModelCaseError(msg)


_P = ParamSpec("_P")


def _with_diagnostics(fit: Callable[_P, FitResult]) -> Callable[_P, FitResult]:
    """Collect all native stages without changing the selected PCG mode."""

    @wraps(fit)
    def measured(*args: _P.args, **kwargs: _P.kwargs) -> FitResult:
        from menobis import _menobis
        from menobis.models.types import NewtonDiagnostics

        result, trace = _menobis._trace_fit(lambda: fit(*args, **kwargs))
        if (
            not trace
            or result.diagnostics is None
            or not is_dataclass(result)
            or isinstance(result, type)
        ):
            return result
        stages = tuple(
            NewtonDiagnostics(**cast("dict[str, Any]", row)) for row in trace
        )
        return replace(result, diagnostics=replace(result.diagnostics, newton=stages))

    return measured


@_with_diagnostics
def fit_model(
    *,
    ensemble: Ensemble = Ensemble.GRAND_CANONICAL,
    family: ModelFamily,
    constraint: Constraint,
    strength_out: NDArray[Any] | None = None,
    strength_in: NDArray[Any] | None = None,
    degree_out: NDArray[Any] | None = None,
    degree_in: NDArray[Any] | None = None,
    total_events: int | None = None,
    target_edges: float | None = None,
    target_cost: float | None = None,
    coord_x: NDArray[Any] | None = None,
    coord_y: NDArray[Any] | None = None,
    node_count: int | None = None,
    known_source: NDArray[Any] | None = None,
    known_target: NDArray[Any] | None = None,
    known_occnum: NDArray[Any] | None = None,
    layers: int = 1,
    self_loops: bool = True,
    tolerance: float = 1e-8,
    max_iterations: int = 10000,
) -> FitResult:
    """Fit a model selected by ensemble, family, and constraint.

    When known_source, known_target, and known_occnum are provided, performs
    partial fitting where those pairs are frozen and only the remaining
    pairs are fitted.

    `node_count` is required by the EDGES_EVENTS constraint, which has no
    per-node sequences.
    """
    provided = [v is not None for v in (known_source, known_target, known_occnum)]
    if any(provided):
        if not all(provided):
            raise ValueError("fixed pairs require source, target and occupation")
        if ensemble != Ensemble.GRAND_CANONICAL:
            raise UnsupportedModelCaseError("partial fitting requires grandcanonical")
        return _fit_compact(
            family,
            constraint,
            layers,
            self_loops,
            tolerance,
            max_iterations,
            strength_out,
            strength_in,
            degree_out,
            degree_in,
            target_edges,
            target_cost,
            coord_x,
            coord_y,
            known_source,
            known_target,
            known_occnum,
            total_events=total_events,
            node_count=node_count,
        )
    return cast(
        "FitResult",
        route_model(
            Verb.FIT,
            ensemble=ensemble,
            family=family,
            constraint=constraint,
            strength_out=strength_out,
            strength_in=strength_in,
            degree_out=degree_out,
            degree_in=degree_in,
            total_events=total_events,
            target_edges=target_edges,
            target_cost=target_cost,
            coord_x=coord_x,
            coord_y=coord_y,
            node_count=node_count,
            layers=layers,
            self_loops=self_loops,
            tolerance=tolerance,
            max_iterations=max_iterations,
        ),
    )


def sample_model(
    *,
    ensemble: Ensemble = Ensemble.GRAND_CANONICAL,
    family: ModelFamily,
    constraint: Constraint,
    fit: FitResult | None = None,
    strength_out: NDArray[Any] | None = None,
    strength_in: NDArray[Any] | None = None,
    degree_out: NDArray[Any] | None = None,
    degree_in: NDArray[Any] | None = None,
    total_events: int | float | None = None,
    target_edges: int | None = None,
    target_cost: float | None = None,
    coord_x: NDArray[Any] | None = None,
    coord_y: NDArray[Any] | None = None,
    node_count: int | None = None,
    known_source: NDArray[Any] | None = None,
    known_target: NDArray[Any] | None = None,
    known_occnum: NDArray[Any] | None = None,
    layers: int | None = None,
    self_loops: bool | None = None,
    seed: int = 0,
    burn_in_sweeps: int = 50,
    sweeps_per_sample: int = 10,
    adaptation_sweeps: int = 50,
    estimation_sweeps: int = 50,
    samples_per_iteration: int = 5,
    max_iterations: int = 30,
    absolute_cost_tolerance: float = 1e-3,
    relative_cost_tolerance: float = 1e-3,
    confidence_multiplier: float = 2.09,
    batch_count: int = 20,
) -> EdgeTable:
    """Sample a network from a fitted model or directly from microcanonical constraints.

    Returns only the sampled occupied-pair table. Use
    :func:`sample_model_detailed` for the full result with metadata.

    Fitted samplers inherit layers and loop policy. Explicit settings must
    match the fit. Direct sampling defaults to one layer and allows loops.
    """
    return sample_model_detailed(
        ensemble=ensemble,
        family=family,
        constraint=constraint,
        fit=fit,
        strength_out=strength_out,
        strength_in=strength_in,
        degree_out=degree_out,
        degree_in=degree_in,
        total_events=total_events,
        target_edges=target_edges,
        target_cost=target_cost,
        coord_x=coord_x,
        coord_y=coord_y,
        node_count=node_count,
        known_source=known_source,
        known_target=known_target,
        known_occnum=known_occnum,
        layers=layers,
        self_loops=self_loops,
        seed=seed,
        burn_in_sweeps=burn_in_sweeps,
        sweeps_per_sample=sweeps_per_sample,
        adaptation_sweeps=adaptation_sweeps,
        estimation_sweeps=estimation_sweeps,
        samples_per_iteration=samples_per_iteration,
        max_iterations=max_iterations,
        absolute_cost_tolerance=absolute_cost_tolerance,
        relative_cost_tolerance=relative_cost_tolerance,
        confidence_multiplier=confidence_multiplier,
        batch_count=batch_count,
    ).edges


def _canonical_fit(
    family: ModelFamily, constraint: Constraint, fit: FitResult | None
) -> StrengthFit:
    """Check canonical selectors before generic fitted-model settings."""
    from menobis.models.types import StrengthFit

    if family != ModelFamily.ME or constraint != Constraint.STRENGTH:
        msg = "canonical supports only family=ME, constraint=STRENGTH"
        raise UnsupportedModelCaseError(msg)
    if fit is None:
        msg = "canonical sampling requires a fit result"
        raise ValueError(msg)
    if not isinstance(fit, StrengthFit):
        msg = (
            "canonical strength sampling requires StrengthFit, got "
            f"{type(fit).__name__}"
        )
        raise TypeError(msg)
    if not fit.converged:
        msg = "canonical sampling requires a converged strength fit"
        raise ValueError(msg)
    if fit.family != "poisson":
        msg = (
            "canonical sampling supports only the Poisson strength "
            f"fit (family='poisson'), got {fit.family!r}"
        )
        raise UnsupportedModelCaseError(msg)
    return fit


def sample_model_detailed(
    *,
    ensemble: Ensemble = Ensemble.GRAND_CANONICAL,
    family: ModelFamily,
    constraint: Constraint,
    fit: FitResult | None = None,
    strength_out: NDArray[Any] | None = None,
    strength_in: NDArray[Any] | None = None,
    degree_out: NDArray[Any] | None = None,
    degree_in: NDArray[Any] | None = None,
    total_events: int | float | None = None,
    target_edges: int | None = None,
    target_cost: float | None = None,
    coord_x: NDArray[Any] | None = None,
    coord_y: NDArray[Any] | None = None,
    node_count: int | None = None,
    known_source: NDArray[Any] | None = None,
    known_target: NDArray[Any] | None = None,
    known_occnum: NDArray[Any] | None = None,
    layers: int | None = None,
    self_loops: bool | None = None,
    seed: int = 0,
    burn_in_sweeps: int = 50,
    sweeps_per_sample: int = 10,
    adaptation_sweeps: int = 50,
    estimation_sweeps: int = 50,
    samples_per_iteration: int = 5,
    max_iterations: int = 30,
    absolute_cost_tolerance: float = 1e-3,
    relative_cost_tolerance: float = 1e-3,
    confidence_multiplier: float = 2.09,
    batch_count: int = 20,
) -> SamplingResult:
    """Sample a network and return the detailed :class:`SamplingResult`.

    The result carries the ensemble, family, constraint, generation method,
    exactness category, seed, and diagnostics.
    """
    from menobis.capabilities import SamplingExactness, capability
    from menobis.models.types import SamplingDiagnostics, SamplingResult, SamplingStage

    if ensemble == Ensemble.CANONICAL:
        _canonical_fit(family, constraint, fit)
    layers, self_loops = _settings(fit, family, constraint, layers, self_loops)
    if (
        ensemble == Ensemble.GRAND_CANONICAL
        and fit is not None
        and any(item is not None for item in (known_source, known_target, known_occnum))
    ):
        raise ValueError("fixed pairs must be supplied during fitting")
    cap = capability(Verb.SAMPLE, ensemble, family, constraint)
    if cap is None or not cap.supported:
        msg = (
            f"unsupported sampling case: verb=sample ensemble={ensemble!r} "
            f"family={family!r} constraint={constraint!r}"
        )
        raise UnsupportedModelCaseError(msg)

    sample = partial(
        route_model,
        Verb.SAMPLE,
        ensemble=ensemble,
        family=family,
        constraint=constraint,
        fit=fit,
        strength_out=strength_out,
        strength_in=strength_in,
        degree_out=degree_out,
        degree_in=degree_in,
        total_events=total_events,
        target_edges=target_edges,
        target_cost=target_cost,
        coord_x=coord_x,
        coord_y=coord_y,
        node_count=node_count,
        known_source=known_source,
        known_target=known_target,
        known_occnum=known_occnum,
        layers=layers,
        self_loops=self_loops,
        seed=seed,
        burn_in_sweeps=burn_in_sweeps,
        sweeps_per_sample=sweeps_per_sample,
        adaptation_sweeps=adaptation_sweeps,
        estimation_sweeps=estimation_sweeps,
        samples_per_iteration=samples_per_iteration,
        max_iterations=max_iterations,
        absolute_cost_tolerance=absolute_cost_tolerance,
        relative_cost_tolerance=relative_cost_tolerance,
        confidence_multiplier=confidence_multiplier,
        batch_count=batch_count,
    )

    stages: tuple[SamplingStage, ...] = ()
    if ensemble is Ensemble.MICROCANONICAL:
        from menobis import _menobis

        _result, rows = _menobis._trace_sample(sample)
        stages = tuple(SamplingStage(**cast("dict[str, Any]", row)) for row in rows)
    else:
        _result = sample()

    edges: EdgeTable
    sc_diagnostics: StrengthCostDiagnostics | None
    et_method_tag: str | None = None
    if isinstance(_result, tuple):
        first, second = _result
        if isinstance(second, str):
            # (EdgeTable, allocation-method tag) from the (E,T) paths.
            edges = cast("EdgeTable", first)
            et_method_tag = second
            sc_diagnostics = None
        else:
            _result_cast = cast("tuple[EdgeTable, StrengthCostDiagnostics]", _result)
            edges, sc_diagnostics = _result_cast
    else:
        edges = cast("EdgeTable", _result)
        sc_diagnostics = None

    if ensemble is Ensemble.MICROCANONICAL:
        if constraint is Constraint.EDGES_EVENTS:
            method = "microcanonical_fixed_et"
            # Honest labels (plan task 5.4): exact_direct requires both a
            # uniform direct support and a direct allocation; the general
            # Gibbs fallback is an invariant kernel with finite-run error.
            if et_method_tag is not None and et_method_tag != "gibbs":
                exactness = SamplingExactness.EXACT_DIRECT
            elif et_method_tag == "gibbs":
                exactness = SamplingExactness.EXACT_STATIONARY_MCMC
            else:
                exactness = SamplingExactness.EXACT_DIRECT
        elif constraint is Constraint.DEGREE_EVENTS:
            method = "microcanonical_fixed_kt"
            exactness = SamplingExactness.EXACT_STATIONARY_MCMC
        elif constraint is Constraint.STRENGTH_COST:
            method = "microcanonical_fixed_strength_cost"
            exactness = SamplingExactness.EXACT_STATIONARY_MCMC
        elif constraint is Constraint.STRENGTH_EDGES:
            # Microcanonical fixed strengths + exact occupied-pair count:
            # exact stationary MCMC (local 4-cycles + censored bridge).
            method = "microcanonical_fixed_strength_edges"
            exactness = SamplingExactness.EXACT_STATIONARY_MCMC
        elif constraint is Constraint.STRENGTH_DEGREE:
            # Microcanonical fixed strengths + exact degrees: extras-first
            # exact constructor + capped first-return degree trace.
            method = "microcanonical_fixed_strength_degree"
            exactness = SamplingExactness.EXACT_STATIONARY_MCMC
        else:
            # Microcanonical STRENGTH: fixed-strength occupation MCMC
            # (4-cycle Metropolis chain on the compressed residual state).
            method = "microcanonical_fixed_strength_mcmc"
            exactness = SamplingExactness.EXACT_STATIONARY_MCMC
    elif ensemble is Ensemble.CANONICAL:
        method = "canonical_multinomial"
        exactness = SamplingExactness.EXACT_DIRECT
    else:
        method = "grandcanonical_independent"
        exactness = SamplingExactness.EXACT_INDEPENDENT

    # Build diagnostics, including gamma-fit info when available.
    if sc_diagnostics is not None:
        # Full-scale decomposition: the Rust estimate is residual-only and
        # observed_cost is full, so publish expected_cost on the observed
        # scale and derive the residual on that same scale.
        expected_residual = sc_diagnostics.expected_cost_estimate
        fixed_cost = sc_diagnostics.fixed_cost
        expected_full = expected_residual + fixed_cost
        cost_residual = abs(expected_full - sc_diagnostics.observed_cost)
        diagnostics = SamplingDiagnostics(
            method=method,
            exactness=exactness,
            iterations=sc_diagnostics.iterations,
            total_steps=sc_diagnostics.proposals,
            accepted=sc_diagnostics.accepted,
            proposals=sc_diagnostics.proposals,
            gamma=sc_diagnostics.gamma,
            expected_cost=expected_full,
            expected_cost_standard_error=sc_diagnostics.expected_cost_standard_error,
            expected_residual_cost=expected_residual,
            fixed_cost=fixed_cost,
            observed_cost=sc_diagnostics.observed_cost,
            cost_residual=cost_residual,
            converged=sc_diagnostics.converged,
        )
    else:
        steps = sum(stage.proposals for stage in stages) if stages else None
        diagnostics = SamplingDiagnostics(
            method=method,
            exactness=exactness,
            stages=stages,
            proposals=steps,
            total_steps=steps,
            accepted=sum(stage.accepted for stage in stages) if stages else None,
        )

    return SamplingResult(
        edges=edges,
        ensemble=ensemble,
        family=family,
        constraint=constraint,
        method=method,
        exactness=exactness,
        seed=seed,
        diagnostics=diagnostics,
    )


def filter_model(
    edges: EdgeTable,
    *,
    family: ModelFamily,
    constraint: Constraint,
    fit: FitResult | None = None,
    layers: int | None = None,
    self_loops: bool | None = None,
    alpha: float = 0.05,
    tail: str = "two-sided",
    correction: str = "none",
    detect_absent: bool = False,
    min_occupation: float = 0.5,
    min_expected: float = 0.0,
    max_absent: int | None = None,
    coord_x: NDArray[Any] | None = None,
    coord_y: NDArray[Any] | None = None,
    node_count: int | None = None,
    total_events: int | None = None,
    target_edges: float | None = None,
) -> FilterResult:
    """Filter edges against a null model selected by family and constraint.

    `node_count`, `total_events`, and `target_edges` are required by the
    EDGES_EVENTS constraint when no fitted model is supplied.
    """
    layers, self_loops = _settings(fit, family, constraint, layers, self_loops)
    return cast(
        "FilterResult",
        route_model(
            Verb.FILTER,
            family=family,
            constraint=constraint,
            edges=edges,
            fit=fit,
            layers=layers,
            self_loops=self_loops,
            alpha=alpha,
            tail=tail,
            correction=correction,
            detect_absent=detect_absent,
            min_occupation=min_occupation,
            min_expected=min_expected,
            max_absent=max_absent,
            coord_x=coord_x,
            coord_y=coord_y,
            node_count=node_count,
            total_events=total_events,
            target_edges=target_edges,
        ),
    )


def _settings(
    fit: FitResult | None,
    family: ModelFamily,
    constraint: Constraint,
    layers: int | None,
    loops: bool | None,
) -> tuple[int, bool]:
    """Distinguish an omitted setting from an explicit contradiction."""
    if fit is None:
        return (1 if layers is None else layers, True if loops is None else loops)
    from menobis.models.types import (
        DegreeEventsFit,
        EdgesEventsFit,
        PartialFitResult,
        StrengthCostFit,
        StrengthDegreeFit,
        StrengthEdgesFit,
        StrengthFit,
    )

    expected = {
        Constraint.STRENGTH: StrengthFit,
        Constraint.STRENGTH_DEGREE: StrengthDegreeFit,
        Constraint.STRENGTH_EDGES: StrengthEdgesFit,
        Constraint.STRENGTH_COST: StrengthCostFit,
        Constraint.DEGREE_EVENTS: DegreeEventsFit,
        Constraint.EDGES_EVENTS: EdgesEventsFit,
    }
    if isinstance(fit, PartialFitResult):
        if fit.constraint != constraint.value or fit._compact is None:
            raise ValueError("partial fit does not match constraint")
    elif not isinstance(fit, expected[constraint]):
        raise TypeError(f"{constraint} requires {expected[constraint].__name__}")
    m = getattr(fit, "layers", None) or 1
    if getattr(fit, "family", None) != _fit_variant(family, m):
        raise ValueError("family contradicts fit")
    if layers is not None and layers != m and family != ModelFamily.ME:
        raise ValueError("layers contradict fit")
    if loops is not None and loops != fit.self_loops:
        raise ValueError("self_loops contradicts fit")
    return m, fit.self_loops


def _boundary_params(
    fit: FitResult, family: ModelFamily, constraint: Constraint
) -> tuple[
    list[float], list[float], list[tuple[int, float]], str, int, bool, float | None
]:
    from menobis.models.types import DegreeEventsFit, StrengthFit

    if (
        isinstance(fit, StrengthFit)
        and constraint == Constraint.STRENGTH
        and family == ModelFamily.B
    ):
        rate = None
    elif isinstance(fit, DegreeEventsFit) and constraint == Constraint.DEGREE_EVENTS:
        rate = fit.q
    else:
        raise ValueError("fixed margins do not match the requested constraint")
    layers = fit.layers or 1
    if fit.family != _fit_variant(family, layers):
        raise ValueError("fixed margins do not match the requested family")
    return (
        fit.x.tolist(),
        fit.y.tolist(),
        list(fit.boundary),
        fit.family,
        layers,
        fit.self_loops,
        rate,
    )


def _fit_variant(family: ModelFamily, layers: int) -> str:
    if layers < 1:
        msg = "layers must be positive"
        raise ValueError(msg)
    match family:
        case ModelFamily.ME:
            return "poisson"
        case ModelFamily.B:
            return "binomial"
        case ModelFamily.W:
            return "geometric" if layers == 1 else "negative_binomial"
        case _:
            msg = f"invalid family: {family!r}"
            raise UnsupportedModelCaseError(msg)


def _family_common(family: ModelFamily, layers: int, common: dict[str, Any]) -> None:
    if (
        family in (ModelFamily.B, ModelFamily.W) and layers > 1
    ) or family == ModelFamily.B:
        common["layers"] = layers


def _fit_model(
    *,
    ensemble: Ensemble,
    family: ModelFamily,
    constraint: Constraint,
    strength_out: NDArray[Any] | None = None,
    strength_in: NDArray[Any] | None = None,
    degree_out: NDArray[Any] | None = None,
    degree_in: NDArray[Any] | None = None,
    total_events: int | None = None,
    target_edges: float | None = None,
    target_cost: float | None = None,
    coord_x: NDArray[Any] | None = None,
    coord_y: NDArray[Any] | None = None,
    node_count: int | None = None,
    layers: int = 1,
    self_loops: bool = True,
    tolerance: float = 1e-8,
    max_iterations: int = 10000,
) -> FitResult:
    from menobis.models import fitting

    match ensemble:
        case Ensemble.MICROCANONICAL:
            msg = (
                "microcanonical has no fitted multipliers; "
                "use sample_model with strength sequences directly"
            )
            raise UnsupportedModelCaseError(msg)
        case Ensemble.CANONICAL if family != ModelFamily.ME:
            msg = "canonical ensemble supports only family=ME"
            raise UnsupportedModelCaseError(msg)
        case Ensemble.CANONICAL if constraint in (
            Constraint.DEGREE_EVENTS,
            Constraint.EDGES_EVENTS,
        ):
            msg = (
                f"canonical ensemble does not support constraint={constraint!r}; "
                "supported: STRENGTH, STRENGTH_COST, STRENGTH_EDGES, "
                "STRENGTH_DEGREE"
            )
            raise UnsupportedModelCaseError(msg)
        case Ensemble.GRAND_CANONICAL | Ensemble.CANONICAL:
            pass
        case _:
            msg = f"invalid ensemble: {ensemble!r}"
            raise UnsupportedModelCaseError(msg)

    variant = _fit_variant(family, layers)
    if (
        ensemble == Ensemble.GRAND_CANONICAL
        and constraint
        in (
            Constraint.STRENGTH_DEGREE,
            Constraint.STRENGTH_EDGES,
        )
        and strength_out is not None
        and strength_in is not None
    ):
        so = np.asarray(strength_out, dtype=float)
        si = np.asarray(strength_in, dtype=float)
        face = False
        if (
            constraint == Constraint.STRENGTH_DEGREE
            and degree_out is not None
            and degree_in is not None
        ):
            ko = np.asarray(degree_out, dtype=float)
            ki = np.asarray(degree_in, dtype=float)
            fitting._validate_strength_degree_constraints(so, si, ko, ki)
            for margin, degree in ((so, ko), (si, ki)):
                if np.any((degree == 0) & (margin > 0)) or np.any(
                    degree > len(so) - int(not self_loops)
                ):
                    raise ValueError(
                        "infeasible degree or positive strength at zero degree"
                    )
                face |= bool(np.any(margin == degree))
                if family == ModelFamily.B:
                    if np.any(margin > layers * degree):
                        raise ValueError("infeasible: strength exceeds M*k")
                    face |= bool(np.any(margin == layers * degree))
        elif constraint == Constraint.STRENGTH_EDGES and target_edges is not None:
            face = so.sum() == target_edges
            if family == ModelFamily.B:
                if so.sum() > layers * target_edges:
                    raise ValueError("infeasible: strength exceeds M*E")
                face |= bool(so.sum() == layers * target_edges)
        if face:
            return _fit_compact(
                family,
                constraint,
                layers,
                self_loops,
                tolerance,
                max_iterations,
                so,
                si,
                degree_out,
                degree_in,
                target_edges,
            )
    dispatch: dict[tuple[Constraint, str], Callable[..., FitResult]] = {
        (Constraint.STRENGTH, "poisson"): fitting._fit_strength_poisson,
        (Constraint.STRENGTH, "binomial"): fitting._fit_strength_binomial,
        (Constraint.STRENGTH, "geometric"): fitting._fit_strength_geometric,
        (
            Constraint.STRENGTH,
            "negative_binomial",
        ): fitting._fit_strength_negative_binomial,
        (Constraint.STRENGTH_EDGES, "poisson"): fitting._fit_strength_edges_poisson,
        (Constraint.STRENGTH_EDGES, "binomial"): fitting._fit_strength_edges_binomial,
        (Constraint.STRENGTH_EDGES, "geometric"): fitting._fit_strength_edges_geometric,
        (
            Constraint.STRENGTH_EDGES,
            "negative_binomial",
        ): fitting._fit_strength_edges_negative_binomial,
        (Constraint.STRENGTH_DEGREE, "poisson"): fitting._fit_strength_degree_poisson,
        (Constraint.STRENGTH_DEGREE, "binomial"): fitting._fit_strength_degree_binomial,
        (
            Constraint.STRENGTH_DEGREE,
            "geometric",
        ): fitting._fit_strength_degree_geometric,
        (
            Constraint.STRENGTH_DEGREE,
            "negative_binomial",
        ): fitting._fit_strength_degree_negative_binomial,
        (Constraint.STRENGTH_COST, "poisson"): fitting._fit_strength_cost_poisson,
        (Constraint.STRENGTH_COST, "binomial"): fitting._fit_strength_cost_binomial,
        (Constraint.STRENGTH_COST, "geometric"): fitting._fit_strength_cost_geometric,
        (
            Constraint.STRENGTH_COST,
            "negative_binomial",
        ): fitting._fit_strength_cost_negative_binomial,
        (Constraint.DEGREE_EVENTS, "poisson"): fitting._fit_degree_events_poisson,
        (Constraint.DEGREE_EVENTS, "binomial"): fitting._fit_degree_events_binomial,
        (Constraint.DEGREE_EVENTS, "geometric"): fitting._fit_degree_events_geometric,
        (
            Constraint.DEGREE_EVENTS,
            "negative_binomial",
        ): fitting._fit_degree_events_negative_binomial,
        (Constraint.EDGES_EVENTS, "poisson"): fitting._fit_edges_events,
        (Constraint.EDGES_EVENTS, "binomial"): fitting._fit_edges_events,
        (Constraint.EDGES_EVENTS, "geometric"): fitting._fit_edges_events,
        (Constraint.EDGES_EVENTS, "negative_binomial"): fitting._fit_edges_events,
    }
    key = (constraint, variant)
    if key not in dispatch:
        msg = f"unsupported (constraint, family): ({constraint!r}, {family!r})"
        raise UnsupportedModelCaseError(msg)

    common: dict[str, Any] = {
        "self_loops": self_loops,
        "tolerance": tolerance,
        "max_iterations": max_iterations,
    }
    _family_common(family, layers, common)

    match constraint:
        case Constraint.STRENGTH:
            if strength_out is None or strength_in is None:
                msg = "strength requires strength_out, strength_in"
                raise ValueError(msg)
            return dispatch[key](
                np.asarray(strength_out, dtype=np.float64),
                np.asarray(strength_in, dtype=np.float64),
                **common,
            )
        case Constraint.STRENGTH_EDGES:
            if strength_out is None or strength_in is None:
                msg = "strength_edges requires strength_out, strength_in"
                raise ValueError(msg)
            if target_edges is None:
                msg = "strength_edges requires target_edges"
                raise ValueError(msg)
            return dispatch[key](
                np.asarray(strength_out, dtype=np.float64),
                np.asarray(strength_in, dtype=np.float64),
                target_edges,
                **common,
            )
        case Constraint.STRENGTH_DEGREE:
            if strength_out is None or strength_in is None:
                msg = "strength_degree requires strength sequences"
                raise ValueError(msg)
            if degree_out is None or degree_in is None:
                msg = "strength_degree requires degree sequences"
                raise ValueError(msg)
            return dispatch[key](
                np.asarray(strength_out, dtype=np.float64),
                np.asarray(strength_in, dtype=np.float64),
                np.asarray(degree_out, dtype=np.float64),
                np.asarray(degree_in, dtype=np.float64),
                **common,
            )
        case Constraint.STRENGTH_COST:
            if strength_out is None or strength_in is None:
                msg = "strength_cost requires strength sequences"
                raise ValueError(msg)
            if target_cost is None:
                msg = "strength_cost requires target_cost"
                raise ValueError(msg)
            s_out = np.asarray(strength_out, dtype=np.float64)
            s_in = np.asarray(strength_in, dtype=np.float64)
            if coord_x is None or coord_y is None:
                msg = "strength_cost requires projected coord_x and coord_y"
                raise ValueError(msg)
            coord_dispatch: dict[str, Callable[..., FitResult]] = {
                "poisson": fitting._fit_strength_cost_poisson,
                "binomial": fitting._fit_strength_cost_binomial,
                "geometric": fitting._fit_strength_cost_geometric,
                "negative_binomial": fitting._fit_strength_cost_negative_binomial,
            }
            return coord_dispatch[variant](
                s_out,
                s_in,
                coord_x,
                coord_y,
                target_cost,
                **common,
            )
        case Constraint.DEGREE_EVENTS:
            if ensemble != Ensemble.GRAND_CANONICAL:
                msg = "degree_events requires ensemble=GRAND_CANONICAL"
                raise UnsupportedModelCaseError(msg)
            if degree_out is None or degree_in is None:
                msg = "degree_events requires degree_out, degree_in"
                raise ValueError(msg)
            if total_events is None:
                msg = "degree_events requires total_events"
                raise ValueError(msg)
            return dispatch[key](
                np.asarray(degree_out, dtype=np.float64),
                np.asarray(degree_in, dtype=np.float64),
                total_events,
                **common,
            )
        case Constraint.EDGES_EVENTS:
            if ensemble != Ensemble.GRAND_CANONICAL:
                msg = "edges_events requires ensemble=GRAND_CANONICAL"
                raise UnsupportedModelCaseError(msg)
            if node_count is None:
                msg = "edges_events requires node_count"
                raise ValueError(msg)
            if total_events is None:
                msg = "edges_events requires total_events"
                raise ValueError(msg)
            if target_edges is None:
                msg = "edges_events requires target_edges"
                raise ValueError(msg)
            return dispatch[key](
                variant,
                target_edges,
                total_events,
                node_count,
                layers=layers,
                self_loops=self_loops,
                max_iterations=max_iterations,
            )
        case _:
            msg = f"invalid constraint: {constraint!r}"
            raise UnsupportedModelCaseError(msg)


def _sample_model(
    *,
    ensemble: Ensemble,
    family: ModelFamily,
    constraint: Constraint,
    fit: FitResult | None = None,
    strength_out: NDArray[Any] | None = None,
    strength_in: NDArray[Any] | None = None,
    degree_out: NDArray[Any] | None = None,
    degree_in: NDArray[Any] | None = None,
    total_events: int | float | None = None,
    target_edges: int | None = None,
    target_cost: float | None = None,
    coord_x: NDArray[Any] | None = None,
    coord_y: NDArray[Any] | None = None,
    node_count: int | None = None,
    known_source: NDArray[Any] | None = None,
    known_target: NDArray[Any] | None = None,
    known_occnum: NDArray[Any] | None = None,
    layers: int = 1,
    self_loops: bool = True,
    seed: int = 0,
    burn_in_sweeps: int = 50,
    sweeps_per_sample: int = 10,
    adaptation_sweeps: int = 50,
    estimation_sweeps: int = 50,
    samples_per_iteration: int = 5,
    max_iterations: int = 30,
    absolute_cost_tolerance: float = 1e-3,
    relative_cost_tolerance: float = 1e-3,
    confidence_multiplier: float = 2.09,
    batch_count: int = 20,
) -> EdgeTable | tuple[EdgeTable, StrengthCostDiagnostics] | tuple[EdgeTable, str]:
    # Hard-count validation before any integer coercion downstream: every
    # branch consumes the validated value.
    if total_events is not None:
        total_events = _validate_hard_count(total_events, "total_events")
    from menobis.models.generation import (
        _merge_fixed_residual,
        _sample_degree_events_fixed_kt,
        _sample_edges_events_fixed_et,
        _sample_fixed_strength_degree_mcmc,
        _sample_fixed_strength_edges_mcmc,
        _sample_model_router,
        _sample_strength_fixed_strength_cost_mcmc,
        _sample_strength_fixed_strength_mcmc,
    )
    from menobis.models.types import (
        DegreeEventsFit,
        EdgesEventsFit,
        StrengthCostFit,
        StrengthDegreeFit,
        StrengthEdgesFit,
        StrengthFit,
    )

    match ensemble:
        case Ensemble.MICROCANONICAL:
            if constraint is Constraint.EDGES_EVENTS:
                if family not in (ModelFamily.ME, ModelFamily.B, ModelFamily.W):
                    msg = (
                        f"microcanonical EDGES_EVENTS does not "
                        f"support family={family!r}"
                    )
                    raise UnsupportedModelCaseError(msg)
                # Exact ME fixed-(E,T) microcanonical sampler
                if target_edges is None:
                    msg = "microcanonical EDGES_EVENTS requires target_edges"
                    raise ValueError(msg)
                if total_events is None:
                    msg = "microcanonical EDGES_EVENTS requires total_events"
                    raise ValueError(msg)
                if node_count is None:
                    msg = "microcanonical EDGES_EVENTS requires node_count"
                    raise ValueError(msg)
                fam = (
                    "ME"
                    if family == ModelFamily.ME
                    else ("B" if family == ModelFamily.B else "W")
                )
                layers_val = int(layers) if fam in ("B", "W") else 1
                fixed = _fixed_pairs_or_none(
                    known_source,
                    known_target,
                    known_occnum,
                    node_count=int(node_count),
                    self_loops=bool(self_loops),
                    layers=layers_val if fam == "B" else None,
                )
                if fixed is None:
                    # Tagged (E,T) backend: uniform support + allocation
                    # dispatcher; the exactness label follows the tag.
                    return _sample_edges_events_fixed_et(
                        family=fam,
                        node_count=int(node_count),
                        residual_edges=int(target_edges),
                        residual_total=int(total_events),
                        layers=layers_val,
                        self_loops=bool(self_loops),
                        burn_in_sweeps=burn_in_sweeps,
                        sweeps_per_sample=sweeps_per_sample,
                        seed=seed,
                    )
                return _sample_fixed_et_edges_events(
                    family=fam,
                    node_count=int(node_count),
                    total_edges=int(target_edges),
                    total_events=int(total_events),
                    self_loops=bool(self_loops),
                    layers=layers_val,
                    fixed=fixed,
                    seed=seed,
                    burn_in_sweeps=burn_in_sweeps,
                    sweeps_per_sample=sweeps_per_sample,
                )
            if constraint is Constraint.STRENGTH:
                if strength_out is None or strength_in is None:
                    msg = (
                        "microcanonical strength requires strength_out and strength_in"
                    )
                    raise ValueError(msg)
                fam = (
                    "ME"
                    if family == ModelFamily.ME
                    else ("B" if family == ModelFamily.B else "W")
                )
                fixed = _fixed_pairs_or_none(
                    known_source,
                    known_target,
                    known_occnum,
                    node_count=len(strength_out),
                    self_loops=bool(self_loops),
                    layers=int(layers) if fam == "B" else None,
                )
                if fixed is None:
                    # Unified Rust router: fixed-strength occupation MCMC.
                    return _sample_model_router(
                        ensemble="microcanonical",
                        family=fam,
                        constraint="strength",
                        self_loops=bool(self_loops),
                        strength_out=np.asarray(strength_out, dtype=np.uint64).tolist(),
                        strength_in=np.asarray(strength_in, dtype=np.uint64).tolist(),
                        layers=int(layers),
                        seed=seed,
                        burn_in_sweeps=burn_in_sweeps,
                        sweeps_per_sample=sweeps_per_sample,
                    )
                known_source, known_target, known_occnum = fixed
                # Generic MCMC backend for fixed-pair cases.
                return _sample_strength_fixed_strength_mcmc(
                    family=fam,
                    strength_out=np.asarray(strength_out, dtype=np.uint64),
                    strength_in=np.asarray(strength_in, dtype=np.uint64),
                    self_loops=bool(self_loops),
                    known_source=known_source,
                    known_target=known_target,
                    known_occnum=known_occnum,
                    layers=int(layers),
                    seed=seed,
                    burn_in_sweeps=burn_in_sweeps,
                    sweeps_per_sample=sweeps_per_sample,
                )
            if constraint is Constraint.STRENGTH_COST:
                if strength_out is None or strength_in is None:
                    msg = (
                        "microcanonical strength-cost requires "
                        "strength_out and strength_in"
                    )
                    raise ValueError(msg)
                if coord_x is None or coord_y is None:
                    msg = "microcanonical strength-cost requires coord_x and coord_y"
                    raise ValueError(msg)
                if target_cost is None:
                    msg = "microcanonical strength-cost requires target_cost"
                    raise ValueError(msg)
                fam = (
                    "ME"
                    if family == ModelFamily.ME
                    else ("B" if family == ModelFamily.B else "W")
                )
                fixed = _fixed_pairs_or_none(
                    known_source,
                    known_target,
                    known_occnum,
                    node_count=len(strength_out),
                    self_loops=bool(self_loops),
                    layers=int(layers) if fam == "B" else None,
                )
                if fixed is not None:
                    known_source, known_target, known_occnum = fixed
                return _sample_strength_fixed_strength_cost_mcmc(
                    family=fam,
                    strength_out=np.asarray(strength_out, dtype=np.uint64),
                    strength_in=np.asarray(strength_in, dtype=np.uint64),
                    coord_x=np.asarray(coord_x, dtype=np.float64),
                    coord_y=np.asarray(coord_y, dtype=np.float64),
                    observed_total_cost=float(target_cost),
                    self_loops=bool(self_loops),
                    known_source=known_source,
                    known_target=known_target,
                    known_occnum=known_occnum,
                    layers=int(layers),
                    seed=seed,
                    burn_in_sweeps=burn_in_sweeps,
                    sweeps_per_sample=sweeps_per_sample,
                    adaptation_sweeps=adaptation_sweeps,
                    estimation_sweeps=estimation_sweeps,
                    samples_per_iteration=samples_per_iteration,
                    max_iterations=max_iterations,
                    absolute_cost_tolerance=absolute_cost_tolerance,
                    relative_cost_tolerance=relative_cost_tolerance,
                    confidence_multiplier=confidence_multiplier,
                    batch_count=batch_count,
                )
            if constraint is Constraint.STRENGTH_EDGES:
                if strength_out is None or strength_in is None:
                    msg = (
                        "microcanonical strength_edges requires "
                        "strength_out and strength_in"
                    )
                    raise ValueError(msg)
                if target_edges is None:
                    msg = "microcanonical strength_edges requires target_edges"
                    raise ValueError(msg)
                fam = (
                    "ME"
                    if family == ModelFamily.ME
                    else ("B" if family == ModelFamily.B else "W")
                )
                fixed = _fixed_pairs_or_none(
                    known_source,
                    known_target,
                    known_occnum,
                    node_count=len(strength_out),
                    self_loops=bool(self_loops),
                    layers=int(layers) if fam == "B" else None,
                )
                if fixed is not None:
                    known_source, known_target, known_occnum = fixed
                # Rust residualizes fixed pairs once and merges positive
                # fixed pairs back (§16, §27).
                return _sample_fixed_strength_edges_mcmc(
                    family=fam,
                    strength_out=np.asarray(strength_out, dtype=np.uint64),
                    strength_in=np.asarray(strength_in, dtype=np.uint64),
                    target_edges=int(target_edges),
                    self_loops=bool(self_loops),
                    known_source=known_source,
                    known_target=known_target,
                    known_occnum=known_occnum,
                    layers=int(layers),
                    seed=seed,
                    burn_in_sweeps=burn_in_sweeps,
                    sweeps_per_sample=sweeps_per_sample,
                )
            if constraint is Constraint.STRENGTH_DEGREE:
                # §57: microcanonical fixed-(s,k) — no fit step (§57).
                # Strengths win routing priority (§54/§80): this must
                # dispatch to the occupation-MCMC fixed-(s,k) backend,
                # never silently degrade to fixed-(k,T).
                if strength_out is None or strength_in is None:
                    msg = (
                        "microcanonical strength_degree requires "
                        "strength_out and strength_in"
                    )
                    raise ValueError(msg)
                if degree_out is None or degree_in is None:
                    msg = (
                        "microcanonical strength_degree requires "
                        "degree_out and degree_in"
                    )
                    raise ValueError(msg)
                fam = (
                    "ME"
                    if family == ModelFamily.ME
                    else ("B" if family == ModelFamily.B else "W")
                )
                fixed = _fixed_pairs_or_none(
                    known_source,
                    known_target,
                    known_occnum,
                    node_count=len(strength_out),
                    self_loops=bool(self_loops),
                    layers=int(layers) if fam == "B" else None,
                )
                if fixed is not None:
                    known_source, known_target, known_occnum = fixed
                # Rust residualizes fixed pairs once and merges positive
                # fixed pairs back (§45).
                return _sample_fixed_strength_degree_mcmc(
                    family=fam,
                    strength_out=np.asarray(strength_out, dtype=np.uint64),
                    strength_in=np.asarray(strength_in, dtype=np.uint64),
                    degree_out=np.asarray(degree_out, dtype=np.uint32),
                    degree_in=np.asarray(degree_in, dtype=np.uint32),
                    self_loops=bool(self_loops),
                    known_source=known_source,
                    known_target=known_target,
                    known_occnum=known_occnum,
                    layers=int(layers),
                    seed=seed,
                    burn_in_sweeps=burn_in_sweeps,
                    sweeps_per_sample=sweeps_per_sample,
                )
            if constraint is Constraint.DEGREE_EVENTS:
                if degree_out is None or degree_in is None:
                    msg = (
                        "microcanonical DEGREE_EVENTS requires degree_out and degree_in"
                    )
                    raise ValueError(msg)
                if total_events is None:
                    msg = "microcanonical DEGREE_EVENTS requires total_events"
                    raise ValueError(msg)
                fam = (
                    "ME"
                    if family == ModelFamily.ME
                    else ("B" if family == ModelFamily.B else "W")
                )
                n = len(degree_out)
                fixed = _fixed_pairs_or_none(
                    known_source,
                    known_target,
                    known_occnum,
                    node_count=n,
                    self_loops=bool(self_loops),
                    layers=int(layers) if fam == "B" else None,
                )
                if fixed is None:
                    # Unified Rust router: degree-support MCMC + fixed-total Gibbs.
                    return _sample_model_router(
                        ensemble="microcanonical",
                        family=fam,
                        constraint="degree_events",
                        self_loops=bool(self_loops),
                        degree_out=np.asarray(degree_out, dtype=np.uint32).tolist(),
                        degree_in=np.asarray(degree_in, dtype=np.uint32).tolist(),
                        residual_total=int(total_events),
                        layers=int(layers),
                        seed=seed,
                        burn_in_sweeps=burn_in_sweeps,
                        sweeps_per_sample=sweeps_per_sample,
                    )
                k_src, k_tgt, k_occ = fixed
                # Fixed contributions to out/in degrees and total T, computed
                # once from the validated positive occupations.
                k_out_fix = np.zeros(n, dtype=np.int64)
                k_in_fix = np.zeros(n, dtype=np.int64)
                positive = k_occ > 0
                np.add.at(k_out_fix, k_src[positive].astype(np.int64), 1)
                np.add.at(k_in_fix, k_tgt[positive].astype(np.int64), 1)
                t_fix = int(k_occ[positive].sum())
                # Residual degrees (int64 to avoid uint64 promotion)
                k_out_res = np.asarray(degree_out, dtype=np.int64) - k_out_fix
                k_in_res = np.asarray(degree_in, dtype=np.int64) - k_in_fix
                if (k_out_res < 0).any() or (k_in_res < 0).any():
                    msg = "fixed pairs exceed target degree sequence"
                    raise ValueError(msg)
                t_res = int(total_events) - t_fix
                if t_res < 0:
                    msg = "fixed pairs exceed total events"
                    raise ValueError(msg)
                # Every frozen coordinate (positive or zero occupation)
                # leaves the free support domain.
                residual = _sample_degree_events_fixed_kt(
                    family=fam,
                    degree_out=k_out_res.astype(np.uint32).tolist(),
                    degree_in=k_in_res.astype(np.uint32).tolist(),
                    total_events=t_res,
                    layers=int(layers),
                    seed=seed,
                    self_loops=bool(self_loops),
                    burn_in_sweeps=burn_in_sweeps,
                    sweeps_per_sample=sweeps_per_sample,
                    excluded_source=k_src.tolist(),
                    excluded_target=k_tgt.tolist(),
                )
                merged = _merge_fixed_residual(residual, k_src, k_tgt, k_occ)
                # Full output must reproduce the original hard inputs.
                if int(merged.occ_num.sum()) != int(total_events):
                    msg = (
                        f"merged T={merged.occ_num.sum()} != requested T={total_events}"
                    )
                    raise ValueError(msg)
                merged_out_deg = np.bincount(
                    merged.source.astype(np.int64),
                    weights=(merged.occ_num > 0).astype(np.float64),
                    minlength=n,
                ).astype(np.int64)
                merged_in_deg = np.bincount(
                    merged.target.astype(np.int64),
                    weights=(merged.occ_num > 0).astype(np.float64),
                    minlength=n,
                ).astype(np.int64)
                out_ok = np.array_equal(
                    merged_out_deg, np.asarray(degree_out, dtype=np.int64)
                )
                in_ok = np.array_equal(
                    merged_in_deg, np.asarray(degree_in, dtype=np.int64)
                )
                if not (out_ok and in_ok):
                    msg = "merged output does not reproduce the degree sequence"
                    raise ValueError(msg)
                return merged
            msg = (
                f"microcanonical does not support constraint={constraint!r}; "
                "supported: STRENGTH, STRENGTH_COST, STRENGTH_EDGES, "
                "STRENGTH_DEGREE, EDGES_EVENTS, DEGREE_EVENTS"
            )
            raise UnsupportedModelCaseError(msg)
        case Ensemble.CANONICAL:
            fit = _canonical_fit(family, constraint, fit)
            if total_events is None:
                msg = "canonical sampling requires total_events"
                raise ValueError(msg)
            total_events_validated = _validate_hard_count(total_events, "total_events")
            return _sample_model_router(
                ensemble="canonical",
                family="ME",
                constraint="strength",
                x=fit.x.tolist(),
                y=fit.y.tolist(),
                total_events=total_events_validated,
                self_loops=fit.self_loops,
                seed=seed,
            )
        case Ensemble.GRAND_CANONICAL:
            pass
        case _:
            msg = f"invalid ensemble: {ensemble!r}"
            raise UnsupportedModelCaseError(msg)

    if fit is None:
        msg = "grand-canonical sampling requires a fit result"
        raise ValueError(msg)
    compact = getattr(fit, "_compact", None)
    if compact is not None:
        from menobis.models.generation import _edge_table_from_lists

        return _edge_table_from_lists(*compact.sample(seed))
    if getattr(fit, "boundary", ()):
        from menobis import _menobis
        from menobis.models.generation import _edge_table_from_lists

        return _edge_table_from_lists(
            *_menobis.sample_boundary(_boundary_params(fit, family, constraint), seed)
        )
    fit_layers = getattr(fit, "layers", None) or layers
    common = {
        "ensemble": "grandcanonical",
        "family": _family_name(family),
        "constraint": constraint.value,
        "self_loops": fit.self_loops,
        "layers": fit_layers,
        "seed": seed,
    }
    if constraint == Constraint.STRENGTH:
        if not isinstance(fit, StrengthFit):
            msg = f"strength sampling requires StrengthFit, got {type(fit).__name__}"
            raise TypeError(msg)
        return _sample_model_router(**common, x=fit.x.tolist(), y=fit.y.tolist())  # type: ignore
    if constraint == Constraint.DEGREE_EVENTS:
        if not isinstance(fit, DegreeEventsFit):
            msg = (
                "degree_events sampling requires DegreeEventsFit, got "
                f"{type(fit).__name__}"
            )
            raise TypeError(msg)
        return _sample_model_router(
            **common,  # type: ignore
            x=fit.x.tolist(),
            y=fit.y.tolist(),
            q=fit.q,
        )
    if constraint == Constraint.EDGES_EVENTS:
        if not isinstance(fit, EdgesEventsFit):
            msg = (
                "edges_events sampling requires EdgesEventsFit, got "
                f"{type(fit).__name__}"
            )
            raise TypeError(msg)
        return _sample_model_router(
            **common,  # type: ignore
            node_count=fit.node_count,
            q=fit.q,
            occupation=fit.occupation,
        )
    if constraint == Constraint.STRENGTH_EDGES:
        if not isinstance(fit, StrengthEdgesFit):
            msg = (
                "strength_edges sampling requires StrengthEdgesFit, got "
                f"{type(fit).__name__}"
            )
            raise TypeError(msg)
        return _sample_model_router(
            **common,  # type: ignore
            x=fit.x.tolist(),
            y=fit.y.tolist(),
            lam=fit.lam,
        )
    if constraint == Constraint.STRENGTH_DEGREE:
        if not isinstance(fit, StrengthDegreeFit):
            msg = (
                "strength_degree sampling requires StrengthDegreeFit, got "
                f"{type(fit).__name__}"
            )
            raise TypeError(msg)
        return _sample_model_router(
            **common,  # type: ignore
            x=fit.x.tolist(),
            y=fit.y.tolist(),
            z=fit.z.tolist(),
            w=fit.w.tolist(),
        )
    if constraint == Constraint.STRENGTH_COST:
        if coord_x is None or coord_y is None:
            msg = "strength_cost sampling requires coord_x and coord_y"
            raise ValueError(msg)
        if not isinstance(fit, StrengthCostFit):
            msg = (
                "strength_cost sampling requires StrengthCostFit, got "
                f"{type(fit).__name__}"
            )
            raise TypeError(msg)
        return _sample_model_router(
            **common,  # type: ignore
            x=fit.x.tolist(),
            y=fit.y.tolist(),
            gamma=fit.gamma,
            coord_x=coord_x.tolist(),
            coord_y=coord_y.tolist(),
        )
    msg = f"unsupported constraint: {constraint!r}"
    raise UnsupportedModelCaseError(msg)


def _family_name(family: ModelFamily) -> str:
    """Map the model family enum to the Rust family identifier."""
    match family:
        case ModelFamily.ME:
            return "ME"
        case ModelFamily.B:
            return "B"
        case ModelFamily.W:
            return "W"
        case _:
            msg = f"invalid family: {family!r}"
            raise UnsupportedModelCaseError(msg)


def _sample_fixed_et_edges_events(
    *,
    family: str,
    node_count: int,
    total_edges: int,
    total_events: int,
    self_loops: bool,
    layers: int = 1,
    fixed: tuple[NDArray[Any], NDArray[Any], NDArray[Any]],
    seed: int,
    burn_in_sweeps: int = 50,
    sweeps_per_sample: int = 10,
) -> tuple[EdgeTable, str]:
    """Sample the exact microcanonical (E,T) model for any family.

    Rust normalizes and residualizes the frozen pairs exactly once:
    every frozen coordinate leaves the free domain, the residual is
    sampled with sparse rank draws (no dense candidate list), positive
    fixed pairs are merged back with collision rejection, and the full
    output is verified against the original hard inputs.
    """
    from menobis.models.generation import _sample_fixed_et_edges_events_fused

    fixed_src, fixed_tgt, fixed_occ = fixed
    return _sample_fixed_et_edges_events_fused(
        family=family,
        node_count=int(node_count),
        total_edges=int(total_edges),
        total_events=int(total_events),
        layers=int(layers),
        self_loops=bool(self_loops),
        fixed_source=fixed_src.tolist(),
        fixed_target=fixed_tgt.tolist(),
        fixed_occnum=fixed_occ.tolist(),
        burn_in_sweeps=int(burn_in_sweeps),
        sweeps_per_sample=int(sweeps_per_sample),
        seed=int(seed),
    )


def _node_count(edges: EdgeTable) -> int:
    if len(edges) == 0:
        return 0
    return int(max(edges.source.max(), edges.target.max())) + 1  # type: ignore


def _strengths(edges: EdgeTable, node_count: int) -> tuple[np.ndarray, np.ndarray]:
    out = np.zeros(node_count, dtype=np.uint64)
    incoming = np.zeros(node_count, dtype=np.uint64)
    np.add.at(out, edges.source, edges.occ_num)
    np.add.at(incoming, edges.target, edges.occ_num)
    return out, incoming


def _filter_model(
    edges: EdgeTable,
    *,
    ensemble: Ensemble,
    family: ModelFamily,
    constraint: Constraint,
    fit: FitResult | None = None,
    layers: int = 1,
    self_loops: bool = True,
    alpha: float = 0.05,
    tail: str = "two-sided",
    correction: str = "none",
    detect_absent: bool = False,
    min_occupation: float = 0.5,
    min_expected: float = 0.0,
    max_absent: int | None = None,
    coord_x: NDArray[Any] | None = None,
    coord_y: NDArray[Any] | None = None,
    node_count: int | None = None,
    total_events: int | None = None,
    target_edges: float | None = None,
) -> FilterResult:
    from menobis.filtering import models as filtering

    if ensemble != Ensemble.GRAND_CANONICAL:
        msg = "filtering requires ensemble=GRAND_CANONICAL"
        raise UnsupportedModelCaseError(msg)

    if family == ModelFamily.B:
        layers = getattr(fit, "layers", None) or layers
        if layers < 1 or np.any(edges.occ_num > layers):
            raise ValueError("binomial observations cannot exceed layers")
    if fit is None:
        if constraint == Constraint.EDGES_EVENTS:
            fit = _fit_model(
                ensemble=ensemble,
                family=family,
                constraint=constraint,
                node_count=node_count,
                total_events=total_events,
                target_edges=target_edges,
                layers=layers,
                self_loops=self_loops,
            )
        else:
            nc = _node_count(edges)
            s_out, s_in = _strengths(edges, nc)
            fit = _fit_model(
                ensemble=ensemble,
                family=family,
                constraint=constraint,
                strength_out=s_out,
                strength_in=s_in,
                layers=layers,
                self_loops=self_loops,
            )

    variant = _fit_variant(family, layers if layers is not None else 1)
    kwargs: dict[str, Any] = {
        "alpha": alpha,
        "tail": tail,
        "correction": correction,
        "detect_absent": detect_absent,
        "min_occupation": min_occupation,
        "min_expected": min_expected,
        "max_absent": max_absent,
    }
    compact = getattr(fit, "_compact", None)
    if compact is not None or getattr(fit, "boundary", ()):
        from menobis import _menobis
        from menobis.filtering.classify import _classify, _lower_alpha
        from menobis.filtering.types import Correction, Tail

        options = (
            (
                _lower_alpha(alpha, cast(Tail, tail)),
                min_occupation,
                min_expected,
                max_absent,
            )
            if detect_absent
            else None
        )
        args = (
            edges.source.tolist(),
            edges.target.tolist(),
            edges.occ_num.tolist(),
            options,
        )
        (up, low, expected, occ), absent = (
            compact.filter(*args)
            if compact is not None
            else _menobis.filter_boundary(
                _boundary_params(fit, family, constraint), *args
            )
        )
        return _classify(
            edges,
            np.asarray(up),
            np.asarray(low),
            np.asarray(expected),
            np.asarray(occ),
            absent,
            alpha=alpha,
            tail=cast(Tail, tail),
            correction=cast(Correction, correction),
        )
    if variant in ("binomial", "negative_binomial") and constraint not in (
        Constraint.EDGES_EVENTS,
        Constraint.DEGREE_EVENTS,
    ):
        kwargs["layers"] = layers
    dispatch: dict[tuple[Constraint, str], Callable[..., FilterResult]] = {
        (Constraint.STRENGTH, "poisson"): filtering._filter_strength_poisson,
        (Constraint.STRENGTH, "binomial"): filtering._filter_strength_binomial,
        (Constraint.STRENGTH, "geometric"): filtering._filter_strength_geometric,
        (
            Constraint.STRENGTH,
            "negative_binomial",
        ): filtering._filter_strength_negative_binomial,
        (Constraint.STRENGTH_COST, "poisson"): filtering._filter_strength_cost_poisson,
        (
            Constraint.STRENGTH_COST,
            "binomial",
        ): filtering._filter_strength_cost_binomial,
        (
            Constraint.STRENGTH_COST,
            "geometric",
        ): filtering._filter_strength_cost_geometric,
        (
            Constraint.STRENGTH_COST,
            "negative_binomial",
        ): filtering._filter_strength_cost_negative_binomial,
        (
            Constraint.STRENGTH_EDGES,
            "poisson",
        ): filtering._filter_strength_edges_poisson,
        (
            Constraint.STRENGTH_EDGES,
            "binomial",
        ): filtering._filter_strength_edges_binomial,
        (
            Constraint.STRENGTH_EDGES,
            "geometric",
        ): filtering._filter_strength_edges_geometric,
        (
            Constraint.STRENGTH_EDGES,
            "negative_binomial",
        ): filtering._filter_strength_edges_negative_binomial,
        (
            Constraint.STRENGTH_DEGREE,
            "poisson",
        ): filtering._filter_strength_degree_poisson,
        (
            Constraint.STRENGTH_DEGREE,
            "binomial",
        ): filtering._filter_strength_degree_binomial,
        (
            Constraint.STRENGTH_DEGREE,
            "geometric",
        ): filtering._filter_strength_degree_geometric,
        (
            Constraint.STRENGTH_DEGREE,
            "negative_binomial",
        ): filtering._filter_strength_degree_negative_binomial,
        (Constraint.DEGREE_EVENTS, "poisson"): filtering._filter_degree_events_poisson,
        (
            Constraint.DEGREE_EVENTS,
            "binomial",
        ): filtering._filter_degree_events_binomial,
        (
            Constraint.DEGREE_EVENTS,
            "geometric",
        ): filtering._filter_degree_events_geometric,
        (
            Constraint.DEGREE_EVENTS,
            "negative_binomial",
        ): filtering._filter_degree_events_negative_binomial,
        (Constraint.EDGES_EVENTS, "poisson"): filtering._filter_edges_events,
        (Constraint.EDGES_EVENTS, "binomial"): filtering._filter_edges_events,
        (Constraint.EDGES_EVENTS, "geometric"): filtering._filter_edges_events,
        (Constraint.EDGES_EVENTS, "negative_binomial"): filtering._filter_edges_events,
    }
    if constraint == Constraint.STRENGTH_COST:
        if coord_x is None or coord_y is None:
            msg = "strength_cost filtering requires projected coord_x and coord_y"
            raise ValueError(msg)
        kwargs["coord_x"] = coord_x
        kwargs["coord_y"] = coord_y

    key = (constraint, variant)
    if key not in dispatch:
        msg = f"unsupported (constraint, family): ({constraint!r}, {family!r})"
        raise UnsupportedModelCaseError(msg)
    return dispatch[key](edges, fit, **kwargs)


def _fit_compact(
    family: ModelFamily,
    constraint: Constraint,
    layers: int,
    self_loops: bool,
    tolerance: float,
    max_iterations: int,
    strength_out: NDArray[Any] | None,
    strength_in: NDArray[Any] | None,
    degree_out: NDArray[Any] | None,
    degree_in: NDArray[Any] | None,
    target_edges: float | None,
    target_cost: float | None = None,
    coord_x: NDArray[Any] | None = None,
    coord_y: NDArray[Any] | None = None,
    known_source: NDArray[Any] | None = None,
    known_target: NDArray[Any] | None = None,
    known_occnum: NDArray[Any] | None = None,
    total_events: int | None = None,
    node_count: int | None = None,
) -> FitResult:
    """Carry the residual domain and its exact endpoint laws through all verbs."""
    import warnings

    from menobis import _menobis
    from menobis.models.fitting import _validate_balanced_sequences
    from menobis.models.types import (
        OptimizationDiagnostics,
        PartialFitResult,
        StrengthDegreeFit,
        StrengthEdgesFit,
    )

    variant = _fit_variant(family, layers)
    fixed: list[tuple[int, int, int]] = []
    if (
        known_source is not None
        and known_target is not None
        and known_occnum is not None
    ):
        for array in (known_source, known_target, known_occnum):
            values = np.asarray(array)
            if (
                values.ndim != 1
                or not np.isfinite(values).all()
                or np.any(values < 0)
                or np.any(values != np.floor(values))
            ):
                raise ValueError("fixed pairs require nonnegative integer values")
        if family == ModelFamily.B and np.any(np.asarray(known_occnum) > layers):
            raise ValueError(f"B fixed occupation exceeds layer capacity M={layers}")
        fixed = list(
            zip(
                map(int, known_source),
                map(int, known_target),
                map(int, known_occnum),
                strict=True,
            )
        )
    if constraint in (Constraint.DEGREE_EVENTS, Constraint.EDGES_EVENTS):
        if constraint == Constraint.DEGREE_EVENTS:
            if degree_out is None or degree_in is None:
                raise ValueError(
                    "partial degree-events requires degree_out and degree_in"
                )
            if total_events is None:
                raise ValueError("partial degree-events requires total_events")
            ko = np.asarray(degree_out, dtype=float)
            ki = np.asarray(degree_in, dtype=float)
            _validate_balanced_sequences(ko, ki, name="degree")
            if ko.shape != ki.shape:
                raise ValueError("degree sequences must have the same shape")
            if ko.ndim != 1:
                raise ValueError("expected one-dimensional degrees")
            native = _menobis.fit_compact_degree_events(
                variant,
                layers,
                np.concatenate((ko, ki)).tolist(),
                int(total_events),
                fixed,
                self_loops,
                tolerance,
                max_iterations,
            )
            n = len(ko)
        else:
            if target_edges is None or total_events is None:
                raise ValueError(
                    "partial edges-events requires target_edges and total_events"
                )
            if node_count is None:
                raise ValueError("partial edges-events requires node_count")
            native = _menobis.fit_compact_edges_events(
                variant,
                layers,
                int(node_count),
                float(target_edges),
                int(total_events),
                fixed,
                self_loops,
                tolerance,
                max_iterations,
            )
            n = int(node_count)
        x, y, z, w, lam, gamma, weight, limits, order, ok, iters = native.parameters()
        q, occupation, positive_mean = native.event_parameters()
        status = "boundary" if weight or any(limits) or order else "solved"
        if not ok:
            status = "budget" if iters >= max_iterations else "inaccurate"
        return PartialFitResult(
            x=np.asarray(x),
            y=np.asarray(y),
            family=variant,
            self_loops=self_loops,
            layers=None if family == ModelFamily.ME else layers,
            converged=bool(ok),
            iterations=iters,
            diagnostics=OptimizationDiagnostics(bool(ok), status, iters),
            boundary=tuple(order),
            limits=tuple(limits),
            constant_weight=weight,
            _compact=native,
            constraint=constraint.value,
            fixed=tuple(fixed),
            z=np.asarray(z),
            w=np.asarray(w),
            lam=lam,
            gamma=gamma,
            q=q,
            positive_mean=positive_mean if q is not None else None,
            occupation=occupation if constraint == Constraint.EDGES_EVENTS else None,
            node_count=n,
        )
    if strength_out is None or strength_in is None:
        raise ValueError("partial fitting requires strength_out and strength_in")
    so, si = np.asarray(strength_out, float), np.asarray(strength_in, float)
    _validate_balanced_sequences(so, si, name="strength")
    if so.ndim != 1 or si.ndim != 1:
        raise ValueError("expected one-dimensional strengths")
    degrees = []
    coords = None
    if constraint == Constraint.STRENGTH_DEGREE:
        if degree_out is None or degree_in is None:
            raise ValueError(
                "partial strength-degree requires degree_out and degree_in"
            )
        ko, ki = np.asarray(degree_out, float), np.asarray(degree_in, float)
        _validate_balanced_sequences(ko, ki, name="degree")
        if ko.shape != so.shape or ki.shape != si.shape:
            raise ValueError("degree and strength must have the same shape")
        degrees = np.concatenate((ko, ki)).tolist()
    if constraint == Constraint.STRENGTH_EDGES and target_edges is None:
        raise ValueError("partial strength-edges requires target_edges")
    if constraint == Constraint.STRENGTH_COST:
        if coord_x is None or coord_y is None or target_cost is None:
            raise ValueError(
                "partial strength-cost requires coord_x, coord_y, target_cost"
            )
        coords = (
            np.asarray(coord_x, float).tolist(),
            np.asarray(coord_y, float).tolist(),
        )
    native = _menobis.fit_compact(
        variant,
        layers,
        np.concatenate((so, si)).tolist(),
        degrees,
        fixed,
        self_loops,
        tolerance,
        max_iterations,
        target_edges if constraint == Constraint.STRENGTH_EDGES else None,
        target_cost if constraint == Constraint.STRENGTH_COST else None,
        coords,
    )
    x, y, z, w, lam, gamma, weight, limits, order, ok, iters = native.parameters()
    if not ok:
        warnings.warn(
            f"{constraint} did not converge after {iters} iterations", stacklevel=3
        )
    status = "boundary" if weight or any(limits) or order else "solved"
    if not ok:
        status = "budget" if iters >= max_iterations else "inaccurate"
    common: dict[str, Any] = {
        "x": np.asarray(x),
        "y": np.asarray(y),
        "family": variant,
        "self_loops": self_loops,
        "layers": None if family == ModelFamily.ME else layers,
        "converged": ok,
        "iterations": iters,
        "diagnostics": OptimizationDiagnostics(ok, status, iters),
        "boundary": tuple(order),
        "limits": tuple(limits),
        "constant_weight": weight,
        "_compact": native,
    }
    if known_source is not None:
        return PartialFitResult(
            **common,
            constraint=constraint.value,
            fixed=tuple(fixed),
            z=np.asarray(z),
            w=np.asarray(w),
            lam=lam,
            gamma=gamma,
        )
    node = np.arange(len(so), dtype=np.uint64)
    if constraint == Constraint.STRENGTH_EDGES:
        return StrengthEdgesFit(**common, node=node, lam=lam)
    return StrengthDegreeFit(**common, node=node, z=np.asarray(z), w=np.asarray(w))


__all__ = [
    "Constraint",
    "Ensemble",
    "ModelFamily",
    "UnsupportedModelCaseError",
    "filter_model",
    "fit_model",
    "sample_model",
    "sample_model_detailed",
]
