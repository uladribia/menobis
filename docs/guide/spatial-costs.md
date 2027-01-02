---
description: Using pair costs (spatial distance) in MENoBiS — when to use cost, coordinates, units, and grand-canonical vs microcanonical semantics.
---

# Spatial costs

## TL;DR

A pair cost \(d_{ij}\) modulates how much occupation the model expects on
pair \((i,j)\). With an exponential cost

\[
f_{ij}=e^{-\gamma d_{ij}},
\]

the grand-canonical pair fugacity becomes

\[
q_{ij}=x_i y_j f_{ij}=x_i y_j e^{-\gamma d_{ij}}.
\]

For positive \(\gamma\), larger distances reduce fugacity at fixed
\(x_i,y_j\). A negative \(\gamma\) reverses that effect.

## When to use cost

Use a cost constraint when spatial/pair separation is part of the null: for
example, origin–destination trips decay with distance. Add cost when the
model should reproduce the observed total cost \(C=\sum_{ij}t_{ij}d_{ij}\)
and the decay that produces it — otherwise distance effects may masquerade
as higher-order structure.

## Coordinates and units

The built-in Euclidean provider expects projected coordinates:

- provide `coord_x` and `coord_y`, same length as the node count;
- **project your coordinates before taking Euclidean distances** (use
  projected CRS distances with real length units, not degrees);
- \(d_{ij}\) units determine the units of \(C\);
- \(\gamma\) has inverse-distance units under \(f_{ij}=e^{-\gamma d_{ij}}\).

## Grand-canonical semantics

Fit with `STRENGTH_COST`:

```python
from menobis.models import Constraint, ModelFamily, fit_model

fit = fit_model(
    family=ModelFamily.ME,
    constraint=Constraint.STRENGTH_COST,
    strength_out=strength_out,
    strength_in=strength_in,
    coord_x=coord_x,
    coord_y=coord_y,
    target_cost=target_cost,
)
if not fit.converged:
    raise RuntimeError(fit.status)
```

The [Newton solver](../decisions/joint-grandcanonical.md) adjusts both
strength sequences and the cost multiplier together. Positive and negative
values of `gamma` are possible. With frozen pairs, the residual target
excludes their cost. W limits each trial using only unrestricted pairs.
Sampling uses the fitted multipliers.

```python
from menobis.models import Constraint, Ensemble, ModelFamily
from menobis.routing import sample_model

sample = sample_model(
    ensemble=Ensemble.GRAND_CANONICAL,
    family=ModelFamily.ME,
    constraint=Constraint.STRENGTH_COST,
    fit=fit,
    coord_x=coord_x,
    coord_y=coord_y,
)
```

The W family keeps every fitted \(q_{ij}\in(0,1)\); the same feasibility
rules as plain strength fitting apply.

## Microcanonical hybrid semantics

The microcanonical `STRENGTH_COST` route is **hybrid**:

- strengths are exact;
- cost is controlled **in expectation** through \(\gamma\),
  \(f_{ij}=e^{-\gamma d_{ij}}\).

```python
sample = sample_model(
    ensemble=Ensemble.MICROCANONICAL,
    family=ModelFamily.ME,
    constraint=Constraint.STRENGTH_COST,
    strength_out=strength_out,   # exact
    strength_in=strength_in,     # exact
    coord_x=coord_x,
    coord_y=coord_y,
    target_cost=target_cost,     # matched in expectation
)
```

Use `sample_model_detailed` to inspect the fit. Check `converged`,
`cost_residual` and `expected_cost_standard_error` together. Both the absolute residual
and the standard error multiplied by the confidence multiplier must fit
within the tolerance. A narrow search interval alone cannot certify the fit. The returned network's realized cost can
differ from the mean.

When pairs are fixed, all published quantities are on the **full**
(observed) scale: `expected_cost = expected_residual_cost + fixed_cost`
and `cost_residual = |expected_cost - observed_cost|`. The residual-only
estimate stays available as `expected_residual_cost` for lower-level
comparisons.

!!! note "Sweep length and cost estimates"
    The gamma search uses the same fixed-length sweeps as fixed-strength
    sampling (corrected 2026-12), so the sweep chain preserves the tilted
    target. Convergence of the cost estimate still depends on the
    estimation-sample count; a collapsed bracket alone no longer reports
    `converged=True` (see
    [MCMC diagnostics](../performance/mcmc-diagnostics.md#sweep-length)).

## Scaling warning

Each call repeats the stochastic search for the cost multiplier, then
runs burn-in and sampling at the selected value. Budget for these stages
separately. See [Practical scaling](../performance/scaling.md).

## Implementing a custom cost provider

Implementing a Rust cost provider is contributor work; see
[Extending MENoBiS](../development/extending-thesis-cases.md).
