---
description: The core MENoBiS workflow — fit a model, sample from it, and inspect fitted and sampled results.
---

# Fit and sample

## TL;DR

Use the observed strength arrays from [Getting started](../getting-started.md)
and keep the same self-loop policy throughout. Here loops are excluded.

```python
from menobis.models import Constraint, Ensemble, ModelFamily, fit_model, sample_model

fit = fit_model(
    family=ModelFamily.ME,
    constraint=Constraint.STRENGTH,
    strength_out=strength_out,
    strength_in=strength_in,
    self_loops=False,
)
if not fit.converged:
    raise RuntimeError(fit.status)

sample = sample_model(
    ensemble=Ensemble.GRAND_CANONICAL,
    family=ModelFamily.ME,
    constraint=Constraint.STRENGTH,
    fit=fit,
    seed=0,
)
```

## Fit

`fit_model` selects the route by `family`, `constraint`, and optional
`ensemble` (default grand canonical) and returns a typed fit result (e.g.
`StrengthFit`, `StrengthCostFit`, `StrengthEdgesFit`, `StrengthDegreeFit`,
`DegreeEventsFit`, `EdgesEventsFit`). Fit results expose at least:

- `fit.converged` — solver convergence flag;
- `fit.status` — human-readable solver status;
- `fit.self_loops` — the self-loop policy used;
- family-specific Lagrange multipliers (`x`, `y`; `lam`; `z`, `w`; `gamma`;
  `q`; `occupation`) — rarely needed by users.

Check `fit.converged` before sampling. The caller must handle failed fits.
For [Newton fits](../decisions/joint-grandcanonical.md), inspect
`fit.diagnostics.newton`. Each stage records its termination, residual,
curvature, domain margin and work. An analytical fit can have no stages.
A budget or line-search failure does not establish infeasibility.

Constraints must be feasible for the chosen model. Derive them from a valid
witness network when possible (see [Getting started](../getting-started.md));
hand-picked sequences are easy to make infeasible.

## Sample

`sample_model` returns an `EdgeTable` — the sparse occupied-pair table with
columns `source target occ_num`.

For metadata about the draw, use `sample_model_detailed`:

```python
from menobis.routing import sample_model_detailed

result = sample_model_detailed(
    ensemble=Ensemble.GRAND_CANONICAL,
    family=ModelFamily.ME,
    constraint=Constraint.STRENGTH,
    fit=fit,
    seed=0,
)
edges = result.edges          # EdgeTable
diagnostics = result.diagnostics
print(diagnostics.exactness)  # generation category (see below)
```

`result.diagnostics.exactness` reports the route classification.
The [runtime label guide](supported-models.md#runtime-labels) explains
which routes use finite Markov chains, including `EDGES_EVENTS`.

## Seeds and reproducibility

Use the same inputs and seed to reproduce a draw on the same build.
A new seed starts a fresh call. Repeating one-shot MCMC calls also repeats
initialization and burn-in. Those outputs cannot measure autocorrelation
along one persistent chain.

## Canonical

Reuse the converged ME strength fit from the first example. To simulate
twice the observed traffic, keep the fitted relative rates and double the
event budget. The sampler reads the diagonal policy from `fit.self_loops`.

```python
total_events = 2 * int(strength_out.sum())
if total_events <= 0:
    raise ValueError("This example requires a positive observed total")

sample = sample_model(
    ensemble=Ensemble.CANONICAL,
    family=ModelFamily.ME,
    constraint=Constraint.STRENGTH,
    fit=fit,
    total_events=total_events,
    seed=7,
)
assert sample.total_events == total_events
assert (sample.source != sample.target).all()
```

The total doubles exactly. Each fitted strength doubles **in expectation**.
See the [multinomial law](../science/ensembles.md#canonical) for the variance.

Use a converged Poisson strength fit with positive mass on allowed pairs
whenever you request a positive total. A zero-mass fit with a positive
total raises a `ValueError` (the sampler never returns an empty table
for a positive request); a zero total with valid inputs returns a typed
empty table. `total_events` must be a nonnegative integer within the
u64 range — exactly integral floats are accepted, booleans and
fractions are rejected.

## Microcanonical

Pass the constraints directly. No prior call to `fit_model` is needed.

```python
sample = sample_model(
    ensemble=Ensemble.MICROCANONICAL,
    family=ModelFamily.ME,
    constraint=Constraint.STRENGTH,
    strength_out=strength_out.astype("uint64"),
    strength_in=strength_in.astype("uint64"),
    self_loops=False,
)
```

See [Microcanonical sampling](microcanonical.md) for the per-route
arguments and exactness.

## Shared entry point

All three verbs route through `route_model(verb, ensemble=..., family=...,
constraint=..., **kwargs)`. The dedicated functions `fit_model`,
`sample_model`, `sample_model_detailed`, and `filter_model` are the
documented public endpoints.

## Filtering

Filtering compares observed edges against the fitted null: see
[Filter node pairs](filter-network.md).
