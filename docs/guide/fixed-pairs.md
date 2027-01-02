---
description: Fixing or excluding known node pairs — residual-domain partial constraints via known_source, known_target, known_occnum.
---

# Fixed / known pairs

## TL;DR

Pass `known_source`, `known_target` and `known_occnum` together to
`fit_model` for a partial fit or to `sample_model` for a supported
microcanonical route. Use arrays of equal length with one entry per
distinct ordered pair. Supply the original totals including the fixed cells.

!!! note "Route support (corrected 2026-12)"
    Every frozen coordinate — positive or zero occupation — now leaves the
    free domain in all microcanonical routes: residual collisions are
    rejected rather than deduplicated, merged output is validated against
    the original hard inputs, and the `(E,T)` residual is sampled with
    sparse rank draws instead of a dense Python enumeration. Zero fixed
    occupations are dropped from the returned table automatically.

## What is frozen?

Each triple `(known_source[k], known_target[k], known_occnum[k])` fixes the
occupation of one ordered pair:

- `known_occnum == 0`: the pair is **excluded** from the free domain and
  contributes nothing;
- `known_occnum > 0`: the pair is **frozen with that occupation** and
  contributes to the constrained totals.

## Residual-domain transformation

The remaining (non-frozen) pairs are fitted/sampled as a residual problem.
For known occupation \(r_{ij}\) on frozen pairs \((i,j)\in Q\), the residual
out-strength of node \(i\) is

\[
s_i^{\mathrm{out,res}}
=
s_i^{\mathrm{out}}
-
\sum_{j:(i,j)\in Q}r_{ij}.
\]

Apply the equivalent residual logic to in-strength, degree, edge count,
total occupation, and cost where relevant:

- a positive fixed occupation \(r_{ij}\) contributes \(r_{ij}\) to
  strengths, \(1\) to support counts, \(r_{ij}\) to \(T\), and
  \(r_{ij}d_{ij}\) to cost;
- a zero fixed occupation contributes nothing and removes the pair from the
  admissible domain.

The frozen positive pairs are merged back into the sampled result.

## Fitting example

```python
from menobis.models import Constraint, ModelFamily, fit_model

fit = fit_model(
    family=ModelFamily.ME,
    constraint=Constraint.STRENGTH,
    strength_out=strength_out,
    strength_in=strength_in,
    known_source=known_source,   # int64/uint64 arrays
    known_target=known_target,
    known_occnum=known_occnum,
)
if not fit.converged:
    raise RuntimeError(fit.status)
```

Grand-canonical partial fits support `STRENGTH`, `STRENGTH_COST`,
`STRENGTH_EDGES` and `STRENGTH_DEGREE`. The returned `PartialFitResult`
stores multipliers and fixed exceptions. Read `fit.intensity_block(start, end)`
for positive expected counts on a half-open range of source rows. Its
`probability` column contains expected counts, including frozen positives.
Accessing `fit.source`, `fit.target` or `fit.intensity` expands the entire table.

```python
from menobis.routing import sample_model, filter_model

options = dict(family=ModelFamily.ME, constraint=Constraint.STRENGTH, fit=fit)
edges = sample_model(**options, seed=7)
result = filter_model(edges, **options)
```

Sampling and filtering inherit the mask, layers and loop policy. Explicit
settings must agree with the fit. For residual strength and degree, a margin
with `s = k` only allows unit positive counts. A B margin with `s = M*k`
requires weight M on every occupied pair. Conflicting endpoints force
zero. Local capacity and connected-component checks can detect contradictions
but cannot prove general feasibility.

## Sampling example

The same keyword set drives partial microcanonical sampling:

```python
from menobis.models import Constraint, Ensemble, ModelFamily
from menobis.routing import sample_model

sample = sample_model(
    ensemble=Ensemble.MICROCANONICAL,
    family=ModelFamily.ME,
    constraint=Constraint.STRENGTH,
    strength_out=strength_out,
    strength_in=strength_in,
    known_source=known_source,
    known_target=known_target,
    known_occnum=known_occnum,
)
```

For the strength example, normalize away any explicit zeros before using
`num_edges` or a statistic based on binary support.

```python
from menobis.data import normalize_edges

sample = normalize_edges(sample.source, sample.target, sample.occ_num)
```

Check each positive fixed pair occurs exactly once with its requested
value, and each fixed zero is absent. Dropping zeros cannot repair a
duplicate or an illegally reoccupied pair.

## Feasibility

The residual constraints must remain feasible: after subtracting fixed
contributions, residual strengths/degrees must be non-negative and fit the
reduced admissible domain. The residual occupied-pair count cannot exceed
the number of remaining admissible pairs.
