---
description: Fixing or excluding known node pairs — residual-domain partial constraints via known_source, known_target, known_occnum.
---

# Fixed / known pairs

## TL;DR

Pass `known_source`, `known_target` and `known_occnum` together to
`fit_model` for a partial fit or to `sample_model` for a supported
microcanonical route. Use arrays of equal length with one entry per
distinct ordered pair. Supply the original totals including the fixed cells.

!!! warning "Route-specific limitations"
    Avoid `DEGREE_EVENTS` with known pairs. The Python path subtracts their
    contributions but currently omits the exclusions when calling Rust.
    A forbidden pair can reappear and a fixed positive pair can be duplicated.

    `STRENGTH` and `STRENGTH_COST` can include explicit zero rows in the
    returned table. Remove those rows before counting occupied pairs.
    `EDGES_EVENTS` with known pairs enumerates the remaining domain in
    Python. Check the [memory cost](../performance/scaling.md) for large networks.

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

The result is a `PartialFitResult`; the free-pair multipliers are fitted on
the residual problem. Fixed pairs whose occupation exceeds the requested
totals raise a validation error.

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
