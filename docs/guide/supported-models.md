---
description: Find the available fit, sample and filter operations for each family, ensemble and constraint.
---

# Supported models

## TL;DR

Read **Fit**, **Sample** and **Filter** separately. If you need a fixed
total with fitted relative rates, use canonical ME with `STRENGTH`.
If the margins themselves must be exact, use a microcanonical route.

The capability registry is authoritative for registered routes. The matrix
also accounts for restrictions in the public router. It describes full
problems. Check [fixed pairs](fixed-pairs.md) before freezing any cells.

--8<-- "_generated/capabilities.md"

## Reading the table

- **Fit** means `fit_model` accepts the selectors. Canonical ME reuses the
  grand-canonical fit. Only `STRENGTH` also has a canonical sampler.
  For `DEGREE_EVENTS` and `EDGES_EVENTS`, the router rejects canonical fitting
  even though the registry lists those fits.
- **Sample** means `sample_model` accepts the selectors for feasible inputs.
  Microcanonical calls take constraints directly. The hybrid cost route
  estimates its cost multiplier internally.
- **Filter** indicates a grand-canonical test against a pair distribution.
- A dash means the operation is unavailable for that combination.

## Runtime labels

`sample_model_detailed` returns a method label in `diagnostics.exactness`.
Read it alongside the algorithm and the [sampling limitations](../performance/mcmc-diagnostics.md).

| Label | Interpretation |
|---|---|
| `exact_independent` | Grand-canonical occupations are independent given the fitted parameters. |
| `exact_direct` | Direct draws on every stage: canonical ME (direct multinomial) and microcanonical `EDGES_EVENTS` when the allocation dispatcher takes a direct branch. |
| `exact_stationary_mcmc` | An invariant kernel with remaining finite-run error: general Gibbs allocations and all other microcanonical MCMC routes. The label does **not** guarantee a direct equilibrium draw. |
| `exact_stationary_mcmc` | The route uses MCMC. The label alone cannot establish invariance at sweep boundaries, connectivity or adequate mixing. |

## Microcanonical arguments

Use the [worked examples](microcanonical.md) for all six constraints.
For B and W, specify `layers=M` explicitly when the layer count differs
from the Python default of 1.

--8<-- "_generated/microcanonical-routes.md"

Regenerate both tables with `uv run python scripts/docs/generate_capabilities.py`.
The documentation workflow checks them with `--check`.
