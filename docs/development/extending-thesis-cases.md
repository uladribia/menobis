---
description: How to extend MENoBiS — grand-canonical soft-constraint routes and microcanonical hard-constraint routes.
---

# Extending MENoBiS

## TL;DR

New cases are family kernels plus constraint layers in Rust: grand-canonical
(GC) routes need fitted multipliers; microcanonical (MC) routes need a
constructor, an initialization repair that stays on the constraint fiber,
and a sampling kernel with the correct stationary law. Python validates
inputs, calls Rust, and returns typed numpy/dataclass results.

## Required design rules

| Rule | Consequence |
|---|---|
| One ontology | route by `Ensemble`, `ModelFamily`, `Constraint` |
| Family separation | ME, B, and W solvers must implement their own expectation equations |
| Shared infrastructure | reuse masks, cost providers, residual checks, providers |
| Sparse first | do not introduce dense `N x N` public inputs |
| Partial is not a family | subtract known pairs, then call the matching full solver |
| Rust owns kernels | no heavy graph or solver loops in Python |
| Exactness is a sampler property | for MC, the sampling kernel defines exactness, not the constructor |
| MC construction needs no reversibility | only the sampler must be correct |

## Add a grand-canonical route

GC routes match constraints **in expectation** through fitted multipliers:

1. Write the thesis equation in a Rust code comment.
2. Add or reuse a family kernel for `E[t_ij]` and, if needed,
   `E[Theta(t_ij>0)]` (the zero-inflated support layer).
3. Add a fitting solver with diagnostics and residual checks.
4. Add a `PairDistributionProvider` for sampling and filtering.
5. Add PyO3 bindings in the domain file.
6. Add Python router dispatch in `menobis.routing`.
7. Add tests using the generate → derive constraints → fit → sample → check
   pipeline (expected-value recovery within tolerance).
8. Add docs that map public names back to thesis terminology.

Sampling a fitted GC model is exact independent per-pair drawing; the
fitted expectations are the constraint.

## Add a microcanonical route

Define the target on the feasible set. A constructor may use biased
repair to find a starting state. Validate the entire sampling procedure,
including its observation schedule. See the [algorithm index](microcanonical-algorithms.md)
and [MCMC diagnostics](../performance/mcmc-diagnostics.md).

| Plan | Routes | Sampler |
|---|---|---|
| Factorized | `(E,T)`, `(k,T)` | Uniform support or degree-preserving switches followed by pair Gibbs for general occupations |
| Coupled | `s`, `(s,E)`, `(s,k)` | Occupied-cell moves, capped bridges or first-return traces |
| Hybrid | `s + cost` | Cost-biased chain with a fitted multiplier |

### Steps

1. **Write the target law in a comment.** For the fiber(s) you fix:

   \[
   \pi(t)\propto \left[\prod_{ij}d_F(t_{ij})\right]
   \mathbf 1[C(t)=C^\star],
   \]

   with the same family degeneracies used everywhere else
   ([Event families](../science/event-families.md)).

2. **Classify the plan.** Choose factorized vs coupled vs direct conditional
   and add the dispatch branch in `route.rs`.

3. **Constructor.** Produce one feasible state on the fiber (compressed,
   extras-first, or a direct conditional allocation). Keep `O(N)` or sparse
   memory, never dense `N x N`; validate feasibility before allocating and
   report exhaustion as a structured error, distinct from genuine
   infeasibility ([Feasibility](../science/constraints.md#feasibility)).

4. **Repair.** If the constructor cannot land exactly (e.g. exact-\(E\)),
   add a biased initialization-only repair with bounded retries/restarts.
   Keep the bias out of the stationary kernel and document exhaustion
   semantics.

5. **Sampler.** Provide a kernel with the target as its stationary law:
   occupied-cell 4-cycle chain, local exact-\(E\) kernel + censored bridge,
   capped first-return trace, or fixed-total pair-Gibbs chain. Prove
   reversibility/detailed balance (Metropolis kernels) or the
   conditioning/tracing identity (trace kernels).

6. **Guarantees.** Document hard constraints and the actual allocation
   algorithm. Validate the runtime label against every stage. Check the
   complete sweep for invariance, connectivity and periodicity.

7. **Diagnostics.** Report movement, support changes and effective
   sample size per statistic when available.

8. **Wire and document.** PyO3 binding + type stub, Python router dispatch,
   capability registry entry, CLI if appropriate, one tested user example
   (constraints derived from a witness network), smoke test, and docs.

See [feasibility checks](../science/constraints.md#feasibility) for
necessary bounds. Use witness networks for examples and tests.

## Add a cost provider

Cost providers are Rust traits that return a pair cost on demand. To support a
new metric:

1. Add a provider struct in `menobis-core` that stores only O(N) or sparse state.
2. Implement the pair-cost method for `(source, target)`.
3. Wire it into fitting, generation, and filtering providers.
4. Expose only typed Python inputs; do not expose dense `N x N` matrices.
5. Add tests comparing a small reference case with hand-computed costs.

!!! warning "No dense public costs"
    Pair metrics can be expensive, but public APIs should not require users to
    allocate all pair costs in Python.

## Tests to add

| Test | Purpose |
|---|---|
| formula unit test | check implemented expectation against dense reference |
| feasibility validation | reject impossible constraints early |
| constraint recovery | fitted expectations reproduce inputs (GC) |
| tiny-fiber oracle | MC enumerated target: row sums, detailed balance, \(\pi P=\pi\) |
| transition-matrix oracle | MC trace kernels: exact \(Q/R\) on enumerated tiny fibers |
| exact recovery | MC constraints reproduced realization by realization (E2E) |
| hybrid cost check | strength+cost: strengths exact, expected cost within tolerance |
| family comparison | ME, B, W differ when formulas differ |
| sampling invariant | sampled weights are non-negative integers |
| CLI/API smoke | public route works and errors are useful |

## Contributor documentation policy

Work on a dedicated branch and use a small failing test to guide each change.
Follow the CLI guidelines when changing flags or output. Update the registry,
scientific pages, route documentation and example tests together.
Include the method, hard constraints, diagnostics, limitations and tested
scales. Check that the generated tables agree with public dispatch.

```bash
uv run python scripts/docs/generate_capabilities.py
uv run python scripts/docs/generate_capabilities.py --check
uv run pytest tests/test_public_docs_contract.py tests/test_docs_examples.py
uv run mkdocs build --strict
```
