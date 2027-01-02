---
description: Assess microcanonical output by checking constraints, stationarity at sweep boundaries, connectivity and Monte Carlo uncertainty.
---

# MCMC diagnostics

## TL;DR

A network with the right margins passes a **constraint check**. To estimate
a probability from many such networks, you also need a sampler that preserves
the target law, can reach the relevant states and has run long enough.
The current implementations have several known limits.

## Check the route first

| Route | What to check before interpreting frequencies |
|---|---|
| `EDGES_EVENTS` | The support is uniform. The exactness label now follows the allocation method: `exact_direct` only for direct allocations, `exact_stationary_mcmc` for the finite Gibbs fallback. |
| `DEGREE_EVENTS` | Two-edge switches alone may leave a support frozen. Alternating cycles can reverse a directed triangle. Holds break the periodicity of pure switches. |
| `STRENGTH` | Fixed (corrected) in 2026-12: every sweep applies the same power of the elementary kernel. |
| `STRENGTH_COST` | The same fixed sweep applies to cost estimation and sampling. Check the [cost fit](../guide/spatial-costs.md#microcanonical-hybrid-semantics) separately. |
| `STRENGTH_EDGES`, `STRENGTH_DEGREE` | Caps on auxiliary moves can make some feasible tables unreachable. |

## Sweep length

One **step** is a proposal, including rejections and holds. A **sweep**
groups steps. For a step matrix \(P\) and target \(\pi\), stationarity means
\(\pi P=\pi\). Any fixed number of steps preserves that identity.

For fixed strengths the sweep length is now **fixed once per chain**:
every sweep applies the same power of the elementary kernel
\(L=\max\{1,2N,\min(T,A)\}\) (or the explicit `proposals_per_sweep`
override), so \(\pi K=\pi\) holds exactly. The historical variable-length
schedule below is retained as a clearly marked regression witness.

!!! warning "Historical (pre-2026-12, revision ≤ 34c9110)"
    The old default sweep started by counting occupied pairs \(E(x)\) in
    the current state \(x\), giving
    \(K(x,y)=P^{L(x)}(x,y)\) with \(L(x)=\max\{E(x),2N,1\}\). Because
    rows of \(K\) came from different powers of \(P\), \(\pi K=\pi\)
    could fail; burn-in could not fix it.

**Small example.** Take B with two layers, four nodes, no diagonal, and
in- and out-strengths all equal to three. There are 69 feasible tables.
Consider the event that all 12 allowed pairs are occupied. Its target
probability is \(32/75\). Starting at the target, one variable-length sweep
already changes that probability from **42.67% to 41.32%**. The stationary
probability of the sweep chain is **37.80%**.

To reproduce the calculation, enumerate tables with entries in \(\{0,1,2\}\)
and weight each by \(\prod_{ij}\binom{2}{t_{ij}}\). Construct \(P\) with the
[occupied-cell proposal](../development/microcanonical-algorithms.md#fixed-strengths).
Form \(K\) row by row as above and solve \(\nu K=\nu\) with \(\sum_x\nu_x=1\).
Here \(K^2\) is strictly positive, so the limiting law is unique.

!!! note "Resolved"
    The fixed schedule resolves the sweep-length bias. Connectivity and
    mixing still need separate checks; the Python `burn_in_sweeps` and
    `sweeps_per_sample` arguments control the number of sweeps only.

## Reachability and periodicity

The **fiber** is the set of all tables satisfying the hard constraints.
Irreducibility means every state in that set is reachable from every other
state. Aperiodicity rules out a forced return schedule. In a finite chain
these two properties together with invariance give convergence to the
target from any starting state.

- **Switches alone.** With three nodes, no diagonal and all
  in/out degrees equal to one, there are two directed triangles.
  Every two-edge switch creates a forbidden loop. See
  [Berger and Müller-Hannemann](https://arxiv.org/abs/0912.0685).
- **Period two.** With two nodes, loops allowed and the same unit degrees,
  every switch alternates the diagonal and antidiagonal. A pure switch sweep has
  two switches, so the observed support always returns to its start.
- **Short bridges.** With two nodes, loops allowed, ME, both margins
  \((17,17)\) and \(E=2\), the only tables are the diagonal and
  antidiagonal with entries 17. Crossing requires at least 17 unit moves.
  The [bridge](../development/microcanonical-fixed-strength-edges.md#path-reversal-and-cap)
  stops at 16 and undoes the excursion. The degree trace inherits this
  limitation for unit degrees.

## What Python reports

Inspect `sample_model_detailed(...).diagnostics.stages`. A single
degree-events call can run both a support chain and an allocation chain.
Each stage includes burn-in and thinning. Times are in seconds.

| Kernel | One proposal | What `accepted` counts |
|---|---|---|
| `binary_support` | Hold, switch or alternating cycle | Changes of support |
| `pair_gibbs` | Redraw the split of a pair of counts | Gibbs draws, including unchanged splits |
| `strength` | Rectangle | Accepted Metropolis moves |
| `edge_bridge` | Local move or bridge | Local accepts and successful bridge returns |
| `degree_trace` | First-return attempt | Returns to a different table |

The totals add work across stages. For movement, inspect `support_changes`
where available and `timeouts` for capped excursions. A timeout restores
the starting table. A missing count means it was not measured. Direct
allocations skip Gibbs. For hybrid cost the top-level `accepted` and
`proposals` cover the gamma fit only, excluding subsequent sampling.

1. Recompute the hard constraints and check the allowed pairs.
2. Repeat the call with different seeds and, where supported, larger
   sweep budgets. Compare the statistic you intend to report. Agreement
   across starts cannot rule out a shared bias or trapped component.
3. For small problems, compare frequencies with [enumerated target
   weights](validation.md). Report the family, constraints, diagonal
   policy, seeds, sweep settings and any fixed pairs.

## Effective sample size

For a stationary **trajectory** of \(R\) observations of a statistic \(g\),
let \(\rho_g(h)\) be its autocorrelation at lag \(h\). Estimate

\[
R_{\mathrm{eff},g}\approx
\frac{R}{1+2\sum_{h\ge 1}\rho_g(h)}.
\]

Use a stable truncation of the autocorrelation sum or batch means.
Each statistic has its own effective sample size. For tail probabilities,
use the indicator of the tail event. Repeated calls to `sample_model`
start new chains, so their order cannot recover a within-chain trajectory.
Instrument a persistent chain to estimate its autocorrelation, movement
rate and changes in occupied pairs. See [ensemble statistics](../guide/ensemble-statistics.md).
