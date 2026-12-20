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
| `EDGES_EVENTS` | The support is uniform. General occupation allocation uses finite pair Gibbs, even when Python reports `exact_direct`. |
| `DEGREE_EVENTS` | Two-edge switches may leave the support frozen. Avoid [fixed pairs](../guide/fixed-pairs.md) on this route. |
| `STRENGTH` | The default sweep length depends on the state and can change the limiting distribution. |
| `STRENGTH_COST` | The same sweep rule affects cost estimation and sampling. Check the [cost fit](../guide/spatial-costs.md#microcanonical-hybrid-semantics) separately. |
| `STRENGTH_EDGES`, `STRENGTH_DEGREE` | Caps on auxiliary moves can make some feasible tables unreachable. |

## Sweep length

One **step** is a proposal, including rejections and holds. A **sweep**
groups steps. For a step matrix \(P\) and target \(\pi\), stationarity means
\(\pi P=\pi\). Any fixed number of steps preserves that identity.

For fixed strengths the default sweep starts by counting occupied pairs
\(E(x)\) in the current state \(x\). The observed transition is

\[
K(x,y)=P^{L(x)}(x,y),\qquad L(x)=\max\{E(x),2N,1\}.
\]

Because rows of \(K\) can come from different powers of \(P\), the equality
\(\pi K=\pi\) can fail. The same issue applies to the strength-cost chain.
For the outer sweeps of fixed \((s,E)\) and \((s,k)\), the occupied-pair
count is constant.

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

!!! warning "More burn-in cannot remove this bias"
    Treat default fixed-strength frequencies with caution. The Rust
    `McmcConfig.proposals_per_sweep` override allows a fixed count.
    The Python arguments `burn_in_sweeps` and `sweeps_per_sample` control
    the number of sweeps only. A fixed count resolves the sweep-length
    issue. Connectivity and mixing still need separate checks.

## Reachability and periodicity

The **fiber** is the set of all tables satisfying the hard constraints.
Irreducibility means every state in that set is reachable from every other
state. Aperiodicity rules out a forced return schedule. In a finite chain
these two properties together with invariance give convergence to the
target from any starting state.

- **Disconnected supports.** With three nodes, no diagonal and all
  in/out degrees equal to one, there are two directed triangles.
  Every two-edge switch creates a forbidden loop. See
  [Berger and Müller-Hannemann](https://arxiv.org/abs/0912.0685).
- **Period two.** With two nodes, loops allowed and the same unit degrees,
  every switch alternates the diagonal and antidiagonal. Each sweep has
  two switches, so the observed support always returns to its start.
- **Short bridges.** With two nodes, loops allowed, ME, both margins
  \((17,17)\) and \(E=2\), the only tables are the diagonal and
  antidiagonal with entries 17. Crossing requires at least 17 unit moves.
  The [bridge](../development/microcanonical-fixed-strength-edges.md#path-reversal-and-cap)
  stops at 16 and undoes the excursion. The degree trace inherits this
  limitation for unit degrees.

## What Python reports

`sample_model_detailed` returns a single final network, a method and a
classification. Only the hybrid cost route currently includes numerical
MCMC counters in `diagnostics`. Its `accepted` and `proposals` describe
the cost fit. They exclude the subsequent sampling run.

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
