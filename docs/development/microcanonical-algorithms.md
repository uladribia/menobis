---
description: How MENoBiS chooses supports, allocates occupations and samples fixed-strength networks.
---

# Microcanonical algorithms

## TL;DR

When constraints involve only the support and total count, sample the
support and allocate positive occupations separately. Fixed strengths
couple rows and columns, so the sampler works on the occupation table.

The hard constraints define the feasible set. The [family weights](../science/event-families.md)
determine the relative probability of feasible tables. Check the
[limitations of each chain](../performance/mcmc-diagnostics.md).

## Fixed support size or degrees

With homogeneous pair weights and a given support of size \(E\), the
conditional law of its positive occupations is

\[
P(t_1,\ldots,t_E\mid A,T)\propto
\mathbf 1\!\left[\sum_{a=1}^E t_a=T\right]
\prod_{a=1}^{E}d_F(t_a),\qquad t_a\ge 1.
\]

Its normalizing constant depends on the support only through \(E\).
Consequently the target support law is uniform among feasible supports.

| Route | Support stage | Occupation stage |
|---|---|---|
| `EDGES_EVENTS` | Choose \(E\) allowed pairs uniformly without replacement (exclusion-aware rank decoding over frozen coordinates). | Shared allocation dispatcher: direct specials (`E=0`, `E=1`, `T=E`, saturated `B`, `W(1)` compositions, `B(2)` doubles) or pair Gibbs with the public sweep settings (defaults 50/10). |
| `DEGREE_EVENTS` | Build a support with the prescribed degrees and propose the hold/cycle/switch mixture (1/20 hold, 1/20 alternating cycle, 18/20 switch). | Shared allocation dispatcher with the sweep settings supplied to the degree sampler. |

Empty supports, a single occupied cell and \(T=E\) have deterministic
occupations when feasible. Otherwise the initializer balances \(T\) across
the occupied cells and shuffles the result. Each Gibbs step picks two
distinct occupied cells uniformly, keeps their sum \(q\) and redraws
the first count \(k\) with mass proportional to \(d_F(k)d_F(q-k)\).

| Family | Distribution before restricting to \(1\le k\le q-1\) |
|---|---|
| ME | Binomial with \(q\) trials and probability \(1/2\) |
| B | Hypergeometric with population \(2M\), \(M\) successes and \(q\) draws |
| W | Beta-binomial with \(q\) trials and parameters \(M,M\) |

For W with one layer the positive split is uniform. Each update draws
from the exact two-cell conditional. The full vector can retain dependence
on its initial state after a finite number of updates.

## Fixed strengths

The constructor allocates blocks of events while matching row and column
totals. It repairs inadmissible cells and capacity violations before the
chain starts. An elementary move subtracts one from \((a,b),(c,d)\)
and adds one to \((a,d),(c,b)\). Invalid proposals hold the current state.

Let \(m\) be the number of occupied cells. The first cell is uniform among
them. The second must differ in both row and column. For first cell
\((a,b)\), the number of choices is
\(v_{ab}=m-k_a^{out}-k_b^{in}+1\). If it vanishes, the chain holds.
Summing the two possible selection orders gives the proposal probability

\[
Q(x,y)=\frac{1}{m}\left(\frac{1}{v_{ab}}+\frac{1}{v_{cd}}\right).
\]

Recompute the reverse probability in \(y\) using the incremented cells.
For target weight \(w(x)=\prod_{ij}d_F(t_{ij})\), accept with probability

\[
\min\left(1,\frac{w(y)Q(y,x)}{w(x)Q(x,y)}\right).
\]

With a cost multiplier, include \(\exp[-\gamma C(x)]\) in \(w(x)\).
The fit estimates \(\gamma\) on the residual problem. The [sweep schedule](../performance/mcmc-diagnostics.md#sweep-length)
requires a separate stationarity check even when each step is reversible.

## Additional hard constraints

- [Fixed strengths and occupied-pair count](microcanonical-fixed-strength-edges.md)
  combines local moves with a capped excursion away from the target edge count.
- [Fixed strengths and degrees](microcanonical-fixed-strength-degree.md)
  constructs an exact initial table and traces the edge-count kernel back
  to the degree constraints.

## Source map

Paths are relative to `crates/menobis-core/src/generation/microcanonical/`.

| Responsibility | Source |
|---|---|
| Route selection | `route.rs` |
| Uniform support and allocation settings | `support/uniform_edges.rs`, `conditional/fixed_et.rs` |
| Conditional allocation | `conditional/fixed_total/chain.rs`, `conditional/fixed_total/pair_conditional.rs` |
| Directed support | `binary/core.rs`, `binary/switch.rs` |
| Proposal and sweep | `occupation_mcmc/move_cycle.rs`, `occupation_mcmc/chain.rs` |
| Bridges, traces and cost fitting | `occupation_mcmc/fixed_edges.rs`, `occupation_mcmc/fixed_degrees.rs`, `occupation_mcmc/cost_fit.rs` |

See [Extending MENoBiS](extending-thesis-cases.md) for the validation and
documentation steps when a route changes.
