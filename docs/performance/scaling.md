---
description: Practical scaling of MENoBiS — asymptotic complexity, measured wall times with provenance, and the sparsity regimes used by the benchmark presets.
---

# Practical scaling

## TL;DR

Estimate work from the number of nodes \(N\), occupied pairs \(E\),
events \(T\) and the constraints you fix. A sparse output can still require
a scan over all pairs. For MCMC, measure the cost of obtaining a useful
number of [effective samples](mcmc-diagnostics.md#effective-sample-size).

## Asymptotic complexity

| Route or operation | Main cost in the current implementation |
|---|---|
| Grand-canonical sampling over all pairs | \(O(N^2)\) pair visits per draw. |
| Grand-canonical [Newton-CG fitting](../decisions/joint-grandcanonical.md) | Each full pair scan costs \(O(N^2)\). Count evaluations, Hessian-vector products and line-search trials across all steps. See [measurements at 1,000 nodes](grandcanonical-n1000.md). |
| ME strength only | With loops and no exclusions the closed form costs \(O(N)\). With a sparse mask of \(K\) excluded pairs, a Hessian-vector product costs \(O(N+K)\). |
| Canonical ME, strengths | \(O(N+RN)\) work for \(R\) rows with positive sampled totals. Active rows scan the destination weights without per-row scratch allocations (2026-12). |
| Microcanonical \((E,T)\) | Without fixed pairs, support selection uses \(O(E)\) space and sorts the chosen indices. General allocation makes `burn_in + thinning` sweeps of \(E\) pair updates each (public defaults 50/10; direct branches skip the chain). |
| Microcanonical \((E,T)\) with fixed pairs | Rust normalizes once, samples the residual over the excluded domain with sparse rank draws and merges with collision rejection — no \(O(N^2)\) Python enumeration. |
| Microcanonical \((k,T)\) | Sort sources once. On the deterministic pass, scan candidate destinations and sort only the selected prefix. Each sweep attempts one move per working edge (at least one). |
| Microcanonical \(s\) | Sparse state uses \(O(N+E)\) space for a complete domain. The [sweep length](mcmc-diagnostics.md#sweep-length) is \(\max(1,2N,\min(T,A))\), resolved once per chain. |
| Microcanonical \(s\) and cost | Repeated sweeps to estimate mean cost at different multipliers, followed by final sampling. |
| Microcanonical \((s,E)\) | Each sweep makes \(\max(E,2N,1)\) outer proposals by default. Each bridge allows up to 16 auxiliary steps. |
| Microcanonical \((s,k)\) | Each sweep attempts \(\max(E,2N,1)\) returns. Diagnostics compare cells touched in the excursion log. [Constant counts](../guide/microcanonical.md#when-strengths-determine-degrees) reduce to binary support sampling. |
| Node statistics | Single pass over occupied pairs plus node arrays, \(O(N+E)\). |

These are work or storage estimates for the stages named above.
A proposal can be rejected or can leave the state unchanged. See the
[algorithm index](../development/microcanonical-algorithms.md) for details.

## Sparsity regimes

Two separate axes describe a network's sparsity:

**Support sparsity** — how many of the admissible pairs are occupied.
For directed networks,

\[
\bar k = \frac{E}{N},
\qquad
\rho = \frac{E}{L},
\]

where \(L=N(N-1)\) without self loops and \(L=N^2\) with self loops.

**Occupation intensity conditional on support** —

\[
\bar t_+ = \frac{T}{E}.
\]

Do not call a network "dense" merely because \(T/E\) is high: the two axes
are independent.

The benchmark presets use:

| Preset | `average_degree` | `events_per_edge` | Character |
|---|---|---|---|
| sparse | \(3.0\) | \(3.0\) | low support density, low occupation intensity |
| dense | \(N/5\) | \(8.0\) | moderate support density, unsaturated, high occupation intensity |
| saturated | \(0.85\,(N-1)\) | \(8.0\) | support near the no-self-loop bound |

These are the generator parameters used by `benchmarks/cli.py`; when a
legacy label "sparse"/"dense" appears in benchmark tables, these parameters
are what it means.

## Empirical wall times

The following measurements predate the current initialization and trace
implementation. Use the [micro benchmark](../cli/benchmarks.md) to time
the current version.

The [fixed-strength and degree benchmark](../decisions/microcanonical-fixed-sk-performance.md)
measured a single release run per size on Linux. It used ME without
self-loops, average degree 8, \(T/E=8\), seed 7, three burn-in sweeps
and one additional sweep, with \(E\) proposals per sweep.

| Nodes | Occupied pairs | Initialization | Four sweeps | Peak RSS |
|---:|---:|---:|---:|---:|
| 100 | 800 | 0.002 s | 0.18 s | 6 MiB |
| 500 | 4,000 | 0.024 s | 6.19 s | 7 MiB |
| 1,000 | 8,000 | 0.162 s | 79.5 s | 8 MiB |
| 2,000 | 16,000 | 0.546 s | 285.7 s | 10 MiB |
| 5,000 | 40,000 | 3.739 s | 1,911 s | 19 MiB |

At 5,000 nodes, four sweeps took about 32 minutes. The Python defaults
request 50 initial and 10 additional sweeps for this route. The benchmark
measures runtime under a shorter budget. It does not establish how many
sweeps any particular statistic needs.

The historical record omits the CPU model and exact commit. For new
measurements, use the [benchmark metadata](benchmarks.md) and report
initialization time, sampling time, peak memory and movement separately.
