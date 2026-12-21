---
description: Decision record for the 2026-12 sampling correctness pass — fixed sweeps, allocation dispatcher, honest exactness labels.
---

# Fixed sweep schedules and the allocation dispatcher

## TL;DR

Three performance-sensitive changes landed together in 2026-12: fixed-length
observation schedules, one shared occupation-allocation dispatcher with
method tags, and exactness labels that follow the actual allocation.
Each trades a small, bounded cost for a mathematical guarantee.

## Fixed sweep length (strengths)

Every sweep of the fixed-strength (and strength-cost) chain now applies the
same power `L = max(1, 2N, min(T, A))` of the elementary kernel, resolved
once per chain. Cost: for large `T >> E`, sweeps attempt up to `T`
proposals where the old schedule attempted `E`. This is the price of an
unbiased observation schedule (`pi K = pi`); step throughput is unchanged.

## Allocation dispatcher

The factorized samplers share one dispatcher: exact `W(1)` compositions
(rank gaps), exact `B(2)` double placement, saturated `B`, `(0,0)`, `E=1`
and `T=E` are direct; everything else runs the pair Gibbs chain.
Cost: direct branches skip the chain entirely (cheaper); the Gibbs path
keeps the public defaults 50/10 instead of the hidden 20+5.

## One generator per composite route

Support draws and occupation allocation consume a single `StdRng`.
Cost: the route-level seed no longer restarts per stage, so historical
seeded draws change wherever the schedule changed. Reproducibility is
preserved (same seed ⇒ same network) but draws are not comparable across
revisions.

## Honest exactness labels

`exact_direct` requires direct support **and** direct allocation;
the general Gibbs fallback reports `exact_stationary_mcmc`, which describes
an invariant kernel with remaining finite-run error, never a guaranteed
equilibrium draw. Cost: none at runtime — labels only.

## Alternatives rejected

- Raising the bridge cap or the sweep count to hide bias — rejected:
  bias must be fixed at the kernel level.
- Dense candidate lists for `(E,T)` with frozen pairs — rejected:
  `O(N²)` memory; the exclusion-aware rank decoding is `O(E + F log F)`.
