---
description: How MENoBiS validates samplers and fits — mathematical, constraint, scalability, and statistical validation, and what validation does not prove.
---

# Validation

## TL;DR

For a hard constraint check each realization. For a constraint imposed
in expectation check the fitted mean, then estimate the same quantity
from the samples. These are two different tests.

## Constraint validation

| Ensemble | Check on the fit | Check on the sample |
|---|---|---|
| Grand canonical | Reconstruct the constrained moments from the pair laws. | Compare sample means with fitted moments, allowing for sampling error. |
| Canonical ME | Rescale fitted strengths by \(T^\star/\Lambda\) as in the [multinomial law](../science/ensembles.md#canonical). | Check \(T^\star\) in each draw and the rescaled strengths on average. |
| Microcanonical | Check feasibility on the free pairs. | Check every hard constraint in each draw. For [hybrid cost](../guide/spatial-costs.md#microcanonical-hybrid-semantics), check strengths exactly and report uncertainty on the mean cost. |

In every case respect the diagonal policy and check any frozen entries
individually. Add their contributions back when comparing with the original
targets.

Take the first node in the [three-node example](../guide/grandcanonical.md#check-the-fit).
Its expected out-strength is 4. With \(R\) independent draws the standard
error of the sample mean is \(\sqrt{4/R}\). At \(R=100\), a sample mean
of 4.2 is one standard error from the target. An **analytical** mean of
4.2 would give a relative error of 5% and fail the fit.

The [1,000-node benchmark](grandcanonical-n1000.md) checks reconstructed
moments independently at \(10^{-7}\). This threshold applies to the
benchmark. The [solver tolerances](../guide/grandcanonical.md#check-the-fit)
apply during fitting.

## Mathematical validation

For a Markov chain we also need to know whether the transition preserves
the target law and whether the chain explores the feasible set.
On small instances, enumerate the feasible tables and normalize their
[family weights](../science/ensembles.md#microcanonical). Compare the
transition matrix with that reference distribution.

| Check | What to verify |
|---|---|
| Stochastic matrix | Probabilities are non-negative and each row sums to one, including holds. |
| Detailed balance for reversible kernels | \(\pi_xP_{xy}=\pi_yP_{yx}\) for each pair of states. |
| Invariance at observation times | Test \(\pi K=\pi\) for the actual sweep or trace matrix \(K\), including the stopping rule. |
| Connectivity | Count communicating classes across **all** feasible states, including unseen states. |
| Periodicity | Check forced cycles at the recording interval. |
| Finite runs | Compare distributions of unconstrained observables against the exact reference from different initial states. |

See the [four-node sweep example](mcmc-diagnostics.md#sweep-length) and
[connectivity counterexamples](mcmc-diagnostics.md#reachability-and-periodicity).
An [exact conditioning identity](../science/ensemble-equivalence.md)
specifies the target even when an implementation has sampling limitations.

## Scalability validation

- benchmark sizes and regimes from the
  [benchmark matrix](benchmarks.md) (N=100/500/1000, sparse/dense,
  with and without self loops);
- memory and wall-time provenance per [Practical scaling](scaling.md).

## Statistical validation

For an inclusive discrete tail under a known null, a valid p-value
satisfies \(P(p\le\alpha)\le\alpha\). Discrete counts can make it
conservative. When the same observations determine fitted parameters
or support selection, repeat those steps inside calibration experiments.
Report false-positive rates and uncertainty for the actual
[filtering procedure](../science/filtering.md).

## What validation does not prove

Exact constraint recovery alone cannot establish the probability of
each feasible table. Detailed balance alone cannot establish that all
states communicate. One successful benchmark cannot establish feasibility
or rapid mixing at other sizes or on other domains. Check the
[route limitations](mcmc-diagnostics.md) before interpreting empirical tails.
