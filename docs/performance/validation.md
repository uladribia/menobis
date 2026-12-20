---
description: How MENoBiS validates samplers and fits — mathematical, constraint, scalability, and statistical validation, and what validation does not prove.
---

# Validation

## TL;DR

Check three claims independently. Does every draw meet its hard
constraints? Does the transition used to record observations preserve
the target law? Can a run explore that law well enough to estimate the
statistic of interest?

## Mathematical validation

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

## Constraint validation

- Check the total of every canonical sample. Compare mean margins with the
  [rescaled expectations](../science/ensembles.md#canonical).
- Check every hard microcanonical constraint in every draw. For the hybrid
  route compare mean cost with the target and report its uncertainty.
- Check grand-canonical expectations against the input constraints within
  the documented tolerances.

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
