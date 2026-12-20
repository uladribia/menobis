---
description: Grand-canonical, canonical and microcanonical ensembles — definitions, semantics and the microcanonical construct-and-sample philosophy.
---

# Ensembles

## TL;DR

An **ensemble** is how the constraints enter the probability law.

- **Grand canonical (GC):** constraints are matched **in expectation**.
- **Canonical:** total occupation \(T\) is fixed **exactly**; the remaining
  fitted structure stays probabilistic.
- **Microcanonical (MC):** the specified hard constraints are fixed
  **exactly**, realization by realization.

```mermaid
flowchart LR
    OBS[Observed constraints] --> GC[Grand canonical]
    OBS --> CAN[Canonical]
    OBS --> MC[Microcanonical]

    GC --> GCT[Constraints matched in expectation]
    CAN --> CANT[Fixed total and fluctuating strengths]
    MC --> MCT[Hard constraints define a fiber]

    MCT --> INIT[Construct one feasible state]
    INIT --> SAMPLE[Sample target measure on / traced onto the fiber]
    SAMPLE --> DIAG[Burn-in, mixing and diagnostics where MCMC is used]
```

The strength+cost microcanonical route is **hybrid**: strengths are exact while cost is controlled in expectation through the cost multiplier.

## Grand canonical

Use the generic sufficient-statistics form

\[
P_{\mathrm{GC}}(t)=\frac{1}{Z(\theta)}
\left[\prod_{ij}d_F(t_{ij})\right]
e^{-\theta\cdot C(t)},
\]

where \(d_F\) is the pair degeneracy of the chosen family and
\(C(t)\) collects the constrained statistics. Implemented GC routes have
independent pair statistics, so sampling factorizes over admissible pairs.

GC constraints fluctuate around their fitted expectations across sampled
networks. That fluctuation is part of the null hypothesis: a GC null asks
whether the observed network is unusual *given that the constrained
quantities average to the observed values*.

## Canonical

For ME with `STRENGTH`, conditioning independent Poisson pair counts on
their sum \(T^\star\) gives a **multinomial** distribution. Let \(A\)
contain the allowed ordered pairs and let \(\lambda_{ij}=x_i y_j\).
For a positive requested total, the fitted mass \(\Lambda\) must be positive.

\[
\Lambda=\sum_{(i,j)\in A}\lambda_{ij},\qquad
p_{ij}=\lambda_{ij}/\Lambda,\qquad
P_{\mathrm{CAN}}(t)=
(T^\star)!\prod_{(i,j)\in A}\frac{p_{ij}^{t_{ij}}}{t_{ij}!}
\quad\text{when }\sum_{(i,j)\in A}t_{ij}=T^\star.
\]

The probability is zero outside that constraint. For distinct allowed
pairs \(a,b\), fixing the total couples their occupations.

\[
\mathbb E[t_a]=T^\star p_a,\qquad
\mathrm{Var}(t_a)=T^\star p_a(1-p_a),\qquad
\mathrm{Cov}(t_a,t_b)=-T^\star p_a p_b.
\]

Every fitted expected strength scales by \(T^\star/\Lambda\).
If the original fitted total is 1,000, requesting 2,000 events changes a
fitted mean of 30 outgoing events to 60. A row with probability strictly between zero and one still fluctuates.

The sampler first draws row totals with probabilities \(x_iY_i/\Lambda\),
where \(Y_i=\sum_{j:(i,j)\in A} y_j\). For each nonempty row it draws
destinations with probabilities \(y_j/Y_i\) on allowed columns.
See the [Python example](../guide/fit-and-sample.md#canonical).

## Microcanonical

For hard constraints \(C(t)=C^\star\),

\[
P_{\mathrm{MC}}(t\mid C^\star)
=
\frac{
\left[\prod_{ij}d_F(t_{ij})\right]
\mathbf 1[C(t)=C^\star]
}{
\Omega_F(C^\star)
},
\]

with

\[
\Omega_F(C^\star)
=
\sum_t
\left[\prod_{ij}d_F(t_{ij})\right]
\mathbf 1[C(t)=C^\star].
\]

The implemented microcanonical routes share a two-stage philosophy:

1. **construct** one feasible state on the constraint fiber;
2. **sample** the target measure on (or traced onto) that fiber.

The formula defines a target distribution. To assess a particular sampler,
check its [transition rules](../development/microcanonical-algorithms.md)
and [limitations](../performance/mcmc-diagnostics.md).

## Hybrid cost route

The microcanonical `STRENGTH_COST` route is hybrid:

- strengths are exact;
- cost is controlled **in expectation** through the cost multiplier
  \(\gamma\) (`f_{ij}=e^{-\gamma d_{ij}}`).

The target on the strength fiber retains the factor
\(\exp[-\gamma C(t)]\). The fit estimates \(\gamma\) from Monte Carlo
measurements. Check the [cost diagnostics](../guide/spatial-costs.md).

## Which combinations exist?

Only a subset of family × ensemble × constraint combinations is
implemented. The authoritative list is the
[generated capability matrix](../guide/supported-models.md), including its
description of how each sampler works.
