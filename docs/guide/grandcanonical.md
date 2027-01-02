---
description: How MENoBiS fits grand-canonical constraints and how to check the resulting moments.
---

# Grand-canonical fitting

## TL;DR

Suppose a node sends 4 trips. We fit the model imposing
\(\sum_j\langle t_{ij}\rangle=4\). How many trips should the node send
in a realization? For ME with strengths alone and no frozen pairs, the sum
of independent Poisson counts is Poisson. Its mean is 4 and its standard
deviation is 2, however accurately we fit the multipliers.

## What do we solve?

Write the grand-canonical weight as \(d_F(t)\exp(\theta^\top C(t))\),
absorbing the minus sign of the [ensemble definition](../science/ensembles.md#grand-canonical)
into \(\theta\). Thus the parameter conjugate to cost is \(-\gamma\).
For a vector of observations \(C^*\) we minimize

\[
F(\theta)=\log Z(\theta)-\theta^\top C^*,\qquad
\nabla F=\langle C\rangle-C^*,\qquad
\nabla^2 F=\operatorname{Cov}(C).
\]

The gradient gives precisely the quantities we want to check. Comparing
multipliers can be misleading. For instance, multiplying all \(x_i\) by
a constant and dividing all \(y_j\) by it leaves \(x_i y_j\) unchanged.

[fit_model](fit-and-sample.md#fit) chooses the method. Coupled equations use Newton-CG.
We first subtract
the contribution of [fixed pairs](fixed-pairs.md) and work on the remaining
pairs. In the table, \(L\) denotes their number.

| Constraints | Calculation |
|---|---|
| \(s\) | For ME with all pairs allowed, \(\langle t_{ij}\rangle=s_i^{out}s_j^{in}/T\) for \(T>0\). Excluding even the diagonal changes the equations. Use Newton-CG for the remaining free margins. |
| \(s,C\) | Fit \(\gamma\) together with the strength multipliers. Either sign is possible. |
| \(s,E\) | Fit one global occupation multiplier together with the strength multipliers. |
| \(s,k\) | Fit the occupation and strength multipliers jointly for all nodes in a single system. |
| \(k,T\) | Fit Bernoulli probabilities to the degrees. For \(E=\sum_i k_i^{out}>0\), the mean count per occupied pair is \(T/E\). |
| \(E,T\) | Each pair is occupied with probability \(E/L\). The same conditional mean \(T/E\) applies for \(E>0\). |

Why do the last two cases separate? Once we condition on \(t_{ij}>0\),
the [occupation multiplier cancels](../science/constraints.md#the-zero-inflated-support-layer).
For \(E>0\) we have one scalar equation left. With geometric weights
(W, \(M=1\)), \(1/(1-q)=T/E\), hence \(q=1-E/T\) in the interior.
Other cases can require a scalar Newton step. For \(T=E\) every occupied
pair carries exactly one event, whatever the family.

## Check the fit

For ME without self-loops, we can check both sets of margins in linear
time. The subtraction of \(y_i\) from \(\sum_j y_j\) removes the diagonal.

```python
import numpy as np
from menobis.models import Constraint, ModelFamily, fit_model

s_out = np.array([4.0, 5.0, 3.0])
s_in = np.array([3.0, 4.0, 5.0])
fit = fit_model(
    family=ModelFamily.ME,
    constraint=Constraint.STRENGTH,
    strength_out=s_out,
    strength_in=s_in,
    self_loops=False,
)
if fit.diagnostics is not None:
    for stage in fit.diagnostics.newton:
        print(stage.termination, stage.steps, stage.residual)
if not fit.converged:
    raise RuntimeError(fit.status)

x, y = fit.x, fit.y
np.testing.assert_allclose(x * (y.sum() - y), s_out, rtol=1e-8, atol=0)
np.testing.assert_allclose(y * (x.sum() - x), s_in, rtol=1e-8, atol=0)
```

The usual stopping criterion is
\(\max_a |\langle C_a\rangle-C_a^*|/\max(1,|C_a^*|)\leq\text{tolerance}\).
The default is \(10^{-8}\). Standalone binomial and Bernoulli margins
use absolute errors. The [conditional rate](../decisions/joint-grandcanonical.md#numerical-safeguards)
has its own tolerance. Each reported residual refers to its stage.
An analytic solution can have an empty trace.

## If the fit fails

Check the [feasibility conditions](../science/constraints.md#feasibility)
on the free pairs first. For example, if \(s_i=k_i\), every occupied
pair at that node must carry a single event. Increasing the number of
iterations cannot move this solution into the interior.

- **Budget**. Increase `max_iterations` and compare the residuals at the
  two budgets. A small change in the multipliers alone tells us little.
- **Domain or LineSearch**. For W, check `min_domain_margin`, the smallest
  \(1-q_{ij}\) over unrestricted pairs at the returned iterate. As it
  approaches zero, the mean diverges. A rejected trial (`rejected_trials`)
  can be followed by a successful shorter step.
- **Stalled, NegativeCurvature or NonFinite**. Check the input scales and
  report the trace with a reproducible example. `min_curvature` measures
  curvature along the directions tried. Redundant constraints can give
  zero curvature. Significant negative curvature is unexpected for a
  covariance matrix. `regularization` applies to the Newton system.

See [Newton-CG](../decisions/joint-grandcanonical.md) for the numerical
details and [Validation](../performance/validation.md) for checks on samples.
