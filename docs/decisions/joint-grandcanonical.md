# Grand-canonical fitting with Newton-CG

**TL;DR** Each family supplies its moments. The constraints determine how to
accumulate them. A single damped Newton method fits the remaining parameters
after exact reductions. Always check `fit.converged` before sampling.

## From moments to a linear operator

On a free ordered pair let \(t\) be its count and \(a=1[t>0]\).
Define \(q=x_i y_j\exp(-\gamma d_{ij})\) and
\(Z=1+v(A(q)-1)\). Here \(v\) is one, a global occupation multiplier
or a product of two endpoint multipliers. With \(M\) layers the three
base partition functions are

| Family | \(A(q)\) | Mean at \(v=1\) | Variance at \(v=1\) |
| --- | --- | --- | --- |
| ME | \(e^q\) | \(q\) | \(q\) |
| B | \((1+q)^M\) | \(Mq/(1+q)\) | \(Mq/(1+q)^2\) |
| W | \((1-q)^{-M}\) | \(Mq/(1-q)\) | \(Mq/(1-q)^2\) |

Let \(B_{ij}\) map \((t,a)\) to the requested statistics. In natural
coordinates, including \(-\gamma\) for cost, minimize the convex dual

\[
 F=\sum_{ij}\log Z_{ij}-\theta^\top C^*,\qquad
 g=\mathbb E[C]-C^*,\qquad
 Hu=\sum_{ij} B_{ij}K_{ij}(B_{ij}^\top u).
\]

The local covariance is

\[
 K_{ij}=\begin{pmatrix}
 \mathrm{Var}(t)&\mu(1-p)\\
 \mu(1-p)&p(1-p)
 \end{pmatrix},
 \quad \mu=\mathbb E[t],\quad p=\mathbb E[a].
\]

The mixed term follows from \(ta=t\). For strength and cost each pair
contributes a variance times \(u_i+u_{N+j}+d_{ij}u_{2N}\) to both
margins and that same quantity times distance to the cost coordinate.
All three families fit both signs of gamma in the same Newton step.
The previous nested cost search repeated a full fit at each trial gamma.

## Exact reductions

- Deduct frozen observations from each target and exclude those pairs.
  Respect forbidden loops throughout evaluation, products and step limits.
- Full ME strength with loops uses \(s_i^{out}s_j^{in}/T\) directly.
- Bernoulli degrees are B with one layer. Peel deterministic margins and
  forced leaves first. See [binomial boundaries](binomial-boundaries.md).
- On a face with \(s_i=k_i\) or \(s_i=Mk_i\) for B, each occupied
  pair has a prescribed count \(r\). Only \(r\log x_i+\log z_i\) is
  identifiable. Hold the strength coordinate fixed and retain the support
  coordinate. Check both residuals in the original coordinates.
- With global events and either edges or degrees, solve the occupancy
  problem separately. For edges use \(p=E/N_{pairs}\). For degrees fit
  Bernoulli margins. The conditional count has dual
  \(\log(A(q)-1)-(T/E)\log q\). Newton divides the conditional mean
  residual by the conditional variance in log coordinates. Unit positive
  counts, maximal B counts and the geometric rate use exact formulas.

## Numerical safeguards

1. Stream pairs through the Hessian operator. Precondition by the diagonal,
   using local strength and degree covariance blocks when available.
   Use diagonal scaling if a block has a nearly singular Schur complement.
2. Check raw directional curvature before applying the diagonal ridge.
   Stop on significant negative curvature or nonfinite arithmetic. Truncate
   flat Krylov directions after useful steps. The ridge only modifies the
   linear solve. Adjust it using observed versus predicted dual reduction.
3. Project the direction off the opposite endpoint shifts in each connected
   free component. Reduced faces transfer their strength shift to occupancy.
   This fixes gauge drift while preserving the original residual tests.
4. For W stay below \(q=1\) on unrestricted pairs. Start at most 99.5%
   of the way to the first pole. Reject invalid trials and backtrack with
   Armijo. Near roundoff, allow a smaller residual within the objective's
   summation error. Compensated sums help on saturated networks.
5. Check every moment, including after the final permitted step. The usual
   residual is \(\max_i |g_i|/\max(1,|C_i^*|)\). Standalone binomial
   and Bernoulli margins keep their absolute tolerance. The conditional
   rate targets relative error 1e-14 and verifies the returned mean at
   1e-10. A small step or an exhausted budget cannot certify a fit.

## Cost and extension points

For N nodes and K exclusions, the mask and solver require O(N+K) space.
A streamed product costs O(N²) in general. ME strength without cost
computes row and column sums by subtraction in O(N+K). A damped step
can require up to 80 PCG products and 48 trials. Timings depend on the
spectrum of the free support and proximity to a boundary.

For a new statistic, specify its free-pair contribution, parameter domain,
boundary reductions and independent moment reconstruction. Implement the
Rust `Dual` evaluation, Hessian product and any finite step limit. Check
directional derivatives, symmetry and curvature on masked and unmasked
witnesses. Verify sampled moments using a dense geographic network.

The Rust modules `b_lbfgs`, `me_lbfgs` and `w_lbfgs` and the unused
`balance_weighted_factors` entry point were retired. Use the family entry
points in `fitting` and the W routines in `w_newton`. Python callers
continue to use `fit_model`.

See [fit diagnostics](../guide/grandcanonical.md#if-the-fit-fails) and
[benchmark protocol](../performance/benchmarks.md).
