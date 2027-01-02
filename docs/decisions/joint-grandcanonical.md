# Joint grand-canonical fitting

**TL;DR** Fit strength and support together with damped Newton-CG for
ME, B and W. Check each original moment separately. For W strength
with fixed pairs, use safeguarded updates on the free margins.

## Motivation

Alternating W updates struggled with strongly coupled weight and support
constraints. ME and B used the largest target as a global tolerance scale.
This allowed large relative errors at smaller nodes. Finite multipliers
alone cannot establish convergence in saturated fits.

## Method

Write \(q=x_i y_j\) and \(v=z_i w_j\) or \(v=\lambda\).
The pair partition function is \(Z=1+v(A(q)-1)\). For ME, B and W,
\(A\) is respectively \(e^q\), \((1+q)^M\) and \((1-q)^{-M}\).
The derivatives of \(\log Z\) in log parameters are the expected count
and probability of occupancy. The mixed Hessian entry is
\(E[T](1-P(T>0))\). Compute log odds using
\(\log v + \log A + \log(1-1/A)\) and stable elementary functions.

Stream allowed pairs for each Hessian-vector product. Each pass takes
quadratic time and linear working space beyond the mask. One Newton step
may take up to 80 CG products and multiple trial passes. A small ridge on
the Newton system handles redundant totals. The dual remains unpenalized.
Use compensated summation for the dual so rounding from many small
contributions does not hide a decrease during backtracking.

### Strength and degree

For a residual margin where each occupied pair must have weight \(r\),
\(T=rI\) with \(I=1[T>0]\). Its contribution depends only on
\(r\log x+\log z\) for a source, or \(r\log y+\log w\) for a destination.
Hold the strength coordinate fixed and solve for the support coordinate.
Omit both coordinates when the residual strength and degree vanish.
The reduced product inserts zeros at removed coordinates, applies the
original Hessian and selects the retained components. The final check still
covers every strength and degree.

Collect a block per unrestricted source and destination during evaluation.
The diagonal contains the sums of the count and occupancy variances,
plus the ridge. The off-diagonal is the sum of the mixed Hessian entries.
Solve the 2 by 2 systems by elimination. Keep diagonal scaling when the
Schur complement is nonfinite or at most \(10^{-10}\) times the occupancy
diagonal. The global edge count in strength-edges retains scalar scaling.

### Direct Newton steps for ME and B

For both full and masked fits, initialize the support odds from
\(d=E/N_{\mathrm{free}}\), where \(E=\sum_i k_i^{\mathrm{out}}\) if
degrees are supplied. Work with the remaining targets after removing
fixed pairs. Set \(q=1\) for ME or \(1/M\) for B and split the log odds
\(\log(d/(1-d))\) equally between endpoints for degree constraints.
The edge constraint uses one global multiplier. This matches the compact
solver's starting point. Exact boundary reductions remain in effect.

With a 10,000-iteration budget the previous default could spend 9,970
steps on L-BFGS before Newton. The explicitly named Rust L-BFGS functions
remain available. The default routes now give Newton the whole budget.

### Masked W strength

With fixed pairs removed, update one axis at a time using
\(\mu_{ij}=Muv/(1-uv)\) and \(\partial_u\mu_{ij}=Mv/(1-uv)^2\).
Limit increases to half the distance to the nearest free pole, excluding
frozen cells and forbidden loops. Use one scratch vector to zero the
excluded factors for a row or column. Test both strength residuals on the
same multipliers after each sweep, including the final allowed sweep.
A small change in the multipliers can still cause a large error in a hub
near \(uv=1\). Each residual must satisfy
\(|r_i|\leq \mathrm{tol}\max(1,s_i^{\mathrm{free}})\).

## Evidence and limits

Run `pytest --run-heavy tests/test_joint_pcg.py tests/test_solver_certificates.py tests/test_fitting_saturation.py`.
The PA grid covers 128 joint fits with 10, 25, 50 and 100 nodes.
Each fit must converge within 500 outer iterations and recover every
original target within 1e-7 times the larger of one and the target.
Tests reconstruct the moments independently of the Rust optimizer.

At N=1000, the phase 5 rerun used the same 18 PA geographic networks as
the baseline at `be9d3c3`. Seeds 10000, 11 and 23 each cover three regimes
with and without self-loops. Success requires convergence and independent
moment verification at 1e-7 within 30 seconds of single-core fit CPU time.

| Cases | Baseline | Direct Newton and masked W updates |
| --- | ---: | ---: |
| Full ME/B, strength and edges or degree | 34/72 | 72/72 |
| W strength, M=1 or 4, 5% or 20% of observed pairs fixed | 52/72 | 72/72 |

The 22 joint boundary cases already took the compact route. Timings
depend on the machine. The rerun excludes strength-cost fits.

On the 10–25 node subset, 4 of 64 fits at commit `34c9110` met both
criteria. The revised solvers met them on all 64 and on all 64 larger
cases. The data are synthetic. Large real networks, extreme boundaries
and arbitrary fixed-pair masks can still be difficult. A small moment
residual does not imply unique multipliers.
