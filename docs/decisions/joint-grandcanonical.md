# Joint grand-canonical fitting

**TL;DR** Fit W strength and support together with damped Newton-CG.
For ME and B, start with L-BFGS and use the remaining budget for the
same Newton refinement. Check each original moment separately.

## Motivation

Alternating W updates struggled with strongly coupled weight and support
constraints. ME and B used the largest target as a global tolerance scale.
This allowed large relative errors at smaller nodes. Degree regularization
now affects initialization only. Finite multipliers alone cannot establish
convergence in saturated fits.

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

### Warm start

For ME and B, reserve up to 30 steps or half the iteration budget,
whichever is smaller. On networks up to 128 nodes, switch after at most
32 L-BFGS steps. This crossover is a heuristic. In a release build with
two Rayon threads, the earlier switch reduced median fitting times on
the 10–25 node PA grid from about 19 to 3 ms for ME and 16 to 4 ms
for B compared with reserving only the last 30 steps. Timings are
indicative and depend on hardware and thread scheduling.

## Evidence and limits

Run `pytest --run-heavy tests/test_solver_certificates.py tests/test_fitting_saturation.py`.
The PA grid covers 128 joint fits with 10, 25, 50 and 100 nodes.
Each fit must converge within 500 outer iterations and recover every
original target within 1e-7 times the larger of one and the target.
Tests reconstruct the moments independently of the Rust optimizer.

On the 10–25 node subset, 4 of 64 fits at commit `34c9110` met both
criteria. The revised solvers met them on all 64 and on all 64 larger
cases. The data are synthetic. Large real networks, extreme boundaries
and arbitrary fixed-pair masks can still be difficult. A small moment
residual does not imply unique multipliers.
