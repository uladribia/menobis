# Binomial strength and Bernoulli degree at the boundary

**TL;DR** Pass the whole fit to sampling and filtering. On a boundary,
the residual multipliers alone cannot describe every pair.

## Reduction

For a row or column with k free cells and M layers, an expected total
of zero fixes all remaining cells at zero. A total of kM fixes each at M.
A single remaining cell has known expectation s and layer probability s/M.
Its count remains random when that probability lies strictly between zero and one.

Remove the margin, deduct the known means from its neighbors, and revisit
affected margins until no more can be removed. Respect the diagonal policy
and any masked pairs. Reject contradictions detected during removal.
This local test does not certify general feasibility.

The fit stores the removal step and probability per endpoint in
`boundary`, rows first and columns second. The earlier nonzero step determines
a pair. The empty tuple means the entire fit is interior. The extra space
is linear in the number of nodes. For degree-events the probability describes
presence, and the positive count follows its separate conditional law.

For the free subproblem, update one log multiplier at a time with bracketed
Newton steps. The slope of its expected total is the sum of M p (1-p)
over free pairs. Test the original outgoing and incoming totals before
reporting convergence. A fully determined fit takes zero Newton sweeps.

## Reproduction

Run `pytest --run-heavy tests/test_binomial_boundary.py`. The 144 analytic
cases cover 3 to 100 nodes, one to 100 layers, both diagonal policies,
three density regimes and optional saturated and empty rows. Under the
same limit of 500 sweeps and absolute tolerance of 1e-8, 48 cases at
`7b105a0` and all 144 revised fits met the independent marginal checks
and reported convergence.
