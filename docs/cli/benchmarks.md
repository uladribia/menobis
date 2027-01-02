---
description: Benchmark CLI reference — all commands and flags.
---

# Benchmark CLI

## TL;DR

The `python -m benchmarks` CLI exercises the MENoBiS full pipeline
(PA-geographic generation, fitting, sampling, filtering) across node sizes,
families, regimes, and constraint types. All commands write JSON to a
results file. The `all` command also accepts `--json` for stdout.

## Commands

### `all` — Full E2E pipeline (fit → sample → filter)

```bash
uv run python -m benchmarks all --nodes 100,500,1000 --regime dense
```

The six default constraints are `strength`, `strength-cost`, `strength-edges`,
`strength-degree`, `degree-events`, and `edges-events`. Use `--known-pairs 0`
for full fits. Positive fractions select observed edges to freeze and run the
complete constraint suite.
`--w-layers 1,4` tests geometric and multilayer W. B uses at least the largest
observed count in the generated witness. Each row records the layer count.

Each fit runs in a fresh process. RSS is its high-water mark through each
stage, including input and interpreter. Python heap peaks are per stage.
After fitting, an independent row-wise calculation checks every requested
moment against an error tolerance of `1e-7 * max(1, abs(target))`. The fit
row records `max_scaled_error`, `worst_moment`, `max_q` and absolute errors.
Only converged and certified cases proceed to sampling, observed filtering,
an absent scan with empty input, and optional upper-tail FPR estimation.
The absent scan times a full candidate traversal.

### `fit` — Fitting and verification

```bash
uv run python -m benchmarks fit --nodes 1000 --regime sparse --known-pairs 0,0.05 --w-layers 1,4
```

Check the fit row for `ok` or `boundary`. Inspect `moment_error`, `budget`,
`numerical_failure`, `infeasible` and `error` separately. A failed optimizer
alone cannot establish infeasibility.

#### Compare strength-degree Newton steps

Both `fit` and `all` accept `--pcg`. Each mode runs in a fresh process on
the same witness with the same seed and known pairs. Other constraints
run once regardless of the number of PCG modes.

```bash
uv run python -m benchmarks fit --constraints strength-degree --nodes 1000 \
  --regime sparse --known-pairs 0 --families me,b,w --w-layers 1,4 \
  --pcg full-diagonal,reduced-diagonal,reduced-block --seed 10000 --no-memory
```

| Mode | Newton coordinates | Preconditioner |
| --- | --- | --- |
| `full-diagonal` | All | Diagonal |
| `reduced-diagonal` | Independent coordinates on restricted margins | Diagonal |
| `reduced-block` (default) | Same reduction | Local strength and degree blocks |

Compare certified fit rows only. `joint_variables` and `joint_active` count
coordinates before and after reduction. `joint_evaluations` includes the
initial state and line search trials. `newton_steps`, `rejected_trials`
and `hessian_products` count actual work. `pcg_blocks` and `pcg_fallbacks`
are cumulative across Newton directions. Zero counters can mean a fit
finished via an exact boundary reduction. Fit time covers
the whole solver. The verification stage is timed separately.

### `compare` — Compare fit precision across families

Same flags, reports per-family precision tables.

### `micro` — Microcanonical sampling benchmarks

```bash
uv run python -m benchmarks micro --nodes 500,1000 --families me,b,w \
  --regime sparse --constraints edges-events,degree-events,strength,strength-degree,strength-cost,strength-edges
```

Runs the complete microcanonical constraint suite. Reports wall/CPU time,
memory and recovery of hard constraints. JSON rows include `mcmc_stages`
with [per-kernel measurements](../performance/mcmc-diagnostics.md#what-python-reports).
For strength-cost the check uses convergence of the estimated mean.
The cost of a single realization can fluctuate.

Flags: `--constraints` (comma-separated: edges-events, degree-events,
strength, strength-degree, strength-cost, strength-edges), `--known-pairs`,
`--burn-in-sweeps`, `--sweeps-per-sample`, gamma-fit tuning flags for
strength-cost.

### `matrix` — Microcanonical fixed-strength benchmark matrix

```bash
uv run python -m benchmarks matrix   # 72-cell default
```

Reports per-stage metrics: construction time, repair time, repair steps,
repair restarts, occupied pairs, MCMC proposals/sec, accepted/sec, gamma
fit time, cost ESS, final sampling time, peak memory.

Flags: `--nodes`, `--families`, `--regime`, `--constraints` (strength,
strength-cost), `--no-memory`.

## Output format

All commands write an array of `BenchmarkRow` objects to the output JSON file.
Each row carries dimension fields (N, family, constraint, regime...) plus
stage-specific metrics. See the [Benchmarks](../performance/benchmarks.md)
page for field semantics and the provenance metadata schema.
