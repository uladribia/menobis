# Grand-canonical fitting at 1,000 nodes

**TL;DR** All 1,008 synthetic fits met the 30 CPU-second budget and the
independent moment check. The previous measurements met both requirements in
830 cases. All 178 recovered cases involve strength and cost.

[Per-fit data (CSV)](grandcanonical-n1000.csv) ·
[Newton method](../decisions/joint-grandcanonical.md)

## Coverage and CPU time

Each count requires solver convergence and a maximum independently
reconstructed moment error of at most 1e-7. Divide each absolute error by
the greater of one and the magnitude of that target. Measure CPU time in
seconds for the fit alone. P95 uses the nearest rank. The four cost detail
rows partition the strength-cost row and contribute only once to the total.

| Constraint | Previous | Newton | Median | P95 | Max | Worst scaled error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| strength | 216/216 | 216/216 | 0.425 | 1.023 | 1.469 | 8.36e-08 |
| strength-edges | 216/216 | 216/216 | 5.282 | 8.987 | 10.307 | 8.25e-08 |
| strength-degree | 216/216 | 216/216 | 5.798 | 7.932 | 10.161 | 9.75e-08 |
| degree-events | 72/72 | 72/72 | 0.238 | 0.395 | 0.404 | 5.14e-10 |
| edges-events | 72/72 | 72/72 | 0.001 | 0.006 | 0.009 | 7.28e-16 |
| strength-cost | 38/216 | 216/216 | 1.260 | 9.713 | 11.523 | 9.39e-08 |
| cost, ME | 31/54 | 54/54 | 0.812 | 1.259 | 1.377 | 9.09e-08 |
| cost, B | 7/54 | 54/54 | 1.024 | 1.507 | 1.527 | 8.53e-08 |
| cost, W(1) | 0/54 | 54/54 | 3.296 | 11.288 | 11.523 | 8.27e-08 |
| cost, W(4) | 0/54 | 54/54 | 2.050 | 7.816 | 9.135 | 9.39e-08 |
| overall | 830/1008 | 1008/1008 | 1.966 | 7.922 | 11.523 | 9.75e-08 |

Peak process RSS was 115.5 MiB, including input and verification.
One observation per case measures coverage at a fixed budget. These times
do not establish a speedup for every input or a bound on real networks.
In particular, a simple row and column scaling loop can have a lower
constant cost on well-conditioned strength-only inputs.

## Matrix

The same 18 directed PA-geographic networks were used for all families.
Each seed (10000, 11, 23) covers both loop policies and three regimes.
At N=1000 the sparse, dense and saturated regimes have mean degrees 3,
200 and 849.15 and respectively 3, 8 and 8 events per occupied pair.
B uses the maximum of 10, the largest observed pair count and four times
the rounded-up ratio of the largest node strength to the number of allowed
destinations per node. W uses 1 and 4 layers.

Each of the four variants has six full fits per network. The four
strength-based constraints also have fits with 5% or 20% of occupied
pairs frozen. The two event-total constraints cover full fits only.
The matrix excludes sampling and filtering. The test suite checks those
operations separately on smaller witnesses.

## Reproduce the inputs and checks

Use a release build, run from the project root and allow one worker
thread per fit. The CLI writes raw fit and verification rows. Apply the
30-second threshold to the CPU time column. The original Linux harness
also interrupted over-budget fits with a profiling timer.

```bash
uv sync --frozen --all-groups
uv run --frozen maturin develop --release -m crates/menobis-python/Cargo.toml
export OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1
for seed in 10000 11 23
do
  for loops in --self-loops --no-self-loops
  do
    uv run --frozen python -m benchmarks fit --nodes 1000 \
      --regime sparse,dense,saturated --families me,b,w --w-layers 1,4 \
      --known-pairs 0,0.05,0.20 --seed "$seed" "$loops" --no-memory \
      --output "grandcanonical-$seed$loops.json"
  done
done
```

## Provenance

Measurements on 2027-01-02 used Linux x86-64, AMD EPYC 9V74, Python
3.12.16 and optimized Rust in a shared environment. Each fit ran on a
single pinned CPU, with up to nine workers per batch. Other batches and
builds ran concurrently, so wall times include contention.

The previous column combines the full baseline at `be9d3c3` and the 144
targeted reruns in [PR #7](https://github.com/uladribia/menobis/pull/7).
The new matrix ran after the gauge and rounding changes on the phase 6
working tree, before exposing the trace to Python and removing unused
solvers. On [the instrumented revision](https://github.com/uladribia/menobis/commit/99645f1504b05cf3441bd33961a8fb494a9fe3d6)
we repeated one case per variant and constraint, selecting the slowest
available case in each group during the run. All 24 reproduced their
iteration counts and scaled errors. The CSV keeps the original measurements.
