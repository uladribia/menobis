---
description: Contributor reference — exact microcanonical fixed-strength + fixed-degree (s,k) sampling via extras-first initialization and a capped first-return degree trace.
---

> **Implementation / proof detail.** This page documents the *algorithm and
> proof* of the fixed `(s,k)` microcanonical route. The model definition and
> user-facing behaviour live in
> [Microcanonical sampling](../guide/microcanonical.md); this page is for
> contributors. Historical design/recovery records are linked at the bottom.

# Microcanonical fixed strengths + exact degrees (s, k)

## Target

With \(t_{ij}\) the integer occupation of ordered pair \((i,j)\),

\[
s_i^{\mathrm{out}}=\sum_j t_{ij},
\qquad
s_j^{\mathrm{in}}=\sum_i t_{ij},
\qquad
k_i^{\mathrm{out}}=\#\{j:t_{ij}>0\},
\qquad
k_j^{\mathrm{in}}=\#\{i:t_{ij}>0\}.
\]

The desired law conditions the family base measure \(d_F\) on exact
strengths and exact degrees:

\[
\pi_{(s,k)}(t)\propto \prod_{ij}d_F(t_{ij})
\quad\text{subject to}\quad
s^{\mathrm{out}}, s^{\mathrm{in}}, k^{\mathrm{out}}, k^{\mathrm{in}},
\]

with \(E^{\mathrm{target}}=\sum k^{\mathrm{out}}=\sum k^{\mathrm{in}}\),
\(d_{\mathrm{ME}}=1/t!\), \(d_{\mathrm B}=\binom Mt\),
\(d_{\mathrm W}=\binom{M+t-1}{t}\) — the same degeneracies used elsewhere.

## Stationary kernel: capped first-return degree trace

The sampler uses the identity

\[
\pi_{(s,k)}=\pi_{(s,E)}(\cdot \mid k=k^{\mathrm{target}}),
\]

conditioning the fixed-\((s,E)\) law on the degree fiber. The
**degree-distance** auxiliary target is

\[
\mu_\lambda(x)\propto \pi_{(s,E)}(x)\exp(-\lambda D(x)),
\]

\[
D(x)=\tfrac12\left(\sum_i|k_i^{\mathrm{out}}(x)-k_i^{\mathrm{out},\star}|
+\sum_j|k_j^{\mathrm{in}}(x)-k_j^{\mathrm{in},\star}|\right).
\]

One complete fixed-\((s,E)\) transition \(K_E\) is the proposal; because
\(K_E\) is reversible for \(\pi_{(s,E)}\), the outer degree-potential
acceptance collapses to

\[
\min\left(1,\exp(-\lambda(D(y)-D(x)))\right),
\]

with no internal Hastings or bridge recomputation. The production kernel is
the **capped first-return trace** of this auxiliary chain onto the fiber
\(A_k=\{D=0\}\); timeouts deterministically restore the origin (an exact
self-loop). The tiny \(Q/R\) oracle checks detailed balance and stationarity
on enumerated cases. The trace inherits any [disconnected components](../performance/mcmc-diagnostics.md#reachability-and-periodicity)
of \(K_E\). A cap can also prevent a return along a longer path.

## Initialization

The constructor finds one feasible state with \(D=0\). Its residual
extras are \(r=s^{\mathrm{out}}-k^{\mathrm{out}}\), \(c=s^{\mathrm{in}}-k^{\mathrm{in}}\).

```text
slot-aware compressed extras transport
  row_slots = k_out, col_slots = k_in   (every positive extras
                                         edge costs one slot)
  pressure(mass, slots) = ceil(mass/slots) rows/columns,
  block x = min(row_mass, col_mass, cap) per coordinate,
  coordinate never reused;
  deterministic attempt 0 + bounded randomized retries
        |
        v
extras support B        (support degrees <= k elementwise)
        |
        v
delta_k = k - degree(B)                  (checked subtraction)
        |
        v
occupation-1 filler support C on domain minus B
        |
        v
t = 1 + y on B,  t = 1 on C  ->  exact (s,k) state, D = 0
```

The transport assigns extras before completing the support so that
strength-heavy rows can share edges with strength-heavy columns.
The constructor scans \(O(N)\) candidates per extras edge. A retry limit
can be exhausted even when a solution exists.

## Validation (N=1000, release)

- **Constructor gate**: realistic ME, balanced, uniform stress grid,
  structural variants (loops, positive/zero fixed pairs), and heterogeneous
  B/W all construct exactly — usually on the first extras attempt, in
  0.06–1.7 s.
- **Mobility gate**: the trace started from the *constructed* state
  (occupation-1 fraction ≈ 0.83) returns a different/support-changed exact
  state in ≈ 61% of top-level attempts at ≈ 1.7 \(K_E\) per effective
  return.
- **E2E**: the one-shot sampler reproduces exact full strengths, degrees,
  and \(E\) for ME/W/B at N=1000.
- **Scale.** Initialization took 0.16 s at N=1000 and 3.7 s at N=5000.
  Reported memory rose from 6 to 19 MiB. See the
  [measurements and limitations](../performance/scaling.md#empirical-wall-times).

## Fixed pairs and the B \(M=1\) invariant

Fixed pairs are residualized once in Rust: positive fixed pairs subtract
from strengths, degrees, and the domain; zero fixed pairs only forbid the
coordinate. After sampling, fixed pairs are merged and the full output
validated. A B family with \(M=1\) (Bernoulli) forces per-pair occupations
in \(\{0,1\}\), so **strength must equal degree per node** — an
ensemble-independent mathematical invariant rejected early in shared target
validation.

## Routing

`Constraint.STRENGTH_DEGREE` with `Ensemble.MICROCANONICAL` routes to this
backend (no fit step). Strengths win routing priority — a strengths+degrees
problem can never silently degrade to fixed-\((k,T)\). Exposed through
`sample_model`/`sample_model_detailed`, the capability registry (ME/B/W),
and the CLI (`strength-degree-mcmc`) / benchmark CLI.

## Design records

See the [constructor](../decisions/microcanonical-fixed-sk-extras-first-init.md),
[trace mobility](../decisions/microcanonical-fixed-sk-trace-mobility.md)
and [timings](../decisions/microcanonical-fixed-sk-performance.md).
