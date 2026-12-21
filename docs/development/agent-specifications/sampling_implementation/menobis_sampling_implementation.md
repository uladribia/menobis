# MENoBiS sampling engines — implementation brief for a coding agent

Repository [uladribia/menobis](https://github.com/uladribia/menobis/tree/34c9110e71720fa2b98cf0f0e20434cc170214f9) · 21 December 2026 · baseline `34c9110e71720fa2b98cf0f0e20434cc170214f9` on `master`, after documentation PR #2.

## 0. Start here

Implement stages 1–8 in order. Complete one numbered task at a time. This file is self-contained. Appendix A is an executable independent reference. The old audit describes the pre-fix behavior. The published warnings in PR #2 are intentional and must stay until their corresponding fixes pass.

| Milestone | Required result | Review separately |
|---|---|---|
| A · 1–3 | Unbiased observation schedule for an invariant step kernel, valid inputs, correct frozen cells and cost units | Correctness |
| B · 4–5 | Reversible support moves, independent stage randomness via one advancing RNG, exact special cases, truthful labels | Changes to draw sequences |
| C · 6–7 | Remove full-table trace comparisons, optimize local ratios and canonical rows | Performance |
| D · 8 | Update actual dispatch, docs, tests and benchmark evidence | Release review |

Use English for code, comments, commits and project docs. Follow `AGENTS.md`, the repository's commit conventions and existing test policy. Do not edit the live website, push, merge, publish packages or rerun deployments. Leave reviewable local commits. If a local helper is unavailable, record the missing helper and respect the repository's commit policy. Never overwrite unrelated changes.

### Setup and evidence

Run from the root on a clean worktree based on current master. Check `git status --short --branch` and `git log -1 --oneline`. If HEAD differs, inspect `git diff 34c9110..HEAD -- crates src tests scripts/docs docs`. For an already-fixed issue add only missing regression coverage. Create `fix/sampling-correctness-and-speed` from the verified base. Never reset a dirty worktree.

```bash
export UV_EXCLUDE_NEWER="$(date -u -d '7 days ago' '+%Y-%m-%dT%H:%M:%SZ')"
uv sync --frozen --all-groups
uv run --frozen maturin develop --release -m crates/menobis-python/Cargo.toml
uv run --frozen python -c 'import menobis._menobis as m; print(m.__file__)'
make test-rust
make test-python
make lint
uv run --frozen python scripts/docs/generate_capabilities.py --check
make docs
```

Record baseline failures separately. Rebuild the extension after every Rust or PyO3 edit before invoking Python. Use the same lockfiles and toolchain throughout. If Rust cannot be built, report native tests as blocked. No stub extensions, silent skips, relaxed tolerances or fabricated timings.

For a small context window, read section 0, the current section and its named files only. After each stage write a short local checkpoint with HEAD, changed files, failing and passing commands, remaining work and next task. Resume from that checkpoint after verifying the working tree. Keep this brief and checkpoint outside generated documentation. Do not execute prior planning documents in parallel with this one.

For each task first reproduce the named defect or measure the baseline. Add the smallest failing test. Run it before and after the edit. Keep a log with task ID, diff, command, status, result and remaining risks. When the failure is a speed issue, replace a timing assertion with a deterministic operation-count or equivalence test. Never change two kernels to explain one failing oracle.

### File map and invariants

All short paths below resolve relative to the following directories.

| Prefix | Directory |
|---|---|
| CORE | `crates/menobis-core/src/` |
| MC | `crates/menobis-core/src/generation/microcanonical/` |
| OCC | `crates/menobis-core/src/generation/microcanonical/occupation_mcmc/` |
| FFI | `crates/menobis-python/src/` |
| PY | `src/menobis/` |
| ORACLE | `crates/menobis-test-oracles/tests/` |

Keep Rust responsible for kernels, residual combinatorics and expensive checks. PyO3 marshals data and translates errors. Python owns user input normalization, orchestration, typed results and CLI. Keep public verbs, defaults unless explicitly specified, sparse storage, and the fast/heavy test split. Do not add a second Python sampler or import test oracles from production.

Use directed ordered pairs. A sparse output contains unique pairs, strictly positive counts and no forbidden loops. Define `E` as occupied pairs, `T` as total events, `s` as row and column sums and `k` as row and column positive counts. The intended hard-constraint law is proportional to the product over allowed cells of

| ME | B with M layers | W with M layers |
|---|---|---|
| `1/t!` | `choose(M,t)` for `0 <= t <= M` | `choose(M+t-1,t)` |

For strength plus cost multiply by `exp(-gamma * cost)` at fixed gamma. Only strengths are hard on that route. A correct target, stationarity, communication between states, aperiodicity and finite-run accuracy are separate claims. Prove or test each claim you make.

## 1. P0 · Eliminate variable-length observation bias

**Files** — OCC `chain.rs`, `cost_fit.rs`, `domain.rs`, MC `mcmc/config.rs`. Read `FixedStrengthChain::new`, `sweep`, `set_target` and all constructors. Keep `occupied_cycle4_step` and its Hastings ratio unchanged in this task.

The old sweep selects a different power of the elementary kernel P for each starting table. Even when pi P = pi, taking row x from P raised to max(E(x), 2N, 1) can bias the observed chain. Burn-in cannot fix this.

1. For the residual problem calculate once, before any sweep, `N = state.node_count`, `T = sum(state.out_strengths)`, `A = domain.admissible_pair_count()`. Use checked totals, checked domain arithmetic and wide intermediates. Exclude frozen cells. Validate type bounds at the fallible problem boundary.
2. Resolve a positive explicit `proposals_per_sweep` unchanged. For `None` use `L = max(1, 2*N, min(T,A))`. This is a conservative fixed upper bound on the former adaptive count, independent of initial state and seed. Preserve any documented zero override semantics. Do not silently reinterpret an explicit zero as the default. Reject it at the configuration boundary if unsupported.
3. Save the resolved count in the existing chain-owned config or a private stored field. Do not recompute the sum or scan the mask per sweep. Every sweep attempts exactly L proposals, counting invalid moves, holds and rejections. Never count only accepted moves. A change of gamma must leave L untouched. Include warm-up, bracket expansion, estimation and final generation.
4. Leave fixed-(s,E), fixed-(s,k), binary support and fixed-total sweeps on their own schedules. Do not introduce the formula globally. If T greatly exceeds typical E, report the extra cost explicitly. Compare old/new step throughput separately from elapsed time per sweep.

**Required tests.** Use the four-node loopless table with all off-diagonal entries one as a mathematical witness. Derive all eight margins from it. Construct a second table by replacing the unit entries at (0,2),(1,3) with zeros and incrementing (0,3),(1,2). Same margins, different E. For each family and both states, assert that the actual production counters increase by 12, and by 7 with override 7. Repeat after changing target. Test a complete-minus domain, an empty residual and a domain with T>A. Confirm counts on the production chain rather than testing only a copied budget formula.

Extend ORACLE `fixed_strength_enumeration.rs` and `fixed_strength_cost_enumeration.rs` or add a sibling test. Enumerate ordered first and second occupied-cell choices, assigning invalid mass to the diagonal. Reuse production proposal/acceptance helpers for one side of the check and independent combinatorial weights for the reference. Compute pi times the observed transition and test every component within `1e-12` absolute error for these small f64 sums. Verify the elementary detailed balance separately. Use the actual resolved count, not a hardcoded 12 in the implementation under test. The negative control reconstructs the old varying row powers and must fail invariance. Add a nonconstant finite cost matrix derived from XY coordinates and a fixed nonzero gamma. Check its tilted law too.

| Family | States | Target P(E=12) | Old one sweep from target | Old stationary | Correct fixed sweep from target |
|---|---:|---:|---:|---:|---:|
| ME | 138 | 0.093689005 | 0.084887794 | 0.077898893 | 0.093689005 |
| B(2) | 69 | 32/75 | 0.413170791 | 0.377986569 | 32/75 |
| W(1) | 138 | 1/138 | 0.006511436 | 0.006365817 | 1/138 |

Rounded columns are for review. Compute reference values at full precision. This is a stationarity test starting at pi, never an assertion that 12 steps mix from any constructor.

## 2. P0 · Enforce canonical sampling and input contracts

**Files** — PY `routing.py`, `models/generation.py`, `models/types.py`, `cli/generate.py`, FFI `generation.rs`, CORE `generation/canonical/mod.rs`, `constraints/validation.rs`. Trace both the public router and direct binding. Search all callers of `sample_strength_multinomial`, including the parallel path.

- Canonical sampling accepts only ME + STRENGTH with a converged `StrengthFit` whose `family == "poisson"`. Read the loop policy from the fit. Preserve existing error types for absent/incorrect fit and unsupported selectors. Reject non-convergence, invalid mass and incompatible family with actionable errors before RNG use. Fix the Rust comment and `strength-multinomial` help. Only total T is fixed.
- Validate one-dimensional equal-length x,y, finite nonnegative rates and integral nonnegative T within u64. For every hard-count API touched, validate before `int`, NumPy unsigned casts or PyO3 extraction. Accept exactly integral floats used by the synthetic helper when safely representable. Reject booleans, fractions, negatives, nonfinite values, out-of-range values and multidimensional inputs. Avoid conversion of integer arrays through f64. Enforce u32 for degrees, valid node indices, and positive layer counts for B/W. Use checked sum/subtraction in Rust and u128 for products such as M times E.
- Define `Y_i = sum(y[j] for j allowed in row i)`, `R_i = x[i] * Y_i`, `Z = sum(R_i)`. For valid inputs and T=0 return a typed empty table. For T>0 require finite Z>0. Surface a typed Rust error and Python ValueError. Never return an empty success for a positive total. Propagate fallibility to all native callers. If a public Rust signature must change, document the migration and isolate it in this commit. No panic or unchecked unwrap on user data.
- Avoid cancellation for forbidden diagonals. Use exclusive prefix and suffix sums to compute Y_i in O(N). Test `x=[1,0], y=[1e20,1]` with loops forbidden. All mass belongs to (0,1). Reject nonfinite arithmetic instead of using a fallback distribution. Preserve the existing valid zero-total contract.

**Tests** — Fix `tests/test_menobis_generation.py::test_multinomial_reproducible`. Store draw a and compare a and b on `source`, `target` and `occ_num`. Test invalid fits by replacing fields of a valid fit. Cover all-zero rates with T=0 and T=1, N=1 without loops, unequal lengths, overflow and only one allowed positive destination. Use the direct binding and high-level API. Run `tests/test_docs_examples.py::test_canonical_total_and_loop_policy`. Add a CLI help assertion. Keep support for the separate custom-probabilities command.

## 3. P0 · Frozen pairs and cost diagnostics

### 3a. Normalize once and merge once

Read PY `routing.py` near the DEGREE_EVENTS branch and `_sample_fixed_et_edges_events`, CORE `constraints/fixed_pairs.rs`, OCC `problem.rs`, `domain.rs`, `chain.rs::merge_fixed_pairs`, FFI `generation.rs` and PY `_menobis.pyi`. Track full versus residual quantities for every call. Reuse existing validation. Do not subtract frozen contributions in both languages.

1. Require the three known arrays together or none. Check lengths, dimensions, indices, distinct ordered pairs, loop policy, integer occupations, B capacities and all subtractions. A known zero on an already forbidden diagonal can be treated as redundant under the existing policy. A positive forbidden loop is invalid.
2. Every frozen coordinate leaves the free domain. Only positive values subtract from E and degrees, once per pair. Subtract their occupations from T and corresponding strengths. Subtract occupation times distance from cost. Validate balanced residual degrees, per-node free slot limits, E<=T, E=0 iff T=0 and B capacity. Empty feasible residuals return only positive fixed entries.
3. Reuse `merge_fixed_pairs` across the affected Rust paths, including the manual merges in sample and benchmark bindings for strengths and cost. Expose a narrow re-export if necessary. Drop zero fixed values only when emitting output. Reject collisions, never sum or deduplicate them to disguise a sampler error. Preserve deterministic order. Verify full output against original hard inputs.

### 3b. Repair the binary support domain and sparse fixed-(E,T) path

- For (k,T) the original Python code builds candidate lists and discards them. The binding sets `admissible_pairs: None`. Delete that unused construction. Pass sparse frozen triples through the binding to Rust. Add a private domain-aware entry point for `sample_fixed_kt_core` and `sample_fixed_degree_support`. Keep existing unmasked wrappers. Existing explicit admissible lists are **allowlists**. Never reinterpret them as exclusions.
- Reuse `PairDomain::CompleteMinus` with every frozen coordinate as an exclusion. Pass the same predicate through `binary/initializer.rs::greedy_directed_initialize_with_admissibility`, `binary/sampler.rs`, `binary/switch.rs` and all new moves. Disable complement representation for restricted domains, including explicit allowlists. Unrestricted dense problems may keep it. Confirm the final state after inversion is on the original domain. A failed greedy attempt is a construction error, not proof of mathematical infeasibility. Never retry by dropping the mask.
- For (E,T) use MC `conditional/fixed_et.rs::sample_fixed_et_core` with its index-to-pair callback. Build sorted unique excluded linear indices under the current loop policy. With loops index (i,j) by i*N+j. Without loops use i*(N-1)+j-indicator(j>i), after checking i!=j. Let L be the complete policy size and F the number of applicable exclusions. Draw E_res distinct uniform ranks from [0,L-F). For each zero-based rank r binary-search the smallest p in [r,r+F] with `p+1 - count(excluded <= p) >= r+1`. Decode via `linear_to_pair`. Use checked counts for N=0,1. No dense list of candidate pairs. Keep explicit-list compatibility for existing callers.
- Test rank mappings exhaustively for N<=3 and all small exclusion sets against an independently filtered ordered list. Include adjacent exclusions, first and last cells. Add a large-N small-E case with a bounded allocation check. Avoid a test that can exhaust RAM on the old path.

**Contract witnesses.** For (k,T) with loops, use the two-cell antidiagonal of ones as witness. Freeze (0,0)=0. Both degrees are (1,1) and T=2. The unique output is that same antidiagonal for every seed. Repeat with a positive frozen cell and an excluded zero, then freeze all positive cells. Test both a unique feasible example and malformed residual totals. Cover ME, B and W, loops on/off and a dense masked example. For strength and cost assert no explicit zeros, correct `num_edges`, no duplicates, and exact original margins. Use feasible dense synthetic networks for end-to-end coverage. Keep the two-node example as a deterministic domain contract.

### 3c. Put expected and observed cost on the same scale

Read OCC `cost_fit.rs::fit_gamma` and `FixedStrengthCostFitResult`. Rust already keeps `fixed_cost`. Trace its passage through FFI, PY `models/generation.py`, `models/types.py` and `routing.py::sample_model_detailed`. Inspect all tuple unpacking, type stubs and benchmark consumers together.

- Retain the internal residual estimate and the existing lower-level `expected_cost_estimate` semantics. Populate `StrengthCostDiagnostics.fixed_cost` with the real value. Append optional `fixed_cost` and `expected_residual_cost` fields to `SamplingDiagnostics`. Publish `expected_cost = expected_residual_cost + fixed_cost` at the detailed public level. Keep `observed_cost` full and `cost_residual = abs(expected_cost - observed_cost)` up to rounding. A constant shift leaves SE unchanged. Document the changed meaning of the public field on frozen inputs.
- Keep the existing residual tolerance `tol = max(abs_tol, rel_tol * abs(residual_obs))`. An estimate qualifies iff its mean, residual and SE are finite, SE is nonnegative, residual <= tol and confidence_multiplier * SE <= tol. Extract one predicate. If the current estimate qualifies, retain that complete iteration and stop. Otherwise keep the best finite candidate by residual for reporting. Never combine gamma, samples, SE and mean from different iterations. Bracket collapse alone must not set `converged=true`. No usable estimate must produce a structured error. Preserve valid deterministic zero-residual cases and existing mobility checks.
- Test fixed contribution 12, residual estimate 30, observed total 43. The reported full mean is 42, error 1. Test collapsed bracket with a failing SE and then with a failing residual via a deterministic helper test. Test a qualifying second estimate after a lower-residual noisy first one. Compare realized cost only as a random statistic. Keep fit counters clearly labeled as fit-only.

## 4. P1 · Make the directed binary support chain lazy and connected on the test fibers

Only apply this task to MC `binary/`. The support target conditional on degrees and T is uniform for homogeneous pair weights. The following mixture is a design choice for this pass. Measure its cost. Never select branches according to current mobility.

1. In `FixedDegreeChain::step` draw a uniform integer in 0..20 exclusive. On 0 hold. On 2..19 use the existing two-edge switch including all original rejection checks and the domain from 3b. On 1 attempt an alternating cycle. Count each call as one proposal. Keep invalid attempts as self-loops in the Markov chain. In `directed_switch_step` explicitly hold for a==c or b==d. With a==c the old two-element array comparison can count the same unordered edge set in reverse order as a successful move. Add a same-source, distinct-destinations unit test and check that accepted does not increase.
2. If N<3 hold on the cycle branch. Otherwise draw length h starting at 3 and increment while h<N and a fresh fair bit is true. Hold if h>E_work. Select h distinct occupied working edges in uniformly random order without replacement. Use O(h) auxiliary storage, never clone E edges. Hold if sources repeat or destinations repeat.
3. For selected pairs (r_i,c_i), choose either cyclic direction d=+1 or -1 with probability 1/2. Proposed additions are (r_i,c_{i+d mod h}). Require all additions admissible and absent. Validate everything before mutation. Remove all old edges, then insert the new ones with `DegreeSupportState` methods. Validate degree arrays and membership indices in debug tests. No retry until success.
4. Reverse by selecting the new edges in the corresponding row order and opposite direction. The length law and ordered edge sampling probabilities agree in reverse because E_work stays fixed. Every feasible binary alternating cycle has positive proposal probability. Difference graphs decompose into alternating cycles on the allowed bipartite domain. The explicit hold removes forced periodicity. Positive probability gives no practical mixing bound for long cycles.
5. Honor `FixedDegreeMcmcConfig.proposals_per_sweep` in the effective config and `sweep`. The existing code discards the override. Default to `max(E_work,1)`. Preserve burn-in conventions. Count holds without double-counting proposals.

Extend ORACLE `fixed_kt_exhaustive.rs`. Derive tiny margins from witness supports and enumerate the kernel including branch probabilities, both directions, invalid choices and diagonal mass. Check stochasticity, uniform detailed balance, one communicating class and strictly positive diagonal in each new witness. Require full traversal, not `connected >= 1`.

- N=2, loops allowed, unit degrees. Both permutation matrices communicate after **two** proposals. With the specified mixture the one-step switch probability is 0.9 and two-step off-diagonal probability is 0.18.
- N=3, no loops, unit degrees. The two orientations of a directed triangle must communicate.
- N=4, loops allowed, mask allowing only (i,i) and (i,(i+1)%4), unit degrees. Exactly two supports. A length-four move must connect them. Test an unmasked complement case too.

These guarantees concern binary degree support only. Do not copy the acceptance rule to weighted tables.

## 5. P1 · Factorized samplers and honest method labels

**Files** — MC `binary/{core,sampler}.rs`, `conditional/fixed_et.rs`, `conditional/fixed_total/{chain,initializer}.rs`, `support/uniform_edges.rs`, `route.rs`, FFI `generation.rs`, PY `routing.py`, `capabilities.py` and stubs.

1. Seed one StdRng at the composite route boundary. Add private `*_with_rng` helpers that borrow it for support, initialization, shuffling and occupation allocation. Keep standalone seeded wrappers. Avoid restarting the same seed between stages. Include both explicit and complete domains and remove hardcoded retry seeds from routed constructors. Check against a reference that consumes the same support step followed by allocation on the same generator, including the next RNG word.
2. Reuse one allocation dispatcher after all residual and layer checks. Handle (0,0), E=1 and T=E directly. For W(1), draw E-1 uniform distinct ranks from `0..T-1` (upper bound excluded, T-1 candidates), add one, sort, append T, and take successive differences starting at 0. Reuse `sample_uniform_support` where types permit. Avoid allocating T items or narrowing u64 without checking. For B(2) uniformly select T-E of the E positions to receive two, with one elsewhere. Each valid vector has the same product weight within its case. Also handle saturated B with T=M*E deterministically. All other allocations use existing positive pair Gibbs. Do not substitute ordinary multinomial draws or uniform compositions for ME.
3. Forward public `burn_in_sweeps` and `sweeps_per_sample` through both (E,T) paths, including frozen pairs. Use the existing Python defaults 50 and 10 when omitted. Document the change from hidden 20+5. Keep lower-level legacy defaults for callers without public settings. Test the actual number of pair updates with instrumentation and positive overrides 2+3 at E=4, giving 20 updates. Direct branches consume zero Gibbs steps.
4. Have the allocation dispatcher return an internal method tag alongside the vector. Carry this through the detailed route without running a second sampler. Preserve the simple EdgeTable return and legacy direct binding layouts via wrappers. `exact_direct` on (E,T) requires both uniform direct support and a direct allocation. Use `exact_stationary_mcmc` for finite Gibbs, meaning an invariant transition with remaining finite-run error. Keep (k,T) labeled MCMC even with direct occupations. Use the residual counts to select the branch. Keep `SamplingResult.exactness` and its nested diagnostics identical. Distinguish the hybrid cost fit from a known-gamma chain in the message.
5. Enumerate W(1), E=3,T=5, yielding six equiprobable compositions. B(2), E=4,T=6 gives six choices of two doubles. Enumerate and check the deterministic map from cut sets or subsets, including boundaries. Test ME general Gibbs and W(2) as negative controls. Check exact output equality between simple and detailed calls for the same seed. Changed historical draws are acceptable only where the random algorithm or schedule changed.

## 6. P1 · Speed up the (s,k) trace without changing its kernel

The one-shot `sample_fixed_strength_degree` delegates to `sample_fixed_strength_degree_bench` and discards metrics. OCC `fixed_degrees.rs::degree_trace_step` sorts the entire table at the origin and endpoint merely to compare two counters. Remove both sorts and both collections from the production loop. Keep exact comparisons in diagnostic runs.

1. Extract one common internal runner from OCC `chain.rs`. Pass a private flag `track_return_changes` through `degree_trace_sweep` and its internal step. Use false in the simple production path and true for existing diagnostic, benchmark and oracle calls. Keep public diagnostic signatures and fields intact. Check uses of `different_state` before editing. Unmeasured metrics must not affect transition logic or appear as measured zeros in returned diagnostics.
2. Keep `excursion_start = record.len()`. First verify that successful inner moves retain every applied `Cycle4Proposal` in order and rejected/undone segments are truncated. Test this invariant before using the log. On a successful return and only when tracking, scan `record[excursion_start..]` in application order. For each proposal visit (a,b,old_ab), (c,d,old_cd), (a,d,old_ad), (c,b,old_cb). Store each cell's **first** old count with `entry(key).or_insert(old)`. For each touched key read the final value via `state.get`.
3. State changed iff any old differs from final. Support changed iff any positivity flag differs. Multiple changes can cancel. Compute both booleans independently before clearing the log. Reuse scratch space and clear it between attempts. Timeouts still undo in reverse order, truncate to excursion_start and restore running distance. Preserve the existing outer `record.clear()`. No change to RNG consumption, bridge cap, acceptance, first-return semantics or self-loops.
4. Keep the old full snapshot implementation under `cfg(test)` as an independent comparison. Test immediate hold, rejected auxiliary step, accepted move and reverse, occupation-only change, support change, bridge return, timeout and a nonempty prefix in the log. In a paired run compare the final sorted triples, RNG continuation, accepted counts and timeout counts with tracking on/off. Diagnostic counters must match the test-only reference on every attempt. No wall-clock gate in CI.
5. The normal branch should have zero full-state snapshots per trace. Diagnostic work should scale with recorded changes. Final output sorting once per returned table remains permitted. Measure separately from initialization. Compare this commit with its immediate parent **before** changing numerical ratios.

## 7. P2 · Local log ratios and canonical allocations

### 7a. Unit moves

CORE `model/family.rs::delta_log_base_measure` currently subtracts complete log weights. Check legal endpoints before arithmetic and preserve existing behavior for invalid inputs. Use the original expression for jumps with magnitude greater than one. For valid equal inputs return 0. For a unit increase from t use the following formulas.

| Family | Stable f64 expression |
|---|---|
| ME | `-ln(float(t+1))` |
| B | `ln(float(M-t)) - ln(float(t+1))`, only for t<M |
| W | `ln_1p(float(M-1) / float(t+1))`, yielding exactly zero for M=1 |

Use the higher endpoint as the already available t+1. Do checked integer differences before conversion. For decreases negate the increment from the smaller endpoint. Do not compute M+t in u64. For B near balance use `ln_1p((a-b)/b)` with signed wide integer difference before conversion, a=M-t and b=t+1, when |a-b| <= b/2. Keep the log difference elsewhere to avoid rounding the argument to -1.

Test legal small counts against independently enumerated factorial/binomial weights, forward/reverse cancellation, B saturation, M=1 and representable extremes near u64::MAX. For small values use absolute tolerance 1e-12, large values use analytic ratios instead of a cancellation-prone lgamma reference. Re-run the stationarity and cost tests. In OCC `move_cycle.rs` and `target.rs` inspect `validate_four_cell` and `log_alpha_with_extra`. Share reads from the proposal and evaluate each log weight once only if all pre-mutation validation remains intact. Preserve `log_q_reverse - log_q_forward`, cost and auxiliary potentials. Never cache a delta across target changes. Do not change the proposal struct if local reuse suffices.

### 7b. Canonical ME, low-risk route first

CORE `generation/canonical/mod.rs` currently copies y and allocates a dense destination-count vector for each active row. Keep the two-level multinomial. Draw row totals with masses R_i from task 2. Conditional on row i, the allowed column probabilities are y_j/Y_i. The joint cell probabilities are p_ij=x_i*y_j/Z.

- Change `append_multinomial_row` to borrow y and receive Y_i plus an optional excluded index. Return early for zero row total. Skip zero masses and the excluded column. Reuse `draw_binomial_prefix_count` with the remaining count and normalized remaining mass. Emit only positive triples in increasing j. Assign the last admissible **positive** destination the exact remaining count. Never send a rounding remainder to a forbidden or zero cell. Guard tiny negative roundoff and reject genuinely invalid probabilities. A fallback recomputation from the remaining allowed suffix is preferable to silently losing events.
- Keep existing serial/Rayon threshold, chunk seed mapping, row order and deterministic merge. No shared mutable RNG. Keep one O(N) row-total vector. The first target is zero dense per-row scratch allocations. The scan can still be O(N + R*N) for R active rows. Do not claim a new asymptotic bound for this version.
- Fast tests force both branches and check totals, loop policy, uniqueness, strictly positive counts, deterministic ordering, skewed rates and zero rows. Compare a and b under the same build and path. For a heavy statistical test use independent seeded draws and a small feasible fit with at least two positive cells. Check mean T*p, variance T*p*(1-p), and covariance -T*p_a*p_b for different cells. Use sample means of X_a, (X_a-T*p_a)^2 and (X_a-T*p_a)*(X_b-T*p_b). Preselect cells with moderate probabilities and run 20,000 draws on a small fixture. Use six estimated standard errors of each transformed quantity plus 1e-10 numerical slack. Explain the multiplier and seed grid in the test docstring. Handle deterministic cells exactly. No single-draw margin assertions.

### Benchmark protocol for 6 and 7

Use `uv run --frozen python -m benchmarks --help` and inspect `benchmarks/cli.py` before selecting available flags. Use the existing Rust benchmark tests for trace metrics. If a case has no CLI, add one focused ignored Rust benchmark within the existing test organization. Compile with `--release`. Keep compilation and fixture generation outside the clock.

| Case | Workload | Report |
|---|---|---|
| (s,k) | Existing feasible witness at N=100 and 500, then 1000 if practical. Same sweep count for each version | constructor time, trace time, proposals/s, snapshots, peak RSS, return and support-change rates |
| Unit deltas | ME, B and W with identical legal transition lists, plus end-to-end fixed strengths | time per update, per proposal and per sweep |
| Canonical | N=100 and 1000, T=N and T=20N, loops on/off, same fit | time per draw, nonempty rows, allocation count or peak RSS |
| Direct allocations | W(1), B(2), same E and feasible T between E and 2E | time per allocation, memory, exact branch and constraint tests |

Record commit, CPU, build profile, Rayon threads, input seed, dimensions, E, T, family, layers, mask, sweep settings and command. Use one warm-up and five timed repetitions per case, matched seeds 7..11 on both versions. Report median and min/max, speedup = parent median / new median. Mark unfinished sizes unmeasured. If timing is noisy, report uncertainty. If an optional optimization consistently regresses its intended case, omit that optimization alone and explain. Keep correctness fixes even if they cost more. Never equate proposals/s with effective samples/s. Estimate ESS only from a persistent stationary trajectory of a named observable.

## 8. P1 · Align registry, tests and public documentation

1. In PY `capabilities.py` register canonical ME FIT only for STRENGTH, STRENGTH_COST, STRENGTH_EDGES and STRENGTH_DEGREE. Only STRENGTH has a canonical sampler. Keep the router's rejection of DEGREE_EVENTS and EDGES_EVENTS canonical fits. Remove the special-case override in `scripts/docs/generate_capabilities.py::_check` once the registry agrees. In `generate_capabilities` the `cells` set currently contains only supported keys. Before sorting add the six canonical ME display combinations using `CONSTRAINT_ORDER` so all 42 rows remain visible. Query the registry for each verb. The two unsupported rows must show dashes. Do not report a fit as a sample.
2. Parametrize actual public calls using dense feasible fixtures, including rejected selectors. Check `tests/test_menobis_unified_routing.py`, `tests/test_menobis_sampling_refactor.py`, `tests/test_public_docs_contract.py` and `tests/test_docs_examples.py`. Replace stale assertions with stricter branch-specific tests. Keep general Gibbs visible beside W(1) and B(2) shortcuts. Keep native method names stable where possible. Specify that exact stationary MCMC describes an invariant kernel and does not guarantee a direct equilibrium draw.
3. Update `docs/guide/{supported-models,fit-and-sample,microcanonical,fixed-pairs,spatial-costs}.md`, `docs/performance/{mcmc-diagnostics,scaling,validation}.md`, `docs/development/microcanonical-algorithms.md` and relevant API/CLI pages. Locate stale statements by searching `variable sweep`, `20 initial`, `25E`, `exact_direct`, `zero-mass`, `DEGREE_EVENTS` and `expected_cost`. Retain the old sweep example as a historical regression clearly marked with the old revision. Retain warnings about unresolved weighted connectivity, finite Gibbs and hybrid uncertainty. Regenerate tables, never edit generated Markdown directly. Document changed seeded draws, defaults and diagnostic fields. Add a short decision record for performance-sensitive choices.
4. Ordinary tests stay deterministic and fast. For E2E use `generate_pa_geographic_network(25, average_degree=5.0, events_per_edge=8.0, self_loops=False, seed=7)` and `derive_synthetic_constraints` as in the docs tests. Preserve the witness's actual loop policy. Derive B feasibility from maximum observed occupation and use dedicated bounded witnesses for B(2). Hand-built tables above are mathematical kernels or boundary contracts. Mark expensive Python tests `pytest.mark.heavy`. Use explicitly named ignored Rust benchmarks only where needed. Never ship a production reference to the oracle crate.

### Final verification and handoff

```bash
uv run --frozen maturin develop --release -m crates/menobis-python/Cargo.toml
uv run --frozen python scripts/docs/generate_capabilities.py
uv run --frozen python scripts/docs/generate_capabilities.py --check
cargo test -p menobis-test-oracles --test fixed_strength_enumeration
cargo test -p menobis-test-oracles --test fixed_kt_exhaustive
cargo test -p menobis-test-oracles --test fixed_total_stationarity
uv run --frozen pytest -q tests/test_public_docs_contract.py tests/test_docs_examples.py
make lint
make test-rust
make test-python
uv run --frozen pytest --run-heavy
make docs
git diff --check
git status --short --branch
```

Run any new ignored benchmarks individually in release mode. Report separate results for pre-existing failures, new failures, passed and unexecuted tests. Include a task-by-task table, commit IDs, exact reproduction commands, changed public semantics, baseline and final measurements and remaining limitations. A failing scientific invariant blocks that task. Do not hide failures by changing documentation or classification. Keep unrelated completed changes isolated.

## Required characterization tests and deferred changes

- Add deterministic characterization tests for two remaining weighted limitations. With N=3, no loops and unit strengths, 4-cycles alone cannot reverse a triangle. With N=2, loops allowed, ME margins (17,17), E=2 and optionally unit degrees, moving between the diagonal and antidiagonal requires at least 17 unit changes before return. The 16-step bridge cannot do it. Test reachability of the actual kernel separately from initialization. These are known limitations to report, not assertions that disconnectedness is desirable.
- Do not raise the bridge cap and call the problem solved. A future reversible block move must cover both the fixed-E transition and the recorded version used by the degree trace, with correct reverse probabilities and rollback. Require a separate design review and finite-state tests before changing either.
- Defer sparse categorical CDF switching, direct ME stub matching, arbitrary-margin uniform sampling, changes to the grand-canonical solvers, formal verification and new dependencies. Do not claim the thesis equivalence argument justifies replacing a hard constraint with a soft constraint.

## Appendix A · Independent reference, ready to run

Copy the following Python block into a temporary file outside the production package. Run `uv run --frozen python /path/to/menobis_kernel_audit.py`. The source targets the numerical kernels before PR #2, which changed documentation and tests only. It intentionally reconstructs the **old** failures after the fix as a negative control. Keep it independent. Production regression tests must exercise the actual Rust implementation. Do not expect this block alone to turn green or red when Rust changes.

```python
"""Small-state reference calculations for uladribia/menobis @ 3f67a03.

Run with Python 3.10+ and NumPy, e.g.
    uv run --with numpy python menobis_kernel_audit.py

Independent reconstruction from the Rust transition rules. No imports from
MENoBiS, no Monte Carlo and no dependency on the Rust toolchain. The matrices
use double precision. This is a fixed example for a regression test.

Source paths under crates/menobis-core/src/generation/microcanonical/
  occupation_mcmc/move_cycle.rs 145-340   occupied-cell MH proposal
  occupation_mcmc/chain.rs 108-128       proposals per sweep
  binary/switch.rs 33-101                directed switches
  binary/sampler.rs 115-142              switches per sweep
  occupation_mcmc/fixed_edges.rs 123-130, 270-364  capped bridge
"""

from itertools import combinations, permutations, product
from math import comb, factorial, prod

import numpy as np


def fiber(family):
    """All loopless 4x4 tables, each row and column summing to three."""
    rows = []
    for i in range(4):
        rows.append([
            t for t in product(range(3 if family == "B2" else 4), repeat=4)
            if t[i] == 0 and sum(t) == 3
        ])
    return [
        sum(table, ()) for table in product(*rows)
        if all(sum(col) == 3 for col in zip(*table))
    ]


def target(states, family):
    weight = {
        "ME": lambda t: 1 / factorial(t),
        "B2": lambda t: comb(2, t),
        "W1": lambda t: 1,
    }[family]
    masses = np.array([prod(map(weight, x)) for x in states], dtype=float)
    return masses / masses.sum()


def proposal(states):
    """Sum both orders of the two occupied cells. Invalid draws are holds."""
    position = {x: i for i, x in enumerate(states)}
    q = np.zeros((len(states), len(states)))
    for i, x in enumerate(states):
        occupied = [divmod(k, 4) for k, t in enumerate(x) if t]
        for a, b in occupied:
            # The Rust second draw rejects only equal rows or equal columns.
            partners = [(c, d) for c, d in occupied if c != a and d != b]
            for c, d in partners:
                y = list(x)
                y[4 * a + b] -= 1
                y[4 * c + d] -= 1
                y[4 * a + d] += 1
                y[4 * c + b] += 1
                j = position.get(tuple(y))
                if j is not None:
                    q[i, j] += 1 / (len(occupied) * len(partners))
    return q


def elementary_transition(pi, q):
    """MH acceptance written in terms of reversible probability flow."""
    flow = pi[:, None] * q
    p = np.minimum(flow, flow.T) / pi[:, None]
    np.fill_diagonal(p, 1 - p.sum(axis=1))
    assert p.min() >= -1e-14
    np.testing.assert_allclose(p.sum(axis=1), 1, atol=1e-14, rtol=0)
    np.testing.assert_allclose(pi[:, None] * p, (pi[:, None] * p).T, atol=1e-14, rtol=0)
    np.testing.assert_allclose(pi @ p, pi, atol=1e-14, rtol=0)
    return p


def sweep_check(family):
    states = fiber(family)
    assert len(states) == (69 if family == "B2" else 138)
    pi = target(states, family)
    p = elementary_transition(pi, proposal(states))
    edges = np.count_nonzero(states, axis=1)
    lengths = np.maximum(8, edges)
    k = np.empty_like(p)
    for length in np.unique(lengths):
        rows = lengths == length
        k[rows] = np.linalg.matrix_power(p, int(length))[rows]
    np.testing.assert_allclose(k.sum(axis=1), 1, rtol=0, atol=1e-13)
    # Strict positivity after two sweeps also establishes uniqueness here.
    assert (k @ k).min() > 0
    system = k.T - np.eye(len(states))
    system[-1] = 1
    rhs = np.zeros(len(states))
    rhs[-1] = 1
    stationary = np.linalg.solve(system, rhs)
    assert stationary.min() > 0
    np.testing.assert_allclose(stationary @ k, stationary, rtol=0, atol=1e-13)
    after_one = pi @ k
    # The control uses the same fixed budget for all rows, here 12 = T.
    fixed = np.linalg.matrix_power(p, 12)
    np.testing.assert_allclose(pi @ fixed, pi, rtol=0, atol=1e-13)
    full = edges == 12
    assert full.sum() == 1
    print(f"{family:3} {len(states):6}", end="")
    for law in (pi, after_one, stationary, pi @ fixed):
        print(f" {law[full].sum():12.7%}", end="")
    print(f" {0.5 * abs(pi - stationary).sum():12.7%}")
    return pi[full].item(), after_one[full].item(), stationary[full].item()


def switches(mapping, loops):
    """For unit margins every support is a permutation."""
    for a, b in combinations(range(len(mapping)), 2):
        y = list(mapping)
        y[a], y[b] = y[b], y[a]
        if loops or all(src != dst for src, dst in enumerate(y)):
            yield tuple(y)


def connectivity_checks():
    triangle = [x for x in permutations(range(3)) if all(i != j for i, j in enumerate(x))]
    assert len(triangle) == 2 and all(not list(switches(x, False)) for x in triangle)
    print("Loopless unit degrees on 3 nodes: 2 supports, 0 switches between them.")

    # Greedy construction picks (0,0), (1,1) under stable ties. Every step
    # swaps the destinations. Each sweep has E = 2 steps, always ending at I.
    identity = (0, 1)
    first, = switches(identity, True)
    second, = switches(first, True)
    assert first == (1, 0) and second == identity
    print("Unit degrees on 2 nodes with loops: each sweep returns to its start.")
    print("If (0,0) is frozen at zero, only the other support is feasible.")

    # All tables with 2x2 margins (17,17) have entries (x,17-x,17-x,x).
    # Holding E = 2 leaves just the endpoints. Each accepted update moves
    # x by one, and failed excursions are undone on reaching the cap.
    margin, cap = 17, 16
    endpoints = [
        x for x in range(margin + 1)
        if sum(z > 0 for z in (x, margin - x, margin - x, x)) == 2
    ]
    assert endpoints == [0, margin] and endpoints[1] - endpoints[0] > cap
    print("Fixed (s,E), 2 nodes with loops: 17 steps required, bridge cap 16.")


if __name__ == "__main__":
    print("P(E=12) for loopless tables with in/out strengths (3,3,3,3)")
    print("Fam states       target     pi @ K    stationary   pi @ P^12   TV(pi,stat)")
    for name in ("ME", "B2", "W1"):
        probabilities = sweep_check(name)
        if name == "B2":
            np.testing.assert_allclose(
                probabilities, [32 / 75, 0.4131707910, 0.3779865686], rtol=0, atol=1e-9
            )
    connectivity_checks()
```
