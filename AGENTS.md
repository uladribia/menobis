# AGENTS.md

Guidance for coding agents and contributors working on the MENoBiS modernization.

## Mission

Work **MENoBIs**, in a well documented and well organized code, that minimizes public API exposure.
The core is on RUST (all heavy operations) while light functions that handle verifications, orchestration, data preparation and formats are in python.
Be clear about equations and mathematical details. In your edits, yo DO NOT need to have backwards compatilibty.
MENoBiS is an experimental package undergoing a full rewrite. Agents must never introduce shims, re-export facades, deprecated aliases, or compatibility layers. 
When code moves, all call sites update in the same change. When APIs change shape, old signatures are deleted, not preserved.

Primary scientific reference: <https://hdl.handle.net/10803/400560>.

## Pi skills

The following pi skills must be used when working on MENoBiS:

- **`/skill:commit`** — Use for all git commits. Follows Conventional Commits format. Never commit without using this skill.
- **`/skill:create-cli`** — Use when designing or modifying CLI commands, flags, output formats, or error handling. Ensures consistent UX patterns (stdout for data, stderr for progress, `--json`, `--quiet`, `--output`, long options preferred, exit codes).
- **`/skill:write-docs`** — Use when writing or updating documentation. Ensures AI-scannable structure: max 150 lines per file, one concept per file, TL;DR at top, tables for structured data, concrete copy-pasteable examples, consistent naming (`{noun}.md` for reference, `{verb}-{noun}.md` for how-to).

For documentation writing, follow the documentation policy below and use `mkdocs build --strict` to validate.

## Mandatory workflow

1. Work on a dedicated branch for every relevant rewrite.
2. Always acquire the relevant context based on code, not docs. Docs and code might diverge (and code should be the source of truth).
3. Keep changes small and targeted.
4. Testing strategy (invariant-first):
   - plan code changes, ask the user if need be, then implement;
   - validate with property-based tests (hypothesis for Python, proptest for Rust) on scientific invariants, and against known oracle configurations (exhaustive small-fiber enumerations, reference data sets);
   - avoid trivial or obvious tests (fixed-value smoke assertions that duplicate the implementation);
   - run E2E tests after each implementation;
   - run full validation loops (format, lint, types, fast suites, oracles) at the end of each phase, not per task.
5. Use property-based tests wherever invariants are more robust than fixed examples.

## Branch naming

Use descriptive branches, for example:

- `refactor/python-cli-analyze`
- `docs/mkdocs-site`
- `test/thesis-invariants`

Never perform substantial rewrite work directly on `master`.

## Tooling requirements

### Python

Use:

- `uv` for package management and task execution.
- Protect dependency resolution with `UV_EXCLUDE_NEWER` set to at least seven days before the current date. The Makefile computes this automatically for project tasks to reduce supply-chain risk from newly published packages.
- `ruff` for linting and formatting.
- `ty` for type checking.
- `pytest` for tests.
- `hypothesis` for property-based tests.
- `typer` for command-line interfaces.
- `loguru` for logging.
- `mkdocs` and `mkdocs-material` for documentation.

### Rust

Use:

- `cargo` workspace under `crates/`.
- `pyo3` and `maturin` for Python bindings.
- `proptest` for property-based tests.
- `criterion` for benchmarks.
- `thiserror` for library errors.
- `rayon` where parallelism is justified and tested.

## Expected checks

Agents should run the smallest relevant checks first, then broader checks before final handoff per stage.
Select well (to preserve tokens) when full test loop is to be executed, and when only partial checks are needed based on code change depth.

Target commands:

```bash
uv run ruff format --check .
uv run ruff check .
uv run ty check
uv run pytest          # fast suite only (skips @pytest.mark.heavy)
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo fmt --all -- --check
mkdocs build --strict
```

## Python test split

Tests marked `@pytest.mark.heavy` are slow E2E / benchmark-level (>2 s) and skipped by default.

```bash
uv run pytest                     # fast suite:  374 tests,  ~11 s
uv run pytest --run-heavy         # full suite:  389 tests, ~180 s
uv run pytest -m heavy            # heavy only:   11 tests
```

## Python style

MENoBiS should use a clean, modern, Pythonic style. Required conventions:

- `uv`-managed `pyproject.toml` with explicit dependency groups.
- Strict Ruff linting, Ruff formatting, and `ty` type checking.
- Google-style docstrings for modules, classes, functions, and methods.
- Typer CLI with a central `app`, subcommands in separate modules, `--version`, and `python -m menobis` support.
- Tests organized clearly, with one test file per module where practical.
- `typer.testing.CliRunner` for CLI tests.
- MkDocs Material documentation under `docs/`.
- numpy arrays for data exchange and pyarrow for file I/O.
- Rust-native kernels for MENoBiS graph statistics; do not use external graph libraries such as NetworkX or rustworkx, but be compatible with them when possible.
- Makefile targets that call `uv run --frozen` for reproducible checks once the lockfile exists.

Additional MENoBiS defaults:

- explicit names over abbreviations;
- typed public APIs;
- small modules and functions;
- pure functions for model math when practical;
- dataclasses or typed result objects for structured returns;
- thin Typer CLI wrappers over tested library code;
- no print-based logging in library code;
- no hidden global mutable state except logging configuration;
- English for code, docs, tests, and logs.

## Model implementation policy

MENoBiS implements three occupation number-distribution families: ME (MultiEdge), B (Aggregated binary),
and W (Weighted). These share mathematical structure but
have distinct expectation equations. Furthermore, those can be sampled via Canonical, Grandcanonical or Microcanonical ensembles. As such, they should share the maximum number of common abstractions via factory methods for fitting, analysis, filtering and sampling.
The only cases where factory methods are difficult to abstract is the speciffic fitting logic per constraint-family (that should happen in RUST) for soft constraints, and the microcanonical sampling (which must also be implemented in RUST).
Python public API surface should be minimize. At its core, only 3 public methods are relevant: fit_model, filter_model and sample_model, all routed via route_model.
Partial and full fitters, samplers and filters should share signature (only the mask should be empty in the case of no partial case).

### Mandatory separation and reuse rules

1. **Every family must have its own solver and detailed sampler implementation.** Never implement B
   or W by calling the ME solver and relabeling the output. Each family has a
   different `E[t_ij]` and sampling graph formula; the code must reflect that.
2. **Unified entry point in python**: A single function should route the choice ensemble (grand canonical, canonical, microcanonical), plus type ME/W/B, plus constraint (by hard-soft choice) to the different public API python endpoints that defer to rust for each case. Failing with custom errors if the choice is not supported. 
3. **Shared infrastructure must be factored into reusable Rust abstractions.**
   Cost providers, IPF balancing loops, gamma search, mask handling, excess
   computation, speciffic formula details, and rate-table assembly are shared across families and must live
   in common factory functions or traits.
3. **Constraint variants (strength, strength-cost, strength-edges,
   strength-degree) add Lagrange multipliers to the same family-specific
   kernel.** Implement them as compositions: family kernel + constraint layer.
4. **Partial implementations must reuse their parent (non-partial) solver.**
   A partial fit computes excess sequences and then calls the corresponding
   full-fit solver on the free pairs. Never duplicate the inner solver logic
   inside the partial path.
5. **Cost providers are orthogonal to families.** The same cost abstraction
   (no cost, sparse triples, Euclidean coordinates) must work with ME, B, and W
   without per-family cost wrappers.

### Mathematical verification checks

When implementing or modifying a fitting kernel:

- Write down the thesis equation being implemented in a code comment or
  docstring.
- Add a unit test that verifies the implemented formula against the dense reference test case (PA geographical)
  with small N=10 case.
- The formulation follows a clear ontology:
  - There are three cases that induce different statistics: ME, B and W.
  - B and W cases only implement for now the "grand canonical" ensemble, for which all node-pair `ij` statistics are independent. In the future, we aim to implement the microcanonical ensemble for all via biased rejection sampling.
  - ME implements additionally the "canonical" ensemble, based on multinomial statistics, and, exceptionally, the "microcanonical ensemble" only for fixed strength via stub matching (as of now).
  - All "grand canonical" ensembles contemplate two kinds of constraints, some of which are implemented in MENoBiS (others can be added in the future)
    - Those that depend linearly on the occupation number $E[t_ij]$, like strength sequence, strength plus average cost. In this case, the statistics are independent.
    - Those that additionally depend on the occupation probability $E[\Theta(t_ij>0)] $, like fixed total binary edges E, fixed degree sequence. In this case, the statistics are always Zero Inflated.
  - All cases contemplate different constraints at three levels. When a constraint reaches saturation level (like total degree=N or N-1), it must be handled specifically and deducted from the problem.
    - Global level: Total events (always), total binary edges, total cost.
    - Node level: Strength sequence, degree sequence.
    - Node pair level: Some node pair statistics might be frozen (so the network is partially frozen).
- For the "grand canonical" ensemble, the mapping family to statistics are as follows:
  - ME maps to Poisson and Zero Inflated Poisson.
  - B maps to Binomial on M layers and zero inflated Binomial. The special case M=1 is a Bernoulli (binary network). This special case has total occupation per node pair bounded by M layers.
  - W maps on M layers to Negative Binomial and zero inflated Negative Binomial. The special case M=1 is geometric.
- Each grand-canonical family depends on `q_ij = x_i y_j f_ij`, where `f_ij` only applies when cost constraints are considered. Zero-inflated constraints additionally use a binary multiplier `l_ij = w_i z_j` for degree related constraints.
  - Non zero inflated:
    - ME/Poisson: `E[t_ij] = q_ij \in (0,\infty)`.
    - B/Binomial(M): `E[t_ij] = M q_ij / (1+q_ij)` with `q_ij \in (0,\infty)`.
    - W/NegBin(M): `E[t_ij] = M q_ij / (1 - q_ij)` with `q_ij \in (0,1)`. This is a key challenge for solvers.
  - Zero inflated:
    - Define the positive-support partition factors `G_ME(q)=exp(q)-1`, `G_B(q)=(1+q)^M-1`, and `G_W(q)=(1-q)^(-M)-1`.
    - Binary occupation is `E[\Theta(t_ij>0)] = l_ij G_F(q_ij) / (1 + l_ij G_F(q_ij))`.
    - Expected weight is `E[t_ij] = l_ij q_ij G'_F(q_ij) / (1 + l_ij G_F(q_ij))`.
    - Equivalently, `E[t_ij | t_ij > 0] = q_ij G'_F(q_ij) / G_F(q_ij)`.
    - ME/Poisson: `E[t_ij | t_ij > 0] = q_ij exp(q_ij)/(exp(q_ij)-1) = q_ij/(1-exp(-q_ij))` with `q_ij, l_ij \in (0,\infty)`.
    - B/Binomial(M): `E[t_ij | t_ij > 0] = M q_ij (1+q_ij)^(M-1) / ((1+q_ij)^M - 1)` with `q_ij, l_ij \in (0,\infty)`.
    - W/NegBin(M): `E[t_ij | t_ij > 0] = M q_ij (1-q_ij)^(-M-1) / ((1-q_ij)^(-M) - 1)` with `l_ij \in (0,\infty)` and `q_ij \in (0,1)`.
- Confirm that constraint recovery tests pass: fitted expectations must
  reproduce the input constraint sequences within documented tolerance.
- Add a comparative test showing ME ≠ B ≠ W results on the same input when
  implementing a new constraint variant.


## Logging policy

Python entry points must configure Loguru with:

- console logging;
- rotating file logging capped at 5 MB;
- configurable log path;
- useful context fields such as model case, input file, seed, and run id.

Example:

```python
from loguru import logger

logger.add(log_path, rotation="5 MB", retention="30 days", enqueue=True)
```

Rust code should return structured errors and diagnostics. Rust library code should not print to stdout/stderr except in intentionally designed CLI/debug paths.

## Documentation policy

All new public elements require Markdown documentation. Documents should only be updated after major works have been completed (like branch merges).

Update or create:

- `docs/getting-started.md` for user-facing workflows.
- `docs/concepts/*.md` for model explanations.
- `docs/api/*.md` for public APIs.
- `docs/cli/*.md` for CLI commands.
- `docs/decisions/*.md` for architectural decisions.
- `docs/development/*.md` for testing, benchmarking, and release workflows.

The documentation should map implementation names back to the thesis terminology whenever possible.

## Testing policy

### Mandatory E2E pipeline

All fitting, generation, and filtering tests MUST follow this pipeline:

1. **Generate** a realistic weighted directed network with projected XY
   coordinates using a gravity-like model (present in the synthethic module), use always the DENSE scenario (unsaturated binary constraints and non sparse occupation numbers).
2. **Derive** constraints from the generated network: strengths, degrees,
   edge counts, total cost. These are guaranteed feasible because they come
   from an actual network.
3. **Fit** the model using derived constraints.
4. **Sample** from the fitted model.
5. **Verify** that the sampled network recovers the original constraints
   within documented stochastic tolerance.

Tests that skip steps 1–2 and use arbitrary hand-picked values are permitted
ONLY for:
- Pure mathematical function unit tests (e.g., verifying formulas).
- API contract tests (return type, field names, error messages).
- CLI smoke tests (exit codes, output format).

Never write a fitting test with arbitrary `s_out = [10, 20, 30]` unless you
first prove those values are feasible for the given model and constraint type.

### Test ordering

Prefer tests in this order:

1. E2E pipeline tests (generate → fit → sample → check).
2. Scientific invariants (sum conservation, non-negativity, reproducibility).
3. API contract tests.
4. CLI smoke tests.
5. Performance regression tests.

### Tolerances

Use **relative** tolerances for constraint recovery:
- Fitting tolerance: `0.01 * max(constraint_sequence)`
- Sampling check: allow 5× the fitting tolerance (stochastic noise)
- W models may need looser tolerance: `max(rel_tol, 1.0)`

Document all tolerance choices in test docstrings.

## Memory, performance, and graph-library policy

- Prefer streaming I/O.
- Use numpy arrays as the canonical data exchange format between Rust and Python.
- Network readers must accept non-negative integer weights, ignore zero-weight edges, and reject negative or non-integer weights at the boundary.
- Never use dense `N x N` matrices, if you need to use them, pause and ask the user about it.
- All computation-heavy code must be implemented in Rust (`menobis-core`), not in Python.
- Python modules are thin wrappers: validate inputs, call Rust via `_menobis`, wrap results in numpy arrays and typed dataclasses.
- Never implement loops, numerical kernels, or graph algorithms in Python when they can run in Rust.
- Use Rust-native implementations for MENoBiS-specific statistics.
- Before implementing any graph algorithm, check if `menobis-core` already provides it.
- Benchmark before optimizing.
- Record performance-sensitive design choices in `docs/decisions/`.


## Handoff checklist

At the end of each agent session, report:

- current branch;
- files changed;
- tests/checks run;
- tests/checks not run and why;
- next recommended red/green step.


## Harness: Microcanonical Refactor

**Objective:** COMPLETED — phases A–H + §35 benchmark matrix merged into `microcanonical-refactor` (spec: `docs/development/agent-specifications/microcanonical_implementation/11_microcanonical_refactor_practical_final.md`). This section is retained as historical harness documentation and as a template for future multi-phase refactors.

**Trigger (historical):** The `/microcanonical-refactor` prompt drove the refactor orchestration. It is now a historical record of that workflow. For future isolated analysis, testing, or review tasks, delegate to individual agents directly via `subagent` with `agentScope: "both"`. Simple edits should be handled directly without the orchestrator.

**Integration branch:** `microcanonical-refactor` (already exists). Never implement directly on it — use `refactor/<phase>-<task>` subbranches.

**Project-local agents:**

| Agent | Role | Tools | Model |
|-------|------|-------|-------|
| `supervisor` | Orchestration manager, gate enforcer, delegation manager | full | z-ai/glm-5.2 |
| `architectural-analyst` | Read-only codebase mapping | read,grep,find,ls,bash | deepseek/deepseek-v4-flash |
| `implementation-agent` | Bounded implementation per task | full | deepseek/deepseek-v4-flash |
| `semantic-reviewer` | Mathematical/scientific validation | read,grep,find,ls,bash | z-ai/glm-5.2 |
| `testing-agent` | Tests, benchmarks, regression detection | full | deepseek/deepseek-v4-flash |
| `integration-reviewer` | Architecture, duplication, API, docs review | read,grep,find,ls,bash | deepseek/deepseek-v4-flash |

**Phase state:** `_workspace/refactor-state.md` — read on session start for durable state recovery.

**Change history:**
| Date | Change | Target | Reason |
|------|--------|--------|--------|
| 2026-08-08 | Initial multi-agent harness creation | .pi/agents/, .pi/skills/, .pi/prompts/, AGENTS.md | Pre-refactor infrastructure setup |
| 2026-08-10 | Microcanonical refactor phases A–H merged (B `8b588c4`, C `ec8d60f`, D `8d5961b`, E `5aae72c`, F `e6dab9a`, G `ae8a2c3`, H `a19bce8`) | microcanonical-refactor branch, menobis-core, menobis-test-oracles | Refactor completion (spec §36–§40) |
| 2026-08-10 | §35 benchmark matrix + docs alignment merged (`5de34ea`, `c9aef40`) | benchmarks/, docs/ | Completion gate evidence; docs aligned with post-refactor architecture |
| 2026-08-10 | Harness/docs updated to reflect refactor completion; historical specs archived | .pi/, AGENTS.md, docs/development/agent-specifications/ | Post-refactor documentation cleanup |
