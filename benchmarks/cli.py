"""Modern MENoBiS end-to-end benchmarks.

The benchmark uses the PA geographic synthetic generator and exercises the modern
Rust/Python stack: derive constraints, fit a null model, sample one null
network, and estimate upper-tail filtering false-positive rate from null samples.

Measures: time (wall + CPU), memory (Python heap + RSS), convergence, precision,
and parallelism factor (CPU/wall ratio).
"""

from __future__ import annotations

import json
import multiprocessing
import sys
import time
import tracemalloc
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import typer

from benchmarks.certificates import certify as _compute_precision
from menobis.data.frames import EdgeTable
from menobis.models.spec import Constraint, Ensemble, ModelFamily
from menobis.routing import (
    filter_model,
    fit_model,
    sample_model,
    sample_model_detailed,
)
from menobis.utilities.synthetic import (
    derive_synthetic_constraints,
    generate_pa_geographic_network,
)

app = typer.Typer(help="MENoBiS PA-geographic E2E benchmarks.")

PCG_MODES = ("full-diagonal", "reduced-diagonal", "reduced-block")
FAMILIES: tuple[str, ...] = ("me", "b", "w")
CONSTRAINTS: tuple[str, ...] = (
    "strength",
    "strength-cost",
    "strength-edges",
    "strength-degree",
    "degree-events",
    "edges-events",
)
REGIMES: tuple[str, ...] = ("sparse", "dense", "saturated")


# --- Measurement infrastructure ---


@dataclass(frozen=True)
class Measurement:
    """Timing and memory measurement for one stage."""

    wall_seconds: float
    cpu_seconds: float
    parallel_factor: float
    memory_python_peak_mb: float
    memory_rss_peak_mb: float


@dataclass
class BenchmarkRow:
    """One benchmark measurement row."""

    stage: str
    node_count: int
    family: str
    constraint: str
    self_loops: bool
    regime: str
    known_pair_fraction: float
    wall_seconds: float = 0.0
    cpu_seconds: float = 0.0
    parallel_factor: float = 1.0
    memory_python_peak_mb: float = 0.0
    memory_rss_peak_mb: float = 0.0
    converged: bool | None = None
    iterations: int | None = None
    max_iterations_hit: bool | None = None
    max_s_out_err: float | None = None
    max_s_in_err: float | None = None
    rel_s_err: float | None = None
    max_k_out_err: float | None = None
    max_k_in_err: float | None = None
    edge_count_err: float | None = None
    cost_err: float | None = None
    false_positive_rate: float | None = None
    sampled_edges: int | None = None
    gamma: float | None = None
    expected_cost: float | None = None
    expected_cost_se: float | None = None
    observed_cost: float | None = None
    gamma_converged: bool | None = None
    gamma_iterations: int | None = None
    status: str = "ok"
    message: str = ""
    layers: int | None = None
    seed: int | None = None
    certified: bool | None = None
    event_count_err: float | None = None
    max_scaled_error: float | None = None
    worst_moment: str | None = None
    max_q: float | None = None
    pcg_mode: str | None = None
    joint_variables: int | None = None
    joint_active: int | None = None
    joint_evaluations: int | None = None
    hessian_products: int | None = None
    newton_steps: int | None = None
    rejected_trials: int | None = None
    pcg_blocks: int | None = None
    pcg_fallbacks: int | None = None
    # Microcanonical (Phase III) metrics
    construction_time_s: float = 0.0
    repair_time_s: float = 0.0
    repair_steps: int = 0
    repair_restarts: int = 0
    occupied_pairs: int = 0
    mcmc_proposals: int = 0
    mcmc_accepted: int = 0
    mcmc_held: int = 0
    mcmc_time_s: float = 0.0
    final_sampling_time_s: float = 0.0
    gamma_fit_time_s: float | None = None
    cost_ess: float | None = None
    structurally_valid_proposals_per_sec: float = 0.0
    accepted_transitions_per_sec: float = 0.0


def _get_rss_mb() -> float:
    """Process high water mark in MiB, including native allocations."""
    try:
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return peak / (1024**2 if sys.platform == "darwin" else 1024)
    except ImportError:
        return 0.0


def _measure(fn, *, track_memory: bool = True) -> tuple[Any, Measurement]:
    """Measure wall, CPU, memory for a callable."""
    if track_memory:
        tracemalloc.start()
        tracemalloc.reset_peak()

    wall_start = time.perf_counter()
    cpu_start = time.process_time()

    try:
        result = fn()
    except BaseException:
        if track_memory:
            tracemalloc.stop()
        raise

    wall_elapsed = time.perf_counter() - wall_start
    cpu_elapsed = time.process_time() - cpu_start

    python_peak_mb = 0.0
    if track_memory:
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        python_peak_mb = peak_bytes / 1e6

    peak = _get_rss_mb() if track_memory else 0.0

    parallel_factor = cpu_elapsed / wall_elapsed if wall_elapsed > 0.001 else 1.0

    return result, Measurement(
        wall_seconds=wall_elapsed,
        cpu_seconds=cpu_elapsed,
        parallel_factor=parallel_factor,
        memory_python_peak_mb=python_peak_mb,
        memory_rss_peak_mb=peak,
    )


# --- Regime parameters ---


def _regime_params(regime: str, node_count: int) -> dict[str, float]:
    """Return PA-geographic parameters for a regime."""
    if regime == "sparse":
        return {"average_degree": 3.0, "events_per_edge": 3.0}
    if regime == "dense":
        return {"average_degree": node_count / 5.0, "events_per_edge": 8.0}
    # saturated: degree near N-1
    return {"average_degree": 0.85 * (node_count - 1), "events_per_edge": 8.0}


# --- Model dispatch via router ---

_FAMILY_MAP = {"me": ModelFamily.ME, "b": ModelFamily.B, "w": ModelFamily.W}
_CONSTRAINT_MAP = {
    "strength": Constraint.STRENGTH,
    "strength-cost": Constraint.STRENGTH_COST,
    "strength-edges": Constraint.STRENGTH_EDGES,
    "strength-degree": Constraint.STRENGTH_DEGREE,
    "degree-events": Constraint.DEGREE_EVENTS,
    "edges-events": Constraint.EDGES_EVENTS,
}


def _fit_case(
    family: str,
    constraint: str,
    network,
    constraints_data,
    *,
    self_loops: bool,
    tolerance: float,
    layers: int = 1,
    known_fraction: float = 0.0,
    seed: int = 0,
):
    """Fit a model (full or partial) via the unified router."""
    import warnings

    c = constraints_data
    kwargs: dict[str, Any] = {
        "family": _FAMILY_MAP[family],
        "constraint": _CONSTRAINT_MAP[constraint],
        "strength_out": c.strength_out,
        "strength_in": c.strength_in,
        "self_loops": self_loops,
        "tolerance": tolerance,
    }
    if constraint == "strength-degree":
        kwargs["degree_out"] = c.degree_out
        kwargs["degree_in"] = c.degree_in
    if constraint == "strength-edges":
        kwargs["target_edges"] = c.total_edges
    if constraint == "strength-cost":
        kwargs["coord_x"] = network.x
        kwargs["coord_y"] = network.y
        kwargs["target_cost"] = c.total_cost
    if constraint == "degree-events":
        kwargs["degree_out"] = c.degree_out
        kwargs["degree_in"] = c.degree_in
        kwargs["total_events"] = c.total_events
    if constraint == "edges-events":
        kwargs.pop("strength_out")
        kwargs.pop("strength_in")
        kwargs["target_edges"] = c.total_edges
        kwargs["total_events"] = c.total_events
        kwargs["node_count"] = len(c.strength_out)
    kwargs["layers"] = c.binomial_layers if family == "b" else layers

    if known_fraction > 0.0:
        n_known = max(1, int(known_fraction * network.edges.num_edges))
        rng = np.random.default_rng(seed)
        indices = rng.choice(network.edges.num_edges, size=n_known, replace=False)
        kwargs["known_source"] = network.edges.source[indices].astype(np.uint64)
        kwargs["known_target"] = network.edges.target[indices].astype(np.uint64)
        kwargs["known_occnum"] = network.edges.occ_num[indices].astype(np.float64)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fit_model(**kwargs)


def _sample_case(family: str, constraint: str, fit, network, c, seed: int) -> EdgeTable:
    """Sample one null network via the unified router."""
    kwargs: dict[str, Any] = {
        "family": _FAMILY_MAP[family],
        "constraint": _CONSTRAINT_MAP[constraint],
        "fit": fit,
        "seed": seed,
    }
    if family == "b":
        kwargs["layers"] = c.binomial_layers
    if constraint == "strength-cost":
        kwargs["coord_x"] = network.x
        kwargs["coord_y"] = network.y
    return sample_model(**kwargs)


def _filter_case(family, constraint, sample, fit, network, c, alpha, absent=False):
    """Filter one sample via the unified router."""
    kwargs: dict[str, Any] = {
        "family": _FAMILY_MAP[family],
        "constraint": _CONSTRAINT_MAP[constraint],
        "fit": fit,
        "alpha": alpha,
        "tail": "lower" if absent else "upper",
        "detect_absent": absent,
    }
    if family == "b":
        kwargs["layers"] = c.binomial_layers
    if constraint == "strength-cost":
        kwargs["coord_x"] = network.x
        kwargs["coord_y"] = network.y
    return filter_model(sample, **kwargs)


# --- Main benchmark runner ---


def _format_row(row: BenchmarkRow) -> str:
    """Format a single row for immediate display."""
    conv_str = ""
    if row.converged is not None:
        conv_str = "\u2713" if row.converged else "\u2717"
    iters_str = str(row.iterations) if row.iterations else ""
    max_s = ""
    if row.max_s_out_err is not None:
        max_s = f"{max(row.max_s_out_err, row.max_s_in_err or 0):.2e}"
    max_k = ""
    if row.max_k_out_err is not None:
        max_k = f"{max(row.max_k_out_err, row.max_k_in_err or 0):.2e}"
    edge_err = ""
    if row.edge_count_err is not None:
        edge_err = f"{row.edge_count_err:.2e}"
    cost_err = ""
    if row.cost_err is not None:
        cost_err = f"{row.cost_err:.2e}"
    kp_str = (
        f"{row.known_pair_fraction * 100:.0f}" if row.known_pair_fraction > 0 else "0"
    )
    micro_str = ""
    if row.pcg_mode and row.stage == "fit":
        micro_str = (
            f" [{row.pcg_mode} active={row.joint_active}/{row.joint_variables}"
            f" products={row.hessian_products} rejects={row.rejected_trials}]"
        )
    if row.construction_time_s or row.mcmc_proposals:
        parts = []
        if row.construction_time_s:
            parts.append(f"construct={row.construction_time_s * 1000:.3f}ms")
        if row.repair_time_s:
            parts.append(f"repair={row.repair_time_s * 1000:.3f}ms")
        if row.repair_steps:
            parts.append(f"steps={row.repair_steps}")
        if row.repair_restarts:
            parts.append(f"restart={row.repair_restarts}")
        if row.occupied_pairs:
            parts.append(f"occ={row.occupied_pairs}")
        if row.mcmc_proposals:
            parts.append(f"props={row.mcmc_proposals}")
        if row.mcmc_accepted:
            parts.append(f"acc={row.mcmc_accepted}")
        if row.structurally_valid_proposals_per_sec:
            parts.append(f"{row.structurally_valid_proposals_per_sec:.0f}/sV")
        if row.accepted_transitions_per_sec:
            parts.append(f"{row.accepted_transitions_per_sec:.0f}/sA")
        if row.mcmc_time_s:
            parts.append(f"mcmc={row.mcmc_time_s * 1000:.3f}ms")
        if row.final_sampling_time_s:
            parts.append(f"final={row.final_sampling_time_s * 1000:.3f}ms")
        if row.gamma_fit_time_s is not None:
            parts.append(f"\u03b3fit={row.gamma_fit_time_s * 1000:.3f}ms")
        if row.cost_ess is not None:
            parts.append(f"ess={row.cost_ess:.2f}")
        if row.mcmc_held:
            parts.append(f"held={row.mcmc_held}")
        if parts:
            micro_str = " [" + " ".join(parts) + "]"
    return (
        f"{row.stage:<15} {row.node_count:>5} {row.family:<3} "
        f"{row.layers or '-':>4} {row.constraint:<16} "
        f"{row.regime:<9} {kp_str:>4} {row.wall_seconds:>8.4f} {row.cpu_seconds:>8.4f} "
        f"{row.parallel_factor:>5.1f} {row.memory_python_peak_mb:>6.1f} "
        f"{row.memory_rss_peak_mb:>7.1f} {conv_str:>5} {iters_str:>6} "
        f"{max_s:>10} {max_k:>10} {edge_err:>10} {cost_err:>10} {row.status:<8}{micro_str}"
    )


def _print_header() -> None:
    """Print the table header."""
    header = (
        f"{'stage':<15} {'N':>5} {'fam':<3} {'M':>4} {'constraint':<16} {'regime':<9} "
        f"{'kp%':>4} {'wall(s)':>8} {'cpu(s)':>8} {'parX':>5} "
        f"{'py_MB':>6} {'rss_MB':>7} {'conv':>5} {'iters':>6} "
        f"{'max_s_err':>10} {'max_k_err':>10} {'edge_err':>10} {'cost_err':>10} {'status':<8}"
    )
    typer.echo(header, err=True)
    typer.echo("\u2500" * len(header), err=True)


def run_benchmark(
    *,
    nodes: tuple[int, ...],
    families: tuple[str, ...],
    constraints: tuple[str, ...],
    regimes: tuple[str, ...],
    known_pairs: tuple[float, ...],
    seed: int,
    self_loops: bool,
    filter_samples: int,
    alpha: float,
    track_memory: bool,
    tol_sparse: float = 1e-7,
    tol_dense: float = 1e-7,
    tol_saturated: float = 1e-7,
    fit_only: bool = False,
    verbose: bool = True,
    w_layers: tuple[int, ...] = (1, 4),
    pcg_modes: tuple[str, ...] = ("reduced-block",),
) -> list[BenchmarkRow]:
    """Run the benchmark matrix."""
    if verbose:
        _print_header()

    def _emit(row: BenchmarkRow) -> None:
        rows.append(row)
        if verbose:
            typer.echo(_format_row(row), err=True)

    rows: list[BenchmarkRow] = []

    for node_count in nodes:
        for regime in regimes:
            params = _regime_params(regime, node_count)

            # Generate network
            net, gen_m = _measure(
                lambda _nc=node_count, _p=params: generate_pa_geographic_network(
                    _nc, seed=seed, self_loops=self_loops, **_p
                ),
                track_memory=track_memory,
            )
            c = derive_synthetic_constraints(net)
            _emit(
                BenchmarkRow(
                    stage="generate",
                    node_count=node_count,
                    family="all",
                    constraint="pa-geographic",
                    self_loops=self_loops,
                    regime=regime,
                    known_pair_fraction=0.0,
                    wall_seconds=gen_m.wall_seconds,
                    cpu_seconds=gen_m.cpu_seconds,
                    parallel_factor=gen_m.parallel_factor,
                    memory_python_peak_mb=gen_m.memory_python_peak_mb,
                    memory_rss_peak_mb=gen_m.memory_rss_peak_mb,
                    sampled_edges=net.edges.num_edges,
                    message=f"events={net.edges.total_events}",
                )
            )

            for family in families:
                for constraint in constraints:
                    for kp_fraction in known_pairs:
                        if regime == "sparse":
                            tolerance = tol_sparse
                        elif regime == "dense":
                            tolerance = tol_dense
                        else:
                            tolerance = tol_saturated
                        variants = (
                            w_layers
                            if family == "w"
                            else (c.binomial_layers if family == "b" else 1,)
                        )
                        for layers in variants:
                            options = dict(
                                family=family,
                                constraint=constraint,
                                regime=regime,
                                kp_fraction=kp_fraction,
                                network=net,
                                constraints_data=c,
                                self_loops=self_loops,
                                seed=seed,
                                layers=layers,
                                filter_samples=filter_samples,
                                alpha=alpha,
                                track_memory=track_memory,
                                fit_only=fit_only,
                                tolerance=tolerance,
                            )
                            modes = (
                                pcg_modes
                                if constraint == "strength-degree"
                                else (None,)
                            )
                            for mode in modes:
                                # Keep each run isolated, including the comparison arms.
                                with ProcessPoolExecutor(
                                    max_workers=1,
                                    mp_context=multiprocessing.get_context("spawn"),
                                ) as pool:
                                    cell_rows = pool.submit(
                                        _run_one_cell, pcg_mode=mode, **options
                                    ).result()
                                for row in cell_rows:
                                    _emit(row)
    return rows


def _run_one_cell(
    *,
    family,
    constraint,
    regime,
    kp_fraction,
    network,
    constraints_data,
    self_loops,
    seed,
    filter_samples,
    alpha,
    track_memory,
    fit_only,
    tolerance,
    layers=1,
    pcg_mode=None,
) -> list[BenchmarkRow]:
    """Gate the sample and filter stages on independently certified moments."""
    c = constraints_data
    rows = []
    dims = dict(
        node_count=len(c.strength_out),
        family=family,
        constraint=constraint,
        self_loops=self_loops,
        regime=regime,
        known_pair_fraction=kp_fraction,
        seed=seed,
        layers=layers,
        pcg_mode=pcg_mode,
    )
    stage = "fit"

    def measure(name, fn):
        nonlocal stage
        stage = name
        value, measurement = _measure(fn, track_memory=track_memory)
        rows.append(BenchmarkRow(stage=name, **dims, **asdict(measurement)))
        return value

    def fit_case():
        return _fit_case(
            family,
            constraint,
            network,
            c,
            self_loops=self_loops,
            tolerance=tolerance,
            known_fraction=kp_fraction,
            seed=seed,
            layers=layers,
        )

    try:
        if pcg_mode is None:
            fit = measure("fit", fit_case)
        else:
            from menobis._menobis import _profile_joint

            fit, counters = measure("fit", lambda: _profile_joint(pcg_mode, fit_case))
            for key, value in counters.items():
                setattr(rows[-1], key, value)
        row = rows[-1]
        row.converged = bool(fit.converged)
        row.iterations = fit.iterations
        row.max_iterations_hit = not row.converged and fit.iterations >= 10_000
        row.certified = False
        row.status = "uncertified"
        metrics = measure(
            "verify",
            lambda: _compute_precision(
                fit,
                constraint,
                c,
                network,
                self_loops=self_loops,
            ),
        )
        for key, value in metrics.items():
            setattr(row, key, value)
        if not fit.converged:
            row.status = "budget" if row.max_iterations_hit else "numerical_failure"
        elif not row.certified:
            row.status = "moment_error"
        else:
            boundary = (
                getattr(fit, "boundary", ())
                or any(getattr(fit, "limits", ()))
                or getattr(fit, "constant_weight", 0)
                or getattr(fit, "q", None) in (0.0, np.inf)
                or getattr(fit, "occupation", None) == 1.0
            )
            row.status = "boundary" if boundary else "ok"
        rows[-1].certified = row.certified
        rows[-1].status = row.status
        if fit_only or not (row.certified and row.converged):
            return rows

        sample = measure(
            "sample", lambda: _sample_case(family, constraint, fit, network, c, seed)
        )
        rows[-1].sampled_edges = sample.num_edges
        measure(
            "filter-observed",
            lambda: _filter_case(family, constraint, sample, fit, network, c, alpha),
        )
        # Empty observed input isolates the absent scan without timing another
        # observed pass. Use the actual sample for the end-to-end FPR below.
        empty = EdgeTable(sample.source[:0], sample.target[:0], sample.occ_num[:0])
        measure(
            "filter-absent",
            lambda: _filter_case(
                family, constraint, empty, fit, network, c, alpha, True
            ),
        )
        if filter_samples:

            def fpr():
                fp = total = 0
                for offset in range(filter_samples):
                    draw = _sample_case(
                        family, constraint, fit, network, c, seed + 10000 + offset
                    )
                    result = _filter_case(
                        family, constraint, draw, fit, network, c, alpha
                    )
                    fp += result.upper.edges.num_edges
                    total += draw.num_edges
                return fp / max(total, 1)

            rate = measure("filter-fpr", fpr)
            rows[-1].false_positive_rate = rate
    except Exception as exc:
        status = "error"
        if stage == "verify":
            status = "numerical_failure"
            rows[0].status = status
        elif (
            stage == "fit" and isinstance(exc, ValueError) and "infeasible" in str(exc)
        ):
            status = "infeasible"
        rows.append(
            BenchmarkRow(
                stage=stage,
                **dims,
                status=status,
                message=f"{type(exc).__name__}: {exc}",
            )
        )
    return rows


# --- CLI commands ---


@app.command("all")
def all_command(
    nodes: Annotated[
        str, typer.Option("--nodes", help="Comma-separated node sizes.")
    ] = "100,500",
    families: Annotated[
        str, typer.Option("--families", help="Comma-separated families: me,b,w.")
    ] = "me,b,w",
    constraints: Annotated[
        str, typer.Option("--constraints", help="Comma-separated constraints.")
    ] = "strength,strength-cost,strength-edges,strength-degree,degree-events,edges-events",
    regimes: Annotated[
        str,
        typer.Option(
            "--regime", help="Comma-separated regimes: sparse,dense,saturated."
        ),
    ] = "dense",
    w_layers: Annotated[str, typer.Option("--w-layers")] = "1,4",
    pcg: Annotated[
        str,
        typer.Option(
            "--pcg",
            help="Strength-degree modes, comma-separated: " + ", ".join(PCG_MODES),
        ),
    ] = "reduced-block",
    known_pairs: Annotated[
        str, typer.Option("--known-pairs", help="Comma-separated known-pair fractions.")
    ] = "0.0,0.05,0.20",
    seed: Annotated[int, typer.Option("--seed", help="Base random seed.")] = 10_000,
    self_loops: Annotated[bool, typer.Option("--self-loops/--no-self-loops")] = False,
    filter_samples: Annotated[
        int, typer.Option("--filter-samples", help="Null samples for FPR.")
    ] = 3,
    alpha: Annotated[float, typer.Option("--alpha", help="Upper-tail alpha.")] = 0.05,
    no_memory: Annotated[
        bool, typer.Option("--no-memory", help="Skip memory profiling.")
    ] = False,
    tol_sparse: Annotated[
        float, typer.Option("--tol-sparse", help="Solver tolerance for sparse regime.")
    ] = 1e-7,
    tol_dense: Annotated[
        float, typer.Option("--tol-dense", help="Solver tolerance for dense regime.")
    ] = 1e-7,
    tol_saturated: Annotated[
        float,
        typer.Option("--tol-saturated", help="Solver tolerance for saturated regime."),
    ] = 1e-7,
    output: Annotated[Path, typer.Option("--output", "-o")] = Path(
        "benchmarks/results/e2e-modern.json"
    ),
    output_json: Annotated[
        bool, typer.Option("--json", help="Print JSON to stdout.")
    ] = False,
) -> None:
    """Run generate → fit → sample → filter-FPR benchmarks."""
    rows = run_benchmark(
        nodes=tuple(_parse_ints(nodes)),
        families=tuple(_parse_tokens(families, FAMILIES, "family")),
        constraints=tuple(_parse_tokens(constraints, CONSTRAINTS, "constraint")),
        regimes=tuple(_parse_tokens(regimes, REGIMES, "regime")),
        known_pairs=tuple(_parse_floats(known_pairs)),
        w_layers=tuple(_parse_ints(w_layers)),
        pcg_modes=tuple(_parse_tokens(pcg, PCG_MODES, "PCG mode")),
        seed=seed,
        self_loops=self_loops,
        filter_samples=filter_samples,
        alpha=alpha,
        track_memory=not no_memory,
        tol_sparse=tol_sparse,
        tol_dense=tol_dense,
        tol_saturated=tol_saturated,
    )
    _save_and_display(rows, output, output_json)


@app.command("fit")
def fit_command(
    nodes: Annotated[str, typer.Option("--nodes")] = "100,500",
    families: Annotated[str, typer.Option("--families")] = "me,b,w",
    constraints: Annotated[
        str, typer.Option("--constraints")
    ] = "strength,strength-cost,strength-edges,strength-degree,degree-events,edges-events",
    regimes: Annotated[str, typer.Option("--regime")] = "dense",
    w_layers: Annotated[str, typer.Option("--w-layers")] = "1,4",
    pcg: Annotated[
        str,
        typer.Option(
            "--pcg",
            help="Strength-degree modes, comma-separated: " + ", ".join(PCG_MODES),
        ),
    ] = "reduced-block",
    known_pairs: Annotated[str, typer.Option("--known-pairs")] = "0.0,0.05,0.20",
    seed: Annotated[int, typer.Option("--seed")] = 10_000,
    self_loops: Annotated[bool, typer.Option("--self-loops/--no-self-loops")] = False,
    no_memory: Annotated[bool, typer.Option("--no-memory")] = False,
    tol_sparse: Annotated[float, typer.Option("--tol-sparse")] = 1e-7,
    tol_dense: Annotated[float, typer.Option("--tol-dense")] = 1e-7,
    tol_saturated: Annotated[float, typer.Option("--tol-saturated")] = 1e-7,
    output: Annotated[Path, typer.Option("--output", "-o")] = Path(
        "benchmarks/results/fit-modern.json"
    ),
) -> None:
    """Run fitting and independent moment verification."""
    rows = run_benchmark(
        nodes=tuple(_parse_ints(nodes)),
        families=tuple(_parse_tokens(families, FAMILIES, "family")),
        constraints=tuple(_parse_tokens(constraints, CONSTRAINTS, "constraint")),
        regimes=tuple(_parse_tokens(regimes, REGIMES, "regime")),
        known_pairs=tuple(_parse_floats(known_pairs)),
        w_layers=tuple(_parse_ints(w_layers)),
        pcg_modes=tuple(_parse_tokens(pcg, PCG_MODES, "PCG mode")),
        seed=seed,
        self_loops=self_loops,
        filter_samples=0,
        alpha=0.05,
        track_memory=not no_memory,
        tol_sparse=tol_sparse,
        tol_dense=tol_dense,
        tol_saturated=tol_saturated,
        fit_only=True,
    )
    _save_and_display(rows, output, False)


@app.command("compare")
def compare_command(
    nodes: Annotated[str, typer.Option("--nodes")] = "500",
    families: Annotated[str, typer.Option("--families")] = "me,w",
    constraints: Annotated[str, typer.Option("--constraints")] = "strength-degree",
    seed: Annotated[int, typer.Option("--seed")] = 10_000,
    self_loops: Annotated[bool, typer.Option("--self-loops/--no-self-loops")] = False,
    no_memory: Annotated[bool, typer.Option("--no-memory")] = False,
    tol_sparse: Annotated[float, typer.Option("--tol-sparse")] = 1e-7,
    tol_dense: Annotated[float, typer.Option("--tol-dense")] = 1e-7,
    tol_saturated: Annotated[float, typer.Option("--tol-saturated")] = 1e-7,
) -> None:
    """Compare regimes side-by-side."""
    rows = run_benchmark(
        nodes=tuple(_parse_ints(nodes)),
        families=tuple(_parse_tokens(families, FAMILIES, "family")),
        constraints=tuple(_parse_tokens(constraints, CONSTRAINTS, "constraint")),
        regimes=("sparse", "dense", "saturated"),
        known_pairs=(0.0,),
        seed=seed,
        self_loops=self_loops,
        filter_samples=0,
        alpha=0.05,
        track_memory=not no_memory,
        tol_sparse=tol_sparse,
        tol_dense=tol_dense,
        tol_saturated=tol_saturated,
        fit_only=True,
    )
    _print_comparison(rows)


# --- Display ---


@app.command("micro")
def micro_command(
    nodes: Annotated[
        str, typer.Option("--nodes", help="Comma-separated node sizes.")
    ] = "100,500",
    families: Annotated[
        str, typer.Option("--families", help="Comma-separated families: me,b,w.")
    ] = "me,b,w",
    regimes: Annotated[
        str, typer.Option("--regime", help="Comma-separated regimes: sparse,dense.")
    ] = "sparse,dense",
    constraints: Annotated[
        str,
        typer.Option(
            "--constraints",
            help="Comma-separated microcanonical constraints: edges-events, "
            "degree-events, strength, strength-degree, strength-cost, strength-edges.",
        ),
    ] = "edges-events,degree-events,strength,strength-degree,strength-cost,strength-edges",
    known_pairs: Annotated[
        str, typer.Option("--known-pairs", help="Comma-separated fixed-pair fractions.")
    ] = "0.0,0.05",
    seed: Annotated[int, typer.Option("--seed", help="Base random seed.")] = 10_000,
    self_loops: Annotated[bool, typer.Option("--self-loops/--no-self-loops")] = False,
    no_memory: Annotated[
        bool, typer.Option("--no-memory", help="Skip memory profiling.")
    ] = False,
    burn_in_sweeps: Annotated[
        int,
        typer.Option(
            "--burn-in-sweeps",
            help="MCMC burn-in sweeps (degree-events / strength / strength-cost).",
        ),
    ] = 50,
    sweeps_per_sample: Annotated[
        int,
        typer.Option(
            "--sweeps-per-sample",
            help="MCMC thinning sweeps (degree-events / strength / strength-cost).",
        ),
    ] = 10,
    fit_max_iterations: Annotated[
        int,
        typer.Option("--fit-max-iterations", help="Gamma-fit bisection iterations."),
    ] = 40,
    fit_adaptation_sweeps: Annotated[
        int,
        typer.Option("--fit-adaptation-sweeps", help="Adaptation sweeps per gamma."),
    ] = 100,
    fit_estimation_sweeps: Annotated[
        int,
        typer.Option("--fit-estimation-sweeps", help="Estimation sweeps per gamma."),
    ] = 80,
    fit_samples_per_iteration: Annotated[
        int,
        typer.Option(
            "--fit-samples-per-iteration", help="Samples per gamma iteration."
        ),
    ] = 20,
    fit_batch_count: Annotated[
        int, typer.Option("--fit-batch-count", help="Batch count for SE.")
    ] = 10,
    fit_cost_tolerance: Annotated[
        float, typer.Option("--fit-cost-tolerance", help="Cost convergence tolerance.")
    ] = 5e-1,
    output: Annotated[Path, typer.Option("--output", "-o")] = Path(
        "benchmarks/results/microcanonical-bench.json"
    ),
    output_json: Annotated[
        bool, typer.Option("--json", help="Print JSON to stdout.")
    ] = False,
) -> None:
    """Benchmark the complete microcanonical route suite.

    For each family, regime, known-pair fraction, and constraint, derives
    feasible constraints from a synthetic PA-geographic network and samples
    the microcanonical model directly (no fitting).
    """
    constraint_list = tuple(_parse_tokens(constraints, CONSTRAINTS, "constraint"))
    rows: list[BenchmarkRow] = []
    _print_header()

    node_list = tuple(_parse_ints(nodes))
    family_list = tuple(_parse_tokens(families, ("me", "b", "w"), "family"))
    regime_list = tuple(_parse_tokens(regimes, ("sparse", "dense"), "regime"))
    kp_list = tuple(_parse_floats(known_pairs))

    for n_index, node_count in enumerate(node_list):
        for regime in regime_list:
            params = _regime_params(regime, node_count)
            net, gen_m = _measure(
                lambda _nc=node_count, _ni=n_index, _p=params: (
                    generate_pa_geographic_network(
                        _nc, seed=seed + _ni, self_loops=self_loops, **_p
                    )
                ),
                track_memory=not no_memory,
            )
            edges = net.edges
            e_total = edges.num_edges
            t_total = edges.total_events

            for family in family_list:
                # B layer count: must satisfy T <= M*E, and fixed occ <= M.
                layers = max(1, int(np.ceil(t_total / e_total)))
                if family == "b":
                    layers = max(layers, int(edges.occ_num.max()) if len(edges) else 1)
                layers = max(layers, 1)

                for kp_fraction in kp_list:
                    # Build fixed pairs (fraction of edges, sorted)
                    known = None
                    if kp_fraction > 0.0:
                        n_fixed = max(1, int(kp_fraction * e_total))
                        idx = np.sort(
                            np.random.default_rng(seed).choice(
                                e_total, size=n_fixed, replace=False
                            )
                        )
                        known = (
                            edges.source[idx].astype(np.uint64),
                            edges.target[idx].astype(np.uint64),
                            edges.occ_num[idx].astype(np.uint64),
                        )

                    # Derive out/in degree and strength sequences from the
                    # generated network.
                    out_deg = np.zeros(node_count, dtype=np.uint64)
                    in_deg = np.zeros(node_count, dtype=np.uint64)
                    out_str = np.zeros(node_count, dtype=np.uint64)
                    in_str = np.zeros(node_count, dtype=np.uint64)
                    for s, t, w in zip(
                        edges.source, edges.target, edges.occ_num, strict=True
                    ):
                        out_deg[int(s)] += 1
                        in_deg[int(t)] += 1
                        out_str[int(s)] += int(w)
                        in_str[int(t)] += int(w)

                    # Compute total observed cost for strength-cost constraint.
                    dists = np.sqrt(
                        (
                            net.x[edges.source.astype(int)]
                            - net.x[edges.target.astype(int)]
                        )
                        ** 2
                        + (
                            net.y[edges.source.astype(int)]
                            - net.y[edges.target.astype(int)]
                        )
                        ** 2
                    )
                    total_cost = float(np.sum(edges.occ_num.astype(np.float64) * dists))

                    for constraint in constraint_list:

                        def _sample_micro(
                            _family=family,
                            _layers=layers,
                            _e=e_total,
                            _t=t_total,
                            _known=known,
                            _sl=self_loops,
                            _seed=seed,
                            _constraint=constraint,
                            _out_deg=out_deg,
                            _in_deg=in_deg,
                            _burn_in=burn_in_sweeps,
                            _sample_sweeps=sweeps_per_sample,
                            _node_count=node_count,
                            _out_str=out_str,
                            _in_str=in_str,
                            _net=net,
                            _total_cost=total_cost,
                        ):
                            if _constraint == "edges-events":
                                kwargs: dict[str, Any] = {
                                    "ensemble": Ensemble.MICROCANONICAL,
                                    "family": _FAMILY_MAP[_family],
                                    "constraint": Constraint.EDGES_EVENTS,
                                    "node_count": _node_count,
                                    "total_events": _t,
                                    "target_edges": _e,
                                    "self_loops": _sl,
                                    "seed": _seed,
                                }
                                if _family in ("b", "w"):
                                    kwargs["layers"] = _layers
                                if _known is not None:
                                    kwargs["known_source"] = _known[0]
                                    kwargs["known_target"] = _known[1]
                                    kwargs["known_occnum"] = _known[2]
                            elif _constraint == "degree-events":
                                kwargs = {
                                    "ensemble": Ensemble.MICROCANONICAL,
                                    "family": _FAMILY_MAP[_family],
                                    "constraint": Constraint.DEGREE_EVENTS,
                                    "degree_out": _out_deg,
                                    "degree_in": _in_deg,
                                    "total_events": _t,
                                    "self_loops": _sl,
                                    "seed": _seed,
                                    "burn_in_sweeps": _burn_in,
                                    "sweeps_per_sample": _sample_sweeps,
                                }
                                if _family in ("b", "w"):
                                    kwargs["layers"] = _layers
                                if _known is not None:
                                    kwargs["known_source"] = _known[0]
                                    kwargs["known_target"] = _known[1]
                                    kwargs["known_occnum"] = _known[2]
                            elif _constraint == "strength":
                                kwargs = {
                                    "ensemble": Ensemble.MICROCANONICAL,
                                    "family": _FAMILY_MAP[_family],
                                    "constraint": Constraint.STRENGTH,
                                    "strength_out": _out_str,
                                    "strength_in": _in_str,
                                    "self_loops": _sl,
                                    "seed": _seed,
                                    "burn_in_sweeps": _burn_in,
                                    "sweeps_per_sample": _sample_sweeps,
                                }
                                if _family in ("b", "w"):
                                    kwargs["layers"] = _layers
                                if _known is not None:
                                    kwargs["known_source"] = _known[0]
                                    kwargs["known_target"] = _known[1]
                                    kwargs["known_occnum"] = _known[2]
                            elif _constraint == "strength-degree":
                                # Fixed-(s,k): extras-first constructor + exact
                                # degree-fiber trace (no fit).
                                kwargs = {
                                    "ensemble": Ensemble.MICROCANONICAL,
                                    "family": _FAMILY_MAP[_family],
                                    "constraint": Constraint.STRENGTH_DEGREE,
                                    "strength_out": _out_str,
                                    "strength_in": _in_str,
                                    "degree_out": _out_deg,
                                    "degree_in": _in_deg,
                                    "self_loops": _sl,
                                    "seed": _seed,
                                    "burn_in_sweeps": _burn_in,
                                    "sweeps_per_sample": _sample_sweeps,
                                }
                                if _family in ("b", "w"):
                                    kwargs["layers"] = _layers
                                if _known is not None:
                                    kwargs["known_source"] = _known[0]
                                    kwargs["known_target"] = _known[1]
                                    kwargs["known_occnum"] = _known[2]
                            elif _constraint == "strength-edges":
                                kwargs = {
                                    "ensemble": Ensemble.MICROCANONICAL,
                                    "family": _FAMILY_MAP[_family],
                                    "constraint": Constraint.STRENGTH_EDGES,
                                    "strength_out": _out_str,
                                    "strength_in": _in_str,
                                    "target_edges": _e,
                                    "self_loops": _sl,
                                    "seed": _seed,
                                    "burn_in_sweeps": _burn_in,
                                    "sweeps_per_sample": _sample_sweeps,
                                }
                                if _family in ("b", "w"):
                                    kwargs["layers"] = _layers
                                if _known is not None:
                                    kwargs["known_source"] = _known[0]
                                    kwargs["known_target"] = _known[1]
                                    kwargs["known_occnum"] = _known[2]
                            elif _constraint == "strength-cost":
                                # Observed total cost from the synthetic network.
                                kwargs = {
                                    "ensemble": Ensemble.MICROCANONICAL,
                                    "family": _FAMILY_MAP[_family],
                                    "constraint": Constraint.STRENGTH_COST,
                                    "strength_out": _out_str,
                                    "strength_in": _in_str,
                                    "coord_x": _net.x,
                                    "coord_y": _net.y,
                                    "target_cost": _total_cost,
                                    "self_loops": _sl,
                                    "seed": _seed,
                                    "burn_in_sweeps": _burn_in,
                                    "sweeps_per_sample": _sample_sweeps,
                                    "adaptation_sweeps": fit_adaptation_sweeps,
                                    "estimation_sweeps": fit_estimation_sweeps,
                                    "samples_per_iteration": fit_samples_per_iteration,
                                    "max_iterations": fit_max_iterations,
                                    "absolute_cost_tolerance": fit_cost_tolerance,
                                    "relative_cost_tolerance": fit_cost_tolerance,
                                    "confidence_multiplier": 2.09,
                                    "batch_count": fit_batch_count,
                                }
                                if _family in ("b", "w"):
                                    kwargs["layers"] = _layers
                                if _known is not None:
                                    kwargs["known_source"] = _known[0]
                                    kwargs["known_target"] = _known[1]
                                    kwargs["known_occnum"] = _known[2]
                            if _constraint == "strength-cost":
                                # Use the detailed route to capture gamma-fit
                                # diagnostics.
                                detailed = sample_model_detailed(**kwargs)
                                return detailed.edges, detailed.diagnostics
                            return sample_model(**kwargs), None

                        try:
                            (sample, sc_diag), m = _measure(
                                _sample_micro, track_memory=not no_memory
                            )
                        except Exception as exc:  # noqa: BLE001 - benchmark reports failures
                            rows.append(
                                BenchmarkRow(
                                    stage="microcanonical-sample",
                                    node_count=node_count,
                                    family=family,
                                    constraint=constraint,
                                    self_loops=self_loops,
                                    regime=regime,
                                    known_pair_fraction=kp_fraction,
                                    wall_seconds=0.0,
                                    cpu_seconds=0.0,
                                    parallel_factor=1.0,
                                    memory_python_peak_mb=0.0,
                                    memory_rss_peak_mb=0.0,
                                    sampled_edges=None,
                                    status="error",
                                    message=f"failed: {exc}",
                                )
                            )
                            typer.echo(f"ERROR {family}/{regime}: {exc}", err=True)
                            continue

                        ok = (
                            sample.num_edges == e_total
                            and sample.total_events == t_total
                        )
                        if constraint == "degree-events":
                            # Verify exact out/in degree recovery
                            out_s = np.zeros(node_count, dtype=np.uint64)
                            in_s = np.zeros(node_count, dtype=np.uint64)
                            for s, t in zip(sample.source, sample.target, strict=True):
                                out_s[int(s)] += 1
                                in_s[int(t)] += 1
                            ok = ok and bool(
                                (out_s == out_deg).all() and (in_s == in_deg).all()
                            )
                        if constraint == "strength-degree":
                            # Fixed-(s,k): exact strengths AND exact degrees.
                            out_s = np.zeros(node_count, dtype=np.uint64)
                            in_s = np.zeros(node_count, dtype=np.uint64)
                            for s, t, w in zip(
                                sample.source,
                                sample.target,
                                sample.occ_num,
                                strict=True,
                            ):
                                out_s[int(s)] += int(w)
                                in_s[int(t)] += int(w)
                            ok = ok and bool(
                                (out_s == out_str).all() and (in_s == in_str).all()
                            )
                            out_k = np.zeros(node_count, dtype=np.uint64)
                            in_k = np.zeros(node_count, dtype=np.uint64)
                            for s, t in zip(sample.source, sample.target, strict=True):
                                out_k[int(s)] += 1
                                in_k[int(t)] += 1
                            ok = ok and bool(
                                (out_k == out_deg).all() and (in_k == in_deg).all()
                            )
                        if constraint == "strength-edges":
                            out_s = np.zeros(node_count, dtype=np.uint64)
                            in_s = np.zeros(node_count, dtype=np.uint64)
                            for s, t, w in zip(
                                sample.source,
                                sample.target,
                                sample.occ_num,
                                strict=True,
                            ):
                                out_s[int(s)] += int(w)
                                in_s[int(t)] += int(w)
                            ok = (
                                sample.num_edges == e_total
                                and sample.total_events == t_total
                                and bool((out_s == out_str).all())
                                and bool((in_s == in_str).all())
                            )
                        if constraint in ("strength", "strength-cost"):
                            # Strength case: edge count is not fixed; only total
                            # occupation (T = sum of strengths) and the exact
                            # out/in strength sequences are constrained.
                            out_s = np.zeros(node_count, dtype=np.uint64)
                            in_s = np.zeros(node_count, dtype=np.uint64)
                            for s, t, w in zip(
                                sample.source,
                                sample.target,
                                sample.occ_num,
                                strict=True,
                            ):
                                out_s[int(s)] += int(w)
                                in_s[int(t)] += int(w)
                            ok = sample.total_events == t_total and bool(
                                (out_s == out_str).all() and (in_s == in_str).all()
                            )
                            if constraint == "strength-cost":
                                # Report sampled cost vs target.  Cost of an edge
                                # is the Euclidean distance between its endpoints.
                                src_idx = sample.source.astype(np.int64)
                                tgt_idx = sample.target.astype(np.int64)
                                sampled_cost = float(
                                    np.sum(
                                        sample.occ_num.astype(np.float64)
                                        * np.hypot(
                                            net.x[src_idx] - net.x[tgt_idx],
                                            net.y[src_idx] - net.y[tgt_idx],
                                        )
                                    )
                                )
                                ok = ok and bool(
                                    abs(sampled_cost - total_cost)
                                    <= 5.0 * fit_cost_tolerance * max(total_cost, 1.0)
                                )
                        row_kwargs: dict[str, Any] = {
                            "stage": "microcanonical-sample",
                            "node_count": node_count,
                            "family": family,
                            "constraint": constraint,
                            "self_loops": self_loops,
                            "regime": regime,
                            "known_pair_fraction": kp_fraction,
                            "wall_seconds": m.wall_seconds,
                            "cpu_seconds": m.cpu_seconds,
                            "parallel_factor": m.parallel_factor,
                            "memory_python_peak_mb": m.memory_python_peak_mb,
                            "memory_rss_peak_mb": m.memory_rss_peak_mb,
                            "sampled_edges": sample.num_edges,
                            "status": "ok" if ok else "error",
                            "message": (
                                f"exact_E={sample.num_edges} exact_T={sample.total_events} "
                                f"layers={layers}"
                            ),
                        }
                        if sc_diag is not None:
                            row_kwargs.update(
                                {
                                    "gamma": sc_diag.gamma,
                                    "expected_cost": sc_diag.expected_cost,
                                    "expected_cost_se": sc_diag.expected_cost_standard_error,
                                    "observed_cost": sc_diag.observed_cost,
                                    "cost_err": sc_diag.cost_residual,
                                    "gamma_converged": sc_diag.converged,
                                    "gamma_iterations": sc_diag.iterations,
                                }
                            )
                            row_kwargs["message"] += (
                                f" gamma={sc_diag.gamma:.4f} "
                                f"exp_cost={sc_diag.expected_cost:.3f} "
                                f"resid={sc_diag.cost_residual:.3f}"
                            )
                        rows.append(BenchmarkRow(**row_kwargs))
                        if ok:
                            typer.echo(_format_row(rows[-1]), err=True)
                        else:
                            typer.echo(
                                f"ERROR {family}/{regime}: E,T mismatch", err=True
                            )

    _save_and_display(rows, output, output_json)


@app.command("matrix")
def matrix_command(
    nodes: Annotated[
        str, typer.Option("--nodes", help="Comma-separated node sizes.")
    ] = "100,500,1000",
    families: Annotated[
        str, typer.Option("--families", help="Comma-separated families: me,b,w.")
    ] = "me,b,w",
    regimes: Annotated[
        str, typer.Option("--regime", help="Comma-separated regimes: sparse,dense.")
    ] = "sparse,dense",
    constraints: Annotated[
        str,
        typer.Option(
            "--constraints",
            help="Comma-separated constraints: strength, strength-cost.",
        ),
    ] = "strength,strength-cost",
    self_loops: Annotated[bool, typer.Option("--self-loops/--no-self-loops")] = False,
    seed: Annotated[int, typer.Option("--seed", help="Base random seed.")] = 42,
    no_memory: Annotated[
        bool, typer.Option("--no-memory", help="Skip memory profiling.")
    ] = False,
    burn_in_sweeps: Annotated[
        int,
        typer.Option("--burn-in-sweeps", help="MCMC burn-in sweeps."),
    ] = 50,
    sweeps_per_sample: Annotated[
        int,
        typer.Option("--sweeps-per-sample", help="MCMC thinning sweeps."),
    ] = 10,
    fit_adaptation_sweeps: Annotated[
        int,
        typer.Option("--fit-adaptation-sweeps", help="Adaptation sweeps per gamma."),
    ] = 100,
    fit_estimation_sweeps: Annotated[
        int,
        typer.Option("--fit-estimation-sweeps", help="Estimation sweeps per gamma."),
    ] = 80,
    fit_samples_per_iteration: Annotated[
        int,
        typer.Option(
            "--fit-samples-per-iteration", help="Samples per gamma iteration."
        ),
    ] = 20,
    fit_max_iterations: Annotated[
        int,
        typer.Option("--fit-max-iterations", help="Gamma-fit bisection iterations."),
    ] = 40,
    fit_batch_count: Annotated[
        int, typer.Option("--fit-batch-count", help="Batch count for SE.")
    ] = 10,
    fit_cost_tolerance: Annotated[
        float,
        typer.Option("--fit-cost-tolerance", help="Cost convergence tolerance."),
    ] = 5e-1,
    output: Annotated[Path, typer.Option("--output", "-o")] = Path(
        "benchmarks/results/microcanonical-bench-matrix.json"
    ),
    output_json: Annotated[
        bool, typer.Option("--json", help="Print JSON to stdout.")
    ] = False,
) -> None:
    """Benchmark the microcanonical fixed-strength sampler matrix.

    For each family, node count, regime, and constraint type, derives
    feasible constraints from a synthetic PA-geographic network and
    samples the microcanonical model directly via the low-level pyo3
    bench bindings.  Captures per-stage timings and MCMC metrics
    (\u00a735).
    """
    allowed_constraints = ("strength", "strength-cost")
    _ = _parse_tokens(constraints, allowed_constraints, "constraint")
    # _parse_tokens already raises for bad tokens, but we need the list.
    constraint_list = tuple(
        p.strip().lower() for p in constraints.split(",") if p.strip()
    )
    rows: list[BenchmarkRow] = []
    _print_header()

    node_list = tuple(_parse_ints(nodes))
    family_list = tuple(_parse_tokens(families, ("me", "b", "w"), "family"))
    regime_list = tuple(_parse_tokens(regimes, ("sparse", "dense"), "regime"))

    # Map family name to the uppercase string expected by pyo3 bindings.
    _family_upper_map: dict[str, str] = {"me": "ME", "b": "B", "w": "W"}

    for n_index, node_count in enumerate(node_list):
        for regime in regime_list:
            params = _regime_params(regime, node_count)
            net, _gen_m = _measure(
                lambda _nc=node_count, _ni=n_index, _p=params: (
                    generate_pa_geographic_network(
                        _nc, seed=seed + _ni, self_loops=self_loops, **_p
                    )
                ),
                track_memory=not no_memory,
            )
            edges = net.edges
            e_total = edges.num_edges
            t_total = edges.total_events

            # Derive out/in strength sequences from the generated network.
            out_str = np.zeros(node_count, dtype=np.uint64)
            in_str = np.zeros(node_count, dtype=np.uint64)
            for s, t, w in zip(edges.source, edges.target, edges.occ_num, strict=True):
                out_str[int(s)] += int(w)
                in_str[int(t)] += int(w)

            # Compute distances for cost constraint.
            dists = np.sqrt(
                (net.x[edges.source.astype(int)] - net.x[edges.target.astype(int)]) ** 2
                + (net.y[edges.source.astype(int)] - net.y[edges.target.astype(int)])
                ** 2
            )
            total_cost = float(np.sum(edges.occ_num.astype(np.float64) * dists))

            for family in family_list:
                # Layer count: must satisfy T <= M*E, and fixed occ <= M.
                layers = max(1, int(np.ceil(t_total / e_total)))
                if family == "b":
                    layers = max(layers, int(edges.occ_num.max()) if len(edges) else 1)
                layers = max(layers, 1)

                family_upper = _family_upper_map[family]

                for constraint in constraint_list:

                    def _bench(
                        _family_upper=family_upper,
                        _out_str=out_str,
                        _in_str=in_str,
                        _sl=self_loops,
                        _layers=layers,
                        _burn_in=burn_in_sweeps,
                        _sample_sweeps=sweeps_per_sample,
                        _seed=seed,
                        _constraint=constraint,
                        _net=net,
                        _total_cost=total_cost,
                        _fa=fit_adaptation_sweeps,
                        _fe=fit_estimation_sweeps,
                        _fs=fit_samples_per_iteration,
                        _fmi=fit_max_iterations,
                        _fct=fit_cost_tolerance,
                        _fbc=fit_batch_count,
                    ):
                        _out_str = _out_str.copy()
                        _in_str = _in_str.copy()
                        import menobis._menobis as _m

                        if _constraint == "strength":
                            return _m.bench_fixed_strength(
                                _family_upper,
                                _out_str,
                                _in_str,
                                _sl,
                                np.array([], dtype=np.uint64),
                                np.array([], dtype=np.uint64),
                                np.array([], dtype=np.uint64),
                                _layers,
                                _burn_in,
                                _sample_sweeps,
                                _seed,
                            )
                        return _m.bench_fixed_strength_with_cost(
                            _family_upper,
                            _out_str,
                            _in_str,
                            _net.x,
                            _net.y,
                            _total_cost,
                            _sl,
                            np.array([], dtype=np.uint64),
                            np.array([], dtype=np.uint64),
                            np.array([], dtype=np.uint64),
                            _layers,
                            _fa,
                            _fe,
                            _fs,
                            _fmi,
                            _fct,
                            _fct,
                            2.09,
                            _fbc,
                            _burn_in,
                            _sample_sweeps,
                            _seed,
                        )

                    try:
                        (sources, targets, occ_nums, metrics), m = _measure(
                            _bench, track_memory=not no_memory
                        )
                    except Exception as exc:  # benchmark error capture
                        rows.append(
                            BenchmarkRow(
                                stage="microcanonical-matrix",
                                node_count=node_count,
                                family=family,
                                constraint=constraint,
                                self_loops=self_loops,
                                regime=regime,
                                known_pair_fraction=0.0,
                                wall_seconds=0.0,
                                cpu_seconds=0.0,
                                parallel_factor=1.0,
                                memory_python_peak_mb=0.0,
                                memory_rss_peak_mb=0.0,
                                sampled_edges=None,
                                status="error",
                                message=f"failed: {exc}",
                            )
                        )
                        typer.echo(
                            f"ERROR {family}/{regime}/{constraint}: {exc}",
                            err=True,
                        )
                        continue

                    # Unpack metrics (10-element tuple for strength,
                    # 12-element for strength-cost).
                    (
                        construction_time_s,
                        repair_time_s,
                        repair_steps,
                        repair_restarts,
                        occupied_pairs,
                        mcmc_proposals,
                        mcmc_accepted,
                        mcmc_held,
                        mcmc_time_s,
                        final_sampling_time_s,
                    ) = metrics[:10]
                    gamma_fit_time_s: float | None = None
                    cost_ess: float | None = None
                    if constraint == "strength-cost" and len(metrics) >= 12:
                        gamma_fit_time_s = float(metrics[10])  # type: ignore[assignment]
                        cost_ess = float(metrics[11])  # type: ignore[assignment]

                    # Verify exact strength recovery.
                    sampled_out = np.zeros(node_count, dtype=np.uint64)
                    sampled_in = np.zeros(node_count, dtype=np.uint64)
                    for s, t, w in zip(sources, targets, occ_nums, strict=True):
                        sampled_out[int(s)] += int(w)
                        sampled_in[int(t)] += int(w)
                    max_s_out_err = float(
                        np.max(
                            np.abs(
                                sampled_out.astype(np.int64) - out_str.astype(np.int64)
                            )
                        )
                    )
                    max_s_in_err = float(
                        np.max(
                            np.abs(
                                sampled_in.astype(np.int64) - in_str.astype(np.int64)
                            )
                        )
                    )
                    max_s_err = max(max_s_out_err, max_s_in_err)
                    ok = max_s_err == 0 and sum(occ_nums) == t_total

                    structurally_valid_proposals_per_sec = (
                        (mcmc_proposals - mcmc_held) / mcmc_time_s
                        if mcmc_time_s > 0
                        else 0.0
                    )
                    accepted_transitions_per_sec = (
                        mcmc_accepted / mcmc_time_s if mcmc_time_s > 0 else 0.0
                    )

                    row_kwargs: dict[str, Any] = {
                        "stage": "microcanonical-matrix",
                        "node_count": node_count,
                        "family": family,
                        "constraint": constraint,
                        "self_loops": self_loops,
                        "regime": regime,
                        "known_pair_fraction": 0.0,
                        "wall_seconds": m.wall_seconds,
                        "cpu_seconds": m.cpu_seconds,
                        "parallel_factor": m.parallel_factor,
                        "memory_python_peak_mb": m.memory_python_peak_mb,
                        "memory_rss_peak_mb": m.memory_rss_peak_mb,
                        "sampled_edges": len(sources),
                        "status": "ok" if ok else "error",
                        "message": (
                            f"exact_T={sum(occ_nums)} "
                            f"layers={layers} "
                            f"max_s_err={max_s_err}"
                        ),
                        "construction_time_s": construction_time_s,
                        "repair_time_s": repair_time_s,
                        "repair_steps": repair_steps,
                        "repair_restarts": repair_restarts,
                        "occupied_pairs": occupied_pairs,
                        "mcmc_proposals": mcmc_proposals,
                        "mcmc_accepted": mcmc_accepted,
                        "mcmc_held": mcmc_held,
                        "mcmc_time_s": mcmc_time_s,
                        "final_sampling_time_s": final_sampling_time_s,
                        "gamma_fit_time_s": gamma_fit_time_s,
                        "cost_ess": cost_ess,
                        "structurally_valid_proposals_per_sec": (
                            structurally_valid_proposals_per_sec
                        ),
                        "accepted_transitions_per_sec": (accepted_transitions_per_sec),
                    }
                    rows.append(BenchmarkRow(**row_kwargs))
                    if ok:
                        typer.echo(_format_row(rows[-1]), err=True)
                    else:
                        typer.echo(
                            f"ERROR {family}/{regime}/{constraint}: "
                            f"strength mismatch (max_s_err={max_s_err})",
                            err=True,
                        )

    _save_and_display(rows, output, output_json)


def _save_and_display(
    rows: list[BenchmarkRow], output: Path, output_json: bool
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = [asdict(row) for row in rows]
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if output_json:
        typer.echo(json.dumps(payload, indent=2))
    else:
        _print_summary(rows)
        typer.echo(f"\nResults: {output}", err=True)


def _print_summary(rows: list[BenchmarkRow]) -> None:
    """Print summary totals after streaming rows."""
    converged_count = sum(
        1 for r in rows if r.converged is True and r.certified is not False
    )
    # The fit row carries verification failures too.
    error_count = sum(
        1 for r in rows if r.stage != "verify" and r.status not in ("ok", "boundary")
    )
    total_wall = sum(r.wall_seconds for r in rows)
    typer.echo(
        f"\nTotals: {len(rows)} rows | {converged_count} converged | {error_count} errors | wall={total_wall:.1f}s",
        err=True,
    )


def _print_comparison(rows: list[BenchmarkRow]) -> None:
    """Print regime comparison."""
    fit_rows = [r for r in rows if r.stage == "fit"]
    by_key: dict[tuple, list[BenchmarkRow]] = {}
    for row in fit_rows:
        key = (row.node_count, row.family, row.constraint, row.layers)
        by_key.setdefault(key, []).append(row)

    for key, group in sorted(by_key.items()):
        n, fam, con, layers = key
        typer.echo(f"\nRegime Comparison (N={n}, {fam}, M={layers}, {con}):", err=True)
        for row in sorted(group, key=lambda r: r.regime):
            par_str = f"x{row.parallel_factor:.1f} par"
            iters_str = f"{row.iterations} iters" if row.iterations else "—"
            s_err = (
                f"max_s={row.max_s_out_err:.2e}"
                if row.max_s_out_err is not None
                else ""
            )
            typer.echo(
                f"  {row.regime:<10} {row.wall_seconds:.3f}s  {par_str}  {iters_str}  {s_err}",
                err=True,
            )


# --- Parsing helpers ---


def _parse_ints(value: str) -> list[int]:
    result = [int(p.strip()) for p in value.split(",") if p.strip()]
    if not result:
        raise typer.BadParameter("expected at least one integer")
    return result


def _parse_floats(value: str) -> list[float]:
    result = [float(p.strip()) for p in value.split(",") if p.strip()]
    if not result:
        raise typer.BadParameter("expected at least one float")
    return result


def _parse_tokens(value: str, allowed: tuple[str, ...], name: str) -> list[str]:
    result = [p.strip().lower() for p in value.split(",") if p.strip()]
    if not result:
        raise typer.BadParameter(f"expected at least one {name}")
    bad = sorted(set(result) - set(allowed))
    if bad:
        raise typer.BadParameter(f"unknown {name}: {','.join(bad)}")
    return result


if __name__ == "__main__":
    app()
