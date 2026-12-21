"""Seeded graph generation samplers backed by Rust kernels."""

import numpy as np
from numpy.typing import NDArray

import menobis._menobis as _menobis
from menobis.data.frames import EdgeTable, ProbabilityTable
from menobis.models.types import (
    StrengthCostDiagnostics,
    StrengthCostFit,
    StrengthDegreeFit,
    StrengthEdgesFit,
)
from menobis.models.validation import validate_hard_count, validate_rate_pair


def _edge_table_from_lists(
    sources: list[int], targets: list[int], occ_nums: list[int]
) -> EdgeTable:
    return EdgeTable(
        source=np.asarray(sources, dtype=np.uint64),
        target=np.asarray(targets, dtype=np.uint64),
        occ_num=np.asarray(occ_nums, dtype=np.uint64),
    )


def _sample_native(function_name: str, *args: object) -> EdgeTable:
    """Call a native sampler and normalize its edge-list output."""
    sources, targets, occ_nums = getattr(_menobis, function_name)(*args)
    return _edge_table_from_lists(sources, targets, occ_nums)


def _as_float_list(values: NDArray[np.floating]) -> list[float]:
    return np.asarray(values, dtype=np.float64).tolist()


def _as_int_list(values: NDArray[np.integer]) -> list[int]:
    return np.asarray(values, dtype=np.int64).tolist()


def _sample_strength_cost_poisson(
    fit: StrengthCostFit,
    coord_x: NDArray[np.floating],
    coord_y: NDArray[np.floating],
    *,
    seed: int = 0,
) -> EdgeTable:
    """Sample from the strength-cost ME model using Euclidean coordinate costs."""
    x_coord = np.asarray(coord_x, dtype=np.float64)
    y_coord = np.asarray(coord_y, dtype=np.float64)
    sources, targets, occ_nums = _menobis.sample_strength_cost_poisson_coordinates(
        fit.x.tolist(),
        fit.y.tolist(),
        fit.gamma,
        x_coord.tolist(),
        y_coord.tolist(),
        fit.self_loops,
        seed,
    )
    return _edge_table_from_lists(sources, targets, occ_nums)


def _sample_edges_events(
    node_count: int,
    q: float,
    occupation: float,
    family: str,
    *,
    layers: int = 1,
    self_loops: bool = True,
    seed: int = 0,
) -> EdgeTable:
    """Sample the symmetric EDGES_EVENTS model from fitted multipliers.

    Every candidate pair draws from the same zero-inflated distribution
    with positive-support parameter `q` and global occupation probability.
    """
    sources, targets, occ_nums = _menobis.sample_edges_events(
        int(node_count),
        float(q),
        float(occupation),
        family,
        int(layers),
        bool(self_loops),
        int(seed),
    )
    return _edge_table_from_lists(sources, targets, occ_nums)


def _sample_strength_fixed_strength_mcmc(
    *,
    family: str,
    strength_out: NDArray[np.integer],
    strength_in: NDArray[np.integer],
    self_loops: bool = True,
    known_source: NDArray[np.integer] | None = None,
    known_target: NDArray[np.integer] | None = None,
    known_occnum: NDArray[np.integer] | None = None,
    layers: int = 1,
    seed: int = 0,
    burn_in_sweeps: int = 50,
    sweeps_per_sample: int = 10,
) -> EdgeTable:
    """Microcanonical fixed-strength sampler via the 4-cycle Metropolis chain.

    Uses the generic occupied-cell 4-cycle MCMC backend on the compressed
    residual state.  Exact strength preservation.
    """
    import menobis._menobis as _menobis

    s_out = np.asarray(strength_out, dtype=np.uint64).tolist()
    s_in = np.asarray(strength_in, dtype=np.uint64).tolist()

    f_src = (
        np.asarray(known_source, dtype=np.uint64).tolist()
        if known_source is not None
        else []
    )
    f_tgt = (
        np.asarray(known_target, dtype=np.uint64).tolist()
        if known_target is not None
        else []
    )
    f_occ = (
        np.asarray(known_occnum, dtype=np.uint64).tolist()
        if known_occnum is not None
        else []
    )

    sources, targets, occ_nums = _menobis.sample_fixed_strength(
        family,
        s_out,
        s_in,
        bool(self_loops),
        f_src,
        f_tgt,
        f_occ,
        int(layers),
        int(burn_in_sweeps),
        int(sweeps_per_sample),
        int(seed),
    )
    return EdgeTable(
        source=np.asarray(sources, dtype=np.uint64),
        target=np.asarray(targets, dtype=np.uint64),
        occ_num=np.asarray(occ_nums, dtype=np.uint64),
    )


def _sample_fixed_strength_edges_mcmc(
    *,
    family: str,
    strength_out: NDArray[np.integer],
    strength_in: NDArray[np.integer],
    target_edges: int,
    self_loops: bool = True,
    known_source: NDArray[np.integer] | None = None,
    known_target: NDArray[np.integer] | None = None,
    known_occnum: NDArray[np.integer] | None = None,
    layers: int = 1,
    seed: int = 0,
    burn_in_sweeps: int = 50,
    sweeps_per_sample: int = 10,
) -> EdgeTable:
    """Microcanonical fixed-strength + fixed-edge-count sampler.

    Rust residualizes fixed pairs exactly once (strengths, domain
    exclusion, edge-target subtraction) and merges positive fixed pairs
    back into the full network.  The output carries exact full strengths
    and the exact full occupied-pair count.
    """
    import menobis._menobis as _menobis

    s_out = np.asarray(strength_out, dtype=np.uint64).tolist()
    s_in = np.asarray(strength_in, dtype=np.uint64).tolist()
    f_src = (
        np.asarray(known_source, dtype=np.uint64).tolist()
        if known_source is not None
        else []
    )
    f_tgt = (
        np.asarray(known_target, dtype=np.uint64).tolist()
        if known_target is not None
        else []
    )
    f_occ = (
        np.asarray(known_occnum, dtype=np.uint64).tolist()
        if known_occnum is not None
        else []
    )
    sources, targets, occ_nums = _menobis.sample_fixed_strength_edges(
        family,
        s_out,
        s_in,
        int(target_edges),
        bool(self_loops),
        f_src,
        f_tgt,
        f_occ,
        int(layers),
        int(burn_in_sweeps),
        int(sweeps_per_sample),
        int(seed),
    )
    return EdgeTable(
        source=np.asarray(sources, dtype=np.uint64),
        target=np.asarray(targets, dtype=np.uint64),
        occ_num=np.asarray(occ_nums, dtype=np.uint64),
    )


def _sample_fixed_strength_degree_mcmc(
    *,
    family: str,
    strength_out: NDArray[np.integer],
    strength_in: NDArray[np.integer],
    degree_out: NDArray[np.integer],
    degree_in: NDArray[np.integer],
    self_loops: bool = True,
    known_source: NDArray[np.integer] | None = None,
    known_target: NDArray[np.integer] | None = None,
    known_occnum: NDArray[np.integer] | None = None,
    layers: int = 1,
    seed: int = 0,
    burn_in_sweeps: int = 50,
    sweeps_per_sample: int = 10,
) -> EdgeTable:
    """Microcanonical fixed-strength + fixed-degree sampler (s,k).

    Rust residualizes fixed pairs exactly once (strengths, domain
    exclusion, degree subtraction), constructs an exact ``D = 0`` state
    with the extras-first constructor, burn-in/thins with the exact
    capped first-return degree trace, and merges positive fixed pairs
    back.  The output carries exact full strengths and exact full
    degrees.
    """
    import menobis._menobis as _menobis

    s_out = np.asarray(strength_out, dtype=np.uint64).tolist()
    s_in = np.asarray(strength_in, dtype=np.uint64).tolist()
    d_out = np.asarray(degree_out, dtype=np.uint32).tolist()
    d_in = np.asarray(degree_in, dtype=np.uint32).tolist()
    f_src = (
        np.asarray(known_source, dtype=np.uint64).tolist()
        if known_source is not None
        else []
    )
    f_tgt = (
        np.asarray(known_target, dtype=np.uint64).tolist()
        if known_target is not None
        else []
    )
    f_occ = (
        np.asarray(known_occnum, dtype=np.uint64).tolist()
        if known_occnum is not None
        else []
    )
    sources, targets, occ_nums = _menobis.sample_fixed_strength_degree(
        family,
        s_out,
        s_in,
        d_out,
        d_in,
        bool(self_loops),
        f_src,
        f_tgt,
        f_occ,
        int(layers),
        int(burn_in_sweeps),
        int(sweeps_per_sample),
        int(seed),
    )
    return EdgeTable(
        source=np.asarray(sources, dtype=np.uint64),
        target=np.asarray(targets, dtype=np.uint64),
        occ_num=np.asarray(occ_nums, dtype=np.uint64),
    )


def _sample_strength_fixed_strength_cost_mcmc(
    *,
    family: str,
    strength_out: NDArray[np.integer],
    strength_in: NDArray[np.integer],
    coord_x: NDArray[np.floating],
    coord_y: NDArray[np.floating],
    observed_total_cost: float,
    self_loops: bool = True,
    known_source: NDArray[np.integer] | None = None,
    known_target: NDArray[np.integer] | None = None,
    known_occnum: NDArray[np.integer] | None = None,
    layers: int = 1,
    seed: int = 0,
    burn_in_sweeps: int = 50,
    sweeps_per_sample: int = 10,
    adaptation_sweeps: int = 50,
    estimation_sweeps: int = 50,
    samples_per_iteration: int = 5,
    max_iterations: int = 30,
    absolute_cost_tolerance: float = 1e-3,
    relative_cost_tolerance: float = 1e-3,
    confidence_multiplier: float = 2.09,
    batch_count: int = 20,
) -> tuple[EdgeTable, StrengthCostDiagnostics]:
    """Microcanonical fixed-strength + expected-cost sampler.

    Fits gamma via stochastic bisection, then draws one sample at the
    fitted gamma.

    Args:
        family: "ME", "B", or "W".
        strength_out: Exact outgoing strength per node.
        strength_in: Exact incoming strength per node.
        coord_x: X coordinates for Euclidean cost.
        coord_y: Y coordinates for Euclidean cost.
        observed_total_cost: Target total cost.
        self_loops: Whether self-loops are allowed.
        known_source: Sources of fixed pairs.
        known_target: Targets of fixed pairs.
        known_occnum: Occupations of fixed pairs.
        layers: Layer count M for B/W.
        seed: Random seed.
        burn_in_sweeps: Burn-in sweeps after gamma is set.
        sweeps_per_sample: Thinning sweeps for final sample.
            Sweeps for gamma fitting adaptation.
        adaptation_sweeps: Adaptation sweeps per gamma change.
        estimation_sweeps: Estimation sweeps per iteration.
        samples_per_iteration: Cost samples per iteration.
        max_iterations: Maximum bisection iterations.
        absolute_cost_tolerance: Absolute convergence tolerance.
        relative_cost_tolerance: Relative convergence tolerance.
        confidence_multiplier: SE multiplier for convergence.
        batch_count: Number of batches for batch-means SE.

    Returns:
        Tuple of (EdgeTable with exact strength preservation, gamma-fit
        diagnostics).
    """
    import menobis._menobis as _menobis

    s_out = np.asarray(strength_out, dtype=np.uint64).tolist()
    s_in = np.asarray(strength_in, dtype=np.uint64).tolist()
    c_x = np.asarray(coord_x, dtype=np.float64).tolist()
    c_y = np.asarray(coord_y, dtype=np.float64).tolist()

    f_src = (
        np.asarray(known_source, dtype=np.uint64).tolist()
        if known_source is not None
        else []
    )
    f_tgt = (
        np.asarray(known_target, dtype=np.uint64).tolist()
        if known_target is not None
        else []
    )
    f_occ = (
        np.asarray(known_occnum, dtype=np.uint64).tolist()
        if known_occnum is not None
        else []
    )

    (
        sources,
        targets,
        occ_nums,
        (
            gamma,
            exp_cost,
            se,
            converged,
            obs_cost,
            residual,
            props,
            accs,
            iterations,
            fixed_cost,
        ),
    ) = _menobis.sample_fixed_strength_with_cost(
        family,
        s_out,
        s_in,
        c_x,
        c_y,
        float(observed_total_cost),
        bool(self_loops),
        f_src,
        f_tgt,
        f_occ,
        int(layers),
        int(adaptation_sweeps),
        int(estimation_sweeps),
        int(samples_per_iteration),
        int(max_iterations),
        float(absolute_cost_tolerance),
        float(relative_cost_tolerance),
        float(confidence_multiplier),
        int(batch_count),
        int(burn_in_sweeps),
        int(sweeps_per_sample),
        int(seed),
    )
    edges = EdgeTable(
        source=np.asarray(sources, dtype=np.uint64),
        target=np.asarray(targets, dtype=np.uint64),
        occ_num=np.asarray(occ_nums, dtype=np.uint64),
    )
    diagnostics = StrengthCostDiagnostics(
        gamma=float(gamma),
        # Residual-scale estimate; the detailed public level publishes the
        # full-scale expectation as
        # expected_cost = expected_cost_estimate + fixed_cost.
        expected_cost_estimate=float(exp_cost),
        expected_cost_standard_error=float(se),
        observed_cost=float(obs_cost),
        residual=float(residual),
        converged=bool(converged),
        iterations=int(iterations),
        proposals=int(props),
        accepted=int(accs),
        fixed_cost=float(fixed_cost),
    )
    return edges, diagnostics


def _sample_me_fixed_et_explicit(
    admissible_sources: NDArray[np.uint64],
    admissible_targets: NDArray[np.uint64],
    residual_edges: int,
    residual_total: int,
    *,
    seed: int = 0,
) -> EdgeTable:
    """Exact ME microcanonical sampler on an explicit admissible-pair set.

    Used when masks or fixed pairs reduce the admissible domain.  The
    caller is responsible for computing residual E and T by subtracting
    fixed-pair contributions, and for merging fixed pairs afterwards.

    Args:
        admissible_sources: Source nodes of admissible (free) pairs.
        admissible_targets: Target nodes of admissible (free) pairs.
        residual_edges: Number of occupied pairs E in the residual graph.
        residual_total: Total occupation T in the residual graph.
        seed: Random seed.

    Returns:
        EdgeTable with exactly ``residual_edges`` occupied pairs and
        total occupation ``residual_total``.
    """
    sources_list = np.asarray(admissible_sources, dtype=np.uint64).tolist()
    targets_list = np.asarray(admissible_targets, dtype=np.uint64).tolist()
    sources, targets, occ_nums = _menobis.sample_me_fixed_et_explicit(
        sources_list,
        targets_list,
        int(residual_edges),
        int(residual_total),
        int(seed),
    )
    return _edge_table_from_lists(sources, targets, occ_nums)


def _sample_b_fixed_et_explicit(
    admissible_sources: NDArray[np.uint64],
    admissible_targets: NDArray[np.uint64],
    layers: int = 1,
    residual_edges: int = 0,
    residual_total: int = 0,
    *,
    seed: int = 0,
) -> EdgeTable:
    """Exact B microcanonical sampler on an explicit admissible-pair set."""
    sources_list = np.asarray(admissible_sources, dtype=np.uint64).tolist()
    targets_list = np.asarray(admissible_targets, dtype=np.uint64).tolist()
    sources, targets, occ_nums = _menobis.sample_b_fixed_et_explicit(
        sources_list,
        targets_list,
        int(layers),
        int(residual_edges),
        int(residual_total),
        int(seed),
    )
    return _edge_table_from_lists(sources, targets, occ_nums)


def _sample_w_fixed_et_explicit(
    admissible_sources: NDArray[np.uint64],
    admissible_targets: NDArray[np.uint64],
    layers: int = 1,
    residual_edges: int = 0,
    residual_total: int = 0,
    *,
    seed: int = 0,
) -> EdgeTable:
    """Exact W microcanonical sampler on an explicit admissible-pair set."""
    sources_list = np.asarray(admissible_sources, dtype=np.uint64).tolist()
    targets_list = np.asarray(admissible_targets, dtype=np.uint64).tolist()
    sources, targets, occ_nums = _menobis.sample_w_fixed_et_explicit(
        sources_list,
        targets_list,
        int(layers),
        int(residual_edges),
        int(residual_total),
        int(seed),
    )
    return _edge_table_from_lists(sources, targets, occ_nums)


def _sample_custom_poisson(
    probabilities: ProbabilityTable,
    *,
    total_events: int,
    seed: int = 0,
) -> EdgeTable:
    """Grand-canonical custom p_ij sampling with ``E[t_ij] = T p_ij``."""
    sources, targets, occ_nums = _menobis.sample_custom_poisson(
        probabilities.source.tolist(),
        probabilities.target.tolist(),
        probabilities.probability.tolist(),
        total_events,
        seed,
    )
    return _edge_table_from_lists(sources, targets, occ_nums)


def _sample_custom_multinomial(
    probabilities: ProbabilityTable,
    *,
    total_events: int,
    seed: int = 0,
) -> EdgeTable:
    """Canonical custom p_ij multinomial sampling with fixed ``T``."""
    sources, targets, occ_nums = _menobis.sample_custom_multinomial(
        probabilities.source.tolist(),
        probabilities.target.tolist(),
        probabilities.probability.tolist(),
        total_events,
        seed,
    )
    return _edge_table_from_lists(sources, targets, occ_nums)


def _sample_strength_edges_poisson(
    fit: StrengthEdgesFit,
    *,
    seed: int = 0,
) -> EdgeTable:
    """Sample exact ME fixed-strength-and-edge-count ME model."""
    sources, targets, occ_nums = _menobis.sample_strength_edges_poisson(
        fit.x.tolist(), fit.y.tolist(), fit.lam, fit.self_loops, seed
    )
    return _edge_table_from_lists(sources, targets, occ_nums)


def _sample_strength_poisson(
    x: NDArray[np.floating],
    y: NDArray[np.floating],
    *,
    self_loops: bool = True,
    seed: int = 0,
) -> EdgeTable:
    """Sample from independent Poisson(x_i * y_j)."""
    sources, targets, occ_nums = _menobis.sample_strength_poisson(
        x.tolist(), y.tolist(), self_loops, seed
    )
    return _edge_table_from_lists(sources, targets, occ_nums)


def _sample_strength_degree_poisson(
    fit: StrengthDegreeFit,
    *,
    seed: int = 0,
) -> EdgeTable:
    """Sample exact ME fixed-strength-degree ME model."""
    sources, targets, occ_nums = _menobis.sample_strength_degree_poisson(
        fit.x.tolist(),
        fit.y.tolist(),
        fit.z.tolist(),
        fit.w.tolist(),
        fit.self_loops,
        seed,
    )
    return _edge_table_from_lists(sources, targets, occ_nums)


def _sample_strength_multinomial(
    x: NDArray[np.floating],
    y: NDArray[np.floating],
    *,
    total_events: int,
    self_loops: bool = True,
    seed: int = 0,
) -> EdgeTable:
    """Multinomial sampling with node-factorized probabilities."""
    x_valid, y_valid = validate_rate_pair(x, y)
    total_valid = validate_hard_count(total_events, "total_events")
    sources, targets, occ_nums = _menobis.sample_strength_multinomial(
        x_valid.tolist(), y_valid.tolist(), total_valid, self_loops, seed
    )
    return _edge_table_from_lists(sources, targets, occ_nums)


def _sample_strength_geometric(
    x: NDArray[np.floating],
    y: NDArray[np.floating],
    *,
    self_loops: bool = True,
    seed: int = 0,
) -> EdgeTable:
    """Sample from independent Geometric(1 - x_i*y_j)."""
    sources, targets, occ_nums = _menobis.sample_strength_geometric(
        x.tolist(), y.tolist(), self_loops, seed
    )
    return _edge_table_from_lists(sources, targets, occ_nums)


def _sample_strength_binomial(
    x: NDArray[np.floating],
    y: NDArray[np.floating],
    *,
    layers: int = 1,
    self_loops: bool = True,
    seed: int = 0,
) -> EdgeTable:
    """Sample from independent Binomial(M, x_i*y_j/(1+x_i*y_j))."""
    sources, targets, occ_nums = _menobis.sample_strength_binomial(
        x.tolist(), y.tolist(), layers, self_loops, seed
    )
    return _edge_table_from_lists(sources, targets, occ_nums)


def _sample_strength_negative_binomial(
    x: NDArray[np.floating],
    y: NDArray[np.floating],
    *,
    layers: int = 1,
    self_loops: bool = True,
    seed: int = 0,
) -> EdgeTable:
    """Sample from independent NegativeBinomial(M, 1-x_i*y_j)."""
    sources, targets, occ_nums = _menobis.sample_strength_negative_binomial(
        x.tolist(), y.tolist(), layers, self_loops, seed
    )
    return _edge_table_from_lists(sources, targets, occ_nums)


def _sample_degree_events_fixed_kt(
    *,
    family: str,
    degree_out: list[int],
    degree_in: list[int],
    total_events: int,
    layers: int = 1,
    seed: int = 0,
    self_loops: bool = False,
    burn_in_sweeps: int = 50,
    sweeps_per_sample: int = 10,
    excluded_source: list[int] | None = None,
    excluded_target: list[int] | None = None,
) -> EdgeTable:
    """Sample microcanonical DEGREE_EVENTS via MCMC support + occupation allocator.

    ``excluded_source``/``excluded_target`` carry the frozen coordinates
    that must leave the free support domain (all of them, positive or
    zero occupation).
    """
    import menobis._menobis as _menobis

    excluded_src = [] if excluded_source is None else excluded_source
    excluded_tgt = [] if excluded_target is None else excluded_target
    if len(excluded_src) != len(excluded_tgt):
        msg = "excluded_source and excluded_target must have the same length"
        raise ValueError(msg)
    sources, targets, occ_nums = _menobis.sample_degree_events_fixed_kt(
        family,
        degree_out,
        degree_in,
        total_events,
        layers,
        burn_in_sweeps,
        sweeps_per_sample,
        seed,
        self_loops,
        excluded_src,
        excluded_tgt,
    )
    return EdgeTable(
        source=np.asarray(sources, dtype=np.uint64),
        target=np.asarray(targets, dtype=np.uint64),
        occ_num=np.asarray(occ_nums, dtype=np.uint64),
    )


def _sample_fixed_et_edges_events_fused(
    *,
    family: str,
    node_count: int,
    total_edges: int,
    total_events: int,
    layers: int = 1,
    self_loops: bool = True,
    fixed_source: list[int],
    fixed_target: list[int],
    fixed_occnum: list[int],
    burn_in_sweeps: int = 50,
    sweeps_per_sample: int = 10,
    seed: int = 0,
) -> tuple[EdgeTable, str]:
    """Exact microcanonical fixed-(E,T) sampler with frozen pairs.

    Rust normalizes and residualizes the frozen pairs exactly once,
    samples the residual over the excluded domain, and merges the
    positive fixed pairs back with collision rejection and full-output
    verification against the original hard inputs. Returns the edge
    table and the allocation-method tag for honest exactness labels.
    """
    sources, targets, occ_nums, method = _menobis.sample_fixed_et_edges_events(
        family,
        node_count,
        total_edges,
        total_events,
        layers,
        self_loops,
        fixed_source,
        fixed_target,
        fixed_occnum,
        burn_in_sweeps,
        sweeps_per_sample,
        seed,
    )
    return _edge_table_from_lists(sources, targets, occ_nums), method


def _sample_edges_events_fixed_et(
    *,
    family: str,
    node_count: int,
    residual_edges: int,
    residual_total: int,
    layers: int = 1,
    self_loops: bool = True,
    burn_in_sweeps: int = 50,
    sweeps_per_sample: int = 10,
    seed: int = 0,
) -> tuple[EdgeTable, str]:
    """Exact microcanonical fixed-(E,T) sampler without frozen pairs.

    Returns the edge table and the allocation-method tag.
    """
    sources, targets, occ_nums, method = _menobis.sample_edges_events_fixed_et(
        family,
        node_count,
        residual_edges,
        residual_total,
        layers,
        self_loops,
        burn_in_sweeps,
        sweeps_per_sample,
        seed,
    )
    return _edge_table_from_lists(sources, targets, occ_nums), method


def _merge_fixed_residual(
    residual: EdgeTable,
    fixed_source: NDArray[np.uint64],
    fixed_target: NDArray[np.uint64],
    fixed_occnum: NDArray[np.uint64],
) -> EdgeTable:
    """Merge positive fixed pairs into a residual table deterministically.

    Zero fixed occupations are dropped, collisions are rejected (never
    summed away), and the merged table is sorted by ``(source, target)``.
    """
    positive = fixed_occnum > 0
    fixed_src_pos = fixed_source[positive]
    fixed_tgt_pos = fixed_target[positive]
    fixed_occ_pos = fixed_occnum[positive]

    if len(residual) == 0:
        return EdgeTable(
            source=fixed_src_pos, target=fixed_tgt_pos, occ_num=fixed_occ_pos
        )

    residual_keys = np.column_stack(
        [residual.source.astype(np.int64), residual.target.astype(np.int64)]
    )
    fixed_keys = np.column_stack(
        [fixed_src_pos.astype(np.int64), fixed_tgt_pos.astype(np.int64)]
    )
    if len(fixed_keys) > 0:
        # Collision check: a residual coordinate on a frozen pair means a
        # domain leak in the sampler, never a mergeable duplicate.
        overlap = np.any(
            np.all(residual_keys[:, None, :] == fixed_keys[None, :, :], axis=2),
            axis=1,
        )
        if overlap.any():
            s, t = residual_keys[np.argmax(overlap)]
            msg = f"residual network collision on frozen pair ({int(s)}, {int(t)})"
            raise ValueError(msg)

    source = np.concatenate([residual.source, fixed_src_pos])
    target = np.concatenate([residual.target, fixed_tgt_pos])
    occ_num = np.concatenate([residual.occ_num, fixed_occ_pos])
    order = np.lexsort((target.astype(np.int64), source.astype(np.int64)))
    return EdgeTable(source=source[order], target=target[order], occ_num=occ_num[order])


def _sample_model_router(
    ensemble: str,
    family: str,
    constraint: str,
    *,
    node_count: int | None = None,
    self_loops: bool = True,
    layers: int = 1,
    seed: int = 0,
    burn_in_sweeps: int = 50,
    sweeps_per_sample: int = 10,
    x: list[float] | None = None,
    y: list[float] | None = None,
    z: list[float] | None = None,
    w: list[float] | None = None,
    lam: float | None = None,
    q: float | None = None,
    occupation: float | None = None,
    gamma: float | None = None,
    coord_x: list[float] | None = None,
    coord_y: list[float] | None = None,
    total_events: int | None = None,
    strength_out: list[int] | None = None,
    strength_in: list[int] | None = None,
    degree_out: list[int] | None = None,
    degree_in: list[int] | None = None,
    residual_edges: int | None = None,
    residual_total: int | None = None,
) -> EdgeTable:
    """Sample a network via the unified Rust router.

    Rust validates the constraint-required parameters and dispatches to
    the grand-canonical, canonical, or microcanonical backend.  The
    Python layer handles fixed-pair residualization and microcanonical
    STRENGTH_COST gamma fitting before calling this function.
    """
    sources, targets, occ_nums = _menobis.sample_model(
        ensemble,
        family,
        constraint,
        node_count,
        bool(self_loops),
        int(layers),
        int(seed),
        int(burn_in_sweeps),
        int(sweeps_per_sample),
        x,
        y,
        z,
        w,
        lam,
        q,
        occupation,
        gamma,
        coord_x,
        coord_y,
        total_events,
        strength_out,
        strength_in,
        degree_out,
        degree_in,
        residual_edges,
        residual_total,
    )
    return EdgeTable(
        source=np.asarray(sources, dtype=np.uint64),
        target=np.asarray(targets, dtype=np.uint64),
        occ_num=np.asarray(occ_nums, dtype=np.uint64),
    )
