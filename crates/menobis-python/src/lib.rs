//! Python bindings for MENoBiS.

use menobis_core::clustering::{
    clustering_coefficients as core_clustering,
    occupation_clustering_coefficients as core_occupation_clustering,
};
use menobis_core::filter::{
    absent_custom_poisson as core_absent_custom_poisson,
    absent_degree_events_binomial as core_absent_degree_events_binomial,
    absent_degree_events_geometric as core_absent_degree_events_geometric,
    absent_degree_events_negative_binomial as core_absent_degree_events_negative_binomial,
    absent_degree_events_poisson as core_absent_degree_events_poisson,
    absent_edges_events as core_absent_edges_events,
    absent_strength_binomial as core_absent_strength_binomial,
    absent_strength_cost_binomial_coordinates as core_absent_strength_cost_binomial,
    absent_strength_cost_geometric_coordinates as core_absent_strength_cost_geometric,
    absent_strength_cost_negative_binomial_coordinates as core_absent_strength_cost_negative_binomial,
    absent_strength_cost_poisson_coordinates as core_absent_strength_cost_poisson,
    absent_strength_degree_binomial as core_absent_strength_degree_binomial,
    absent_strength_degree_geometric as core_absent_strength_degree_geometric,
    absent_strength_degree_negative_binomial as core_absent_strength_degree_negative_binomial,
    absent_strength_degree_poisson as core_absent_strength_degree_poisson,
    absent_strength_edges_binomial as core_absent_strength_edges_binomial,
    absent_strength_edges_geometric as core_absent_strength_edges_geometric,
    absent_strength_edges_negative_binomial as core_absent_strength_edges_negative_binomial,
    absent_strength_edges_poisson as core_absent_strength_edges_poisson,
    absent_strength_geometric as core_absent_strength_geometric,
    absent_strength_negative_binomial as core_absent_strength_negative_binomial,
    absent_strength_poisson as core_absent_strength_poisson,
    benjamini_hochberg as core_benjamini_hochberg,
    filter_custom_poisson as core_filter_custom_poisson,
    filter_degree_events_binomial as core_filter_degree_events_binomial,
    filter_degree_events_geometric as core_filter_degree_events_geometric,
    filter_degree_events_negative_binomial as core_filter_degree_events_negative_binomial,
    filter_degree_events_poisson as core_filter_degree_events_poisson,
    filter_edges_events as core_filter_edges_events,
    filter_strength_binomial as core_filter_strength_binomial,
    filter_strength_cost_binomial_coordinates as core_filter_strength_cost_binomial,
    filter_strength_cost_geometric_coordinates as core_filter_strength_cost_geometric,
    filter_strength_cost_negative_binomial_coordinates as core_filter_strength_cost_negative_binomial,
    filter_strength_cost_poisson_coordinates as core_filter_strength_cost_poisson,
    filter_strength_degree_binomial as core_filter_strength_degree_binomial,
    filter_strength_degree_geometric as core_filter_strength_degree_geometric,
    filter_strength_degree_negative_binomial as core_filter_strength_degree_negative_binomial,
    filter_strength_degree_poisson as core_filter_strength_degree_poisson,
    filter_strength_edges_binomial as core_filter_strength_edges_binomial,
    filter_strength_edges_geometric as core_filter_strength_edges_geometric,
    filter_strength_edges_negative_binomial as core_filter_strength_edges_negative_binomial,
    filter_strength_edges_poisson as core_filter_strength_edges_poisson,
    filter_strength_geometric as core_filter_strength_geometric,
    filter_strength_negative_binomial as core_filter_strength_negative_binomial,
    filter_strength_poisson as core_filter_strength_poisson,
};
use menobis_core::fitting::edges_events::fit_edges_events as core_fit_edges_events;
use menobis_core::fitting::{
    balance_degree_bernoulli, balance_strength_binomial, balance_strength_degree_poisson,
    balance_strength_edges_poisson,
    fit_degree_events_geometric as core_fit_degree_events_geometric,
    fit_degree_events_negative_binomial as core_fit_degree_events_negative_binomial,
    fit_strength_degree_binomial as core_fit_strength_degree_binomial,
    fit_strength_degree_geometric as core_fit_strength_degree_geometric,
    fit_strength_degree_negative_binomial as core_fit_strength_degree_negative_binomial,
    fit_strength_edges_binomial as core_fit_strength_edges_binomial,
    fit_strength_edges_geometric as core_fit_strength_edges_geometric,
    fit_strength_edges_negative_binomial as core_fit_strength_edges_negative_binomial,
    fit_strength_geometric as core_fit_strength_geometric,
    fit_strength_negative_binomial as core_fit_strength_negative_binomial,
    fit_strength_poisson as core_fit_strength_poisson, WConicFitOptions,
};
use menobis_core::fitting::{
    fit_partial_degree as core_fit_partial_degree,
    fit_partial_strength as core_fit_partial_strength,
    fit_partial_strength_binomial as core_fit_partial_strength_binomial,
    fit_partial_strength_cost_binomial_coordinates as core_fit_partial_strength_cost_binomial_coordinates,
    fit_partial_strength_cost_coordinates as core_fit_partial_strength_cost_coordinates,
    fit_partial_strength_cost_w_coordinates as core_fit_partial_strength_cost_w_coordinates,
    fit_partial_strength_degree as core_fit_partial_strength_degree,
    fit_partial_strength_degree_binomial as core_fit_partial_strength_degree_binomial,
    fit_partial_strength_degree_w as core_fit_partial_strength_degree_w,
    fit_partial_strength_edges as core_fit_partial_strength_edges,
    fit_partial_strength_edges_binomial as core_fit_partial_strength_edges_binomial,
    fit_partial_strength_edges_w as core_fit_partial_strength_edges_w,
    fit_partial_strength_w as core_fit_partial_strength_w,
};
use menobis_core::fitting::{
    fit_strength_cost_binomial_coordinates as core_fit_strength_cost_binomial_coordinates,
    fit_strength_cost_poisson_coordinates as core_fit_strength_cost_coordinates,
    fit_strength_cost_w_newton as core_fit_strength_cost_w_coordinates, CostFitOptions,
};
use menobis_core::generation::{
    sample_b_fixed_et_explicit as core_sample_b_fixed_et_explicit,
    sample_custom_multinomial as core_sample_custom_multinomial,
    sample_custom_poisson as core_sample_custom_poisson,
    sample_edges_events as core_sample_edges_events, sample_fixed_kt_core as core_sample_fixed_kt,
    sample_fixed_strength as core_sample_fixed_strength,
    sample_me_fixed_et_explicit as core_sample_me_fixed_et_explicit,
    sample_strength_binomial as core_sample_strength_binomial,
    sample_strength_cost_poisson_coordinates as core_sample_strength_cost_poisson_coordinates,
    sample_strength_degree_poisson as core_sample_strength_degree_poisson,
    sample_strength_edges_poisson as core_sample_strength_edges_poisson,
    sample_strength_geometric as core_sample_strength_geometric,
    sample_strength_multinomial as core_sample_strength_multinomial,
    sample_strength_negative_binomial as core_sample_strength_negative_binomial,
    sample_strength_poisson as core_sample_strength_poisson,
    sample_w_fixed_et_explicit as core_sample_w_fixed_et_explicit,
    FixedDegreeMcmcConfig as CoreFixedDegreeMcmcConfig, FixedKTConfig as CoreFixedKTConfig,
};
use menobis_core::graph::{
    directed_degrees as core_directed_degrees, directed_strengths as core_directed_strengths,
    OccupiedPair,
};
use menobis_core::stats::{
    compute_all_node_stats as core_compute_all_stats,
    occupation_distribution as core_occupation_distribution,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

type FitPair = (Vec<f64>, Vec<f64>, bool, usize);
type FitStrengthEdges = (Vec<f64>, Vec<f64>, f64, bool, usize);
type FitStrengthDegree = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, bool, usize);

type FitStrengthCost = (Vec<f64>, Vec<f64>, f64, bool, usize);
type WStrengthFit = (
    Vec<f64>,
    Vec<f64>,
    u32,
    String,
    f64,
    usize,
    f64,
    f64,
    f64,
    f64,
    (usize, usize, usize, usize, usize, usize),
);
type WStrengthEdgesFit = (
    Vec<f64>,
    Vec<f64>,
    f64,
    u32,
    String,
    f64,
    usize,
    (f64, f64, f64, f64, f64),
    (usize, usize, usize, usize, usize, usize),
);
type WStrengthDegreeFit = (
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
    u32,
    String,
    f64,
    usize,
    (f64, f64, f64, f64, f64),
    (usize, usize, usize, usize, usize, usize),
);
type ObservedFilter = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>);
type AbsentFilter = (Vec<u64>, Vec<u64>, Vec<f64>, Vec<f64>, Vec<f64>);

/// Return the version of the Rust core exposed through Python.
#[pyfunction]
fn rust_core_version() -> &'static str {
    menobis_core::VERSION
}

fn build_edges(
    node_count: usize,
    sources: Vec<usize>,
    targets: Vec<usize>,
    occ_nums: Vec<u64>,
) -> PyResult<Vec<OccupiedPair>> {
    if sources.len() != targets.len() || sources.len() != occ_nums.len() {
        return Err(PyValueError::new_err(
            "sources, targets, and occ_nums must have the same length",
        ));
    }
    let mut edges = Vec::with_capacity(sources.len());
    for ((source, target), occ) in sources.into_iter().zip(targets).zip(occ_nums) {
        if source >= node_count || target >= node_count {
            return Err(PyValueError::new_err(
                "edge endpoint is outside the declared node count",
            ));
        }
        if occ == 0 {
            continue;
        }
        edges.push(OccupiedPair::new(source, target, occ));
    }
    Ok(edges)
}

mod boundary;
mod filter;
mod fitting;
mod generation;
mod stats;

macro_rules! add_pyfunction {
    ($module:expr, $function:path) => {
        $module.add_function(wrap_pyfunction!($function, $module)?)
    };
}

/// Run a synchronous benchmark without changing the user-facing fitting API.
#[pyfunction]
fn _profile_joint(
    mode: &str,
    fit: &Bound<'_, PyAny>,
) -> PyResult<(PyObject, std::collections::BTreeMap<&'static str, usize>)> {
    use menobis_core::fitting::joint_profile::{measure, Mode};
    let mode = match mode {
        "full-diagonal" => Mode::FullDiagonal,
        "reduced-diagonal" => Mode::ReducedDiagonal,
        "reduced-block" => Mode::ReducedBlock,
        _ => return Err(PyValueError::new_err("unknown PCG mode")),
    };
    let (result, stats) = measure(mode, || fit.call0());
    Ok((
        result?.unbind(),
        std::collections::BTreeMap::from([
            ("joint_variables", stats.variables),
            ("joint_active", stats.active),
            ("joint_evaluations", stats.evaluations),
            ("hessian_products", stats.products),
            ("newton_steps", stats.steps),
            ("rejected_trials", stats.rejected),
            ("pcg_blocks", stats.blocks),
            ("pcg_fallbacks", stats.fallbacks),
        ]),
    ))
}

/// Collect the kernels actually run, including reductions and Gibbs allocation.
#[pyfunction]
fn _trace_sample(py: Python<'_>, sample: &Bound<'_, PyAny>) -> PyResult<(PyObject, Vec<PyObject>)> {
    let (result, stages) =
        menobis_core::generation::microcanonical::trace::capture(|| sample.call0());
    let mut trace = Vec::new();
    for stage in stages {
        let d = pyo3::types::PyDict::new(py);
        d.set_item("kernel", stage.kernel)?;
        d.set_item("proposals", stage.proposals)?;
        d.set_item("accepted", stage.accepted)?;
        d.set_item("held", stage.held)?;
        d.set_item("timeouts", stage.timeouts)?;
        d.set_item("support_changes", stage.support_changes)?;
        d.set_item("initialization_s", stage.initialization_s)?;
        d.set_item("sampling_s", stage.sampling_s)?;
        trace.push(d.into_any().unbind());
    }
    Ok((result?.unbind(), trace))
}

/// Preserve every subproblem, including the scalar part of degree-events.
#[pyfunction]
fn _trace_fit(py: Python<'_>, fit: &Bound<'_, PyAny>) -> PyResult<(PyObject, Vec<PyObject>)> {
    use menobis_core::fitting::joint_profile::{capture, Stop};
    let (result, records) = capture(|| fit.call0());
    let mut trace = Vec::new();
    for c in records {
        let d = pyo3::types::PyDict::new(py);
        d.set_item("termination", format!("{:?}", c.stop))?;
        d.set_item("steps", c.steps)?;
        d.set_item("hessian_products", c.products)?;
        d.set_item("rejected_trials", c.rejected)?;
        d.set_item("flat_products", c.flat_products)?;
        d.set_item("regularization", c.regularization)?;
        d.set_item(
            "min_curvature",
            c.min_curvature.is_finite().then_some(c.min_curvature),
        )?;
        d.set_item("min_domain_margin", c.min_domain_margin)?;
        d.set_item(
            "objective",
            (c.stop != Stop::InvalidStart).then_some(c.objective),
        )?;
        d.set_item(
            "residual",
            (c.stop != Stop::InvalidStart).then_some(c.error),
        )?;
        d.set_item("decrement_squared", c.decrement)?;
        trace.push(d.into_any().unbind());
    }
    Ok((result?.unbind(), trace))
}

#[pymodule]
fn _menobis(module: &Bound<'_, PyModule>) -> PyResult<()> {
    add_pyfunction!(module, rust_core_version)?;
    add_pyfunction!(module, _profile_joint)?;
    add_pyfunction!(module, _trace_sample)?;
    add_pyfunction!(module, _trace_fit)?;
    add_pyfunction!(module, stats::directed_strengths)?;
    add_pyfunction!(module, stats::directed_degrees)?;
    add_pyfunction!(module, stats::compute_all_node_stats)?;
    add_pyfunction!(module, stats::occupation_distribution)?;
    add_pyfunction!(module, fitting::fit_strength_cost_poisson_coordinates)?;
    add_pyfunction!(module, fitting::fit_strength_cost_binomial_coordinates)?;
    add_pyfunction!(module, fitting::fit_strength_cost_w_coordinates)?;
    add_pyfunction!(module, boundary::fit_compact)?;
    add_pyfunction!(module, boundary::fit_compact_degree_events)?;
    add_pyfunction!(module, boundary::fit_compact_edges_events)?;
    add_pyfunction!(module, boundary::sample_boundary)?;
    add_pyfunction!(module, boundary::filter_boundary)?;
    add_pyfunction!(module, fitting::fit_degree_bernoulli)?;
    add_pyfunction!(module, fitting::fit_edges_events)?;
    add_pyfunction!(module, fitting::positive_rate)?;
    add_pyfunction!(module, fitting::fit_strength_edges_poisson)?;
    add_pyfunction!(module, fitting::fit_strength_degree_poisson)?;
    add_pyfunction!(module, fitting::fit_strength_edges_binomial)?;
    add_pyfunction!(module, fitting::fit_strength_degree_binomial)?;
    add_pyfunction!(module, fitting::fit_strength_poisson)?;
    add_pyfunction!(module, fitting::fit_strength_geometric)?;
    add_pyfunction!(module, fitting::fit_strength_negative_binomial)?;
    add_pyfunction!(module, fitting::fit_strength_edges_geometric)?;
    add_pyfunction!(module, fitting::fit_strength_edges_negative_binomial)?;
    add_pyfunction!(module, fitting::fit_strength_degree_geometric)?;
    add_pyfunction!(module, fitting::fit_strength_degree_negative_binomial)?;
    add_pyfunction!(module, generation::sample_edges_events)?;
    add_pyfunction!(module, generation::sample_b_fixed_et_explicit)?;
    add_pyfunction!(module, generation::sample_model)?;
    add_pyfunction!(module, generation::sample_me_fixed_et_explicit)?;
    add_pyfunction!(module, generation::sample_w_fixed_et_explicit)?;
    add_pyfunction!(module, generation::sample_custom_poisson)?;
    add_pyfunction!(module, generation::sample_custom_multinomial)?;
    add_pyfunction!(module, generation::sample_strength_edges_poisson)?;
    add_pyfunction!(module, generation::sample_strength_cost_poisson_coordinates)?;
    add_pyfunction!(module, generation::sample_strength_poisson)?;
    add_pyfunction!(module, generation::sample_strength_degree_poisson)?;
    add_pyfunction!(module, generation::sample_strength_multinomial)?;
    add_pyfunction!(module, generation::sample_strength_geometric)?;
    add_pyfunction!(module, generation::sample_strength_binomial)?;
    add_pyfunction!(module, generation::sample_strength_negative_binomial)?;
    add_pyfunction!(module, fitting::fit_strength_binomial)?;
    add_pyfunction!(module, fitting::fit_degree_events_geometric)?;
    add_pyfunction!(module, fitting::fit_degree_events_negative_binomial)?;
    add_pyfunction!(module, fitting::fit_partial_strength_poisson_full)?;
    add_pyfunction!(module, fitting::fit_partial_degree_poisson_full)?;
    add_pyfunction!(module, fitting::fit_partial_strength_degree_poisson_full)?;
    add_pyfunction!(module, fitting::fit_partial_strength_edges_poisson_full)?;
    add_pyfunction!(
        module,
        fitting::fit_partial_strength_cost_poisson_coordinates_full
    )?;
    add_pyfunction!(
        module,
        fitting::fit_partial_strength_cost_binomial_coordinates_full
    )?;
    add_pyfunction!(
        module,
        fitting::fit_partial_strength_cost_w_coordinates_full
    )?;
    add_pyfunction!(module, fitting::fit_partial_strength_binomial_full)?;
    add_pyfunction!(module, fitting::fit_partial_strength_edges_binomial_full)?;
    add_pyfunction!(module, fitting::fit_partial_strength_degree_binomial_full)?;
    add_pyfunction!(module, fitting::fit_partial_strength_edges_w_full)?;
    add_pyfunction!(module, fitting::fit_partial_strength_w_full)?;
    add_pyfunction!(module, fitting::fit_partial_strength_degree_w_full)?;
    add_pyfunction!(module, filter::filter_strength_poisson)?;
    add_pyfunction!(module, filter::absent_strength_poisson)?;
    add_pyfunction!(module, filter::filter_custom_poisson)?;
    add_pyfunction!(module, filter::absent_custom_poisson)?;
    add_pyfunction!(module, filter::filter_strength_edges_poisson)?;
    add_pyfunction!(module, filter::absent_strength_edges_poisson)?;
    add_pyfunction!(module, filter::filter_strength_cost_poisson)?;
    add_pyfunction!(module, filter::absent_strength_cost_poisson)?;
    add_pyfunction!(module, filter::filter_strength_degree_poisson)?;
    add_pyfunction!(module, filter::absent_strength_degree_poisson)?;
    add_pyfunction!(module, filter::filter_degree_events_poisson)?;
    add_pyfunction!(module, filter::absent_degree_events_poisson)?;
    add_pyfunction!(module, filter::filter_edges_events)?;
    add_pyfunction!(module, filter::absent_edges_events)?;
    add_pyfunction!(module, filter::filter_strength_geometric)?;
    add_pyfunction!(module, filter::absent_strength_geometric)?;
    add_pyfunction!(module, filter::filter_strength_binomial)?;
    add_pyfunction!(module, filter::absent_strength_binomial)?;
    add_pyfunction!(module, filter::filter_strength_cost_binomial)?;
    add_pyfunction!(module, filter::absent_strength_cost_binomial)?;
    add_pyfunction!(module, filter::filter_strength_edges_binomial)?;
    add_pyfunction!(module, filter::absent_strength_edges_binomial)?;
    add_pyfunction!(module, filter::filter_strength_degree_binomial)?;
    add_pyfunction!(module, filter::absent_strength_degree_binomial)?;
    add_pyfunction!(module, filter::filter_degree_events_binomial)?;
    add_pyfunction!(module, filter::absent_degree_events_binomial)?;
    add_pyfunction!(module, filter::filter_strength_cost_geometric)?;
    add_pyfunction!(module, filter::absent_strength_cost_geometric)?;
    add_pyfunction!(module, filter::filter_strength_cost_negative_binomial)?;
    add_pyfunction!(module, filter::absent_strength_cost_negative_binomial)?;
    add_pyfunction!(module, filter::filter_strength_edges_geometric)?;
    add_pyfunction!(module, filter::absent_strength_edges_geometric)?;
    add_pyfunction!(module, filter::filter_strength_edges_negative_binomial)?;
    add_pyfunction!(module, filter::absent_strength_edges_negative_binomial)?;
    add_pyfunction!(module, filter::filter_strength_degree_geometric)?;
    add_pyfunction!(module, filter::absent_strength_degree_geometric)?;
    add_pyfunction!(module, filter::filter_strength_degree_negative_binomial)?;
    add_pyfunction!(module, filter::absent_strength_degree_negative_binomial)?;
    add_pyfunction!(module, filter::filter_degree_events_geometric)?;
    add_pyfunction!(module, filter::absent_degree_events_geometric)?;
    add_pyfunction!(module, filter::filter_degree_events_negative_binomial)?;
    add_pyfunction!(module, filter::absent_degree_events_negative_binomial)?;
    add_pyfunction!(module, filter::filter_strength_negative_binomial)?;
    add_pyfunction!(module, filter::absent_strength_negative_binomial)?;
    add_pyfunction!(module, stats::benjamini_hochberg)?;
    add_pyfunction!(module, stats::clustering_coefficients)?;
    add_pyfunction!(module, stats::occupation_clustering_coefficients)?;
    add_pyfunction!(module, generation::sample_degree_events_fixed_kt)?;
    add_pyfunction!(module, generation::sample_fixed_et_edges_events)?;
    add_pyfunction!(module, generation::sample_edges_events_fixed_et)?;
    add_pyfunction!(module, generation::sample_fixed_strength)?;
    add_pyfunction!(module, generation::sample_fixed_strength_edges)?;
    add_pyfunction!(module, generation::sample_fixed_strength_degree)?;
    add_pyfunction!(module, generation::sample_fixed_strength_with_cost)?;
    add_pyfunction!(module, generation::bench_fixed_strength)?;
    add_pyfunction!(module, generation::bench_fixed_strength_with_cost)?;
    Ok(())
}
