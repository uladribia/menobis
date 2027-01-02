//! Thin adapters for fits with deterministic rows and columns.
use super::*;
use menobis_core::{
    distribution::OccupationFamily,
    filter::{detect_absent_provider, filter_observed_provider, AbsentFilterOptions},
    fitting::compact::{self, CompactFit},
    generation::grandcanonical::sample_provider,
    pairs::{BoundaryProvider, PairDistributionProvider},
};

type Params = (
    Vec<f64>,
    Vec<f64>,
    Vec<(usize, f64)>,
    String,
    u32,
    bool,
    Option<f64>,
);
fn provider(
    (x, y, order, name, layers, self_loops, positive_intensity): Params,
) -> PyResult<BoundaryProvider> {
    if x.len() != y.len() || order.len() != 2 * x.len() || layers == 0 {
        return Err(PyValueError::new_err(
            "invalid binomial boundary dimensions or layers",
        ));
    }
    let family = match name.as_str() {
        "binomial" => OccupationFamily::Binomial(layers),
        "poisson" if positive_intensity.is_some() => OccupationFamily::Poisson,
        "geometric" if positive_intensity.is_some() => OccupationFamily::Geometric,
        "negative_binomial" if positive_intensity.is_some() => {
            OccupationFamily::NegativeBinomial(layers)
        }
        _ => return Err(PyValueError::new_err("invalid family for fixed margins")),
    };
    Ok(BoundaryProvider {
        x,
        y,
        order,
        family,
        self_loops,
        positive_intensity,
    })
}

#[pyfunction]
pub(crate) fn sample_boundary(
    params: Params,
    seed: u64,
) -> PyResult<(Vec<u64>, Vec<u64>, Vec<u64>)> {
    let s = sample_provider(&provider(params)?, seed);
    Ok((s.sources, s.targets, s.occ_nums))
}

#[pyfunction]
#[pyo3(signature=(params,sources,targets,counts,options=None))]
pub(crate) fn filter_boundary(
    params: Params,
    sources: Vec<u64>,
    targets: Vec<u64>,
    counts: Vec<u64>,
    options: Option<(f64, f64, f64, Option<usize>)>,
) -> PyResult<(ObservedFilter, Option<AbsentFilter>)> {
    let model = provider(params)?;
    filter(&model, model.x.len(), sources, targets, counts, options)
}

fn filter<P: PairDistributionProvider>(
    model: &P,
    n: usize,
    sources: Vec<u64>,
    targets: Vec<u64>,
    counts: Vec<u64>,
    options: Option<(f64, f64, f64, Option<usize>)>,
) -> PyResult<(ObservedFilter, Option<AbsentFilter>)> {
    if sources.len() != targets.len()
        || targets.len() != counts.len()
        || sources.iter().chain(&targets).any(|&i| i as usize >= n)
    {
        return Err(PyValueError::new_err("invalid edge table for boundary fit"));
    }
    let obs = filter_observed_provider(&sources, &targets, &counts, model);
    let absent = options.map(|(alpha_lower, min_occupation, min_expected, max_absent)| {
        let a = detect_absent_provider(
            model,
            &sources,
            &targets,
            AbsentFilterOptions {
                alpha_lower,
                min_occupation,
                min_expected,
                max_absent,
            },
        );
        (
            a.sources,
            a.targets,
            a.lower_pvalues,
            a.expected,
            a.occupation,
        )
    });
    Ok((
        (
            obs.upper_pvalues,
            obs.lower_pvalues,
            obs.expected,
            obs.occupation,
        ),
        absent,
    ))
}

#[pyclass(frozen)]
pub(crate) struct CompactModel {
    fit: CompactFit,
}

type Parameters = (
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
    f64,
    f64,
    u32,
    Vec<u32>,
    Vec<(usize, f64)>,
    bool,
    usize,
);

#[pymethods]
impl CompactModel {
    fn parameters(&self) -> Parameters {
        let f = &self.fit;
        (
            f.x.clone(),
            f.y.clone(),
            f.z.clone(),
            f.w.clone(),
            f.lam,
            f.gamma,
            f.constant_weight,
            f.limits.clone(),
            f.boundary.clone(),
            f.converged,
            f.iterations,
        )
    }

    fn sample(&self, seed: u64) -> (Vec<u64>, Vec<u64>, Vec<u64>) {
        let draw = sample_provider(&self.fit, seed);
        (draw.sources, draw.targets, draw.occ_nums)
    }

    fn event_parameters(&self) -> (Option<f64>, f64, f64) {
        self.fit.event_parameters()
    }

    fn intensities(&self, start: usize, end: usize) -> PyResult<(Vec<u64>, Vec<u64>, Vec<f64>)> {
        if start > end || end > self.fit.x.len() {
            return Err(PyValueError::new_err("invalid row bounds"));
        }
        let (mut src, mut dst, mut values) = (Vec::new(), Vec::new(), Vec::new());
        for i in start..end {
            for j in 0..self.fit.y.len() {
                if let Some(law) = self.fit.distribution(i, j) {
                    let mu = law.expected();
                    if mu > 0. {
                        src.push(i as u64);
                        dst.push(j as u64);
                        values.push(mu);
                    }
                }
            }
        }
        Ok((src, dst, values))
    }

    #[pyo3(signature=(sources, targets, counts, options=None))]
    fn filter(
        &self,
        sources: Vec<u64>,
        targets: Vec<u64>,
        counts: Vec<u64>,
        options: Option<(f64, f64, f64, Option<usize>)>,
    ) -> PyResult<(ObservedFilter, Option<AbsentFilter>)> {
        filter(
            &self.fit,
            self.fit.x.len(),
            sources,
            targets,
            counts,
            options,
        )
    }
}

#[pyfunction]
#[pyo3(signature=(name, layers, strengths, degrees, known, loops, tolerance, budget, edges=None, cost=None, coords=None))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn fit_compact(
    name: &str,
    layers: u32,
    strengths: Vec<f64>,
    degrees: Vec<f64>,
    known: Vec<(usize, usize, u64)>,
    loops: bool,
    tolerance: f64,
    budget: usize,
    edges: Option<f64>,
    cost: Option<f64>,
    coords: Option<(Vec<f64>, Vec<f64>)>,
) -> PyResult<CompactModel> {
    let law = match name {
        "poisson" => OccupationFamily::Poisson,
        "binomial" => OccupationFamily::Binomial(layers),
        "geometric" => OccupationFamily::Geometric,
        "negative_binomial" => OccupationFamily::NegativeBinomial(layers),
        _ => return Err(PyValueError::new_err("unknown occupation family")),
    };
    let opts = CostFitOptions {
        self_loops: loops,
        tolerance,
        max_iterations: budget,
    };
    let fit = compact::fit(law, strengths, degrees, edges, cost, coords, known, opts)
        .map_err(PyValueError::new_err)?;
    Ok(CompactModel { fit })
}

fn occupation_law(name: &str, layers: u32) -> PyResult<OccupationFamily> {
    match name {
        "poisson" => Ok(OccupationFamily::Poisson),
        "binomial" => Ok(OccupationFamily::Binomial(layers)),
        "geometric" => Ok(OccupationFamily::Geometric),
        "negative_binomial" => Ok(OccupationFamily::NegativeBinomial(layers)),
        _ => Err(PyValueError::new_err("unknown occupation family")),
    }
}

#[pyfunction]
#[pyo3(signature=(name, layers, degrees, total_events, known, loops, tolerance, budget))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn fit_compact_degree_events(
    name: &str,
    layers: u32,
    degrees: Vec<f64>,
    total_events: u64,
    known: Vec<(usize, usize, u64)>,
    loops: bool,
    tolerance: f64,
    budget: usize,
) -> PyResult<CompactModel> {
    let law = occupation_law(name, layers)?;
    let opts = CostFitOptions {
        self_loops: loops,
        tolerance,
        max_iterations: budget,
    };
    let fit = compact::fit_degree_events(law, degrees, total_events, known, opts)
        .map_err(PyValueError::new_err)?;
    Ok(CompactModel { fit })
}

#[pyfunction]
#[pyo3(signature=(name, layers, node_count, total_edges, total_events, known, loops, tolerance, budget))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn fit_compact_edges_events(
    name: &str,
    layers: u32,
    node_count: usize,
    total_edges: f64,
    total_events: u64,
    known: Vec<(usize, usize, u64)>,
    loops: bool,
    tolerance: f64,
    budget: usize,
) -> PyResult<CompactModel> {
    let law = occupation_law(name, layers)?;
    let opts = CostFitOptions {
        self_loops: loops,
        tolerance,
        max_iterations: budget,
    };
    let fit = compact::fit_edges_events(law, node_count, total_edges, total_events, known, opts)
        .map_err(PyValueError::new_err)?;
    Ok(CompactModel { fit })
}
