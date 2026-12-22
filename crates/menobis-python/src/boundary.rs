//! Thin adapters for fits with deterministic rows and columns.
use super::*;
use menobis_core::{
    distribution::OccupationFamily,
    filter::{detect_absent_provider, filter_observed_provider, AbsentFilterOptions},
    generation::grandcanonical::sample_provider,
    pairs::BoundaryProvider,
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
    if sources.len() != targets.len()
        || targets.len() != counts.len()
        || sources
            .iter()
            .chain(&targets)
            .any(|&i| i as usize >= model.x.len())
    {
        return Err(PyValueError::new_err("invalid edge table for boundary fit"));
    }
    let obs = filter_observed_provider(&sources, &targets, &counts, &model);
    let absent = options.map(|(alpha_lower, min_occupation, min_expected, max_absent)| {
        let a = detect_absent_provider(
            &model,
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
