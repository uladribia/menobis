//! Residual strength models. A fixed pair is removed from the dual and
//! reinstated as a point mass for every consumer, including absent filtering.
use super::joint::{Family, Joint};
use super::support::coord_distance;
use super::*;
use crate::constraints::mask::PairMask;
use crate::distribution::{OccupationFamily as Law, PairDistribution as Dist};
use crate::pairs::{CandidateSupport, PairDistributionProvider};
use std::collections::HashMap;

#[derive(Clone, Copy, Debug)]
pub enum EventMode {
    /// Residual degree sequence with a shared positive conditional mean.
    Degree {
        positive_rate: f64,
        positive_mean: f64,
    },
    /// Residual global (E, T) constraints on the free pairs.
    Edges {
        occupation: f64,
        positive_rate: f64,
        positive_mean: f64,
    },
}

pub struct CompactFit {
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub z: Vec<f64>,
    pub w: Vec<f64>,
    pub lam: f64,
    pub gamma: f64,
    pub constant_weight: u32,
    pub limits: Vec<u32>,
    pub boundary: Vec<(usize, f64)>,
    pub iterations: usize,
    pub converged: bool,
    law: Law,
    family: Family,
    loops: bool,
    fixed: HashMap<(usize, usize), u64>,
    coords: Option<(Vec<f64>, Vec<f64>)>,
    event_mode: Option<EventMode>,
}

fn binary(p: f64, count: u32) -> Dist {
    Dist::ZeroInflatedBinomial {
        occupation: p,
        xy: f64::INFINITY,
        layers: count,
    }
}

impl PairDistributionProvider for CompactFit {
    fn support(&self) -> CandidateSupport<'_> {
        CandidateSupport::AllPairs {
            node_count: self.x.len(),
            self_loops: self.loops,
        }
    }

    fn distribution(&self, i: usize, j: usize) -> Option<Dist> {
        if i >= self.x.len() || j >= self.y.len() || (!self.loops && i == j) {
            return None;
        }
        if let Some(&t) = self.fixed.get(&(i, j)) {
            return Some(Dist::Fixed(t));
        }
        if let Some(mode) = self.event_mode {
            return Some(match mode {
                EventMode::Degree { positive_rate, .. } => {
                    let z = self.x[i] * self.y[j];
                    let occupation = if z.is_finite() { z / (1. + z) } else { 1. };
                    self.law.zip_distribution(occupation, positive_rate)
                }
                EventMode::Edges {
                    occupation,
                    positive_rate,
                    ..
                } => self.law.zip_distribution(occupation, positive_rate),
            });
        }
        let fixed = b::fixed_probability(&self.boundary, self.x.len(), i, j);
        if self.constant_weight > 0 {
            let p = fixed.unwrap_or_else(|| b::binary_probability(self.x[i], self.y[j]));
            return Some(binary(p, self.constant_weight));
        }
        if let Some(p) = fixed {
            return Some(
                self.law
                    .distribution(if p == 1. { f64::INFINITY } else { p / (1. - p) }),
            );
        }
        let mut q = self.x[i] * self.y[j];
        if let Some((cx, cy)) = &self.coords {
            q *= (-self.gamma * coord_distance(cx, cy, i, j)).exp();
        }
        if self.limits.is_empty() && self.z.is_empty() && self.lam == 0. {
            return Some(self.law.distribution(q));
        }
        let v = if self.z.is_empty() {
            self.lam
        } else {
            self.z[i] * self.w[j]
        };
        let left = self.limits.get(i).copied().unwrap_or(0);
        let right = self.limits.get(self.x.len() + j).copied().unwrap_or(0);
        let p = self.family.probability(q, v, left, right)?;
        Some(if left.max(right) > 0 {
            binary(p, left.max(right))
        } else {
            self.law.zip_distribution(p, q)
        })
    }
}

// Traverse the bipartite graph implicitly. Each vertex is visited once,
// even for a fragmented mask. No adjacency matrix or list of free pairs.
fn components(s: &[f64], k: &[f64], mask: &PairMask, limits: &[u32]) -> Result<(), &'static str> {
    let n = mask.n();
    let mut seen = vec![false; 2 * n];
    for start in 0..2 * n {
        if seen[start] || s[start] == 0. {
            continue;
        }
        let mut stack = vec![start];
        seen[start] = true;
        let (mut ds, mut dk, mut total, mut degree) = (0_f64, 0_f64, 0_f64, 0_f64);
        while let Some(a) = stack.pop() {
            let sign = if a < n { 1. } else { -1. };
            ds += sign * s[a];
            total += s[a];
            if !k.is_empty() {
                dk += sign * k[a];
                degree += k[a];
            }
            let mut slots = 0;
            for other in 0..n {
                let (i, j, b) = if a < n {
                    (a, other, n + other)
                } else {
                    (other, a - n, other)
                };
                if s[b] == 0. || mask.is_masked(i, j) {
                    continue;
                }
                if !limits.is_empty() && limits[a] != 0 && limits[b] != 0 && limits[a] != limits[b]
                {
                    continue;
                }
                slots += 1;
                if !seen[b] {
                    stack.push(b);
                    seen[b] = true;
                }
            }
            if slots == 0 || (!k.is_empty() && k[a] > slots as f64 + 1e-10) {
                return Err("infeasible residual degree or isolated strength");
            }
        }
        if ds.abs() > 1e-10 * total.max(1.) || dk.abs() > 1e-10 * degree.max(1.) {
            return Err("infeasible residual totals in a free component");
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn fit(
    law: Law,
    mut s: Vec<f64>,
    mut k: Vec<f64>,
    mut edges: Option<f64>,
    mut cost: Option<f64>,
    coords: Option<(Vec<f64>, Vec<f64>)>,
    known: Vec<(usize, usize, u64)>,
    opts: CostFitOptions,
) -> Result<CompactFit, &'static str> {
    let n = s.len() / 2;
    if n == 0
        || s.len() != 2 * n
        || (!k.is_empty() && k.len() != 2 * n)
        || law.layers() == Some(0)
        || cost.is_some() != coords.is_some()
        || coords.as_ref().is_some_and(|(x, y)| {
            x.len() != n || y.len() != n || x.iter().chain(y).any(|x| !x.is_finite())
        })
        || s.iter().chain(&k).any(|x| !x.is_finite() || *x < 0.)
    {
        return Err("invalid dimensions, layers, coordinates or margins");
    }
    let mut fixed = HashMap::new();
    let (mut src, mut dst) = (Vec::new(), Vec::new());
    for (i, j, t) in known {
        if i >= n || j >= n || (!opts.self_loops && i == j) || fixed.insert((i, j), t).is_some() {
            return Err("invalid or duplicate fixed pair");
        }
        if !law.validate_occnum(t) {
            return Err("infeasible fixed occupation above layer capacity");
        }
        src.push(i as u64);
        dst.push(j as u64);
        s[i] -= t as f64;
        s[n + j] -= t as f64;
        if t > 0 {
            if !k.is_empty() {
                k[i] -= 1.;
                k[n + j] -= 1.;
            }
            if let Some(e) = &mut edges {
                *e -= 1.;
            }
        }
        if let (Some(c), Some((x, y))) = (&mut cost, &coords) {
            *c -= t as f64 * coord_distance(x, y, i, j);
        }
    }
    let mask = PairMask::new(n, opts.self_loops, &src, &dst);
    let tol = opts.tolerance;
    let budget = opts.max_iterations;
    let family = match law {
        Law::Poisson => Family::Me,
        Law::Geometric => Family::W(1),
        Law::NegativeBinomial(m) => Family::W(m),
        Law::Binomial(m) => Family::B(m),
    };
    let mut out = CompactFit {
        x: vec![0.; n],
        y: vec![0.; n],
        z: vec![],
        w: vec![],
        lam: 0.,
        gamma: 0.,
        constant_weight: 0,
        limits: vec![],
        boundary: vec![],
        iterations: 0,
        converged: true,
        law,
        family,
        loops: opts.self_loops,
        fixed,
        coords,
        event_mode: None,
    };
    if s.iter().chain(&k).any(|&v| v < 0.) || cost.is_some_and(|v| !v.is_finite() || v < -tol) {
        return Err("infeasible: known pair contributions exceed observed constraints");
    }
    let total: f64 = s[..n].iter().sum();
    let cap = if let Law::Binomial(m) = law {
        Some(m)
    } else {
        None
    };
    if let Some(e) = edges {
        if !e.is_finite()
            || e < 0.
            || (e == 0. && total > 0.)
            || e > total
            || e > mask.n_free() as f64
            || cap.is_some_and(|m| total > e * f64::from(m))
        {
            return Err("infeasible residual edge or event total");
        }
        if total == e {
            out.constant_weight = 1;
        } else if let Some(m) = cap.filter(|&m| total == f64::from(m) * e) {
            out.constant_weight = m;
        }
    }
    if !k.is_empty() {
        for (&a, &b) in s.iter().zip(&k) {
            if b > a || (b == 0. && a > 0.) || cap.is_some_and(|m| a > f64::from(m) * b) {
                return Err(
                    "infeasible residual margins: require k <= s <= M*k and k=0 implies s=0",
                );
            }
            out.limits.push(if a == b {
                1
            } else {
                cap.filter(|&m| a == f64::from(m) * b).unwrap_or(0)
            });
        }
        let e: f64 = k[..n].iter().sum();
        if s.iter().zip(&k).all(|(a, b)| a == b) {
            out.constant_weight = 1;
        } else if let Some(m) =
            cap.filter(|&m| s.iter().zip(&k).all(|(&a, &b)| a == b * f64::from(m)))
        {
            out.constant_weight = m;
        }
        if e > total {
            return Err("infeasible: degree exceeds strength");
        }
    }
    components(&s, &k, &mask, &out.limits)?;
    let (so, si) = s.split_at(n);
    if out.constant_weight > 0 {
        let scale = f64::from(out.constant_weight);
        let degrees: Vec<_> = s.iter().map(|a| a / scale).collect();
        let f = b::balance_sparse_masked_degree_bernoulli(
            &degrees[..n],
            &degrees[n..],
            &mask,
            tol,
            budget,
        );
        if !f.feasible {
            return Err("infeasible binary support");
        }
        out.x = f.x;
        out.y = f.y;
        out.boundary = f.boundary;
        out.converged = f.converged;
        out.iterations = f.iterations;
        out.limits.clear();
        out.z = vec![1.; n];
        out.w = vec![1.; n];
    } else if total == 0. {
        if cost.is_some_and(|v| v.abs() > tol) {
            return Err("infeasible residual cost");
        }
    } else if let (Some(c), Some((x, y))) = (cost, &out.coords) {
        let f = match family {
            Family::Me => partial::fit_masked_strength_cost_poisson_coordinates(
                so,
                si,
                x,
                y,
                c.max(0.),
                &mask,
                tol,
                budget,
            ),
            Family::B(m) => fit_strength_cost_binomial_coordinates_masked(
                so,
                si,
                x,
                y,
                c.max(0.),
                m,
                &mask,
                &opts,
            ),
            Family::W(m) => {
                fit_strength_cost_w_newton_masked(so, si, x, y, c.max(0.), m, &mask, tol, budget)
            }
        };
        out.x = f.x;
        out.y = f.y;
        out.gamma = f.gamma;
        out.converged = f.converged;
        out.iterations = f.iterations;
    } else if !k.is_empty() || edges.is_some() {
        let mut target = s.clone();
        if let Some(e) = edges {
            target.push(e);
        } else {
            target.extend_from_slice(&k);
        }
        let problem = Joint {
            n,
            family,
            mask: &mask,
            target,
        };
        let state = problem
            .solve_on_face(tol, budget, &out.limits)
            .ok_or("invalid starting point for the residual dual")?;
        out.x.copy_from_slice(&state.params[..n]);
        out.y.copy_from_slice(&state.params[n..2 * n]);
        if edges.is_some() {
            out.lam = state.params[2 * n];
        } else {
            out.z = state.params[2 * n..3 * n].to_vec();
            out.w = state.params[3 * n..].to_vec();
        }
        out.converged = state.error <= tol;
        out.iterations = state.iterations;
    } else {
        let f = match family {
            Family::Me => balance_sparse_masked_strength_poisson(so, si, &mask, tol, budget),
            Family::W(m) => balance_sparse_masked_strength_w(so, si, &mask, m, tol, budget),
            Family::B(m) => {
                let b = balance_sparse_masked_strength_binomial(so, si, &mask, m, tol, budget);
                if !b.feasible {
                    return Err("infeasible binomial margins");
                }
                out.boundary = b.boundary;
                FitResult {
                    x: b.x,
                    y: b.y,
                    converged: b.converged,
                    iterations: b.iterations,
                }
            }
        };
        out.x = f.x;
        out.y = f.y;
        out.converged = f.converged;
        out.iterations = f.iterations;
    }
    // Reconstruct free moments after rounding the public multipliers.
    let mut residual = s;
    let mut degree = k;
    let mut err_e = edges.unwrap_or(0.);
    let mut err_c = cost.unwrap_or(0.);
    let reference = residual.clone();
    let degrees = degree.clone();
    for i in 0..n {
        for j in 0..n {
            if mask.is_masked(i, j) {
                continue;
            }
            let Some(d) = out.distribution(i, j) else {
                out.converged = false;
                continue;
            };
            let mu = d.expected();
            let p = d.occupation_probability();
            residual[i] -= mu;
            residual[n + j] -= mu;
            if !degree.is_empty() {
                degree[i] -= p;
                degree[n + j] -= p;
            }
            if edges.is_some() {
                err_e -= p;
            }
            if let Some((x, y)) = &out.coords {
                err_c -= mu * coord_distance(x, y, i, j);
            }
        }
    }
    out.converged &= support::moments_match(&residual, &reference, tol)
        && support::moments_match(&degree, &degrees, tol)
        && err_e.abs() <= tol * edges.unwrap_or(1.).max(1.)
        && err_c.abs() <= tol * cost.unwrap_or(1.).max(1.);
    Ok(out)
}

impl CompactFit {
    /// Return `(positive_rate, occupation, positive_mean)` for event modes.
    pub fn event_parameters(&self) -> (Option<f64>, f64, f64) {
        match self.event_mode {
            None => (None, 0., 0.),
            Some(EventMode::Degree {
                positive_rate,
                positive_mean,
            }) => (Some(positive_rate), 0., positive_mean),
            Some(EventMode::Edges {
                occupation,
                positive_rate,
                positive_mean,
            }) => (Some(positive_rate), occupation, positive_mean),
        }
    }
}

struct ResidualKnown {
    fixed: HashMap<(usize, usize), u64>,
    mask: PairMask,
    degree_fixed: Vec<f64>,
    events_fixed: u64,
    positive_fixed: f64,
}

fn residualize_known(
    n: usize,
    known: Vec<(usize, usize, u64)>,
    law: Law,
    opts: &CostFitOptions,
    track_degrees: bool,
) -> Result<ResidualKnown, &'static str> {
    let mut fixed = HashMap::new();
    let (mut src, mut dst) = (Vec::new(), Vec::new());
    let mut degree_fixed = vec![0.; 2 * n];
    let mut events_fixed = 0_u64;
    let mut positive_fixed = 0_f64;
    for (i, j, t) in known {
        if i >= n || j >= n || (!opts.self_loops && i == j) || fixed.insert((i, j), t).is_some() {
            return Err("invalid or duplicate fixed pair");
        }
        if !law.validate_occnum(t) {
            return Err("infeasible fixed occupation above layer capacity");
        }
        src.push(i as u64);
        dst.push(j as u64);
        if t > 0 {
            if track_degrees {
                degree_fixed[i] += 1.;
                degree_fixed[n + j] += 1.;
            }
            events_fixed += t;
            positive_fixed += 1.;
        }
    }
    let mask = PairMask::new(n, opts.self_loops, &src, &dst);
    Ok(ResidualKnown {
        fixed,
        mask,
        degree_fixed,
        events_fixed,
        positive_fixed,
    })
}

/// Fit a masked degree-sequence plus total-events model with fixed pairs.
#[allow(clippy::too_many_arguments)]
pub fn fit_degree_events(
    law: Law,
    targets: Vec<f64>,
    total_events: u64,
    known: Vec<(usize, usize, u64)>,
    opts: CostFitOptions,
) -> Result<CompactFit, &'static str> {
    let n = targets.len() / 2;
    if n == 0
        || targets.len() != 2 * n
        || law.layers() == Some(0)
        || targets.iter().any(|x| !x.is_finite() || *x < 0.)
    {
        return Err("invalid dimensions, layers or degree margins");
    }
    let residual = residualize_known(n, known, law, &opts, true)?;
    let mut k = targets;
    for idx in 0..2 * n {
        k[idx] -= residual.degree_fixed[idx];
    }
    if k.iter().any(|&v| v < -opts.tolerance) {
        return Err("infeasible: known pair contributions exceed observed degrees");
    }
    for value in &mut k {
        if *value < 0. {
            *value = 0.;
        }
    }
    let (ko, ki) = k.split_at(n);
    let e: f64 = ko.iter().sum();
    if (e - ki.iter().sum::<f64>()).abs() > opts.tolerance * e.max(1.) {
        return Err("infeasible residual degree totals in free component");
    }
    let t = total_events as f64 - residual.events_fixed as f64;
    if t < -opts.tolerance
        || (e <= opts.tolerance && t.abs() > opts.tolerance)
        || t < e - opts.tolerance
    {
        return Err("infeasible residual degree-events constraints");
    }
    let t = t.max(0.);
    let (positive_rate, positive_mean, rate_ok, rate_iters) = if e <= opts.tolerance {
        (0., 1., true, 0)
    } else {
        let mean = t / e;
        let (q, ok, iters) = super::edges_events::positive_rate(law, mean, opts.max_iterations)
            .map_err(|_| "conditional moments are not representable")?;
        (q, mean, ok, iters)
    };
    let f = b::balance_sparse_masked_degree_bernoulli(
        ko,
        ki,
        &residual.mask,
        opts.tolerance,
        opts.max_iterations,
    );
    if !f.feasible {
        return Err("infeasible residual binary degree sequence");
    }
    let converged = f.converged && rate_ok;
    Ok(CompactFit {
        x: f.x,
        y: f.y,
        z: vec![],
        w: vec![],
        lam: 0.,
        gamma: 0.,
        constant_weight: 0,
        limits: vec![],
        boundary: f.boundary,
        iterations: f.iterations.max(rate_iters),
        converged,
        law,
        family: match law {
            Law::Poisson => Family::Me,
            Law::Geometric => Family::W(1),
            Law::NegativeBinomial(m) => Family::W(m),
            Law::Binomial(m) => Family::B(m),
        },
        loops: opts.self_loops,
        fixed: residual.fixed,
        coords: None,
        event_mode: Some(EventMode::Degree {
            positive_rate,
            positive_mean,
        }),
    })
}

/// Fit masked global edge/event constraints with fixed pairs.
#[allow(clippy::too_many_arguments)]
pub fn fit_edges_events(
    law: Law,
    n: usize,
    total_edges: f64,
    total_events: u64,
    known: Vec<(usize, usize, u64)>,
    opts: CostFitOptions,
) -> Result<CompactFit, &'static str> {
    if n == 0 || !total_edges.is_finite() || total_edges < 0. || law.layers() == Some(0) {
        return Err("invalid dimensions, layers or edge total");
    }
    let residual = residualize_known(n, known, law, &opts, false)?;
    let e = total_edges - residual.positive_fixed;
    let t = total_events as f64 - residual.events_fixed as f64;
    let free = residual.mask.n_free() as f64;
    if !e.is_finite() || e < -opts.tolerance || e > free + opts.tolerance {
        return Err("infeasible residual edge total on the free domain");
    }
    if t < -opts.tolerance || t < e - opts.tolerance {
        return Err("infeasible residual event total");
    }
    let e = e.max(0.);
    let t = t.max(0.);
    let (occupation, positive_rate, positive_mean, rate_ok, rate_iters) = if free <= 0. {
        if e > opts.tolerance || t > opts.tolerance {
            return Err("infeasible residual edge or event total");
        }
        (0., 0., 1., true, 0)
    } else if e <= opts.tolerance {
        if t > opts.tolerance {
            return Err("residual events require positive residual edges");
        }
        (0., 0., 1., true, 0)
    } else {
        let mean = t / e;
        let (q, ok, iters) = super::edges_events::positive_rate(law, mean, opts.max_iterations)
            .map_err(|_| "conditional moments are not representable")?;
        (e / free, q, mean, ok, iters)
    };
    Ok(CompactFit {
        x: vec![1.; n],
        y: vec![1.; n],
        z: vec![],
        w: vec![],
        lam: 0.,
        gamma: 0.,
        constant_weight: 0,
        limits: vec![],
        boundary: vec![],
        iterations: rate_iters,
        converged: rate_ok,
        law,
        family: match law {
            Law::Poisson => Family::Me,
            Law::Geometric => Family::W(1),
            Law::NegativeBinomial(m) => Family::W(m),
            Law::Binomial(m) => Family::B(m),
        },
        loops: opts.self_loops,
        fixed: residual.fixed,
        coords: None,
        event_mode: Some(EventMode::Edges {
            occupation,
            positive_rate,
            positive_mean,
        }),
    })
}
