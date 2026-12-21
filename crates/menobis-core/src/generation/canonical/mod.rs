//! Canonical generation: fixed-total multinomial sampling.
//!
//! At least one global integer quantity (total events) is exact while pair
//! occupations remain conditionally multinomial.

use thiserror::Error;

use crate::pairs::{chunk_seed, PARALLEL_PAIR_THRESHOLD, SPARSE_CHUNK_SIZE};
use rand::rngs::StdRng;
use rand::Rng;
use rand::SeedableRng;
use rand_distr::{Binomial, Distribution};
use rayon::prelude::*;

use super::output::{merge_samples, SampledNetwork};

/// Errors from the canonical strength-multinomial sampler.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum CanonicalError {
    /// The rate arrays are invalid (length mismatch, non-finite or
    /// negative entries).
    #[error("invalid multinomial rates: {0}")]
    InvalidRates(String),
    /// A positive total was requested but the admissible rate mass is
    /// zero or non-finite, so no valid distribution exists.
    #[error(
        "zero or non-finite admissible rate mass for total_events = {total_events}"
    )]
    ZeroRateMass {
        /// The requested positive total.
        total_events: u64,
    },
}

pub fn sample_custom_multinomial(
    sources: &[u64],
    targets: &[u64],
    probabilities: &[f64],
    total_events: u64,
    seed: u64,
) -> SampledNetwork {
    let mut rng = StdRng::seed_from_u64(seed);
    sparse_multinomial_sample(sources, targets, probabilities, total_events, &mut rng)
}

/// Canonical ME sampler with node-factorized probabilities and fixed total.
///
/// The joint cell probabilities are `p_ij = x_i * y_j / Z` over the allowed
/// cells, where `Z = Σ_i x_i * Y_i` and `Y_i = Σ_{j allowed in row i} y_j`.
/// Only the global total `T` is fixed: a draw assigns `T` events in a
/// two-level multinomial (row totals, then within-row destinations).
/// This is **not** a uniform sample over tables with fixed strengths —
/// exact-strength sampling requires the microcanonical samplers.
///
/// Row masses are computed with exclusive prefix and suffix sums so the
/// `y_sum − y_i` form of the loopless row mass never cancels catastrophically
/// (e.g., `x = [1, 0], y = [1e20, 1]` keeps mass `1` on row 0).
///
/// # Errors
///
/// Returns [`CanonicalError::InvalidRates`] for mismatched lengths or
/// non-finite/negative rates, and [`CanonicalError::ZeroRateMass`] when a
/// positive `total_events` is requested but `Z` is zero or non-finite.
/// A zero total with valid inputs returns a typed empty table.
pub fn sample_strength_multinomial(
    x: &[f64],
    y: &[f64],
    total_events: u64,
    self_loops: bool,
    seed: u64,
) -> Result<SampledNetwork, CanonicalError> {
    let row_rates = multinomial_row_rates(x, y, self_loops)?;
    let total_rate: f64 = row_rates.iter().sum();
    if total_events == 0 {
        // Valid inputs and zero total: typed empty table.
        return Ok(SampledNetwork::default());
    }
    if !(total_rate > 0.0) || !total_rate.is_finite() {
        return Err(CanonicalError::ZeroRateMass { total_events });
    }

    let mut rng = StdRng::seed_from_u64(seed);
    let row_events = multinomial_sample(&row_rates, total_events, &mut rng);
    let non_empty_rows = row_events.iter().filter(|&&events| events > 0).count();
    if (x.len()).saturating_mul(non_empty_rows) < PARALLEL_PAIR_THRESHOLD {
        let mut result = SampledNetwork::default();
        for (i, &t_i) in row_events.iter().enumerate() {
            append_multinomial_row(&mut result, i, t_i, y, self_loops, &mut rng);
        }
        return Ok(result);
    }

    let chunks: Vec<SampledNetwork> = row_events
        .par_iter()
        .enumerate()
        .map(|(i, &t_i)| {
            let mut local = SampledNetwork::default();
            let mut row_rng = StdRng::seed_from_u64(chunk_seed(seed, i));
            append_multinomial_row(&mut local, i, t_i, y, self_loops, &mut row_rng);
            local
        })
        .collect();
    Ok(merge_samples(chunks))
}

/// Validate the rate arrays and compute the row masses
/// `R_i = x_i * Y_i` with `Y_i = Σ_{j allowed in row i} y_j`, using
/// exclusive prefix and suffix sums so the loopless row mass never
/// cancels catastrophically (`y_total − y_i` would).
fn multinomial_row_rates(
    x: &[f64],
    y: &[f64],
    self_loops: bool,
) -> Result<Vec<f64>, CanonicalError> {
    let n = x.len();
    if n != y.len() {
        return Err(CanonicalError::InvalidRates(
            "x and y must have the same length".to_string(),
        ));
    }
    for (name, rates) in [("x", x), ("y", y)] {
        for (i, &v) in rates.iter().enumerate() {
            if !v.is_finite() {
                return Err(CanonicalError::InvalidRates(format!(
                    "{name}[{i}] is not finite"
                )));
            }
            if v < 0.0 {
                return Err(CanonicalError::InvalidRates(format!(
                    "{name}[{i}] is negative"
                )));
            }
        }
    }

    // prefix[i] = Σ_{k<i} y_k, suffix[i] = Σ_{k>i} y_k.
    let mut prefix = vec![0.0f64; n + 1];
    for i in 0..n {
        prefix[i + 1] = prefix[i] + y[i];
    }
    let mut suffix = vec![0.0f64; n + 1];
    for i in (0..n).rev() {
        suffix[i] = suffix[i + 1] + y[i];
    }

    let row_rates: Vec<f64> = x
        .iter()
        .enumerate()
        .map(|(i, &xi)| {
            let y_allowed = if self_loops {
                // All columns allowed: the full y sum.
                prefix[n]
            } else {
                // prefix[i] + suffix[i + 1] = Σ_{k≠i} y_k without the
                // catastrophic `total − y_i` subtraction.
                prefix[i] + suffix[i + 1]
            }
            .min(f64::MAX); // saturate before multiply; overflow handled below
            xi * y_allowed
        })
        .collect();
    if row_rates.iter().any(|r| !r.is_finite()) {
        // Non-finite rate arithmetic: reject instead of falling back.
        return Err(CanonicalError::InvalidRates(
            "row rate arithmetic produced a non-finite value".to_string(),
        ));
    }
    Ok(row_rates)
}

fn append_multinomial_row(
    result: &mut SampledNetwork,
    i: usize,
    total_events: u64,
    y: &[f64],
    self_loops: bool,
    rng: &mut StdRng,
) {
    if total_events == 0 {
        return;
    }
    let mut col_rates: Vec<f64> = y.to_vec();
    if !self_loops {
        col_rates[i] = 0.0;
    }
    let col_events = multinomial_sample(&col_rates, total_events, rng);
    for (j, &count) in col_events.iter().enumerate() {
        if count > 0 {
            result.sources.push(i as u64);
            result.targets.push(j as u64);
            result.occ_nums.push(count);
        }
    }
}

fn sparse_multinomial_sample(
    sources: &[u64],
    targets: &[u64],
    rates: &[f64],
    total: u64,
    rng: &mut StdRng,
) -> SampledNetwork {
    if rates.len() < SPARSE_CHUNK_SIZE || total == 0 {
        return sparse_multinomial_sample_serial(sources, targets, rates, total, rng);
    }
    let ranges: Vec<(usize, usize)> = (0..rates.len())
        .step_by(SPARSE_CHUNK_SIZE)
        .map(|start| (start, (start + SPARSE_CHUNK_SIZE).min(rates.len())))
        .collect();
    let chunk_rates: Vec<f64> = ranges
        .iter()
        .map(|&(start, end)| rates[start..end].iter().sum())
        .collect();
    let chunk_events = multinomial_sample(&chunk_rates, total, rng);
    let base_seed = rng.random::<u64>();
    let chunks: Vec<SampledNetwork> = ranges
        .into_par_iter()
        .zip(chunk_events.into_par_iter())
        .enumerate()
        .map(|(chunk_index, ((start, end), events))| {
            let mut local_rng = StdRng::seed_from_u64(chunk_seed(base_seed, chunk_index));
            sparse_multinomial_sample_serial(
                &sources[start..end],
                &targets[start..end],
                &rates[start..end],
                events,
                &mut local_rng,
            )
        })
        .collect();
    merge_samples(chunks)
}

fn sparse_multinomial_sample_serial(
    sources: &[u64],
    targets: &[u64],
    rates: &[f64],
    total: u64,
    rng: &mut StdRng,
) -> SampledNetwork {
    let mut result = SampledNetwork::default();
    let rate_sum: f64 = rates.iter().sum();
    if rate_sum == 0.0 || total == 0 {
        return result;
    }

    let mut remaining = total;
    let mut remaining_rate = rate_sum;
    let mut last_positive: Option<(u64, u64)> = None;

    for ((&source, &target), &rate) in sources.iter().zip(targets.iter()).zip(rates.iter()) {
        if rate > 0.0 {
            last_positive = Some((source, target));
        }
        if remaining == 0 || remaining_rate <= 0.0 {
            break;
        }
        let p = (rate / remaining_rate).min(1.0);
        if p <= 0.0 {
            remaining_rate -= rate;
            continue;
        }
        let count = draw_binomial_prefix_count(remaining, p, rng);
        if count > 0 {
            result.sources.push(source);
            result.targets.push(target);
            result.occ_nums.push(count);
        }
        remaining -= count;
        remaining_rate -= rate;
    }

    if remaining > 0 {
        if let Some((source, target)) = last_positive {
            result.sources.push(source);
            result.targets.push(target);
            result.occ_nums.push(remaining);
        }
    }
    result
}

fn draw_binomial_prefix_count(remaining: u64, p: f64, rng: &mut StdRng) -> u64 {
    if p >= 1.0 {
        remaining
    } else if remaining == 1 {
        u64::from(rng.random::<f64>() < p)
    } else {
        match Binomial::new(remaining, p) {
            Ok(dist) => dist.sample(rng),
            Err(_) => 0,
        }
    }
}

fn multinomial_sample(rates: &[f64], total: u64, rng: &mut StdRng) -> Vec<u64> {
    let n = rates.len();
    let mut result = vec![0_u64; n];
    let rate_sum: f64 = rates.iter().sum();
    if rate_sum == 0.0 || total == 0 {
        return result;
    }

    let mut remaining = total;
    let mut remaining_rate = rate_sum;

    for i in 0..n {
        if remaining == 0 || remaining_rate <= 0.0 {
            break;
        }
        let p = (rates[i] / remaining_rate).min(1.0);
        if p <= 0.0 {
            remaining_rate -= rates[i];
            continue;
        }
        let count = draw_binomial_prefix_count(remaining, p, rng);
        result[i] = count;
        remaining -= count;
        remaining_rate -= rates[i];
    }
    if remaining > 0 {
        for i in (0..n).rev() {
            if rates[i] > 0.0 {
                result[i] += remaining;
                break;
            }
        }
    }

    result
}
