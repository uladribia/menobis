//! Canonical generation: fixed-total multinomial sampling.
//!
//! At least one global integer quantity (total events) is exact while pair
//! occupations remain conditionally multinomial.

use std::fmt;

use crate::pairs::{chunk_seed, PARALLEL_PAIR_THRESHOLD, SPARSE_CHUNK_SIZE};
use rand::rngs::StdRng;
use rand::Rng;
use rand::SeedableRng;
use rand_distr::{Binomial, Distribution};
use rayon::prelude::*;

use super::output::{merge_samples, SampledNetwork};

/// Errors from the canonical strength-multinomial sampler.
#[derive(Debug, Clone, PartialEq)]
pub enum CanonicalError {
    /// The rate arrays are invalid (length mismatch, non-finite or
    /// negative entries).
    InvalidRates(String),
    /// A positive total was requested but the admissible rate mass is
    /// zero or non-finite, so no valid distribution exists.
    ZeroRateMass {
        /// The requested positive total.
        total_events: u64,
    },
}

impl fmt::Display for CanonicalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidRates(message) => write!(f, "invalid multinomial rates: {message}"),
            Self::ZeroRateMass { total_events } => write!(
                f,
                "zero or non-finite admissible rate mass for total_events = {total_events}"
            ),
        }
    }
}

impl std::error::Error for CanonicalError {}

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
    sample_strength_multinomial_with_threshold(
        x,
        y,
        total_events,
        self_loops,
        seed,
        PARALLEL_PAIR_THRESHOLD,
    )
}

/// Threshold-injectable core so tests can force both dispatch branches.
pub fn sample_strength_multinomial_with_threshold(
    x: &[f64],
    y: &[f64],
    total_events: u64,
    self_loops: bool,
    seed: u64,
    parallel_threshold: usize,
) -> Result<SampledNetwork, CanonicalError> {
    let (row_rates, y_allowed_sums) = multinomial_row_rates(x, y, self_loops)?;
    let total_rate: f64 = row_rates.iter().sum();
    if total_events == 0 {
        // Valid inputs and zero total: typed empty table.
        return Ok(SampledNetwork::default());
    }
    if total_rate <= 0.0 || !total_rate.is_finite() {
        return Err(CanonicalError::ZeroRateMass { total_events });
    }

    let mut rng = StdRng::seed_from_u64(seed);
    let row_events = multinomial_sample(&row_rates, total_events, &mut rng);
    let non_empty_rows = row_events.iter().filter(|&&events| events > 0).count();
    if (x.len()).saturating_mul(non_empty_rows) < parallel_threshold {
        let mut result = SampledNetwork::default();
        for (i, &t_i) in row_events.iter().enumerate() {
            let excluded = if self_loops { None } else { Some(i) };
            append_multinomial_row(
                &mut result,
                i,
                t_i,
                y,
                y_allowed_sums[i],
                excluded,
                &mut rng,
            );
        }
        return Ok(result);
    }

    let chunks: Vec<SampledNetwork> = row_events
        .par_iter()
        .enumerate()
        .map(|(i, &t_i)| {
            let mut local = SampledNetwork::default();
            let mut row_rng = StdRng::seed_from_u64(chunk_seed(seed, i));
            let excluded = if self_loops { None } else { Some(i) };
            append_multinomial_row(
                &mut local,
                i,
                t_i,
                y,
                y_allowed_sums[i],
                excluded,
                &mut row_rng,
            );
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
) -> Result<(Vec<f64>, Vec<f64>), CanonicalError> {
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

    let mut row_rates: Vec<f64> = Vec::with_capacity(n);
    let mut y_allowed_sums: Vec<f64> = Vec::with_capacity(n);
    for (i, &xi) in x.iter().enumerate() {
        let y_allowed = if self_loops {
            // All columns allowed: the full y sum.
            prefix[n]
        } else {
            // prefix[i] + suffix[i + 1] = Σ_{k≠i} y_k without the
            // catastrophic `total − y_i` subtraction.
            prefix[i] + suffix[i + 1]
        };
        y_allowed_sums.push(y_allowed);
        row_rates.push(xi * y_allowed.min(f64::MAX));
    }
    if row_rates.iter().any(|r| !r.is_finite()) {
        // Non-finite rate arithmetic: reject instead of falling back.
        return Err(CanonicalError::InvalidRates(
            "row rate arithmetic produced a non-finite value".to_string(),
        ));
    }
    Ok((row_rates, y_allowed_sums))
}

/// Draw one row's destination counts without per-row scratch allocations
/// (plan task 7b).
///
/// Conditional on row `i` with row total `t_i > 0`, the allowed column
/// probabilities are `y_j / Y_i` (zero masses and the excluded column
/// skipped). Sequential binomial-prefix draws emit only positive triples
/// in increasing `j`; the last admissible **positive** destination
/// receives the exact remaining count, with a fallback recomputation
/// from the remaining allowed suffix when rounding drifts. Tiny negative
/// roundoff is guarded; genuinely invalid probabilities are an error
/// (never a silent fallback distribution).
fn append_multinomial_row(
    result: &mut SampledNetwork,
    i: usize,
    total_events: u64,
    y: &[f64],
    y_allowed_sum: f64,
    excluded: Option<usize>,
    rng: &mut StdRng,
) {
    if total_events == 0 {
        return;
    }
    if y_allowed_sum <= 0.0 || y_allowed_sum.is_nan() {
        // A row total > 0 with zero allowed mass would be an invalid
        // distribution; the row-total draw already made this impossible
        // (the row mass is x_i · Y_i), so this is an internal invariant.
        debug_assert!(false, "row draw with zero allowed mass");
        return;
    }

    let mut remaining = total_events;
    let mut remaining_mass = y_allowed_sum;
    let mut last_positive: Option<usize> = None;
    let mut first_positive: Option<usize> = None;

    for (j, &y_j) in y.iter().enumerate() {
        if Some(j) == excluded || y_j <= 0.0 {
            continue;
        }
        if first_positive.is_none() {
            first_positive = Some(j);
        }
        if remaining == 0 || remaining_mass <= 0.0 {
            break;
        }
        let p = y_j / remaining_mass;
        if p <= 0.0 || !p.is_finite() {
            // Genuinely invalid probability: reject instead of falling
            // back to a silently different distribution.
            debug_assert!(false, "invalid column probability {p}");
            return;
        }
        let count = draw_binomial_prefix_count(remaining, p.min(1.0), rng);
        if count > 0 {
            result.sources.push(i as u64);
            result.targets.push(j as u64);
            result.occ_nums.push(count);
            last_positive = Some(j);
        }
        remaining -= count;
        remaining_mass -= y_j;
        // Guard tiny negative roundoff.
        if remaining_mass < 0.0 && remaining_mass > -1e-9 * y_allowed_sum {
            remaining_mass = 0.0;
        }
    }

    if remaining > 0 {
        // A fallback recomputation from the remaining allowed suffix is
        // preferable to silently losing events: assign the exact
        // remainder to the last admissible positive destination (or the
        // first one when no count was emitted at all).
        let fallback = last_positive.or(first_positive);
        if let Some(j) = fallback {
            match last_positive {
                Some(_) => {
                    let last = result.occ_nums.len() - 1;
                    result.occ_nums[last] += remaining;
                }
                None => {
                    result.sources.push(i as u64);
                    result.targets.push(j as u64);
                    result.occ_nums.push(remaining);
                }
            }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_branches_preserve_contract() {
        // Force both dispatch branches and check totals, loop policy,
        // uniqueness, strictly positive counts, deterministic ordering,
        // skewed rates and zero rows (plan task 7b fast tests).
        let x = vec![2.0, 0.5, 1.0, 0.0, 3.0];
        let y = vec![0.1, 5.0, 0.0, 2.0, 0.3];
        for (threshold, label) in [(usize::MAX, "serial"), (0, "parallel")] {
            for &self_loops in &[true, false] {
                for &total in &[0u64, 1, 37, 500] {
                    let a = sample_strength_multinomial_with_threshold(
                        &x, &y, total, self_loops, 7, threshold,
                    )
                    .unwrap();
                    let b = sample_strength_multinomial_with_threshold(
                        &x, &y, total, self_loops, 7, threshold,
                    )
                    .unwrap();
                    // Deterministic ordering and reproducibility.
                    assert_eq!(a.sources, b.sources, "{label}");
                    assert_eq!(a.targets, b.targets, "{label}");
                    assert_eq!(a.occ_nums, b.occ_nums, "{label}");
                    // Total preserved exactly.
                    assert_eq!(a.occ_nums.iter().sum::<u64>(), total, "{label}");
                    // Strictly positive counts.
                    assert!(a.occ_nums.iter().all(|&o| o > 0), "{label}");
                    // Uniqueness and loop policy.
                    for k in 1..a.sources.len() {
                        assert!(
                            (a.sources[k - 1], a.targets[k - 1]) < (a.sources[k], a.targets[k]),
                            "{label} loops={self_loops} total={total}: {:?} not after {:?}",
                            (a.sources[k], a.targets[k]),
                            (a.sources[k - 1], a.targets[k - 1]),
                        );
                    }
                    if !self_loops {
                        for (&s, &t) in a.sources.iter().zip(a.targets.iter()) {
                            assert_ne!(s, t, "{label}");
                        }
                    }
                    // Zero-rate cells never appear.
                    for (&s, &t) in a.sources.iter().zip(a.targets.iter()) {
                        assert!(x[s as usize] > 0.0 && y[t as usize] > 0.0, "{label}");
                    }
                }
            }
        }
    }

    #[test]
    fn skewed_rates_keep_mass() {
        // x = [1, 0], y = [1e20, 1] loopless: the entire total must land
        // on the single allowed cell (cancellation-free row masses).
        let x = vec![1.0, 0.0];
        let y = vec![1e20, 1.0];
        for threshold in [usize::MAX, 0] {
            let net = sample_strength_multinomial_with_threshold(&x, &y, 100, false, 7, threshold)
                .unwrap();
            assert_eq!(net.sources, vec![0]);
            assert_eq!(net.targets, vec![1]);
            assert_eq!(net.occ_nums, vec![100]);
        }
    }
}
