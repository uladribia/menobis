//! Occupation-allocation dispatcher for the factorized microcanonical
//! samplers (plan task 5).
//!
//! Handles the exact special cases directly — `(0,0)`, `E = 1`, `T = E`,
//! `W(1)` compositions, `B(2)` double placement and saturated `B` — and
//! falls back to the general positive-pair Gibbs chain otherwise. Every
//! exact branch draws a uniform vector among the equally weighted
//! occupation vectors of its case (within fixed `(E, T)` the hard
//! product weight is constant for W(1) and B(2)).

use rand::rngs::StdRng;
use rand::SeedableRng;

use super::chain::FixedTotalChain;
use super::errors::FixedTotalError;
use super::initializer::initialize_balanced;
use super::state::FixedTotalState;
use crate::generation::microcanonical::mcmc::McmcConfig;
use crate::generation::microcanonical::support::uniform_edges::sample_uniform_support;
use crate::model::family::OccupationFamily;
use crate::OccNum;

/// Occupation-allocation method tag (plan task 5.4).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AllocationMethod {
    /// `E = 0` with `T = 0`: deterministic empty vector.
    Empty,
    /// `E = 1`: the single occupied pair takes the whole total.
    SingleEdge,
    /// `T = E`: every occupied pair exactly one event.
    UnitOccupations,
    /// `W(1)` exact composition: `E−1` uniform distinct ranks from
    /// `[0, T−1)` mapped to successive differences.
    W1ExactComposition,
    /// `B(2)` exact doubles: uniform choice of `T−E` positions receiving
    /// two events, one elsewhere.
    B2ExactDoubles,
    /// Saturated `B`: `T = M·E` with every pair at the layer capacity.
    BSaturated,
    /// General positive-pair Gibbs chain (invariant kernel with finite
    /// remaining error, not a direct equilibrium draw).
    Gibbs,
}

impl AllocationMethod {
    /// Stable snake_case identifier for diagnostics and Python.
    #[must_use]
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Empty => "empty",
            Self::SingleEdge => "single_edge",
            Self::UnitOccupations => "unit_occupations",
            Self::W1ExactComposition => "w1_exact_composition",
            Self::B2ExactDoubles => "b2_exact_doubles",
            Self::BSaturated => "b_saturated",
            Self::Gibbs => "gibbs",
        }
    }

    /// Whether the method is a direct (deterministic-count) draw rather
    /// than a finite Gibbs run.
    #[must_use]
    pub fn is_direct(&self) -> bool {
        !matches!(self, Self::Gibbs)
    }
}

/// Dispatch the occupation allocation after the residual and layer
/// checks (plan task 5.2).
///
/// `config` only matters for the Gibbs fallback; all exact branches
/// consume randomness from `rng` alone.
pub fn allocate_fixed_total_with_rng(
    family: OccupationFamily,
    e: usize,
    t: OccNum,
    config: &McmcConfig,
    rng: &mut StdRng,
) -> Result<(Vec<OccNum>, AllocationMethod), FixedTotalError> {
    if e == 0 {
        return if t == 0 {
            Ok((Vec::new(), AllocationMethod::Empty))
        } else {
            Err(FixedTotalError::InvalidResidual(
                "zero edges but total occupation > 0".into(),
            ))
        };
    }
    if t < e as OccNum {
        return Err(FixedTotalError::InvalidResidual(format!(
            "total occupation {t} < edge count {e} (each edge needs ≥1 event)"
        )));
    }

    if e == 1 {
        return Ok((vec![t], AllocationMethod::SingleEdge));
    }
    if t == e as OccNum {
        return Ok((vec![1; e], AllocationMethod::UnitOccupations));
    }

    if let OccupationFamily::B { layers } = family {
        let capacity = u64::from(layers).saturating_mul(e as OccNum);
        if t > capacity {
            return Err(FixedTotalError::InvalidResidual(format!(
                "total occupation {t} exceeds B capacity {layers} × {e} = {capacity}"
            )));
        }
        if t == capacity {
            return Ok((vec![layers as OccNum; e], AllocationMethod::BSaturated));
        }
        if layers == 2 {
            // Uniformly select T−E of the E positions to receive two;
            // every valid vector has the same product weight within the
            // case (each has exactly T−E doubles).
            let doubles = (t - e as OccNum) as usize;
            let positions = sample_uniform_support(e, doubles, rng);
            let mut occ = vec![1; e];
            for &idx in &positions {
                occ[idx] = 2;
            }
            return Ok((occ, AllocationMethod::B2ExactDoubles));
        }
    }

    if let OccupationFamily::W { layers: 1 } = family {
        // W(1): draw E−1 uniform distinct ranks from [0, T−1), add one,
        // sort, append T, and take successive differences starting at 0
        // (each of the C(T−1, E−1) compositions equally likely).
        let ranks = sample_uniform_support((t - 1) as usize, e - 1, rng);
        let mut cuts: Vec<OccNum> = ranks.iter().map(|&r| r as OccNum + 1).collect();
        cuts.sort_unstable();
        cuts.push(t);
        let mut occ = Vec::with_capacity(e);
        let mut previous = 0;
        for &cut in &cuts {
            occ.push(cut - previous);
            previous = cut;
        }
        return Ok((occ, AllocationMethod::W1ExactComposition));
    }

    // General case: positive-pair Gibbs chain on the balanced start.
    let start = std::time::Instant::now();
    let occ = initialize_balanced(family, e, t, rng)?;
    let mut chain = FixedTotalChain::new(FixedTotalState::new(occ), family, config.clone());
    let init = start.elapsed().as_secs_f64();
    let start = std::time::Instant::now();
    chain.burn_in(rng);
    let sample = chain.sample(rng);
    crate::generation::microcanonical::trace::Stage::chain(
        "pair_gibbs",
        &chain.counters,
        init,
        start.elapsed().as_secs_f64(),
    )
    .record();
    Ok((sample, AllocationMethod::Gibbs))
}

/// One-shot fixed-total sampling returning only the occupation vector
/// (seeded wrapper over [`allocate_fixed_total_with_rng`]).
pub fn sample_fixed_total(
    family: OccupationFamily,
    e: usize,
    t: OccNum,
    config: &McmcConfig,
) -> Result<Vec<OccNum>, FixedTotalError> {
    let mut rng = StdRng::seed_from_u64(config.seed);
    allocate_fixed_total_with_rng(family, e, t, config, &mut rng).map(|(occ, _)| occ)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(seed: u64) -> McmcConfig {
        McmcConfig {
            burn_in_sweeps: 5,
            sweeps_per_sample: 2,
            proposals_per_sweep: None,
            seed,
        }
    }

    #[test]
    fn exact_special_cases() {
        let mut rng = StdRng::seed_from_u64(1);
        let (occ, tag) =
            allocate_fixed_total_with_rng(OccupationFamily::ME, 0, 0, &config(1), &mut rng)
                .unwrap();
        assert!(occ.is_empty() && tag == AllocationMethod::Empty);

        let (occ, tag) =
            allocate_fixed_total_with_rng(OccupationFamily::ME, 1, 7, &config(1), &mut rng)
                .unwrap();
        assert_eq!(occ, vec![7]);
        assert_eq!(tag, AllocationMethod::SingleEdge);

        let (occ, tag) =
            allocate_fixed_total_with_rng(OccupationFamily::ME, 4, 4, &config(1), &mut rng)
                .unwrap();
        assert_eq!(occ, vec![1, 1, 1, 1]);
        assert_eq!(tag, AllocationMethod::UnitOccupations);

        let (occ, tag) = allocate_fixed_total_with_rng(
            OccupationFamily::B { layers: 3 },
            2,
            6,
            &config(1),
            &mut rng,
        )
        .unwrap();
        assert_eq!(occ, vec![3, 3]);
        assert_eq!(tag, AllocationMethod::BSaturated);
    }

    #[test]
    fn w1_composition_uniform_support() {
        // W(1), E=3, T=5: six equiprobable compositions.
        let mut counts: std::collections::HashMap<Vec<OccNum>, usize> =
            std::collections::HashMap::new();
        let trials = 6000;
        for seed in 0..trials {
            let mut rng = StdRng::seed_from_u64(seed);
            let (occ, tag) = allocate_fixed_total_with_rng(
                OccupationFamily::W { layers: 1 },
                3,
                5,
                &config(1),
                &mut rng,
            )
            .unwrap();
            assert_eq!(tag, AllocationMethod::W1ExactComposition);
            *counts.entry(occ).or_default() += 1;
        }
        assert_eq!(counts.len(), 6, "all C(4,2) = 6 compositions must appear");
        for count in counts.values() {
            let ratio = *count as f64 / (trials as f64 / 6.0);
            assert!(ratio > 0.75 && ratio < 1.25, "ratio {ratio:.2}");
        }
    }

    #[test]
    fn b2_doubles_uniform_support() {
        // B(2), E=4, T=6: six choices of two doubles.
        let mut counts: std::collections::HashMap<Vec<OccNum>, usize> =
            std::collections::HashMap::new();
        let trials = 6000;
        for seed in 0..trials {
            let mut rng = StdRng::seed_from_u64(seed);
            let (occ, tag) = allocate_fixed_total_with_rng(
                OccupationFamily::B { layers: 2 },
                4,
                6,
                &config(1),
                &mut rng,
            )
            .unwrap();
            assert_eq!(tag, AllocationMethod::B2ExactDoubles);
            *counts.entry(occ).or_default() += 1;
        }
        assert_eq!(
            counts.len(),
            6,
            "all C(4,2) = 6 double placements must appear"
        );
        for count in counts.values() {
            let ratio = *count as f64 / (trials as f64 / 6.0);
            assert!(ratio > 0.75 && ratio < 1.25, "ratio {ratio:.2}");
        }
    }

    #[test]
    fn me_and_w2_fall_back_to_gibbs() {
        // Negative controls: ME and W(2) weights vary within (E, T), so
        // they must use the Gibbs chain.
        for family in [OccupationFamily::ME, OccupationFamily::W { layers: 2 }] {
            let mut rng = StdRng::seed_from_u64(1);
            let (_, tag) =
                allocate_fixed_total_with_rng(family, 4, 8, &config(1), &mut rng).unwrap();
            assert_eq!(tag, AllocationMethod::Gibbs, "{family:?}");
        }
    }

    #[test]
    fn invalid_totals_rejected() {
        let mut rng = StdRng::seed_from_u64(1);
        assert!(
            allocate_fixed_total_with_rng(OccupationFamily::ME, 0, 3, &config(1), &mut rng)
                .is_err()
        );
        assert!(
            allocate_fixed_total_with_rng(OccupationFamily::ME, 4, 3, &config(1), &mut rng)
                .is_err()
        );
        assert!(allocate_fixed_total_with_rng(
            OccupationFamily::B { layers: 2 },
            3,
            7,
            &config(1),
            &mut rng
        )
        .is_err());
    }
}
