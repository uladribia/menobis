//! Base-measure family abstraction for MENoBiS occupation-number models.
//!
//! Defines the three occupation families — ME (MultiEdge), B (Aggregated
//! Binary), and W (Weighted) — through their local degeneracy (base
//! measure) and support.  This is the single source of truth for
//! microcanonical and canonical degeneracy formulas.
//!
//! # Mapping
//!
//! | Family | GC distribution | Degeneracy |
//! |--------|-----------------|------------|
//! | ME     | Poisson         | `1 / t!`   |
//! | B(M)   | Binomial(M)     | `C(M, t)`  |
//! | W(M)   | NegBin(M)       | `C(M+t-1,t)`|

use crate::OccNum;

/// Thesis model-family base measure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OccupationFamily {
    /// MultiEdge: d_ME(t) = 1/t!.
    ME,
    /// Aggregated binary: d_B,M(t) = C(M, t), 0 ≤ t ≤ M.
    B { layers: u32 },
    /// Weighted: d_W,M(t) = C(M+t-1, t).
    W { layers: u32 },
}

impl OccupationFamily {
    /// Maximum admissible occupation number per pair (None = unbounded).
    pub fn max_occupation(&self) -> Option<OccNum> {
        match self {
            Self::ME | Self::W { .. } => None,
            Self::B { layers } => Some(*layers as OccNum),
        }
    }

    /// Log of the local base measure (degeneracy) for occupation `t`.
    ///
    /// - ME: `ln d(t) = -ln Γ(t+1)`
    /// - B:  `ln d(t) = ln C(M, t)` (zero degeneracy for t > M)
    /// - W:  `ln d(t) = ln C(M+t-1, t)`
    pub fn log_base_measure(&self, t: OccNum) -> f64 {
        let tf = t as f64;
        match self {
            Self::ME => -libm::lgamma(tf + 1.0),
            Self::B { layers } => {
                if t > *layers as OccNum {
                    return f64::NEG_INFINITY;
                }
                let mf = *layers as f64;
                libm::lgamma(mf + 1.0) - libm::lgamma(tf + 1.0) - libm::lgamma(mf - tf + 1.0)
            }
            Self::W { layers } => {
                let mf = *layers as f64;
                libm::lgamma(mf + tf) - libm::lgamma(tf + 1.0) - libm::lgamma(mf)
            }
        }
    }

    /// Whether `occ_num` is a valid occupation number for this family.
    ///
    /// B rejects occupation numbers above its layer capacity `M`.
    pub fn validate_occnum(&self, occ_num: OccNum) -> bool {
        match self {
            Self::B { layers } => occ_num <= *layers as OccNum,
            _ => true,
        }
    }

    /// Layer count `M` for B and W families; `None` for ME.
    pub fn layers(&self) -> Option<u32> {
        match self {
            Self::ME => None,
            Self::B { layers } | Self::W { layers } => Some(*layers),
        }
    }

    /// Difference of log base measures: `ln d(new) − ln d(old)`.
    ///
    /// Unit jumps use stable local formulas evaluated at the lower
    /// endpoint `t` (plan task 7a):
    ///
    /// | Family | stable f64 unit increment from `t` to `t + 1` |
    /// |---|---|
    /// | ME | `−ln(t + 1)` |
    /// | B | `ln(M − t) − ln(t + 1)` for `t < M` (else `−∞`) |
    /// | W | `ln_1p((M − 1) / (t + 1))`, exactly `0` for `M = 1` |
    ///
    /// Decreases negate the unit increment at the smaller endpoint; for
    /// `B` near balance the increment uses `ln_1p((a−b)/b)` with a signed
    /// wide integer difference (`a = M − t`, `b = t + 1`, used when
    /// `|a − b| ≤ b/2`) to avoid rounding the argument toward −1. Jumps
    /// of magnitude greater than one keep the full log difference.
    /// Equal endpoints return `0.0` exactly.
    pub fn delta_log_base_measure(&self, old: OccNum, new: OccNum) -> f64 {
        if old == new {
            return 0.0;
        }
        // Magnitude of the jump via checked wide-integer difference
        // (no u64 overflow near the representable extremes).
        let magnitude = if new > old {
            i128::from(new) - i128::from(old)
        } else {
            i128::from(old) - i128::from(new)
        };
        if magnitude == 1 {
            let (t_low, increasing) = if new > old { (old, true) } else { (new, false) };
            let unit = self.unit_log_ratio(t_low);
            if increasing {
                unit
            } else {
                -unit
            }
        } else {
            self.log_base_measure(new) - self.log_base_measure(old)
        }
    }

    /// Stable degeneracy log-ratio for a unit occupation increase
    /// `t → t + 1` at the lower endpoint `t`.
    fn unit_log_ratio(&self, t: OccNum) -> f64 {
        match self {
            Self::ME => -(t as f64 + 1.0).ln(),
            Self::B { layers } => {
                let m = *layers as OccNum;
                if t >= m {
                    // t + 1 exceeds the layer capacity: illegal endpoint.
                    return f64::NEG_INFINITY;
                }
                let a = m - t; // checked above: t < m
                let b = match t.checked_add(1) {
                    Some(b) => b,
                    None => return f64::NEG_INFINITY,
                };
                let diff = i128::from(a) - i128::from(b);
                if diff.unsigned_abs() <= u128::from(b / 2) {
                    // Near balance: ln_1p((a−b)/b) keeps precision.
                    (diff as f64 / b as f64).ln_1p()
                } else {
                    (a as f64).ln() - (b as f64).ln()
                }
            }
            Self::W { layers } => {
                let m_minus_1 = u64::from(*layers - 1);
                let ratio = match t.checked_add(1) {
                    Some(t1) => m_minus_1 as f64 / t1 as f64,
                    // At the u64 extreme the analytic limit is (M−1)/t.
                    None => m_minus_1 as f64 / t as f64,
                };
                ratio.ln_1p()
            }
        }
    }
}

// Conversion to the existing distribution-level enum for backward
// compatibility during the refactor.  Will be removed once all callers
// are migrated to the new family type.
impl From<OccupationFamily> for crate::distribution::OccupationFamily {
    fn from(family: OccupationFamily) -> Self {
        match family {
            OccupationFamily::ME => Self::Poisson,
            OccupationFamily::B { layers } => Self::Binomial(layers),
            OccupationFamily::W { layers: 1 } => Self::Geometric,
            OccupationFamily::W { layers } => Self::NegativeBinomial(layers),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn me_log_base(t: u64) -> f64 {
        -libm::lgamma(t as f64 + 1.0)
    }

    fn b_log_base(t: u64, m: u32) -> f64 {
        if t > m as u64 {
            return f64::NEG_INFINITY;
        }
        let mf = m as f64;
        libm::lgamma(mf + 1.0) - libm::lgamma(t as f64 + 1.0) - libm::lgamma(mf - t as f64 + 1.0)
    }

    fn w_log_base(t: u64, m: u32) -> f64 {
        let mf = m as f64;
        libm::lgamma(mf + t as f64) - libm::lgamma(t as f64 + 1.0) - libm::lgamma(mf)
    }

    #[test]
    fn me_values() {
        let f = OccupationFamily::ME;
        assert!((f.log_base_measure(0) - me_log_base(0)).abs() < 1e-12);
        assert!((f.log_base_measure(1) - me_log_base(1)).abs() < 1e-12);
        assert!((f.log_base_measure(5) - me_log_base(5)).abs() < 1e-12);
    }

    #[test]
    fn b_values() {
        let f = OccupationFamily::B { layers: 4 };
        for t in 0..=4 {
            assert!((f.log_base_measure(t) - b_log_base(t, 4)).abs() < 1e-12);
        }
        assert!(f.log_base_measure(5).is_infinite() && f.log_base_measure(5) < 0.0);
    }

    #[test]
    fn w_values() {
        let f = OccupationFamily::W { layers: 3 };
        for t in 0..5u64 {
            assert!((f.log_base_measure(t) - w_log_base(t, 3)).abs() < 1e-12);
        }
    }

    #[test]
    fn unit_deltas_match_enumerated_weights() {
        // Legal small counts against independently enumerated
        // factorial/binomial weights (plan task 7a).
        for t in 0..12u64 {
            let d = OccupationFamily::ME.delta_log_base_measure(t, t + 1);
            let expected = -(t as f64 + 1.0).ln();
            assert!((d - expected).abs() < 1e-12, "ME t={t}: {d} vs {expected}");

            for m in [1u32, 2, 3, 5] {
                if t < m as u64 {
                    let d = OccupationFamily::B { layers: m }.delta_log_base_measure(t, t + 1);
                    let expected = ((m as u64 - t) as f64).ln() - (t as f64 + 1.0).ln();
                    assert!((d - expected).abs() < 1e-12, "B M={m} t={t}");
                }
                let d = OccupationFamily::W { layers: m }.delta_log_base_measure(t, t + 1);
                let expected = ((m as f64 - 1.0) / (t as f64 + 1.0)).ln_1p();
                assert!((d - expected).abs() < 1e-12, "W M={m} t={t}");
            }
        }
    }

    #[test]
    fn forward_reverse_cancellation() {
        for family in [
            OccupationFamily::ME,
            OccupationFamily::B { layers: 3 },
            OccupationFamily::W { layers: 1 },
            OccupationFamily::W { layers: 4 },
        ] {
            for t in 0..10u64 {
                // Only legal endpoints participate in the cancellation
                // check (B saturation is an -inf/+inf pair).
                let legal = match family {
                    OccupationFamily::B { layers } => t < u64::from(layers),
                    _ => true,
                };
                if !legal {
                    continue;
                }
                let up = family.delta_log_base_measure(t, t + 1);
                let down = family.delta_log_base_measure(t + 1, t);
                assert!((up + down).abs() < 1e-12, "{family:?} t={t}");
            }
        }
    }

    #[test]
    fn equal_endpoints_return_zero_exactly() {
        for family in [
            OccupationFamily::ME,
            OccupationFamily::B { layers: 2 },
            OccupationFamily::W { layers: 3 },
        ] {
            for t in [0u64, 1, 7] {
                assert_eq!(family.delta_log_base_measure(t, t), 0.0);
            }
        }
    }

    #[test]
    fn b_saturation_is_negative_infinity() {
        // Unit increase at the capacity is illegal: -inf.
        assert_eq!(
            OccupationFamily::B { layers: 2 }.delta_log_base_measure(2, 3),
            f64::NEG_INFINITY
        );
        // Decreasing out of an illegal endpoint gives +inf.
        assert_eq!(
            OccupationFamily::B { layers: 2 }.delta_log_base_measure(3, 2),
            f64::INFINITY
        );
        // M = 1: B behaves like Bernoulli; 0 -> 1 is a no-op ratio.
        assert_eq!(
            OccupationFamily::B { layers: 1 }.delta_log_base_measure(0, 1),
            0.0
        );
    }

    #[test]
    fn w1_unit_delta_is_exactly_zero() {
        let family = OccupationFamily::W { layers: 1 };
        for t in 0..64u64 {
            assert_eq!(family.delta_log_base_measure(t, t + 1), 0.0);
        }
    }

    #[test]
    fn large_values_use_analytic_ratios() {
        // Near u64::MAX the lgamma reference is meaningless; compare
        // against analytic ratios instead (plan task 7a).
        let t = u64::MAX - 8;
        // ME: delta = -ln(t+1) (no u64 overflow).
        let me = OccupationFamily::ME.delta_log_base_measure(t, t + 1);
        let me_expected = -(t as f64 + 1.0f64).ln();
        assert!((me - me_expected).abs() <= 1e-9 * me_expected.abs());

        // W: delta = ln_1p((M-1)/(t+1)) ~ (M-1)/(t+1), tiny and positive.
        for m in [1u32, 2, 5] {
            let w = OccupationFamily::W { layers: m }.delta_log_base_measure(t, t + 1);
            let expected = ((m as f64 - 1.0) / (t as f64 + 1.0)).ln_1p();
            assert!((w - expected).abs() < 1e-15, "W M={m}: {w} vs {expected}");
            assert!(w.is_finite());
        }
    }

    #[test]
    fn multi_step_jumps_keep_full_difference() {
        // Jumps of magnitude > 1 must keep the exact log difference.
        for family in [
            OccupationFamily::ME,
            OccupationFamily::B { layers: 5 },
            OccupationFamily::W { layers: 3 },
        ] {
            for (old, new) in [(0u64, 4u64), (2, 9), (9, 2), (5, 5)] {
                let d = family.delta_log_base_measure(old, new);
                let full = family.log_base_measure(new) - family.log_base_measure(old);
                assert_eq!(d, full, "{family:?} {old}->{new}");
            }
        }
    }

    #[test]
    fn delta_equals_full_difference() {
        for family in [
            OccupationFamily::ME,
            OccupationFamily::B { layers: 5 },
            OccupationFamily::W { layers: 3 },
            OccupationFamily::W { layers: 1 },
        ] {
            for old in 0..6u64 {
                for new in 0..6u64 {
                    let delta = family.delta_log_base_measure(old, new);
                    let full = family.log_base_measure(new) - family.log_base_measure(old);
                    assert!(
                        (delta - full).abs() < 1e-10,
                        "{family:?}: {delta} vs {full}"
                    );
                }
            }
        }
    }

    #[test]
    fn max_occupation() {
        assert_eq!(OccupationFamily::ME.max_occupation(), None);
        assert_eq!(OccupationFamily::W { layers: 3 }.max_occupation(), None);
        assert_eq!(OccupationFamily::B { layers: 7 }.max_occupation(), Some(7));
    }

    #[test]
    fn conversion_to_distribution_family() {
        use crate::distribution::OccupationFamily as DistFam;
        assert_eq!(DistFam::from(OccupationFamily::ME), DistFam::Poisson);
        assert_eq!(
            DistFam::from(OccupationFamily::B { layers: 5 }),
            DistFam::Binomial(5)
        );
        assert_eq!(
            DistFam::from(OccupationFamily::W { layers: 1 }),
            DistFam::Geometric
        );
        assert_eq!(
            DistFam::from(OccupationFamily::W { layers: 3 }),
            DistFam::NegativeBinomial(3)
        );
    }
}
