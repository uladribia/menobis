//! Support-domain restriction for the binary support chains.
//!
//! Frozen pairs leave the free domain in exclusion form (sparse, never a
//! dense `N × N` candidate list). Explicit admissible lists keep their
//! existing allowlist semantics: they are never reinterpreted as
//! exclusions.

use std::collections::HashSet;

/// A restricted support domain: optional allowlist plus optional
/// exclusion set.
///
/// A pair is admissible iff it is in the allowlist (when present) and
/// not in the exclusion set (when present). Unrestricted domains admit
/// every pair allowed by the self-loop policy.
#[derive(Clone, Copy, Debug, Default)]
pub struct SupportDomain<'a> {
    /// Explicit allowlist (admissible pairs only).
    pub allowed: Option<&'a [(u64, u64)]>,
    /// Excluded coordinates (every frozen pair coordinate, positive or
    /// zero occupation).
    pub excluded: Option<&'a [(u64, u64)]>,
}

impl<'a> SupportDomain<'a> {
    /// Every pair allowed by the self-loop policy.
    #[must_use]
    pub fn unrestricted() -> Self {
        Self::default()
    }

    /// Allowlist-only domain (existing explicit admissible lists).
    #[must_use]
    pub fn from_allowed(pairs: &'a [(u64, u64)]) -> Self {
        Self {
            allowed: Some(pairs),
            excluded: None,
        }
    }

    /// Exclusion-only domain (frozen-pair residualization).
    #[must_use]
    pub fn from_excluded(pairs: &'a [(u64, u64)]) -> Self {
        Self {
            allowed: None,
            excluded: Some(pairs),
        }
    }

    /// Whether any restriction is active.
    ///
    /// Complement representation must be disabled for restricted
    /// domains: a dense complement of a restricted domain is not the
    /// original problem's complement.
    #[must_use]
    pub fn is_restricted(&self) -> bool {
        self.allowed.is_some() || self.excluded.is_some()
    }

    /// Whether the pair `(s, t)` is admissible.
    #[must_use]
    pub fn is_admissible(&self, s: u64, t: u64) -> bool {
        if let Some(allowed) = self.allowed {
            if !allowed.contains(&(s, t)) {
                return false;
            }
        }
        if let Some(excluded) = self.excluded {
            if excluded.contains(&(s, t)) {
                return false;
            }
        }
        true
    }
}

/// Exclusion set with O(1) membership for large frozen sets.
///
/// Small exclusion sets (the common case) use linear scans; larger sets
/// switch to a hash set built once.
#[derive(Clone, Debug, Default)]
pub struct ExcludedPairs {
    pairs: Vec<(u64, u64)>,
    set: Option<HashSet<(u64, u64)>>,
}

impl ExcludedPairs {
    /// Build from sorted-or-unsorted unique pairs.
    #[must_use]
    pub fn new(pairs: Vec<(u64, u64)>) -> Self {
        if pairs.len() >= 32 {
            Self {
                set: Some(pairs.iter().copied().collect()),
                pairs,
            }
        } else {
            Self { pairs, set: None }
        }
    }

    /// Whether the coordinate is excluded.
    #[must_use]
    pub fn contains(&self, s: u64, t: u64) -> bool {
        match &self.set {
            Some(set) => set.contains(&(s, t)),
            None => self.pairs.contains(&(s, t)),
        }
    }

    /// Number of excluded coordinates.
    #[must_use]
    pub fn len(&self) -> usize {
        self.pairs.len()
    }

    /// Whether nothing is excluded.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.pairs.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allowlist_and_exclusion_compose() {
        let allowed = vec![(0, 1), (1, 2)];
        let excluded = vec![(0, 1)];
        let d = SupportDomain {
            allowed: Some(&allowed),
            excluded: Some(&excluded),
        };
        assert!(!d.is_admissible(0, 1));
        assert!(d.is_admissible(1, 2));
        assert!(!d.is_admissible(2, 0));
        assert!(d.is_restricted());
    }

    #[test]
    fn unrestricted_admits_all() {
        let d = SupportDomain::unrestricted();
        assert!(!d.is_restricted());
        assert!(d.is_admissible(7, 9));
    }

    #[test]
    fn large_exclusion_uses_hash_membership() {
        let pairs: Vec<(u64, u64)> = (0..64).map(|i| (i, i + 100)).collect();
        let ex = ExcludedPairs::new(pairs);
        assert!(ex.contains(0, 100));
        assert!(!ex.contains(0, 101));
        assert_eq!(ex.len(), 64);
        assert!(!ex.is_empty());
    }
}
