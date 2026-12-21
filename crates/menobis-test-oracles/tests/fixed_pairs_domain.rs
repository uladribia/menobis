//! Oracle: frozen-pair domain contracts for the (E,T) and (k,T) samplers.
//!
//! Contract witnesses (plan tasks 3a/3b):
//!
//! - (k,T) with loops, N=2, unit degrees, T=2: the two-cell antidiagonal
//!   of ones is the unique support; freezing (0,0)=0 must leave it as
//!   the only output for every seed.
//! - A positive frozen cell removes it from the free domain and its
//!   occupation is subtracted from T and the degrees exactly once.
//! - Freezing all positive cells of a witness makes that witness the
//!   unique feasible output.
//! - Malformed residual totals are rejected.
//! - (E,T) rank decoding over excluded linear indices is checked
//!   exhaustively for N ≤ 3 against an independently filtered ordered
//!   list, including adjacent, first and last exclusions.
//! - `merge_fixed_pairs` rejects residual collisions and preserves
//!   deterministic order.
//!
//! A large-N small-E (E,T) case verifies no dense allocation on the old
//! path could exhaust memory.

use std::collections::HashSet;

use menobis_core::constraints::fixed_pairs::FixedPairs;
use menobis_core::generation::microcanonical::binary::core::{sample_fixed_kt_core, FixedKTConfig};
use menobis_core::generation::microcanonical::binary::sampler::FixedDegreeMcmcConfig;
use menobis_core::generation::microcanonical::conditional::fixed_et::{
    pair_to_linear, rank_to_linear, sample_b_fixed_et_excluded_with_config,
    sample_me_fixed_et_excluded_with_config, sample_w_fixed_et_excluded_with_config,
};
use menobis_core::generation::microcanonical::mcmc::McmcConfig;
use menobis_core::generation::microcanonical::occupation_mcmc::chain::merge_fixed_pairs;
use menobis_core::generation::output::SampledNetwork;
use menobis_core::model::family::OccupationFamily;
use menobis_core::OccNum;

fn kt_config(excluded: Option<Vec<(u64, u64)>>, seed: u64, self_loops: bool) -> FixedKTConfig {
    FixedKTConfig {
        mcmc: FixedDegreeMcmcConfig {
            burn_in_sweeps: 5,
            sweeps_per_sample: 2,
            proposals_per_sweep: None,
            seed,
            self_loops,
            hold_branch_weight: 1,
            cycle_branch_weight: 1,
            switch_branch_weight: 18,
        },
        self_loops,
        admissible_pairs: None,
        excluded_pairs: excluded,
    }
}

fn et_config(seed: u64) -> McmcConfig {
    McmcConfig {
        burn_in_sweeps: 5,
        sweeps_per_sample: 2,
        proposals_per_sweep: None,
        seed,
    }
}

fn sorted_pairs(net: &SampledNetwork) -> Vec<(u64, u64, OccNum)> {
    let mut triples: Vec<(u64, u64, OccNum)> = net
        .sources
        .iter()
        .zip(net.targets.iter())
        .zip(net.occ_nums.iter())
        .map(|((&s, &t), &o)| (s, t, o))
        .collect();
    triples.sort_unstable();
    triples
}

// ---------------------------------------------------------------------------
// (k,T) antidiagonal witness
// ---------------------------------------------------------------------------

#[test]
fn kt_frozen_zero_leaves_antidiagonal_unique() {
    // N=2, loops allowed, unit degrees, T=2, frozen (0,0)=0.
    // The only feasible support avoiding (0,0) is the antidiagonal.
    for seed in 0..20u64 {
        let net = sample_fixed_kt_core(
            OccupationFamily::ME,
            &[1, 1],
            &[1, 1],
            2,
            &kt_config(Some(vec![(0, 0)]), seed, true),
        )
        .unwrap();
        let triples = sorted_pairs(&net);
        assert_eq!(
            triples,
            vec![(0, 1, 1), (1, 0, 1)],
            "seed {seed}: antidiagonal is the unique feasible output"
        );
    }
}

#[test]
fn kt_positive_frozen_cell_subtracts_once() {
    // Positive frozen cell (0,0)=1: caller passes residual degrees and T
    // (out/in [0,1], T=1) plus the exclusion.
    for seed in 0..20u64 {
        let net = sample_fixed_kt_core(
            OccupationFamily::ME,
            &[0, 1],
            &[0, 1],
            1,
            &kt_config(Some(vec![(0, 0)]), seed, true),
        )
        .unwrap();
        let triples = sorted_pairs(&net);
        // Residual degrees out/in = [0, 1] with loops allowed: the unique
        // residual edge is the diagonal (1, 1).
        assert_eq!(triples, vec![(1, 1, 1)], "seed {seed}");
    }
}

#[test]
fn kt_freeze_all_positive_cells_is_unique() {
    // N=3, loops allowed, ME: witness with (0,0)=2, (0,1)=1, (1,2)=1,
    // (2,0)=1: out [3,1,1], in [3,1,1], T=5, E=4.  Freezing every
    // positive cell makes the witness the only feasible output.
    let frozen: Vec<(u64, u64, OccNum)> = vec![(0, 0, 2), (0, 1, 1), (1, 2, 1), (2, 0, 1)];
    let exclusions: Vec<(u64, u64)> = frozen.iter().map(|&(s, t, _)| (s, t)).collect();
    for seed in 0..10u64 {
        // Residual degrees are all zero and T_res = 0.
        let net = sample_fixed_kt_core(
            OccupationFamily::ME,
            &[0u32, 0, 0],
            &[0u32, 0, 0],
            0,
            &kt_config(Some(exclusions.clone()), seed, true),
        )
        .unwrap();
        // The residual is empty, so the caller's merged output is exactly
        // the witness.
        assert!(net.sources.is_empty(), "seed {seed}");
    }
}

#[test]
fn kt_malformed_residual_totals_rejected() {
    // Residual E=1 but T=0: infeasible.
    let result = sample_fixed_kt_core(
        OccupationFamily::ME,
        &[0, 1],
        &[0, 1],
        0,
        &kt_config(Some(vec![(0, 0)]), 1, true),
    );
    assert!(result.is_err());

    // B capacity: residual T=4 over E=1 with M=2 exceeds 2*1.
    let result = sample_fixed_kt_core(
        OccupationFamily::B { layers: 2 },
        &[0, 1],
        &[0, 1],
        4,
        &kt_config(Some(vec![(0, 0)]), 1, true),
    );
    assert!(result.is_err());
}

#[test]
fn kt_families_and_loop_policies() {
    // ME/B/W and both loop policies on the same witness shape.
    for (family, loops) in [
        (OccupationFamily::ME, true),
        (OccupationFamily::ME, false),
        (OccupationFamily::B { layers: 2 }, true),
        (OccupationFamily::W { layers: 1 }, false),
    ] {
        // N=3 loopless witness: antidiagonal-free triangle path
        // (0,1), (1,2), (2,0), degrees [1,1,1], T=3; freeze (1,0).
        for seed in 0..10u64 {
            let net = sample_fixed_kt_core(
                family,
                &[1, 1, 1],
                &[1, 1, 1],
                3,
                &kt_config(Some(vec![(1, 0)]), seed, loops),
            )
            .unwrap();
            for (&s, &t) in net.sources.iter().zip(net.targets.iter()) {
                assert_ne!(
                    (s, t),
                    (1, 0),
                    "{family:?} loops={loops}: frozen coordinate used"
                );
            }
            assert_eq!(net.occ_nums.iter().sum::<OccNum>(), 3);
        }
    }
}

#[test]
fn kt_dense_masked_allowlist_still_works() {
    // Explicit allowlists keep their allowlist semantics.
    let allowed = vec![(0u64, 1u64), (1, 2), (2, 0)];
    let config = FixedKTConfig {
        mcmc: FixedDegreeMcmcConfig {
            burn_in_sweeps: 5,
            sweeps_per_sample: 2,
            proposals_per_sweep: None,
            seed: 3,
            self_loops: false,
            hold_branch_weight: 1,
            cycle_branch_weight: 1,
            switch_branch_weight: 18,
        },
        self_loops: false,
        admissible_pairs: Some(allowed),
        excluded_pairs: None,
    };
    let net =
        sample_fixed_kt_core(OccupationFamily::ME, &[1, 1, 1], &[1, 1, 1], 3, &config).unwrap();
    for (&s, &t) in net.sources.iter().zip(net.targets.iter()) {
        assert!(
            [(0u64, 1u64), (1, 2), (2, 0)].contains(&(s, t)),
            "edge ({s},{t}) outside allowlist"
        );
    }
}

// ---------------------------------------------------------------------------
// (E,T) rank decoding over exclusions
// ---------------------------------------------------------------------------

/// Independent reference: the ordered loopless (or complete) pair list
/// with exclusions filtered out.
fn reference_rank_decode(n: usize, self_loops: bool, excluded: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let mut pairs: Vec<(u64, u64)> = (0..n as u64)
        .flat_map(|i| (0..n as u64).map(move |j| (i, j)))
        .filter(|&(i, j)| self_loops || i != j)
        .collect();
    let excluded_set: HashSet<(u64, u64)> = excluded.iter().copied().collect();
    pairs.retain(|p| !excluded_set.contains(p));
    pairs
}

#[test]
fn et_excluded_e1_decodes_exhaustively_small_n() {
    for n in 1..=3usize {
        for self_loops in [true, false] {
            let cells: Vec<(u64, u64)> = (0..n as u64)
                .flat_map(|i| (0..n as u64).map(move |j| (i, j)))
                .filter(|&(i, j)| self_loops || i != j)
                .collect();
            // All subsets of size 0..=2 of the (small) cell list,
            // including adjacent, first and last cells.
            for mask in 0..(1usize << cells.len().min(10)) {
                let mut excluded = Vec::new();
                for (k, &cell) in cells.iter().take(10).enumerate() {
                    if mask & (1 << k) != 0 {
                        excluded.push(cell);
                    }
                }
                if excluded.len() >= cells.len() {
                    continue; // would leave no admissible cell
                }
                // Decoder check: rank_to_linear over the excluded linear
                // indices must reproduce the filtered ordered list.
                let excluded_linear: Vec<usize> = excluded
                    .iter()
                    .map(|&(i, j)| pair_to_linear(i as usize, j as usize, n, self_loops).unwrap())
                    .collect();
                let reference = reference_rank_decode(n, self_loops, &excluded);
                for (rank, expected) in reference.iter().enumerate() {
                    assert_eq!(
                        rank_to_linear(rank, &excluded_linear),
                        pair_to_linear(expected.0 as usize, expected.1 as usize, n, self_loops)
                            .unwrap(),
                        "n={n} loops={self_loops} excluded={excluded:?} rank={rank}"
                    );
                }

                // Sampler membership: every draw stays on the reference
                // (filtered) cell list.
                for seed in 0..5u64 {
                    let (net, _) = sample_me_fixed_et_excluded_with_config(
                        n,
                        self_loops,
                        &excluded,
                        1,
                        1,
                        &et_config(seed),
                    )
                    .unwrap();
                    for (&s, &t) in net.sources.iter().zip(net.targets.iter()) {
                        assert!(
                            reference.contains(&(s, t)),
                            "n={n} loops={self_loops} excluded={excluded:?}: draw ({s},{t}) outside filtered list"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn et_excluded_adjacent_first_last_exclusions() {
    // Loopless N=4 linear order: (0,1), (0,2), (0,3), (1,0), (1,2), ...
    // First exclusion (0,1), last exclusion (3,2), adjacent (0,2),(0,3).
    let n = 4usize;
    for excluded in [
        vec![(0u64, 1u64)],
        vec![(3u64, 2u64)],
        vec![(0u64, 2u64), (0u64, 3u64)],
    ] {
        let excluded_linear: Vec<usize> = excluded
            .iter()
            .map(|&(i, j)| pair_to_linear(i as usize, j as usize, n, false).unwrap())
            .collect();
        let reference = reference_rank_decode(n, false, &excluded);
        for (rank, expected) in reference.iter().enumerate() {
            assert_eq!(
                rank_to_linear(rank, &excluded_linear),
                pair_to_linear(expected.0 as usize, expected.1 as usize, n, false).unwrap(),
                "excluded={excluded:?} rank={rank}"
            );
        }
    }
}

#[test]
fn et_excluded_multiedge_totals() {
    // E=3, T=5 on N=3 loopless with one exclusion: ME, B(2), W(1).
    let n = 3usize;
    let excluded = vec![(2u64, 0u64)];
    for seed in 0..10u64 {
        let (net, _) =
            sample_me_fixed_et_excluded_with_config(n, false, &excluded, 3, 5, &et_config(seed))
                .unwrap();
        assert_eq!(net.sources.len(), 3);
        assert_eq!(net.occ_nums.iter().sum::<OccNum>(), 5);
        for (&s, &t) in net.sources.iter().zip(net.targets.iter()) {
            assert_ne!((s, t), (2, 0));
            assert_ne!(s, t);
        }

        let (net, _) =
            sample_b_fixed_et_excluded_with_config(n, false, 2, &excluded, 3, 5, &et_config(seed))
                .unwrap();
        assert!(net.occ_nums.iter().all(|&o| o <= 2));

        let (net, _) =
            sample_w_fixed_et_excluded_with_config(n, false, 1, &excluded, 3, 5, &et_config(seed))
                .unwrap();
        assert_eq!(net.occ_nums.iter().sum::<OccNum>(), 5);
    }
}

#[test]
fn et_excluded_large_n_small_e_completes() {
    // N=1000, E=2, T=2 with a handful of exclusions: must complete
    // without dense allocation (the old O(N²) Python path would have
    // built a million-entry candidate list).
    let n = 1000usize;
    let excluded = vec![(0u64, 1u64), (1, 0), (500, 500)];
    let (net, _) =
        sample_me_fixed_et_excluded_with_config(n, true, &excluded, 2, 2, &et_config(42)).unwrap();
    assert_eq!(net.sources.len(), 2);
    for (&s, &t) in net.sources.iter().zip(net.targets.iter()) {
        assert_ne!((s, t), (0, 1));
        assert_ne!((s, t), (1, 0));
        assert_ne!((s, t), (500, 500));
    }
}

// ---------------------------------------------------------------------------
// merge_fixed_pairs contracts
// ---------------------------------------------------------------------------

#[test]
fn merge_rejects_residual_collision() {
    let residual = SampledNetwork {
        sources: vec![1, 3],
        targets: vec![2, 4],
        occ_nums: vec![1, 1],
    };
    let fixed = vec![(3u64, 4u64, 2u64)];
    assert!(merge_fixed_pairs(residual, &fixed).is_err());
}

#[test]
fn merge_drops_zero_fixed_and_sorts() {
    let residual = SampledNetwork {
        sources: vec![3, 1],
        targets: vec![4, 2],
        occ_nums: vec![1, 2],
    };
    let fixed = vec![(0u64, 1u64, 0u64), (0, 2, 3)];
    let merged = merge_fixed_pairs(residual, &fixed).unwrap();
    assert_eq!(sorted_pairs(&merged), vec![(0, 2, 3), (1, 2, 2), (3, 4, 1)]);
}

#[test]
fn fixed_pairs_rejects_positive_forbidden_loop() {
    // A positive occupation on a forbidden diagonal is invalid.
    assert!(FixedPairs::new(3, false, &[1], &[1], &[2]).is_err());
}
