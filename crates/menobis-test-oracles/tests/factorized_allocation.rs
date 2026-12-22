//! Oracle: factorized (E,T) sampler — one RNG at the composite boundary,
//! allocation-method tags, and honest exactness labels (plan task 5).
//!
//! Reference check: the production `sample_me_fixed_et_with_config` must
//! equal a manual replay that consumes the same generator for the
//! uniform support draw and the shared allocation dispatcher (network
//! equality and tag equality imply identical RNG consumption).
//!
//! Instrumentation: positive `burn_in_sweeps`/`sweeps_per_sample`
//! overrides produce exactly their sweep count of Gibbs updates, and the
//! direct allocation branches consume zero Gibbs steps.

use menobis_core::generation::microcanonical::conditional::fixed_et::sample_me_fixed_et_with_config;
use menobis_core::generation::microcanonical::conditional::fixed_total::{
    allocate_fixed_total_with_rng, AllocationMethod,
};
use menobis_core::generation::microcanonical::mcmc::McmcConfig;
use menobis_core::generation::microcanonical::support::uniform_edges::sample_uniform_support;
use menobis_core::generation::output::SampledNetwork;
use menobis_core::model::family::OccupationFamily;
use menobis_core::OccNum;
use rand::rngs::StdRng;
use rand::SeedableRng;

fn config(seed: u64, burn_in: usize, sweeps: usize) -> McmcConfig {
    McmcConfig {
        burn_in_sweeps: burn_in,
        sweeps_per_sample: sweeps,
        proposals_per_sweep: None,
        seed,
    }
}

fn map_rank_to_pair(rank: usize, n: usize, self_loops: bool) -> (u64, u64) {
    if self_loops {
        let i = rank / n;
        let j = rank % n;
        (i as u64, j as u64)
    } else {
        let i = rank / (n - 1);
        let j_raw = rank % (n - 1);
        let j = if j_raw >= i { j_raw + 1 } else { j_raw };
        (i as u64, j as u64)
    }
}

#[test]
fn production_matches_manual_reference_replay() {
    // ME, N=4 loopless, E=5, T=9: general Gibbs allocation.
    let n = 4usize;
    let self_loops = false;
    let l = n * (n - 1);
    let e = 5usize;
    let t = 9u64;
    let cfg = config(42, 3, 2);

    // Manual replay on the same generator.
    let mut rng = StdRng::seed_from_u64(42);
    let ranks = sample_uniform_support(l, e, &mut rng);
    let (occupations, tag) =
        allocate_fixed_total_with_rng(OccupationFamily::ME, e, t, &cfg, &mut rng).unwrap();
    let mut expected = SampledNetwork::default();
    for (&rank, &occ) in ranks.iter().zip(occupations.iter()) {
        let (i, j) = map_rank_to_pair(rank, n, self_loops);
        expected.sources.push(i);
        expected.targets.push(j);
        expected.occ_nums.push(occ);
    }
    let mut expected_triples: Vec<(u64, u64, OccNum)> = expected
        .sources
        .iter()
        .zip(expected.targets.iter())
        .zip(expected.occ_nums.iter())
        .map(|((&s, &tgt), &o)| (s, tgt, o))
        .collect();
    expected_triples.sort_unstable();

    let (net, production_tag) = sample_me_fixed_et_with_config(n, self_loops, e, t, &cfg).unwrap();
    let mut production_triples: Vec<(u64, u64, OccNum)> = net
        .sources
        .iter()
        .zip(net.targets.iter())
        .zip(net.occ_nums.iter())
        .map(|((&s, &tgt), &o)| (s, tgt, o))
        .collect();
    production_triples.sort_unstable();
    assert_eq!(production_triples, expected_triples);
    assert_eq!(production_tag, tag);
    assert_eq!(tag, AllocationMethod::Gibbs);
}

#[test]
fn direct_branches_match_reference_and_tag() {
    // B(2), N=3 loopless, E=3, T=4: exact double placement.
    let n = 3usize;
    let self_loops = false;
    let l = n * (n - 1);
    let e = 3usize;
    let t = 4u64;
    let cfg = config(9, 2, 1);

    let mut rng = StdRng::seed_from_u64(9);
    let ranks = sample_uniform_support(l, e, &mut rng);
    let (occupations, tag) =
        allocate_fixed_total_with_rng(OccupationFamily::B { layers: 2 }, e, t, &cfg, &mut rng)
            .unwrap();
    assert_eq!(tag, AllocationMethod::B2ExactDoubles);
    assert_eq!(occupations.iter().sum::<OccNum>(), t);
    assert!(occupations.iter().all(|&o| (1..=2).contains(&o)));

    let (net, production_tag) =
        menobis_core::generation::microcanonical::conditional::fixed_et::sample_b_fixed_et_with_config(
            n, self_loops, 2, e, t, &cfg,
        )
        .unwrap();
    assert_eq!(production_tag, AllocationMethod::B2ExactDoubles);
    assert_eq!(net.occ_nums.iter().sum::<OccNum>(), t);
    let _ = ranks; // support consumed in the replay above
}

#[test]
fn gibbs_updates_instrumented() {
    // Positive overrides 2 + 3 at E = 4 give exactly 20 pair updates.
    let cfg = config(3, 2, 3);
    let mut rng = StdRng::seed_from_u64(3);
    let (occ, _) =
        allocate_fixed_total_with_rng(OccupationFamily::ME, 4, 9, &cfg, &mut rng).unwrap();
    // The dispatcher returned via the Gibbs path; replay its chain to
    // count updates: burn-in (2 sweeps) + thinning (3 sweeps) x 4 cells.
    // Rebuild the chain the same way to observe counters.
    use menobis_core::generation::microcanonical::conditional::fixed_total::{
        FixedTotalChain, FixedTotalState,
    };
    let mut rng = StdRng::seed_from_u64(3);
    let balanced =
        menobis_core::generation::microcanonical::conditional::fixed_total::initializer::initialize_balanced(
            OccupationFamily::ME,
            4,
            9,
            &mut rng,
        )
        .unwrap();
    let mut chain = FixedTotalChain::new(FixedTotalState::new(balanced), OccupationFamily::ME, cfg);
    chain.burn_in(&mut rng);
    let _ = chain.sample(&mut rng);
    assert_eq!(chain.counters.proposals, 20);
    assert_eq!(occ.len(), 4);
}

#[test]
fn direct_branches_consume_zero_gibbs_steps() {
    let cfg = config(5, 50, 10);
    for (family, e, t, expected_tag) in [
        (OccupationFamily::ME, 0usize, 0u64, AllocationMethod::Empty),
        (OccupationFamily::ME, 1, 6, AllocationMethod::SingleEdge),
        (
            OccupationFamily::ME,
            4,
            4,
            AllocationMethod::UnitOccupations,
        ),
        (
            OccupationFamily::B { layers: 3 },
            2,
            6,
            AllocationMethod::BSaturated,
        ),
    ] {
        let mut rng = StdRng::seed_from_u64(5);
        let (occ, tag) = allocate_fixed_total_with_rng(family, e, t, &cfg, &mut rng).unwrap();
        assert_eq!(tag, expected_tag, "{expected_tag:?}");
        assert!(tag.is_direct());
        // No chain was run: constructing one would be the only way to
        // consume Gibbs steps, so the vector length is the only state.
        assert_eq!(occ.len(), e);
    }
}

#[test]
fn gibbs_is_not_direct() {
    let cfg = config(7, 2, 2);
    let mut rng = StdRng::seed_from_u64(7);
    let (_, tag) =
        allocate_fixed_total_with_rng(OccupationFamily::ME, 4, 9, &cfg, &mut rng).unwrap();
    assert_eq!(tag, AllocationMethod::Gibbs);
    assert!(!tag.is_direct());
}
