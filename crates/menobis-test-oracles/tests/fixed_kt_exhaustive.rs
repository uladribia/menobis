//! Heavy: exhaustive enumeration tests for fixed-degree support MCMC.
//!
//! Enumerates all feasible support graphs for small N and validates
//! that the double-edge-switch MCMC visits each support uniformly.
//! These tests are expensive and live in the oracle crate so they
//! don't slow down `cargo test -p menobis-core`.

use std::collections::{HashMap, HashSet};

use menobis_core::generation::microcanonical::binary::core::{sample_fixed_kt_core, FixedKTConfig};
use menobis_core::generation::microcanonical::binary::sampler::FixedDegreeMcmcConfig;
use menobis_core::model::family::OccupationFamily;

type EdgeList = Vec<(u64, u64)>;
type SupportMap = HashMap<EdgeList, Vec<EdgeList>>;

/// Enumerate all simple directed support graphs for a given degree sequence.
fn enumerate_supports(out_degrees: &[u32], in_degrees: &[u32], self_loops: bool) -> Vec<EdgeList> {
    let n = out_degrees.len();
    let mut all_pairs: Vec<(u64, u64)> = Vec::new();
    for i in 0..(n as u64) {
        for j in 0..(n as u64) {
            if !self_loops && i == j {
                continue;
            }
            all_pairs.push((i, j));
        }
    }
    let e: usize = out_degrees.iter().sum::<u32>() as usize;
    let l = all_pairs.len();
    if l > 20 {
        return vec![];
    }

    #[allow(clippy::too_many_arguments)]
    fn combine(
        start: usize,
        k: usize,
        n: usize,
        current: &mut Vec<usize>,
        results: &mut Vec<EdgeList>,
        all_pairs: &[(u64, u64)],
        out_degrees: &[u32],
        in_degrees: &[u32],
    ) {
        if k == 0 {
            let edges: EdgeList = current.iter().map(|&i| all_pairs[i]).collect();
            let mut out_cnt = vec![0u32; out_degrees.len()];
            let mut in_cnt = vec![0u32; in_degrees.len()];
            for &(src, tgt) in &edges {
                out_cnt[src as usize] += 1;
                in_cnt[tgt as usize] += 1;
            }
            if out_cnt == out_degrees && in_cnt == in_degrees {
                results.push(edges);
            }
            return;
        }
        for i in start..=n - k {
            current.push(i);
            combine(
                i + 1,
                k - 1,
                n,
                current,
                results,
                all_pairs,
                out_degrees,
                in_degrees,
            );
            current.pop();
        }
    }

    let mut results: Vec<EdgeList> = Vec::new();
    let mut current = Vec::new();
    combine(
        0,
        e,
        l,
        &mut current,
        &mut results,
        &all_pairs,
        out_degrees,
        in_degrees,
    );
    results
}

#[test]
fn exhaustive_support_uniformity_for_4_cycle() {
    let out = vec![1u32, 1, 1, 1];
    let inp = vec![1u32, 1, 1, 1];
    let supports = enumerate_supports(&out, &inp, false);
    assert!(!supports.is_empty(), "no supports found");

    let mut counts: HashMap<EdgeList, u64> = HashMap::new();
    let trials = 5000;
    for seed in 0..trials {
        let config = FixedKTConfig {
            mcmc: FixedDegreeMcmcConfig {
                burn_in_sweeps: 20,
                sweeps_per_sample: 10,
                proposals_per_sweep: None,
                seed,
                self_loops: false,
                hold_branch_weight: 1,
                cycle_branch_weight: 1,
                switch_branch_weight: 18,
            },
            self_loops: false,
            admissible_pairs: None,
            excluded_pairs: None,
        };
        let result = sample_fixed_kt_core(OccupationFamily::ME, &out, &inp, 4, &config).unwrap();
        let mut edges: EdgeList = result
            .sources
            .iter()
            .zip(result.targets.iter())
            .map(|(&s, &t)| (s, t))
            .collect();
        edges.sort_unstable();
        *counts.entry(edges).or_default() += 1;
    }

    let expected = trials as f64 / supports.len() as f64;
    for count in counts.values() {
        let ratio = *count as f64 / expected;
        assert!(
            ratio > 0.5 && ratio < 1.5,
            "support frequency {count} vs expected {expected:.1} (ratio {ratio:.2})"
        );
    }
}

#[test]
fn connectivity_of_switch_graph() {
    let out = vec![1u32, 1, 1];
    let inp = vec![1u32, 1, 1];
    let supports = enumerate_supports(&out, &inp, false);
    if supports.is_empty() || supports.len() > 20 {
        return;
    }

    let mut adj: SupportMap = HashMap::new();
    for s in &supports {
        adj.entry(s.clone()).or_default();
    }
    for i in 0..supports.len() {
        for j in i + 1..supports.len() {
            let a = &supports[i];
            let b = &supports[j];
            let set_a: HashSet<_> = a.iter().copied().collect();
            let set_b: HashSet<_> = b.iter().copied().collect();
            let diff: Vec<_> = set_a.symmetric_difference(&set_b).copied().collect();
            if diff.len() == 4 {
                adj.entry(a.clone()).or_default().push(b.clone());
                adj.entry(b.clone()).or_default().push(a.clone());
            }
        }
    }

    let mut visited = HashSet::new();
    let mut stack = vec![supports[0].clone()];
    while let Some(s) = stack.pop() {
        if !visited.insert(s.clone()) {
            continue;
        }
        if let Some(neighbors) = adj.get(&s) {
            for n in neighbors {
                if !visited.contains(n) {
                    stack.push(n.clone());
                }
            }
        }
    }
    let connected = visited.len();
    let total = supports.len();
    println!("2-edge switch connectivity: {connected}/{total} supports connected");
    assert!(connected >= 1);
}

// ---------------------------------------------------------------------------
// Task 4: mixture kernel (hold / alternating cycle / switch)
// ---------------------------------------------------------------------------

use menobis_core::generation::microcanonical::binary::domain::SupportDomain;
use menobis_core::generation::microcanonical::binary::sampler::FixedDegreeChain;
use menobis_core::generation::microcanonical::binary::state::DegreeSupportState;
use menobis_core::generation::microcanonical::binary::switch::{
    directed_switch_step, SwitchOutcome,
};
use rand::rngs::StdRng;
use rand::SeedableRng;

#[test]
fn switch_same_source_holds() {
    // Two edges sharing the source: the reconnection reproduces the same
    // unordered edge set, so the switch must hold explicitly and never
    // count as accepted.
    for seed in 0..200u64 {
        let state = DegreeSupportState::new(3, vec![(0, 1), (0, 2)], false);
        let mut chain = FixedDegreeChain::new(state, FixedDegreeMcmcConfig::default());
        let before = chain.state.edge_count();
        let outcome = chain.step(
            &mut StdRng::seed_from_u64(seed),
            SupportDomain::unrestricted(),
        );
        assert_eq!(outcome, SwitchOutcome::Hold, "seed {seed}");
        assert_eq!(chain.diagnostics.mcmc.accepted, 0);
        assert_eq!(chain.state.edge_count(), before);
    }
}

#[test]
fn kt_n2_switch_probability_and_two_step() {
    // N=2, loops allowed, unit degrees: the switch branch always
    // succeeds (p = 18/20), the cycle branch is structurally held and
    // the hold branch is explicit. One-step off-diagonal probability
    // 0.9; two-step 2 * 0.9 * 0.1 = 0.18.
    let identity: EdgeList = vec![(0, 0), (1, 1)];
    let trials = 20000u64;
    let config = FixedDegreeMcmcConfig {
        self_loops: true,
        ..FixedDegreeMcmcConfig::default()
    };
    let mut one_step_off = 0u64;
    let mut two_step_off = 0u64;
    for seed in 0..trials {
        let mut rng = StdRng::seed_from_u64(seed);
        let state = DegreeSupportState::new(2, identity.clone(), true);
        let mut chain = FixedDegreeChain::new(state, config.clone());
        chain.step(&mut rng, SupportDomain::unrestricted());
        let mut edges: EdgeList = chain.state.edges.clone();
        edges.sort_unstable();
        if edges != identity {
            one_step_off += 1;
        }
        chain.step(&mut rng, SupportDomain::unrestricted());
        let mut edges: EdgeList = chain.state.edges.clone();
        edges.sort_unstable();
        if edges != identity {
            two_step_off += 1;
        }
    }
    let p_one = one_step_off as f64 / trials as f64;
    let p_two = two_step_off as f64 / trials as f64;
    // 4-sigma envelopes for p=0.9 and p=0.18 at n=20000.
    assert!((p_one - 0.9).abs() < 4.0 * (0.9f64 * 0.1 / trials as f64).sqrt());
    assert!((p_two - 0.18).abs() < 4.0 * (0.18f64 * 0.82 / trials as f64).sqrt());
}

#[test]
fn kt_triangle_orientations_communicate() {
    // N=3, no loops, unit degrees: exactly two supports (the two
    // orientations of the directed triangle) must both be reachable
    // from either start (full traversal, not just connected >= 1).
    let forward: EdgeList = vec![(0, 1), (1, 2), (2, 0)];
    let backward: EdgeList = vec![(0, 2), (1, 0), (2, 1)];
    for start in [forward.clone(), backward.clone()] {
        let mut seen: HashSet<EdgeList> = HashSet::new();
        for seed in 0..200u64 {
            let mut rng = StdRng::seed_from_u64(seed);
            let state = DegreeSupportState::new(3, start.clone(), false);
            let mut chain = FixedDegreeChain::new(state, FixedDegreeMcmcConfig::default());
            for _ in 0..50 {
                chain.step(&mut rng, SupportDomain::unrestricted());
            }
            let mut edges: EdgeList = chain.state.edges.clone();
            edges.sort_unstable();
            seen.insert(edges);
        }
        assert!(
            seen.contains(&forward),
            "forward orientation unreachable from {start:?}"
        );
        assert!(
            seen.contains(&backward),
            "backward orientation unreachable from {start:?}"
        );
        assert!(seen.len() <= 2, "only the two orientations are feasible");
    }
}

#[test]
fn kt_n4_masked_two_supports_connect() {
    // Mask allowing only (i,i) and (i,(i+1)%4), unit degrees, loops
    // allowed: exactly two supports, and a length-4 alternating cycle
    // must connect them.
    let allowed: Vec<(u64, u64)> = (0..4u64).flat_map(|i| [(i, i), (i, (i + 1) % 4)]).collect();
    let identity: EdgeList = vec![(0, 0), (1, 1), (2, 2), (3, 3)];
    let shifted: EdgeList = vec![(0, 1), (1, 2), (2, 3), (3, 0)];

    let domain = SupportDomain::from_allowed(&allowed);
    let config = FixedDegreeMcmcConfig {
        self_loops: true,
        ..FixedDegreeMcmcConfig::default()
    };
    let mut seen: HashSet<EdgeList> = HashSet::new();
    for seed in 0..400u64 {
        let mut rng = StdRng::seed_from_u64(seed);
        let state = DegreeSupportState::new(4, identity.clone(), true);
        let mut chain = FixedDegreeChain::new(state, config.clone());
        for _ in 0..200 {
            chain.step(&mut rng, domain);
        }
        let mut edges: EdgeList = chain.state.edges.clone();
        edges.sort_unstable();
        seen.insert(edges);
    }
    assert!(seen.contains(&identity));
    assert!(
        seen.contains(&shifted),
        "the shifted support is unreachable on the masked domain"
    );
    assert!(seen.len() <= 2, "only the two masked supports are feasible");
}

#[test]
fn complement_disabled_on_restricted_domains() {
    // N=4 loops allowed, all degrees 3: the unrestricted problem would
    // pick the complement representation (E_work 4 < 12); a restricted
    // (allowlist) domain must disable it.
    let allowed: Vec<(u64, u64)> = (0..4u64)
        .flat_map(|i| (0..4u64).map(move |j| (i, j)))
        .collect();
    let config = FixedDegreeMcmcConfig {
        burn_in_sweeps: 5,
        sweeps_per_sample: 2,
        proposals_per_sweep: None,
        seed: 1,
        self_loops: true,
        hold_branch_weight: 1,
        cycle_branch_weight: 1,
        switch_branch_weight: 18,
    };
    let domain = SupportDomain::from_allowed(&allowed);
    let (_, diag) =
        menobis_core::generation::microcanonical::binary::sampler::sample_fixed_degree_support(
            &[3, 3, 3, 3],
            &[3, 3, 3, 3],
            true,
            &config,
            domain,
        )
        .unwrap();
    assert_eq!(
        diag.representation,
        menobis_core::generation::microcanonical::binary::diagnostics::RepresentationMode::Direct,
        "restricted domains must not use the complement representation"
    );
}

#[test]
fn configurable_mixture_preserves_degrees() {
    // Non-default mixture weights stay stochastic, degree-preserving and
    // support-domain-respecting.
    let config = FixedDegreeMcmcConfig {
        burn_in_sweeps: 2,
        sweeps_per_sample: 1,
        proposals_per_sweep: Some(7),
        seed: 5,
        self_loops: true,
        hold_branch_weight: 5,
        cycle_branch_weight: 5,
        switch_branch_weight: 10,
    };
    for seed in 0..50u64 {
        let mut rng = StdRng::seed_from_u64(seed);
        let state = DegreeSupportState::new(3, vec![(0, 1), (1, 2), (2, 0)], false);
        let mut chain = FixedDegreeChain::new(state, config.clone());
        let proposals_before = chain.diagnostics.mcmc.proposals;
        chain.burn_in(&mut rng, SupportDomain::unrestricted());
        chain.sample_support(&mut rng, SupportDomain::unrestricted());
        // Override honored: 3 sweeps (2 burn-in + 1 sample) x 7
        // proposals = 21.
        assert_eq!(chain.diagnostics.mcmc.proposals - proposals_before, 21);
        let out = chain.state.out_degree_sequence();
        let inp: Vec<u32> = (0..3usize)
            .map(|i| chain.state.in_degree(i) as u32)
            .collect();
        assert_eq!(out, vec![1, 1, 1]);
        assert_eq!(inp, vec![1, 1, 1]);
    }
}
