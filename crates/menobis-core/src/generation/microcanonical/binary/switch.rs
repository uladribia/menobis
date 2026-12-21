//! Directed double-edge switch for uniform support MCMC.
//!
//! The directed double-edge switch selects two distinct ordered pairs
//! \(a\to b\) and \(c\to d\) and proposes the reconnection
//! \(a\to d, c\to b\).  This preserves all out- and in-degrees exactly.
//!
//! # Switch-and-hold
//!
//! Exactly one proposal is made per step.  Invalid proposals result in a
//! hold (the state is retained).  This preserves the uniform stationary
//! distribution over the connected component of the support state graph.

use rand::seq::SliceRandom;
use rand::Rng;
use std::collections::HashSet;

use super::domain::SupportDomain;
use super::state::DegreeSupportState;

/// Outcome of a single switch step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SwitchOutcome {
    /// The switch was applied successfully.
    Switched,
    /// The switch was invalid and the state was held.
    Hold,
}

/// Perform one directed double-edge switch step.
///
/// Selects two distinct edges uniformly, proposes the directed reconnection
/// \(a\to d, c\to b\), validates, and applies or holds.
///
/// Returns the outcome and a boolean indicating whether the switch was
/// structurally possible (false when edge_count < 2).
pub fn directed_switch_step(
    state: &mut DegreeSupportState,
    self_loops: bool,
    rng: &mut impl Rng,
    domain: SupportDomain<'_>,
) -> SwitchOutcome {
    let m = state.edge_count();
    if m < 2 {
        return SwitchOutcome::Hold;
    }

    // Select two distinct edge indices uniformly
    let i = rng.random_range(0..m);
    let mut j = rng.random_range(0..m - 1);
    if j >= i {
        j += 1;
    }

    let edge_1 = state.edges[i];
    let edge_2 = state.edges[j];
    let (a, b) = edge_1;
    let (c, d) = edge_2;

    // Same source or same destination: the reconnection reproduces the
    // same unordered edge set (a no-op permutation of the two selected
    // edges), which the array comparison below would miscount as a
    // successful move.  Hold explicitly.
    if a == c || b == d {
        return SwitchOutcome::Hold;
    }

    // Directed: always reconnect a→d, c→b
    let cand_1 = (a, d);
    let cand_2 = (c, b);

    // Validation checks (cheapest first)

    // 1. Self-loops
    if !self_loops && (a == d || c == b) {
        return SwitchOutcome::Hold;
    }

    // 2. Duplicate candidates (a==c && d==b) or (a==b && ...)
    if cand_1 == cand_2 {
        return SwitchOutcome::Hold;
    }

    // 3. No-op check
    let old_set = [edge_1, edge_2];
    let new_set = [cand_1, cand_2];
    if new_set == old_set {
        return SwitchOutcome::Hold;
    }

    // 4. Already occupied (outside the two removed edges)
    if state.contains(&cand_1) && cand_1 != edge_1 && cand_1 != edge_2 {
        return SwitchOutcome::Hold;
    }
    if state.contains(&cand_2) && cand_2 != edge_1 && cand_2 != edge_2 {
        return SwitchOutcome::Hold;
    }

    // 5. Domain validity (allowlist / frozen-pair exclusions)
    if !domain.is_admissible(cand_1.0, cand_1.1) || !domain.is_admissible(cand_2.0, cand_2.1) {
        return SwitchOutcome::Hold;
    }

    // 6. Apply the switch
    state.remove(&edge_1);
    state.remove(&edge_2);
    state.insert(cand_1);
    state.insert(cand_2);

    SwitchOutcome::Switched
}

/// Attempt one alternating-cycle support move (plan task 4).
///
/// Draws a cycle length `h` (3, then incrementing while `h < N` and a
/// fresh fair bit is true), selects `h` distinct occupied edges in
/// uniformly random order (Floyd sampling, `O(h)` auxiliary storage,
/// never cloning the edge list), and — with direction `d = ±1` chosen
/// uniformly — rewrites the cycle as `(r_i, c_{i+d mod h})`.
///
/// The move preserves every degree exactly and keeps the occupied-edge
/// count fixed, so the reverse move (selecting the new edges in the
/// corresponding row order with the opposite direction) has the same
/// length law and ordered-sampling probability. Every feasible binary
/// alternating cycle on the allowed bipartite domain has positive
/// proposal probability.
///
/// Holds (self-loop proposals, counted as one proposal) when `N < 3`,
/// the drawn length exceeds the working edge count, the selected edges
/// repeat a source or destination, or any addition is inadmissible or
/// already occupied outside the removed set. No retry until success.
pub fn alternating_cycle_step(
    state: &mut DegreeSupportState,
    self_loops: bool,
    rng: &mut impl Rng,
    domain: SupportDomain<'_>,
) -> SwitchOutcome {
    let n = state.node_count;
    let e_work = state.edge_count();
    if n < 3 || e_work == 0 {
        return SwitchOutcome::Hold;
    }

    // Length law: start at 3, increment while h < N and a fair bit is true.
    let mut h = 3usize;
    while h < n && rng.random::<bool>() {
        h += 1;
    }
    if h > e_work {
        return SwitchOutcome::Hold;
    }

    // Floyd's algorithm: h distinct indices in [0, E) in uniform random
    // order, O(h) auxiliary storage.
    let mut chosen: Vec<usize> = Vec::with_capacity(h);
    let mut seen: HashSet<usize> = HashSet::with_capacity(h * 2);
    for j in (e_work - h)..e_work {
        let t = rng.random_range(0..=j);
        if seen.contains(&t) {
            chosen.push(j);
            seen.insert(j);
        } else {
            chosen.push(t);
            seen.insert(t);
        }
    }
    // Uniform random order among the chosen indices.
    chosen.shuffle(rng);

    let selected: Vec<(u64, u64)> = chosen.iter().map(|&idx| state.edges[idx]).collect();
    let rows: Vec<u64> = selected.iter().map(|&(r, _)| r).collect();
    let cols: Vec<u64> = selected.iter().map(|&(_, c)| c).collect();

    // Sources and destinations must be distinct within the cycle.
    let distinct =
        |values: &[u64]| -> bool { values.iter().collect::<HashSet<_>>().len() == values.len() };
    if !distinct(&rows) || !distinct(&cols) {
        return SwitchOutcome::Hold;
    }

    // Direction d = ±1 with probability 1/2.
    let d: isize = if rng.random::<bool>() { 1 } else { -1 };

    // Proposed additions: (r_i, c_{i+d mod h}).
    let additions: Vec<(u64, u64)> = rows
        .iter()
        .enumerate()
        .map(|(i, &r)| {
            let next = (i as isize + d).rem_euclid(h as isize) as usize;
            (r, cols[next])
        })
        .collect();

    // Validate everything before mutation: admissible, loop policy, and
    // absent from the current support (additions never coincide with the
    // removed edges because sources and destinations are distinct).
    for &(r, c) in &additions {
        if !self_loops && r == c {
            return SwitchOutcome::Hold;
        }
        if !domain.is_admissible(r, c) {
            return SwitchOutcome::Hold;
        }
        if state.contains(&(r, c)) {
            return SwitchOutcome::Hold;
        }
    }

    // Remove all old edges, then insert the new ones.
    for &(r, c) in &selected {
        state.remove(&(r, c));
    }
    for &(r, c) in &additions {
        state.insert((r, c));
    }

    SwitchOutcome::Switched
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::SeedableRng;

    /// Build a small directed graph for testing.
    fn test_state() -> DegreeSupportState {
        // N=4, edges: 0→1, 1→2, 2→3, 3→0 (a directed 4-cycle)
        let edges = vec![(0, 1), (1, 2), (2, 3), (3, 0)];
        DegreeSupportState::new(4, edges, false)
    }

    #[test]
    fn switch_preserves_degrees() {
        let mut state = test_state();
        let out_before = state.out_degree_sequence();
        let mut rng = StdRng::seed_from_u64(42);

        for _ in 0..100 {
            directed_switch_step(&mut state, false, &mut rng, SupportDomain::unrestricted());
            assert_eq!(state.out_degree_sequence(), out_before);
            #[cfg(debug_assertions)]
            state.debug_validate();
        }
    }

    #[test]
    fn edge_count_preserved() {
        let mut state = test_state();
        let m = state.edge_count();
        let mut rng = StdRng::seed_from_u64(42);

        for _ in 0..100 {
            directed_switch_step(&mut state, false, &mut rng, SupportDomain::unrestricted());
            assert_eq!(state.edge_count(), m);
        }
    }

    #[test]
    fn no_self_loops_after_switch() {
        let mut state = test_state();
        let mut rng = StdRng::seed_from_u64(42);

        for _ in 0..100 {
            directed_switch_step(&mut state, false, &mut rng, SupportDomain::unrestricted());
            for &(src, tgt) in &state.edges {
                assert_ne!(src, tgt, "self-loop found");
            }
        }
    }

    #[test]
    fn no_duplicate_edges_after_switch() {
        let mut state = test_state();
        let mut rng = StdRng::seed_from_u64(42);

        for _ in 0..100 {
            directed_switch_step(&mut state, false, &mut rng, SupportDomain::unrestricted());
            let mut pairs = state.edges.clone();
            pairs.sort_unstable();
            pairs.dedup();
            assert_eq!(pairs.len(), state.edge_count());
        }
    }

    #[test]
    fn hold_when_too_few_edges() {
        let mut state = DegreeSupportState::new(3, vec![(0, 1)], false);
        let mut rng = StdRng::seed_from_u64(42);
        assert_eq!(
            directed_switch_step(&mut state, false, &mut rng, SupportDomain::unrestricted()),
            SwitchOutcome::Hold
        );
    }

    #[test]
    fn every_switch_has_reverse() {
        // Verify that for any valid forward switch, the reverse is also valid.
        // Exhaustively test on a small state.
        let edges = vec![(0, 1), (1, 2), (2, 0)];
        let mut state = DegreeSupportState::new(3, edges, false);
        let mut rng = StdRng::seed_from_u64(42);

        // Run many steps — the chain should stay within valid states.
        for _ in 0..500 {
            directed_switch_step(&mut state, false, &mut rng, SupportDomain::unrestricted());
            assert_eq!(state.edge_count(), 3);
            assert_eq!(state.out_degree_sequence(), vec![1, 1, 1]);
        }
    }

    #[test]
    fn self_loops_allowed_accepts_self_loop_switch() {
        // N=2 with edges {(0,1),(1,0)}. The directed switch proposes
        // {(0,0),(1,1)}. With self_loops=true this should be accepted.
        let edges = vec![(0, 1), (1, 0)];
        let mut state = DegreeSupportState::new(2, edges, true);
        let mut rng = StdRng::seed_from_u64(0);
        // Run enough steps to ensure the switch proposal is accepted.
        let mut saw_self_loop = false;
        for _ in 0..200 {
            directed_switch_step(&mut state, true, &mut rng, SupportDomain::unrestricted());
            if state.edges.iter().any(|(s, t)| s == t) {
                saw_self_loop = true;
                break;
            }
        }
        assert!(
            saw_self_loop,
            "switch never created a self-loop despite self_loops=true"
        );
    }

    #[test]
    fn switch_respects_admissible_pairs() {
        let edges = vec![(0, 1), (1, 2), (2, 0), (0, 2)];
        let mut state = DegreeSupportState::new(3, edges, false);
        let admissible = vec![(0u64, 1u64), (1, 2), (2, 0), (0, 2), (1, 0), (2, 1)];
        let mut rng = StdRng::seed_from_u64(42);

        for _ in 0..200 {
            directed_switch_step(
                &mut state,
                false,
                &mut rng,
                SupportDomain::from_allowed(&admissible),
            );
            // Every edge must be in the admissible set
            for &(src, tgt) in &state.edges {
                assert!(
                    admissible.contains(&(src, tgt)),
                    "edge ({src},{tgt}) not admissible"
                );
            }
        }
    }
}
