---
description: Sample a directed network with hard constraints, check the result and identify the limits of each microcanonical sampler.
---

# Microcanonical sampling

## TL;DR

Choose the quantities that must match the observed network in **every**
draw. Supply them directly to `sample_model`. Only `STRENGTH_COST` fits a
parameter internally, to match cost **in expectation**.

A feasible table can satisfy every margin and still have the wrong
probability under the null. Before using sample frequencies for inference,
check the [limitations of the sampler](../performance/mcmc-diagnostics.md).

## Choose the constraints

| Keep fixed | Python constraint | What can still vary |
|---|---|---|
| Occupied pairs \(E\) and events \(T\) | `EDGES_EVENTS` | Which pairs carry the events and how many each carries |
| In/out degrees \(k\) and \(T\) | `DEGREE_EVENTS` | Partners and node strengths |
| In/out strengths \(s\) | `STRENGTH` | Degrees and occupied pairs |
| \(s\) and \(E\) | `STRENGTH_EDGES` | Individual degrees and partners |
| \(s\) and \(k\) | `STRENGTH_DEGREE` | Partners and allocation on the support |
| \(s\), with an expected cost | `STRENGTH_COST` | Realized total cost and support |

For example, to test whether a hub concentrates its traffic unusually
strongly **given its number of partners**, fix both strengths and degrees.
Fixing the global edge count alone leaves that hub's degree free.

## Derive feasible inputs

Start with an observed network. This example generates one without loops
and keeps that same policy for each null model.

```python
import numpy as np
from menobis.models import Constraint, Ensemble, ModelFamily
from menobis.routing import sample_model, sample_model_detailed
from menobis.utilities.synthetic import (
    derive_synthetic_constraints,
    generate_pa_geographic_network,
)

network = generate_pa_geographic_network(
    25, average_degree=5.0, self_loops=False, seed=7
)
c = derive_synthetic_constraints(network)
common = dict(
    ensemble=Ensemble.MICROCANONICAL, family=ModelFamily.ME,
    self_loops=network.self_loops, seed=7,
)
strengths = dict(
    strength_out=c.strength_out.astype("uint64"),
    strength_in=c.strength_in.astype("uint64"),
)
degrees = dict(
    degree_out=c.degree_out.astype("uint32"),
    degree_in=c.degree_in.astype("uint32"),
)
E, T = network.edges.num_edges, network.edges.total_events
```

## Fix the number of occupied pairs and events

```python
sample = sample_model(
    **common, constraint=Constraint.EDGES_EVENTS,
    node_count=len(network.x), target_edges=E, total_events=T,
)
assert (sample.num_edges, sample.total_events) == (E, T)
assert np.all(sample.source != sample.target)
```

The support is uniform among allowed sets of size \(E\). The occupation
stage then goes through a shared allocation dispatcher: \(E=0\), \(E=1\),
\(T=E\), saturated \(B\), exact `W(1)` compositions and exact `B(2)`
double placements are **direct** draws; everything else runs the pair
Gibbs chain with the **public sweep arguments** (defaults 50 burn-in and
10 thinning sweeps). The runtime label follows the allocation method:
`exact_direct` only when both the support and the allocation are direct,
`exact_stationary_mcmc` for the finite Gibbs fallback (an invariant
kernel with remaining finite-run error, not a direct equilibrium draw).

> **Historical (pre-2026-12, revision ≤ 34c9110).** The allocation used
> hidden 20+5 sweep defaults, ignored the public sweep arguments and
> labelled every route `exact_direct`. That example is retained as a
> regression witness only — do not rely on it.

## Fix degrees or strengths

Choose one call below. Each reuses the inputs from the first example.

```python
by_degree = sample_model(
    **common, constraint=Constraint.DEGREE_EVENTS, **degrees, total_events=T,
)
by_strength = sample_model(
    **common, constraint=Constraint.STRENGTH, **strengths,
)
with_edges = sample_model(
    **common, constraint=Constraint.STRENGTH_EDGES, **strengths, target_edges=E,
)
with_degrees = sample_model(
    **common, constraint=Constraint.STRENGTH_DEGREE, **strengths, **degrees,
)
```

Check the hard constraints on both ends of each edge. For example, for
`with_degrees` the following checks each margin, including zero rows.

```python
for nodes, side in [(with_degrees.source, "out"), (with_degrees.target, "in")]:
    counts = np.zeros(len(network.x), dtype=np.uint64)
    np.add.at(counts, nodes, with_degrees.occ_num)
    np.testing.assert_array_equal(counts, strengths[f"strength_{side}"])
    k = np.bincount(nodes.astype(np.intp), minlength=len(network.x))
    np.testing.assert_array_equal(k, degrees[f"degree_{side}"])
```

### When strengths determine degrees

Remove the frozen entries first. If \(T=E\) on the remaining pairs, every
occupied pair carries one event. For B with \(T=ME\), each carries \(M\).
In either case \(t_{ij}=r a_{ij}\), with \(r=1\) or \(M\), and the degrees
are \(k_i=s_i/r\). The weight of a support is then \(d_F(r)^E\), the same
for every feasible support. With B(1), strengths alone suffice.

These cases use the same binary chain as degree-events. On three nodes
with unit margins and no loops, a two-edge switch cannot reverse the
triangle. An alternating cycle can. The reduction is exact, but a finite
chain still needs [mixing checks](../performance/mcmc-diagnostics.md).
A cost term generally gives the two orientations different weights.

## Fix strengths and match cost in expectation

```python
result = sample_model_detailed(
    **common, constraint=Constraint.STRENGTH_COST, **strengths,
    coord_x=network.x, coord_y=network.y, target_cost=float(c.total_cost),
)
d = result.diagnostics
print(d.converged, d.gamma, d.expected_cost, d.expected_cost_standard_error)
```

Compare the estimated mean and its uncertainty with the target. An individual
network can have a different cost. See [Spatial costs](spatial-costs.md).

## Feasibility and implementation

Always check \(E\le T\) and \(k_i\le s_i\) where applicable. For B with
\(M\) layers also require \(T\le ME\) and \(s_i\le Mk_i\). See
[feasibility](../science/constraints.md#feasibility), the
[route table](supported-models.md#microcanonical-sampling-routes) and
[algorithm details](../development/microcanonical-algorithms.md).
