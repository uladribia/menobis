"""Independent, row-streaming moment checks for grand-canonical fits."""

import numpy as np


def _moments(family, m, q):
    """Return log A and E[t] for the unmodified pair law."""
    if np.any(~np.isfinite(q)) or np.any(q < 0):
        raise ValueError("invalid pair parameter")
    if family == "poisson":
        return q, q
    if family == "binomial":
        return m * np.log1p(q), m * (q / (1 + q))
    if family not in ("geometric", "negative_binomial") or np.any(q >= 1):
        raise ValueError("unknown law or q outside the W domain")
    return -m * np.log1p(-q), m * q / (1 - q)


def _positive(family, m, q):
    if q == 0:
        return 1.0
    if family == "binomial" and q == np.inf:
        return float(m)
    log_a, mean = _moments(family, m, q)
    return mean / -np.expm1(-log_a)


def _rows(fit, name, net, loops, n):
    """Reconstruct free cells from public parameters, then restore exact cells."""
    family, m = fit.family, getattr(fit, "layers", None) or 1
    order = np.asarray(getattr(fit, "boundary", ()))
    limits = np.asarray(getattr(fit, "limits", ()), dtype=int)
    fixed = {}
    for i, j, t in getattr(fit, "fixed", ()):
        fixed.setdefault(i, []).append((j, t))
    idx = np.arange(n)
    for i in range(n):
        live = np.ones(n, dtype=bool) if loops else idx != i
        for j, _ in fixed.get(i, ()):
            live[j] = False
        d = (
            np.hypot(net.x[i] - net.x, net.y[i] - net.y)
            if name == "strength-cost"
            else None
        )
        q = fit.x[i] * fit.y
        if d is not None:
            q = q * np.exp(-fit.gamma * d)
        q = np.where(live, q, 0.0)
        cap = np.zeros(n, dtype=int)
        if limits.size:
            a, b = limits[i], limits[n:]
            cap = np.where((a != 0) & (b != 0) & (a != b), -1, np.maximum(a, b))
        ordinary = live & (cap == 0)
        if name == "degree-events" or getattr(fit, "constant_weight", 0):
            p = q / (1 + q)
            weight = getattr(fit, "constant_weight", 0) or _positive(family, m, fit.q)
            mu = p * weight
        else:
            log_a, mu = _moments(family, m, np.where(ordinary, q, 0.0))
            p = -np.expm1(-log_a)
            if name in ("strength-edges", "strength-degree"):
                # log(A-1) = log A + log(1-1/A), including extreme odds.
                v = fit.lam if name == "strength-edges" else fit.z[i] * fit.w
                with np.errstate(divide="ignore"):
                    odds = np.log(v) + log_a + np.log(p)
                    odds = np.where(
                        cap > 0,
                        np.log(v)
                        + cap * np.log(np.where(cap > 0, q, 1.0))
                        + np.where(cap == 1, np.log(m), 0.0),
                        odds,
                    )
                positive = np.divide(mu, p, out=np.ones(n), where=p > 0)
                p = np.where(live & (cap >= 0), np.exp(-np.logaddexp(0.0, -odds)), 0.0)
                mu = p * np.where(cap > 0, cap, positive)
        if order.size:
            step, value = order[i]
            other = order[n:, 0]
            use_row = (step > 0) & ((other == 0) | (step < other))
            peeled = use_row | (other > 0)
            prob = np.where(use_row, value, order[n:, 1])
            if name == "strength" and not getattr(fit, "constant_weight", 0):
                p = np.where(peeled, 1 - (1 - prob) ** m, p)
                mu = np.where(peeled, m * prob, mu)
            else:
                p = np.where(peeled, prob, p)
                mu = p * weight
        p[~live] = mu[~live] = 0.0
        for j, t in fixed.get(i, ()):
            p[j], mu[j] = float(t > 0), t
        yield i, p, mu, d, float(q[ordinary].max(initial=0.0))


def certify(fit, name, c, net, *, self_loops):
    """Check only requested moments, with the same per-target scale for each."""
    n = len(c.strength_out)
    result = dict.fromkeys(
        (
            "max_s_out_err",
            "max_s_in_err",
            "rel_s_err",
            "max_k_out_err",
            "max_k_in_err",
            "edge_count_err",
            "event_count_err",
            "cost_err",
            "max_q",
        )
    )
    worst, label = -1.0, ""

    def check(field, actual, target):
        nonlocal worst, label
        err = np.atleast_1d(np.abs(actual - target))
        scale = err / np.maximum(1.0, np.abs(target))
        if not np.all(np.isfinite(scale)):
            raise ValueError("nonfinite moments")
        result[field] = float(err.max(initial=0.0))
        if scale.size and scale.max() > worst:
            worst = float(scale.max())
            label = f"{field}[{scale.argmax()}]"
        if field.startswith("max_s_"):
            result["rel_s_err"] = max(
                result["rel_s_err"] or 0.0, float(scale.max(initial=0.0))
            )

    if name == "edges-events":
        if not 0 <= fit.occupation <= 1:
            raise ValueError("invalid occupation")
        fixed = tuple(getattr(fit, "fixed", ()))
        fixed_edges = sum(1 for _, _, t in fixed if t > 0)
        fixed_events = sum(t for _, _, t in fixed)
        n_pairs = n * (n - int(not self_loops))
        free_pairs = n_pairs - len(fixed)
        free_edges = free_pairs * fit.occupation
        positive = _positive(fit.family, getattr(fit, "layers", None) or 1, fit.q)
        edges = fixed_edges + free_edges
        total = fixed_events + free_edges * positive
        check("edge_count_err", edges, c.total_edges)
        check("event_count_err", total, c.total_events)
        result["max_q"] = float(fit.q) if np.isfinite(fit.q) else None
    else:
        so, si, ko, ki = np.zeros((4, n))
        cost, peak = 0.0, 0.0
        for i, p, mu, d, q in _rows(fit, name, net, self_loops, n):
            if np.any((p < 0) | (p > 1)) or not np.all(np.isfinite(p)):
                raise ValueError("invalid occupation")
            so[i], ko[i] = mu.sum(), p.sum()
            si += mu
            ki += p
            if d is not None:
                cost += float(mu @ d)
            peak = max(peak, q)
        if name.startswith("strength"):
            check("max_s_out_err", so, c.strength_out)
            check("max_s_in_err", si, c.strength_in)
        if name in ("strength-degree", "degree-events"):
            check("max_k_out_err", ko, c.degree_out)
            check("max_k_in_err", ki, c.degree_in)
        if name == "strength-edges":
            check("edge_count_err", ko.sum(), c.total_edges)
        if name == "strength-cost":
            check("cost_err", cost, c.total_cost)
        if name == "degree-events":
            check("event_count_err", so.sum(), c.total_events)
            peak = fit.q
        result["max_q"] = float(peak) if np.isfinite(peak) else None
    result.update(
        max_scaled_error=worst, worst_moment=label, certified=0 <= worst <= 1e-7
    )
    return result
