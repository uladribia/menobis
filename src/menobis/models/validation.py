"""Input-contract validators shared by the sampling entry points."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

_U64_MAX = 2**64 - 1


def normalize_fixed_pairs(
    node_count: int,
    self_loops: bool,
    known_source: NDArray[Any],
    known_target: NDArray[Any],
    known_occnum: NDArray[Any],
    *,
    layers: int | None = None,
) -> tuple[NDArray[np.uint64], NDArray[np.uint64], NDArray[np.uint64]]:
    """Normalize and validate frozen-pair triples.

    Checks one-dimensional equal-length arrays, integral nonnegative
    occupations, in-range indices, distinct ordered pairs, the loop
    policy (a redundant zero occupation on a forbidden diagonal is
    dropped; a positive forbidden loop is invalid) and the B layer
    capacity when ``layers`` is given.

    Args:
        node_count: Number of nodes (index bound).
        self_loops: Whether self-loops are admissible.
        known_source: Frozen-pair source nodes.
        known_target: Frozen-pair target nodes.
        known_occnum: Frozen-pair occupation numbers.
        layers: Layer count for B models (capacity check) or ``None``.

    Returns:
        The validated ``(source, target, occ_num)`` arrays; redundant
        forbidden-diagonal zeros are removed.

    Raises:
        ValueError: On any contract violation.
    """
    src = np.asarray(known_source)
    tgt = np.asarray(known_target)
    occ = np.asarray(known_occnum)
    if src.ndim != 1 or tgt.ndim != 1 or occ.ndim != 1:
        msg = "known pair arrays must be one-dimensional"
        raise ValueError(msg)
    if not (len(src) == len(tgt) == len(occ)):
        msg = "known_source, known_target and known_occnum must have the same length"
        raise ValueError(msg)

    try:
        occ_i = np.asarray(occ, dtype=np.int64)
    except (TypeError, ValueError, OverflowError) as exc:
        msg = "known occupations must be integral"
        raise ValueError(msg) from exc
    if not np.all(occ_i >= 0):
        msg = "known occupations must be nonnegative"
        raise ValueError(msg)
    if not np.array_equal(occ_i.astype(np.float64), np.asarray(occ, dtype=np.float64)):
        msg = "known occupations must be integral"
        raise ValueError(msg)

    try:
        src_i = np.asarray(src, dtype=np.int64)
        tgt_i = np.asarray(tgt, dtype=np.int64)
    except (TypeError, ValueError, OverflowError) as exc:
        msg = "known pair indices must be integers"
        raise ValueError(msg) from exc
    if (
        (src_i < 0).any()
        or (tgt_i < 0).any()
        or (src_i >= node_count).any()
        or (tgt_i >= node_count).any()
    ):
        msg = "known pair index out of range"
        raise ValueError(msg)

    seen: set[tuple[int, int]] = set()
    keep: list[int] = []
    for k in range(len(src_i)):
        s, t, o = int(src_i[k]), int(tgt_i[k]), int(occ_i[k])
        if not self_loops and s == t:
            if o == 0:
                # Redundant fixed zero on a forbidden diagonal.
                continue
            msg = f"positive fixed occupation on forbidden loop ({s}, {t})"
            raise ValueError(msg)
        if (s, t) in seen:
            msg = f"duplicate known pair coordinate ({s}, {t})"
            raise ValueError(msg)
        seen.add((s, t))
        if layers is not None and o > layers:
            msg = f"B fixed occupation {o} exceeds layer capacity M={layers}"
            raise ValueError(msg)
        keep.append(k)

    if not keep:
        empty = np.array([], dtype=np.uint64)
        return empty, empty.copy(), empty.copy()
    idx = np.asarray(keep)
    return (
        src_i[idx].astype(np.uint64),
        tgt_i[idx].astype(np.uint64),
        occ_i[idx].astype(np.uint64),
    )


def validate_hard_count(value: object, name: str) -> int:
    """Validate an integral, nonnegative hard count within u64.

    Accepts Python/numpy integers and exactly integral floats; rejects
    booleans, fractions, negatives, non-finite and oversized values with
    an actionable error. Must run before ``int(...)``, NumPy unsigned
    casts or PyO3 extraction.

    Args:
        value: Candidate count (Python/numpy int, or exactly integral float).
        name: Parameter name used in error messages.

    Returns:
        The validated count as a Python ``int``.

    Raises:
        TypeError: If ``value`` is not a number.
        ValueError: If ``value`` is a bool, fractional, negative,
            non-finite, or exceeds the u64 range.
    """
    if isinstance(value, bool):
        msg = f"{name} must be an integer, got bool"
        raise ValueError(msg)
    if isinstance(value, int | np.integer):
        count = int(value)
    elif isinstance(value, float | np.floating):
        fval = float(value)
        if not np.isfinite(fval) or not fval.is_integer():
            msg = f"{name} must be a nonnegative integer, got {value!r}"
            raise ValueError(msg)
        count = int(fval)
    else:
        msg = f"{name} must be an integer, got {type(value).__name__}"
        raise TypeError(msg)
    if count < 0:
        msg = f"{name} must be nonnegative, got {count}"
        raise ValueError(msg)
    if count > _U64_MAX:
        msg = f"{name} exceeds the u64 range ({count})"
        raise ValueError(msg)
    return count


def validate_rate_pair(
    x: NDArray[Any], y: NDArray[Any]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Validate a factorized rate pair: 1-D, equal length, finite, >= 0.

    Args:
        x: Source-side rate array.
        y: Target-side rate array.

    Returns:
        The arrays as finite, nonnegative ``float64`` vectors.

    Raises:
        ValueError: If the arrays are not one-dimensional, have different
            lengths, or contain non-finite or negative entries.
    """
    x_arr = np.asarray(x)
    y_arr = np.asarray(y)
    if x_arr.ndim != 1 or y_arr.ndim != 1:
        msg = "rate arrays must be one-dimensional"
        raise ValueError(msg)
    if x_arr.shape[0] != y_arr.shape[0]:
        msg = "x and y must have the same length"
        raise ValueError(msg)
    x_f = np.asarray(x_arr, dtype=np.float64)
    y_f = np.asarray(y_arr, dtype=np.float64)
    for name, arr in (("x", x_f), ("y", y_f)):
        if not np.all(np.isfinite(arr)):
            msg = f"{name} contains non-finite rates"
            raise ValueError(msg)
        if np.any(arr < 0):
            msg = f"{name} contains negative rates"
            raise ValueError(msg)
    return x_f, y_f
