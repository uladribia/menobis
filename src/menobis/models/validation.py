"""Input-contract validators shared by the sampling entry points."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

_U64_MAX = 2**64 - 1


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
