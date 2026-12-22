"""Input validators adapted from LDpred3 (commit 2f5d108); the scalar ones come from allelign."""
from collections.abc import Sequence

import numpy as np
from allelign._common import finite_control, integer_at_least

_NOT_REAL_SCALAR = (np.ndarray, complex, np.complexfloating, np.datetime64, np.timedelta64)


def reject_masked(name, value):
    """Reject active masks, including nested rows, before asarray drops them."""
    if isinstance(value, np.ndarray):
        if isinstance(value, np.ma.MaskedArray) and np.ma.is_masked(value):
            raise ValueError(f"{name} contains masked values. Subset all aligned inputs "
                             "together and retain the reference variant count for LDSC.")
        if value.dtype.kind != "O":
            return
        value = value.flat
    elif isinstance(value, (str, bytes, bytearray, range)) or not isinstance(value, Sequence):
        return
    for item in value:
        if isinstance(item, (np.ndarray, Sequence)):
            reject_masked(name, item)


def _require_bool(name, value):
    reject_masked(name, value)
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a Boolean scalar")


def _as_float_array(name, value):
    """Convert to a float array without exposing hidden values."""
    reject_masked(name, value)
    raw = np.asarray(value)
    if raw.dtype.kind in "cMm" or (raw.dtype.kind == "O" and
                                  any(isinstance(x, _NOT_REAL_SCALAR) for x in raw.flat)):
        raise ValueError(f"{name} must contain real numbers")
    try:
        return np.asarray(raw, dtype=float)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{name} must contain numeric values") from None


def _integer_at_least(name, value, minimum):
    # NumPy counts timedeltas as integers and converts nanoseconds to int.
    reject_masked(name, value)
    if isinstance(value, np.timedelta64):
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return integer_at_least(name, value, minimum)


def _finite_control(name, value, *, lower=None, upper=None):
    reject_masked(name, value)
    if isinstance(value, np.ndarray) and value.ndim == 0:
        value = value[()]  # .item() turns nanosecond dates and durations into int.
    if isinstance(value, _NOT_REAL_SCALAR):
        raise ValueError(f"{name} must be a finite number")
    return finite_control(name, value, lower=lower, upper=upper)


def _as_sample_sizes(name, values, *, allow_strings=True):
    """Convert sample sizes without promoting True to 1. Callers check shape and bounds."""
    reject_masked(name, values)
    # Inspect sequences before NumPy can promote a mixed list to numbers.
    raw = values if isinstance(values, np.ndarray) else np.asarray(values, dtype=object)
    if raw.dtype.kind not in "iuf":
        forbidden = (bool, np.bool_) + _NOT_REAL_SCALAR
        if not allow_strings:
            forbidden += (str, bytes)
        for x in raw.flat:
            if isinstance(x, forbidden):
                raise ValueError(f"{name} must contain real numeric sample sizes")
    try:
        return np.asarray(values, dtype=float)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{name} must contain numeric sample sizes") from None


def _checked_n(n_eff, m, *, name="n_eff", allow_strings=True):
    """Validate sample sizes without expanding a scalar to one value per row."""
    n_eff = _as_sample_sizes(name, n_eff, allow_strings=allow_strings)
    if n_eff.ndim != 0 and n_eff.shape != (m,):
        raise ValueError(f"{name} must be a scalar or length-{m} vector")
    if np.any(~np.isfinite(n_eff)) or np.any(n_eff <= 0):
        raise ValueError(f"{name} must contain only finite positive values")
    return n_eff


def _as_n_vector(n_eff, m, *, name="n_eff", allow_strings=True):
    """Coerce sample sizes to a positive float vector."""
    n_eff = _checked_n(n_eff, m, name=name, allow_strings=allow_strings)
    return np.full(m, float(n_eff)) if n_eff.ndim == 0 else n_eff
