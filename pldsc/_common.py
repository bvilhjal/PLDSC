"""Input validators adapted from LDpred3 (commit 2f5d108); the scalar ones come from allelign."""
from collections.abc import Sequence

import numpy as np
from allelign._common import finite_control, integer_at_least as _integer_at_least  # noqa: F401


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


def _as_float_array(name, value):
    """Convert to a float array without exposing hidden values."""
    reject_masked(name, value)
    return np.asarray(value, dtype=float)


def _finite_control(name, value, *, lower=None, upper=None):
    reject_masked(name, value)
    if isinstance(value, np.ndarray) and value.ndim == 0:
        value = value.item()
    return finite_control(name, value, lower=lower, upper=upper)


def _as_sample_sizes(name, values, *, allow_strings=True):
    """Convert sample sizes without promoting True to 1. Callers check shape and bounds."""
    reject_masked(name, values)
    # Inspect sequences before NumPy can promote a mixed list to numbers.
    raw = values if isinstance(values, np.ndarray) else np.asarray(values, dtype=object)
    if raw.dtype.kind not in "iuf":
        forbidden = (bool, np.bool_) if allow_strings else (bool, np.bool_, str, bytes)
        for x in raw.flat:
            if isinstance(x, np.ndarray) and x.ndim == 0:
                x = x.item()
            if isinstance(x, forbidden):
                raise ValueError(f"{name} must contain numeric sample sizes, not booleans or labels")
    try:
        return np.asarray(values, dtype=float)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{name} must contain numeric sample sizes") from None


def _as_n_vector(n_eff, m, *, name="n_eff", allow_strings=True):
    """Coerce sample sizes to a positive float vector."""
    n_eff = _as_sample_sizes(name, n_eff, allow_strings=allow_strings)
    if n_eff.ndim == 0:
        n_eff = np.full(m, float(n_eff))
    elif n_eff.shape != (m,):
        raise ValueError(f"{name} must be a scalar or length-{m} vector")
    if np.any(~np.isfinite(n_eff)) or np.any(n_eff <= 0):
        raise ValueError(f"{name} must contain only finite positive values")
    return n_eff
