"""Input validators adapted from LDpred3 (commit 2f5d108); the scalar ones come from allelign."""
import numpy as np
from allelign._common import (finite_control as _finite_control,  # noqa: F401
                              integer_at_least as _integer_at_least)

def _as_n_vector(n_eff, m, *, name="n_eff", allow_strings=True):
    """Coerce sample sizes to a positive float vector without promoting True to 1."""
    # Inspect sequences before NumPy can promote a mixed list to numbers.
    raw = n_eff if isinstance(n_eff, np.ndarray) else np.asarray(n_eff, dtype=object)
    if raw.dtype.kind not in "iuf":
        forbidden = (bool, np.bool_) if allow_strings else (bool, np.bool_, str, bytes)
        for x in raw.flat:
            if isinstance(x, np.ndarray) and x.ndim == 0:
                x = x.item()
            if isinstance(x, forbidden):
                raise ValueError(f"{name} must be a positive finite scalar or length-m vector")
    try:
        n_eff = np.asarray(n_eff, dtype=float)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{name} must be a scalar or finite numeric vector") from None
    if n_eff.ndim == 0:
        n_eff = np.full(m, float(n_eff))
    elif n_eff.shape != (m,):
        raise ValueError(f"{name} must be a scalar or length-{m} vector")
    if np.any(~np.isfinite(n_eff)) or np.any(n_eff <= 0):
        raise ValueError(f"{name} must contain only finite positive values")
    return n_eff
