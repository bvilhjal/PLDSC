"""Input validators adapted from LDpred3 (commit 2f5d108); the scalar ones come from allelign."""
import numpy as np
from allelign._common import (finite_control as _finite_control,  # noqa: F401
                              integer_at_least as _integer_at_least)

def _as_n_vector(n_eff, m):
    """Coerce ``n_eff`` into a length-``m`` positive float vector."""
    raw_n_eff = np.asarray(n_eff)
    if np.issubdtype(raw_n_eff.dtype, np.bool_):
        raise ValueError("n_eff must contain only finite positive values")
    try:
        n_eff = np.asarray(n_eff, dtype=float)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("n_eff must be a scalar or finite numeric vector") from None
    if n_eff.ndim == 0:
        n_eff = np.full(m, float(n_eff))
    elif n_eff.shape != (m,):
        raise ValueError(f"n_eff must be a scalar or length-{m} vector")
    if np.any(~np.isfinite(n_eff)) or np.any(n_eff <= 0):
        raise ValueError("n_eff must contain only finite positive values")
    return n_eff
