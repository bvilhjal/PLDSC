"""LD Score regression with a provisional block-jackknife helper (milestone M5).

Weighted least-squares regression of a per-variant statistic (chi^2 or z^2) on
an LD score, with a delete-a-block jackknife for provisional standard errors.
Kept separate from score construction: it consumes an LD score and a statistic
and knows nothing about how either was built.

The intercept SE reported here is the *regression* SE at a fixed operator. When
the LD score / statistic come from a fitted V_c, that operator is itself
uncertain; ``experiments/m5_inference.py`` illustrates that omitted uncertainty
but does not provide a validated propagation correction.
The caller must supply chromosome/position-sorted observations and choose blocks
that cover the dependence range. Two-step weights are estimated once from the
full data and held fixed across replicates, so this helper is not a complete
genomic block-jackknife implementation; see report Appendix C.9.1.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ._common import _as_float_array, _integer_at_least, _require_bool
from .ldsc import _wls

Float = NDArray[np.float64]


@dataclass
class RegressionResult:
    """Intercept and slope with delete-a-block SEs over ``n_blocks`` groups.

    ``weighting`` records ordinary least squares (``"ols"``), supplied weights
    (``"user"``), fitted inverse-variance weights (``"two-step"``), or their
    product (``"user+two-step"``).
    """

    intercept: float
    slope: float
    intercept_se: float
    slope_se: float
    n_blocks: int
    weighting: str


def _wls_beta(x: Float, y: Float, w: Float) -> Float:
    """WLS of ``y ~ 1 + x`` with weights ``w``; returns ``[intercept, slope]``."""
    slope, intercept = _wls(x, y, w, None, min_norm=False)
    if not (np.isfinite(slope) and np.isfinite(intercept)):
        raise ValueError("singular weighted design or non-finite regression coefficients")
    return np.array([intercept, slope])


def ld_score_regression(
    chi2: Float,
    ldscore: Float,
    *,
    weights: Float | None = None,
    two_step: bool = False,
    n_blocks: int = 200,
) -> RegressionResult:
    """Regress ``chi2`` on ``ldscore`` and return estimates with jackknife SEs.

    Parameters
    ----------
    chi2, ldscore
        1-D arrays of equal length ``n >= 4`` (per-variant statistic and LD score).
    weights
        Optional per-variant regression weights. ``None`` is ordinary LS.
    two_step
        If true, apply a *simplified* LDSC-style heteroscedasticity weighting: a
        first pass predicts ``E[chi2]`` and reweights by ``1 / (2 E[chi2]^2)``
        (clipped at ``E[chi2] >= 1``). Note this is the heteroscedasticity term
        only; full LDSC additionally down-weights redundant correlated outcomes
        using an LD-overlap approximation (Bulik-Sullivan 2015). That factor is
        not automatically valid for a changed metric. Composes with ``weights``
        if both are given. The preliminary weights are not recomputed inside
        delete-block replicates.
    n_blocks
        Number of contiguous array-order jackknife blocks (``n_blocks >= 2``,
        capped at ``n``). Input genomic order is assumed and is not checked.

    Returns
    -------
    RegressionResult
        Point estimates and delete-a-block jackknife standard errors.
    """
    _require_bool("two_step", two_step)
    n_blocks = _integer_at_least("n_blocks", n_blocks, 2)
    chi2 = _as_float_array("chi2", chi2)
    ld = _as_float_array("ldscore", ldscore)
    if chi2.ndim != 1 or chi2.shape != ld.shape:
        raise ValueError("chi2 and ldscore must be 1-D arrays of equal length")
    if not np.all(np.isfinite(chi2)) or not np.all(np.isfinite(ld)):
        raise ValueError("chi2 and ldscore must contain only finite values")
    n = chi2.size
    if n < 4:
        raise ValueError("need at least 4 points for a block jackknife")

    if weights is None:
        w = np.ones(n)
        tag = "ols"
    else:
        w = _as_float_array("weights", weights)
        if w.shape != chi2.shape:
            raise ValueError("weights must match chi2 shape")
        if not np.all(np.isfinite(w)):
            raise ValueError("weights must contain only finite values")
        if np.any(w <= 0.0):
            raise ValueError("weights must be strictly positive")
        tag = "user"
    if two_step:
        b0 = _wls_beta(ld, chi2, w)
        pred = np.maximum(b0[0] + b0[1] * ld, 1.0)
        w = w / (2.0 * pred ** 2)
        tag = "two-step" if tag == "ols" else tag + "+two-step"

    beta = _wls_beta(ld, chi2, w)

    nb = min(n_blocks, n)
    blocks = np.array_split(np.arange(n), nb)
    ests = np.empty((nb, 2))
    for i, blk in enumerate(blocks):
        keep = np.ones(n, dtype=bool)
        keep[blk] = False
        ests[i] = _wls_beta(ld[keep], chi2[keep], w[keep])
    mean = ests.mean(axis=0)
    se = np.sqrt((nb - 1) / nb * np.sum((ests - mean) ** 2, axis=0))

    return RegressionResult(
        intercept=float(beta[0]),
        slope=float(beta[1]),
        intercept_se=float(se[0]),
        slope_se=float(se[1]),
        n_blocks=nb,
        weighting=tag,
    )
