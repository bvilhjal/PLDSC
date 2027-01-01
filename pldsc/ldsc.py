"""Univariate LDSC, adapted from LDpred3 (commit 2f5d108). LDpred3's
``ldsc_h2`` now runs this code (:func:`_ldsc_h2` with ``strict=True``).

The default fit is LDpred3's one-step iteratively reweighted regression with
the weights refit in every jackknife deletion. It is not the estimator of the
reference ldsc software: there is no two-step estimator, the regression
scores double as the over-counting weights, the fitted mean is floored at
one, and the default is 100 blocks. On equal inputs (scores, N, M, no
chi-square cap) it agreed with ldsc's one-step fit to about 1e-4 in h2 in
the 2026-11-23 review, not exactly. ``ldsc_compat=True`` runs the reference
estimator (:mod:`pldsc.ldsc_compat`), which is tested to agree with ldsc's
own code to rounding error. Scores must be built over the same M variants
used in the regression scaling.
"""
from __future__ import annotations
from dataclasses import dataclass
from math import fsum
import warnings
import numpy as np
from ._numba import HAVE_NUMBA, _jit, _jit_parallel, _pinned_threads, prange
from ._common import (_as_float_array, _as_n_vector, _checked_n, _integer_at_least,
                      _finite_control, _require_bool, reject_masked)

@dataclass
class LDSCResult:
    """Output of :func:`ldsc_h2`. The ratio is NaN when ``mean_chisq <= 1``."""

    h2: float                   # SNP heritability (regression slope on x = N*ell/M)
    h2_se: float                # block-jackknife standard error
    intercept: float            # ~1 without confounding and with exact, matched LD
    # Finite-reference LD-score error and LD mismatch can shift it. The jackknife SE omits both.
    intercept_se: float
    mean_chisq: float
    ratio: float                # (intercept - 1) / (mean_chisq - 1), NaN when mean_chisq <= 1

    @property
    def h2_ci(self):
        """Approximate 95% interval. Coverage can fall below 95% with few independent regions."""
        return (self.h2 - 1.96 * self.h2_se, self.h2 + 1.96 * self.h2_se)

    def __repr__(self):
        return (f"LDSCResult(h2={self.h2:.3f} ± {self.h2_se:.3f}, "
                f"intercept={self.intercept:.3f}, mean_chi2={self.mean_chisq:.2f})")


def _compensated_sum(products):
    """Sum a scratch vector, allowing for rounding in the individual products."""
    total = fsum(products)
    if abs(total) <= 8 * np.finfo(float).eps * np.abs(products, out=products).sum():
        return 0.
    return total


def _wls(x, y, w, constrain_intercept, min_norm=True):
    """Return WLS slope/intercept. A free intercept with no weighted variation in
    ``x`` gives NaNs with ``min_norm=False`` (the univariate fit, LDpred3 and
    bipred), else minimum-norm coefficients."""
    if constrain_intercept is None:
        # Shift before centering, using values nearest zero so a downweighted
        # outlier cannot erase small differences among the other rows.
        x0, y0 = x[np.argmin(np.abs(x))], y[np.argmin(np.abs(y))]
        dx = np.asarray(x, dtype=float) - x0
        dy = np.asarray(y, dtype=float) - y0
        sw = np.sum(w)
        mx, my = np.dot(w, dx) / sw, np.dot(w, dy) / sw
        dx -= mx
        dy -= my
        wx = w * dx
        variance = np.dot(wx, dx)
        if not np.isfinite(variance):
            return float("nan"), float("nan")
        if variance == 0.0:
            if not min_norm:
                return float("nan"), float("nan")
            intercept = (y0 + my) / (1.0 + x0 * x0)
            return float(x0 * intercept), float(intercept)
        numerator = np.dot(wx, dy)
        # A balanced marginal can leave only summation noise and hence a
        # spurious positive denominator for r_g. For nonnegative x and y,
        # sum |w dx dy| <= |numerator| + 4 sum(w) mean(x) mean(y).
        tol = max(8, x.size) * np.finfo(float).eps
        if abs(numerator) <= 5 * tol * sw * abs(x0 + mx) * abs(y0 + my):
            np.multiply(wx, dy, out=wx)
            scale = np.abs(wx, out=wx).sum()
            if scale and abs(numerator) <= tol * scale:
                # Correct the means too. A two-step fit reuses the intercept.
                cx = fsum(np.multiply(w, dx, out=wx)) / sw
                cy = fsum(np.multiply(w, dy, out=wx)) / sw
                mx += cx
                my += cy
                dx -= cx
                dy -= cy
                np.multiply(w, dx, out=wx)
                variance = np.dot(wx, dx)
                np.multiply(wx, dy, out=wx)
                numerator = _compensated_sum(wx)
        slope = numerator / variance
        return float(slope), float(y0 + my - slope * (x0 + mx))
    c = float(constrain_intercept)
    slope = np.sum(w * x * (y - c)) / np.sum(w * x * x)
    return float(slope), c


def _weights(pred_mean, ell_w):
    """Heteroscedasticity (1 / 2 mu^2) x overcounting (1 / ell) regression weights."""
    het = 1.0 / (2.0 * np.maximum(pred_mean, 1e-6) ** 2)
    over = 1.0 / np.maximum(ell_w, 1.0)
    return het * over


def _jackknife_bounds(m, n_blocks, ld_block_ids=None):
    """Start and stop rows of contiguous delete-one blocks.

    Without LD blocks, ``min(n_blocks, m)`` near-equal row ranges (those of
    ``np.array_split``). With ``ld_block_ids``, every LD block is its own
    jackknife block when there are at most ``n_blocks`` of them; otherwise
    adjacent LD blocks whose first rows fall in the same of ``n_blocks`` equal
    row ranges are merged. A jackknife block never splits an LD block.
    """
    if ld_block_ids is None:
        nb = int(min(n_blocks, m))
        sizes = np.full(nb, m // nb, dtype=np.int64)
        sizes[:m % nb] += 1
        stops = np.cumsum(sizes)
        return stops - sizes, stops
    reject_masked("ld_block_ids", ld_block_ids)
    # A common dtype can silently merge 9 and "9", or round large integers
    # in a list containing a float. Keep the original scalars until checked.
    ids = np.asarray(ld_block_ids, dtype=None if isinstance(ld_block_ids, np.ndarray) else object)
    if ids.shape != (m,):
        raise ValueError("ld_block_ids must have one label per row")
    if ids.dtype.kind in "fcMm" and np.any(ids != ids):
        raise ValueError("ld_block_ids must not contain missing labels")
    try:
        if ids.dtype.kind == "O":
            kind = None
            for label in ids:
                if label is None or label != label:
                    raise ValueError("ld_block_ids must not contain missing labels")
                current = np.dtype(type(label)).kind
                if kind is not None and current != kind:
                    raise ValueError("ld_block_ids must have a single label type")
                kind = current
        starts = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1]])
        distinct = len(set(ids[starts]))
    except TypeError:
        raise ValueError("ld_block_ids must contain nonmissing, hashable scalar labels") from None
    if distinct != starts.size:
        raise ValueError("ld_block_ids must label contiguous runs of rows, one run per LD block")
    if starts.size > n_blocks:
        group = starts * n_blocks // m
        starts = starts[np.r_[True, group[1:] != group[:-1]]]
    return starts.astype(np.int64), np.r_[starts[1:], m].astype(np.int64)


_SQRT_TINY = np.sqrt(np.finfo(float).tiny)


def _scale_predictor(x):
    """Keep x² out of the subnormal range for extreme M. Divide slopes and SEs by the scale."""
    if x.size and x[0] < _SQRT_TINY:
        scale = float(x.max())
        if 0. < scale < _SQRT_TINY:
            return x / scale, scale
    return x, 1.


def _varies(lo, hi):
    """Whether the predictor range exceeds rounding in the N, LD and M products."""
    # Repeating rows cannot change the precision of either endpoint.
    return hi - lo > 8 * np.finfo(np.float64).eps * np.maximum(np.abs(lo), np.abs(hi))


def _deletion_extremum(x, starts, op, initial):
    """Reduce the blocks before and after each deletion in O(m + B)."""
    blocks = op.reduceat(x, starts)
    return op(np.r_[initial, op.accumulate(blocks)[:-1]],
              np.r_[op.accumulate(blocks[::-1])[::-1][1:], initial])


def _deletion_extrema(x, starts):
    """Minimum and maximum after each block deletion."""
    return (_deletion_extremum(x, starts, np.minimum, np.inf),
            _deletion_extremum(x, starts, np.maximum, -np.inf))


def _identified_deletions(x, starts):
    """Check all free-intercept deletions for resolvable predictor variation."""
    return _varies(*_deletion_extrema(x, starts))


def _jackknife_fits(x, y, ell_w, starts, stops, x_min, y_min, n_iter, constrained, c,
                    h2_out, int_out, n_chunks):
    """Every delete-a-block IRLS fit of :func:`ldsc_h2`, without masked copies.

    Free-intercept fits cache weights, then center in a second pass to avoid
    cancellation. Fixed-intercept fits need only one pass. Each chunk
    reuses its own weights buffer across its deletions.
    """
    m = x.shape[0]
    nb = starts.size
    for chunk in prange(n_chunks):
        chunk = np.int64(chunk)
        first = chunk * nb // n_chunks
        last = (chunk + 1) * nb // n_chunks
        weights = np.empty(0 if constrained else m)
        for b in range(first, last):
            lo = starts[b]
            hi = stops[b]
            # A deleted outlier can be far from all retained observations.
            x0, y0 = x_min[b], y_min[b]
            slope = 0.0
            intercept = 0.0
            for it in range(n_iter + 1):
                sw = 0.0
                swx = 0.0
                swxx = 0.0
                swy = 0.0
                swxy = 0.0
                # The kept rows are the two stretches either side of [lo, hi).
                for part in range(2):
                    a = 0 if part == 0 else hi
                    e = lo if part == 0 else m
                    for i in range(a, e):
                        xi = x[i]
                        if it == 0:
                            pred = 1.0
                        else:
                            pred = intercept + slope * xi
                            if pred < 1.0:
                                pred = 1.0
                        li = ell_w[i]
                        if li < 1.0:
                            li = 1.0
                        w = (1.0 / (2.0 * pred * pred)) * (1.0 / li)
                        yi = y[i]
                        if constrained:
                            swxx += w * xi * xi
                            swxy += w * xi * (yi - c)
                        else:
                            sw += w
                            swx += w * (xi - x0)
                            swy += w * (yi - y0)
                            weights[i] = w
                if constrained:
                    slope = swxy / swxx if swxx > 0 else np.nan
                    intercept = c
                else:
                    if sw <= 0.0:
                        slope = intercept = np.nan
                        break
                    mx, my = swx / sw, swy / sw
                    abs_xy = 0.0
                    for part in range(2):
                        a = 0 if part == 0 else hi
                        e = lo if part == 0 else m
                        for i in range(a, e):
                            dx = (x[i] - x0) - mx
                            wx = weights[i] * dx
                            swxx += wx * dx
                            xy = wx * ((y[i] - y0) - my)
                            swxy += xy
                            abs_xy += abs(xy)
                    # Request a compensated refit when serial summation can
                    # change the sign. A constant response is exact already.
                    tol = max(8, m - (hi - lo)) * np.finfo(np.float64).eps
                    if swxx == 0.0 or (abs_xy > 0.0 and abs(swxy) <= tol * abs_xy):
                        slope = intercept = np.nan
                        break
                    slope = swxy / swxx
                    intercept = y0 + my - slope * (x0 + mx)
            h2_out[b] = slope
            int_out[b] = intercept


_jackknife_fits_jit = _jit(_jackknife_fits)
_jackknife_fits_par = _jit_parallel(_jackknife_fits)


#: High-chi-square exclusion for LD-score regression: drop a variant whose
#: chi-square exceeds ``max(LDSC_CHI2_CAP, LDSC_CHI2_N_SCALE * N)``. The
#: formula is ldsc's (``max(80, N/1000)``), but ldsc applies it by default only
#: to partitioned h2; for one-annotation h2 and for rg it uses no cap unless
#: ``--chisq-max`` is given, and relies on the two-step estimator instead.
#: PLDSC's sumstats functions and CLI apply it by default (not with
#: ``ldsc_compat``), as ``smartpred._runner_trait_qc._QC_LDSC_PARAMETERS`` does,
#: so a CLI regression and a SMARTpred regression exclude the same rows. A
#: handful of very large chi-squares at high LD scores can dominate the slope,
#: which is the heritability.
LDSC_CHI2_CAP = 80.0
LDSC_CHI2_N_SCALE = 0.001


def ldsc_chi2_keep(chisq, n_eff):
    """Rows below the standard high-chi-square cap, and the cap itself.

    For a vector of statistics, supply finite positive sample sizes as a
    scalar or a matching vector. Returns ``(keep, cap)`` with a scalar cap
    for scalar ``n_eff``. A caller that regresses every row is free to ignore this, but
    should say so: it is the largest single lever on the point estimate.
    """
    chisq = _as_float_array("chisq", chisq)
    if chisq.ndim != 1:
        raise ValueError("chisq must be one-dimensional")
    cap = np.maximum(LDSC_CHI2_CAP, LDSC_CHI2_N_SCALE * _checked_n(n_eff, chisq.size))
    return np.isfinite(chisq) & (chisq <= cap), cap


def ldsc_h2(chisq, ld_scores, n_eff, *, m_snps=None, n_blocks=None,
            constrain_intercept=None, n_iter=2, ldsc_compat=False, w_ld=None,
            ncores=1, ld_block_ids=None):
    """Estimate SNP heritability and intercept by LD Score regression (:class:`LDSCResult`).

    Regresses ``chisq`` (``z_j^2``; for standardized effects
    ``N*beta_std^2/(1-beta_std^2)``) on ``x_j = N_j * ell_j / M``, where
    ``m_snps`` defaults to ``len(chisq)`` (pass the full reference count M).
    Starts with ``mu = 1`` and performs ``n_iter`` (default 2) updates with
    weights ``1 / (2 * mu^2 * max(ell, 1))`` and ``mu = max(intercept + h2*x, 1)``.
    Apply the optional high-chi-square cap via :func:`ldsc_chi2_keep`.
    ``ratio = (intercept - 1) / (mean_chisq - 1)`` is NaN when ``mean_chisq <= 1``.

    Block-jackknife SEs refit weights over ``n_blocks`` (default 100) contiguous
    groups in input order, or along contiguous ``ld_block_ids``. A singular full
    fit raises ``ValueError``; singular deletions or ``n_blocks < 2`` give NaN
    SEs; ``constrain_intercept`` fixes the intercept with SE 0. ``ncores`` sets
    Numba worker threads (one weights buffer per thread when free).

    With ``ldsc_compat=True`` (:func:`pldsc.ldsc_compat.ldsc_h2_compat`), pass
    ``m_snps`` explicitly (published ``ldsc`` uses MAF 5–50%), leave ``n_iter=2``
    and omit ``ld_block_ids``. Uses 200 fixed-weight blocks, the chi-square 30
    two-step estimator for a free intercept, and optional ``w_ld`` scores.
    """
    _require_bool("ldsc_compat", ldsc_compat)
    ncores = _integer_at_least("ncores", ncores, 1)
    if ldsc_compat:
        from .ldsc_compat import ldsc_h2_compat
        n_iter = _integer_at_least("n_iter", n_iter, 0)
        if ld_block_ids is not None:
            raise ValueError("ld_block_ids is not used with ldsc_compat=True")
        if n_iter != 2:
            raise ValueError("ldsc_compat uses ldsc's two weight updates; leave n_iter at 2")
        return ldsc_h2_compat(chisq, ld_scores, n_eff, m_snps=m_snps, w_ld=w_ld,
                              n_blocks=200 if n_blocks is None else n_blocks,
                              constrain_intercept=constrain_intercept)
    if w_ld is not None:
        raise ValueError("w_ld is used only with ldsc_compat=True")
    return _ldsc_h2(chisq, ld_scores, n_eff, m_snps=m_snps,
                    n_blocks=100 if n_blocks is None else n_blocks,
                    constrain_intercept=constrain_intercept, n_iter=n_iter,
                    ncores=ncores, ld_block_ids=ld_block_ids)


def _ldsc_h2(chisq, ld_scores, n_eff, *, m_snps, n_blocks, constrain_intercept,
             n_iter, ncores=1, ld_block_ids=None, strict=False):
    """The default estimator of :func:`ldsc_h2`, and LDpred3's ``ldsc_h2``.

    ``strict=True`` keeps LDpred3's convention of no warning when ``m_snps``
    defaults to the row count.
    """
    # Validate before a malformed N or control can resemble a valid null fit.
    chisq = _as_float_array("chisq", chisq)
    ell = _as_float_array("ld_scores", ld_scores)
    if chisq.ndim != 1 or ell.ndim != 1:
        raise ValueError("chisq and ld_scores must be one-dimensional")
    m = chisq.shape[0]
    if m == 0:
        raise ValueError("chisq must contain at least one variant")
    if ell.shape[0] != m:
        raise ValueError("chisq and ld_scores must have the same length")
    if not np.all(np.isfinite(chisq)) or np.any(chisq < 0.0):
        raise ValueError("chisq must contain only finite, non-negative values")
    if not np.all(np.isfinite(ell)) or np.any(ell <= 0.0):
        raise ValueError("ld_scores must contain only finite, positive values")
    N = _as_n_vector(n_eff, m)
    n_iter = _integer_at_least("n_iter", n_iter, 0)
    n_blocks = _integer_at_least("n_blocks", n_blocks, 1)
    if m_snps is not None:
        m_snps = _finite_control("m_snps", m_snps, lower=1.0)
    if constrain_intercept is not None:
        constrain_intercept = _finite_control("constrain_intercept",
                                              constrain_intercept)
    if m_snps is None and not strict:
        warnings.warn(
            f"ldsc_h2: m_snps not given, so M defaults to the {m} regression rows. h2 scales with M; "
            "pass the number of variants summed into each LD score (ldsc publishes M_5_50)",
            UserWarning, stacklevel=3)
    M = float(m_snps if m_snps is not None else m)

    x, scale = _scale_predictor(N * ell / M)
    if constrain_intercept is None and not _varies(x.min(), x.max()):
        raise ValueError(
            "LD scores (times N) have no variation across variants, so the "
            "LDSC slope and intercept are not jointly identified; provide "
            "variants spanning a range of LD scores or fix the intercept with "
            "constrain_intercept")
    ell_w = np.maximum(ell, 1.0)

    def fit(mask=None):
        xi, yi, li = (x, chisq, ell_w) if mask is None else (x[mask], chisq[mask], ell_w[mask])
        pred = np.ones_like(yi)
        slope = intercept = 0.0
        for _ in range(n_iter + 1):
            w = _weights(pred, li)
            slope, intercept = _wls(xi, yi, w, constrain_intercept, min_norm=False)
            if not np.isfinite(slope):
                break
            pred = np.maximum(intercept + slope * xi, 1.0)
        return slope, intercept

    h2, intercept = fit()
    if not (np.isfinite(h2) and np.isfinite(intercept)):
        raise ValueError("LD-score regression did not identify finite coefficients")

    starts, stops = _jackknife_bounds(m, n_blocks, ld_block_ids)
    nb = int(starts.size)
    constrained = constrain_intercept is not None
    if not constrained and nb >= 2:
        x_min, x_max = _deletion_extrema(x, starts)
    if nb < 2 or (not constrained and not _varies(x_min, x_max).all()):
        # Every deletion must identify the slope for a jackknife SE.
        h2_se = float("nan")
        int_se = 0.0 if constrain_intercept is not None else float("nan")
    else:
        h2_jk = np.empty(nb)
        int_jk = np.empty(nb)
        if HAVE_NUMBA:
            if constrained:
                x_min = y_min = x  # unused, no centering
            else:
                y_min = _deletion_extremum(chisq, starts, np.minimum, np.inf)
            args = (x, chisq, ell_w, starts, stops, x_min, y_min, n_iter, constrained,
                    float(constrain_intercept) if constrained else 0.0,
                    h2_jk, int_jk)
            with _pinned_threads(min(ncores, nb)) as n_threads:
                kernel = _jackknife_fits_par if n_threads > 1 else _jackknife_fits_jit
                kernel(*args, n_threads)
            refit = np.flatnonzero(~np.isfinite(h2_jk))
        else:
            refit = range(nb)
        for b in refit:
            keep = np.ones(m, dtype=bool)
            keep[starts[b]:stops[b]] = False
            h2_jk[b], int_jk[b] = fit(keep)
        fac = (nb - 1) / nb
        h2_se = float(np.sqrt(fac * np.sum((h2_jk - h2_jk.mean()) ** 2)))
        int_se = (0.0 if constrain_intercept is not None
                  else float(np.sqrt(fac * np.sum((int_jk - int_jk.mean()) ** 2))))

    mean_chisq = float(chisq.mean())
    ratio = (intercept - 1.0) / (mean_chisq - 1.0) if mean_chisq > 1.0 else float("nan")
    return LDSCResult(h2=float(h2 / scale), h2_se=float(h2_se / scale), intercept=float(intercept),
                      intercept_se=int_se, mean_chisq=mean_chisq, ratio=ratio)
