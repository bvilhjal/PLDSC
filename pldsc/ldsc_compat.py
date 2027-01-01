"""LD Score regression with the estimator of the reference ``ldsc`` software.

This is an opt-in alternative to the default one-step fits of
:func:`pldsc.ldsc_h2` and :func:`pldsc.ldsc_rg`. It follows
``bulik/ldsc`` (``ldscore/regressions.py``, ``irwls.py``, ``jackknife.py``,
commit 2fdeeb3) for a single LD-score annotation:

* initial weights from the aggregate estimator, then two weight updates;
* a separate over-counting score ``w_ld`` (``1 / max(w_ld, 1)``);
* heteroscedasticity weights with the heritability clipped to [0, 1] and the
  fitted intercept used without a floor;
* the block jackknife with the *final weights held fixed*
  (``LstsqJackknifeFast``), 200 blocks at ``floor(linspace(0, n, B + 1))``;
* for h2 with a free intercept, the two-step estimator (intercept from rows
  with chi-square below 30, slope on all rows with that intercept fixed),
  with ldsc's adjustment of the step-two delete values;
* for rg, one-step fits, because ``ldsc --rg`` uses the two-step estimator
  only when ``--two-step`` is given: ``estimate_rg`` turns ``intercept_h2``
  into a list before it tests ``intercept_h2 is None``, so the default
  cutoff of 30 never applies there. ``twostep=30`` reproduces
  ``ldsc --rg --two-step 30``;
* no high-chi-square cap; h2 and gcov reported from the full-data fit;
* rg with ldsc's ratio jackknife.

Two quirks are reproduced on purpose: step one of the two-step estimator
computes its weight updates from ``N * ell / mean(N)`` rather than ``ell``
(identical when N is constant), and the genetic covariance is clipped to
[-1, 1] inside the cross-trait weights. ``M`` must be given explicitly; the
published ldsc results use the MAF 5-50% count (``M_5_50``).

A free intercept needs resolvable variation in ``N * ell`` on the fitted
rows. A singular design or fewer two-step rows than blocks raises a
ValueError. A singular deletion leaves the full fit intact with NaN SEs.
An r_g SE also requires both marginal h2 estimates in every deletion to
be positive.

Parity is tested against the reference code's output in
``tests/test_ldsc_compat.py``.
"""
from __future__ import annotations

import numpy as np

from ._common import _as_float_array, _as_n_vector, _finite_control, _integer_at_least
from .ldsc import LDSCResult, _compensated_sum, _deletion_extrema, _identified_deletions, _varies, _wls

TWOSTEP_CUTOFF = 30.0
_UNIDENTIFIED = ("N * ell does not vary across the regression rows{}, so a free intercept "
                 "and the slope are not identified; fix the intercept or use variants "
                 "spanning a range of LD scores")


def _separators(n, n_blocks):
    return np.floor(np.linspace(0, n, n_blocks + 1)).astype(np.int64)


def _free_fit_rows(x, sep, where=""):
    """Validate the fitted rows and flag deletions that preserve rank."""
    if x.size < sep.size - 1:
        raise ValueError(f"More blocks than data points: {sep.size - 1} jackknife blocks "
                         f"for {x.size} rows{where}")
    if not _varies(x.min(), x.max()):
        raise ValueError(_UNIDENTIFIED.format(where))
    return _identified_deletions(x, sep[:-1])


def _jackknife(x, y, w, sep, ok, offset=0.):
    """Solve fixed-weight full and delete-block fits from block cross-products.

    Centering before forming the normal equations protects a narrow but
    identifiable predictor. If subtracting a high-leverage block loses most
    of the information, solve that deletion directly on the retained rows.
    """
    nb = sep.size - 1
    p = x.shape[1]
    if p == 2:
        weights = w * w
        sw = weights.sum()
        x0, y0 = (weights @ x[:, 0]) / sw, (weights @ y) / sw
        del weights
        xw = np.column_stack(((x[:, 0] - x0) * w, w))
        yw = (y - y0) * w
    else:
        xw, yw = x * w[:, None], y * w
    xtx = np.empty((nb, p, p))
    xty = np.empty((nb, p))
    for b in range(nb):
        xs, ys = xw[sep[b]:sep[b + 1]], yw[sep[b]:sep[b + 1]]
        xtx[b] = xs.T @ xs
        xty[b] = xs.T @ ys
    XtX, Xty = xtx.sum(0), xty.sum(0)
    est = np.linalg.solve(XtX, Xty)
    A, B = XtX - xtx, Xty - xty
    # Bound cancellation on the scale of the centered products. A
    # coherent tiny slope has both a tiny covariance and a tiny bound.
    tol = max(8, y.size) * np.finfo(float).eps * np.sqrt(XtX[0, 0]) * np.linalg.norm(yw)
    # In step two the rounded first-stage intercept shifts every residual
    # together, changing the numerator by up to one ulp times sum(w² x).
    if offset:
        rounding = np.spacing(abs(offset))
        tol += rounding * (xw[:, 0] @ w)

    def refit(rows):
        xi, yi, wi = x[rows, 0], y[rows], w[rows]**2
        if p == 2:
            return _wls(xi, yi, wi, None, min_norm=False)
        wx = wi * xi
        numerator = _compensated_sum(wx * yi)
        if offset and abs(numerator) <= rounding * wx.sum() and yi.min() < 0. < yi.max():
            return 0.
        return numerator / (wx @ xi)

    if p == 2:
        # A near-total loss of determinant indicates a high-leverage deletion.
        det = A[:, 0, 0] * A[:, 1, 1] - A[:, 0, 1]**2
        direct = det <= 1e-8 * XtX[0, 0] * XtX[1, 1]
        unresolved = np.abs(B[:, 0] * A[:, 1, 1] - B[:, 1] * A[:, 0, 1]) <= tol * A[:, 1, 1]
    else:
        ok = np.ones(nb, dtype=bool)
        direct = A[:, 0, 0] <= 1e-8 * XtX[0, 0]
        unresolved = np.abs(B[:, 0]) <= tol
    direct |= unresolved
    take = ok & ~direct
    dele = np.full((nb, p), np.nan)
    dele[take] = np.linalg.solve(A[take], B[take, :, None])[..., 0]
    if p == 2:
        est[1] += y0 - x0 * est[0]
        dele[:, 1] += y0 - x0 * dele[:, 0]
    if abs(est[0]) * XtX[0, 0] <= tol:
        est[:] = refit(slice(None))
    for b in np.flatnonzero(ok & direct):
        keep = np.ones(y.size, dtype=bool)
        keep[sep[b]:sep[b + 1]] = False
        dele[b] = refit(keep)
    if p == 2:
        # Subtracting block sums can give a constant response a tiny positive
        # slope, enough to turn an undefined genetic correlation into a number.
        lo, hi = _deletion_extrema(y, sep[:-1])
        flat = ok & (lo == hi)
        dele[flat, 0] = 0.
        dele[flat, 1] = lo[flat]
    return est, dele


def _pseudo_cov(est, dele):
    nb = dele.shape[0]
    pseudo = nb * est[None, :] - (nb - 1) * dele
    return np.atleast_2d(np.cov(pseudo.T, ddof=1)) / nb


def _irwls(x, y, update, w0, sep, ok=None, offset=0.):
    """ldsc IRWLS: two weight updates, then the fixed-weight jackknife."""
    w = np.sqrt(w0)
    for _ in range(2):
        coef, _, rank, _ = np.linalg.lstsq(x * w[:, None], y * w, rcond=None)
        if rank < x.shape[1] and x.shape[1] == 2:
            # SVD of the unscaled columns can discard a resolvable slope.
            coef = _wls(x[:, 0], y, w * w, None, min_norm=False)
        w = np.sqrt(update(coef))
    return _jackknife(x, y, w, sep, ok, offset)


def _working_weights(variance, w_ld, stage):
    if not np.all(np.isfinite(variance)) or np.any(variance <= 0.):
        raise ValueError(f"{stage} working variance must be finite and positive")
    weights = 1.0 / variance / np.fmax(w_ld, 1.0)
    if not np.all(np.isfinite(weights)) or np.any(weights <= 0.):
        raise ValueError(f"{stage} regression weights must be finite and positive")
    return weights


def _hsq_weights(ld, w_ld, N, M, hsq, intercept):
    hsq = min(max(hsq, 0.0), 1.0)
    ld = np.fmax(ld, 1.0)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        c = hsq * N / M
        return _working_weights(2.0 * np.square(intercept + c * ld), w_ld, "heritability")


def _gencov_weights(ld, w_ld, N1, N2, M, h1, h2, rho_g, int_gc, int1, int2):
    h1, h2 = min(max(h1, 0.0), 1.0), min(max(h2, 0.0), 1.0)
    rho_g = max(min(rho_g, 1.0), -1.0)
    ld = np.fmax(ld, 1.0)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        a = N1 * h1 * ld / M + int1
        b = N2 * h2 * ld / M + int2
        c = np.sqrt(N1) * np.sqrt(N2) * rho_g * ld / M + int_gc
        return _working_weights(a * b + c * c, w_ld, "cross-trait")


def _regression(y, ld, N, M, n_blocks, intercept, step1, null_intercept, weights):
    """ldsc's LD_Score_Regression for one annotation.

    ``weights(ld_used, rows, coef_slope_scaled, intercept)`` returns
    regression weights for the selected ``rows`` (a boolean mask or None).
    Returns (slope, intercept, slope delete values, slope SE, intercept SE), with
    the slope already converted to h2 or gcov units.
    """
    n = y.size
    Nbar = float(np.mean(N))
    xs = N * ld / Nbar
    sep = _separators(n, n_blocks)
    if y[0] == y[-1] and y.min() == y.max():
        # The exact line needs no weights (which can be infinite at y = 0).
        if intercept == y[0]:
            return 0., float(intercept), np.zeros(n_blocks), 0., 0.
        if intercept is None:
            # The free intercept must still be identified on its own rows.
            rows = xs if step1 is None else xs[step1]
            ok = _free_fit_rows(rows, _separators(rows.size, n_blocks))
            slopes = np.where(ok, 0., np.nan)
            se = 0. if ok.all() else float("nan")
            return 0., float(y[0]), slopes, se, se
    agg = M * (np.mean(y) - (null_intercept if intercept is None else intercept)) / np.mean(ld * N)
    w0 = weights(ld, None, agg, intercept)
    if intercept is not None:
        yp = y - intercept
        X = xs[:, None]
        update = lambda a: weights(ld, None, M * a[0] / Nbar, intercept)   # noqa: E731
        est, dele = _irwls(X, yp, update, w0, sep)
        cov = _pseudo_cov(est, dele)
        return (M * est[0] / Nbar, float(intercept), M * dele[:, 0] / Nbar,
                float(np.sqrt(cov[0, 0])) * M / Nbar, 0.0)
    X = np.column_stack((xs, np.ones(n)))
    if step1 is None:
        ok = _free_fit_rows(xs, sep)
        update = lambda a: weights(ld, None, M * a[0] / Nbar, a[1])          # noqa: E731
        est, dele = _irwls(X, y, update, w0, sep, ok)
        cov = _pseudo_cov(est, dele)
        return (M * est[0] / Nbar, float(est[1]), M * dele[:, 0] / Nbar,
                float(np.sqrt(cov[0, 0])) * M / Nbar, float(np.sqrt(cov[1, 1])))
    # Two-step estimator. Step one: free intercept on rows below the cutoff,
    # with ldsc's weight updates computed from N*ell/Nbar on those rows.
    n1 = int(step1.sum())
    X1 = X[step1]
    sep1 = _separators(n1, n_blocks)
    ok1 = _free_fit_rows(X1[:, 0], sep1, " below the two-step cutoff")
    y1 = y[step1]
    if y1[0] == y1[-1] and y1.min() == y1.max():
        # The constant line is exact. At zero its inverse-variance weights diverge.
        int1 = float(y1[0])
        deleted_intercepts = np.where(ok1, int1, np.nan)
    else:
        update1 = lambda a: weights(X1[:, 0], step1, M * a[0] / Nbar, a[1])     # noqa: E731
        est1, dele1 = _irwls(X1, y1, update1, w0[step1], sep1, ok1)
        int1 = float(est1[1])
        deleted_intercepts = dele1[:, 1]
    # Step two: slope on all rows with that intercept fixed, on blocks whose
    # boundaries are the step-one boundaries mapped back to all rows.
    rows1 = np.flatnonzero(step1)
    sep2 = np.concatenate(([0], rows1[sep1[1:-1]], [n]))
    update2 = lambda a: weights(ld, None, M * a[0] / Nbar, int1)             # noqa: E731
    est2, dele2 = _irwls(xs[:, None], y - int1, update2, w0, sep2, offset=int1)
    c = np.sum(w0 * xs) / np.sum(w0 * xs * xs)
    dele = np.column_stack((dele2[:, 0] - c * (deleted_intercepts - int1), deleted_intercepts))
    est = np.array([est2[0], int1])
    cov = _pseudo_cov(est, dele)
    return (M * est[0] / Nbar, int1, M * dele[:, 0] / Nbar,
            float(np.sqrt(cov[0, 0])) * M / Nbar, float(np.sqrt(cov[1, 1])))


def _check(chisq_or_z, ld_scores, w_ld, name):
    y = _as_float_array(name, chisq_or_z)
    ell = _as_float_array("ld_scores", ld_scores)
    if y.ndim != 1 or ell.shape != y.shape or y.size < 2:
        raise ValueError(f"{name} and ld_scores must be one-dimensional with equal length >= 2")
    if not np.all(np.isfinite(y)) or not np.all(np.isfinite(ell)) or np.any(ell <= 0.0):
        raise ValueError(f"{name} and ld_scores must be finite; ld_scores positive")
    wl = ell if w_ld is None else _as_float_array("w_ld", w_ld)
    if wl.shape != ell.shape or not np.all(np.isfinite(wl)):
        raise ValueError("w_ld must be finite with one value per row")
    return y, ell, wl


def _options(m_snps, n_blocks, twostep, constrain_intercept, m):
    if m_snps is None:
        raise ValueError("ldsc-compatible mode requires an explicit m_snps (ldsc uses M_5_50)")
    M = _finite_control("m_snps", m_snps, lower=1.0)
    nb = min(_integer_at_least("n_blocks", n_blocks, 2), m)
    if constrain_intercept is not None:
        constrain_intercept = _finite_control("constrain_intercept", constrain_intercept)
        twostep = None                     # ldsc: twostep is incompatible with a fixed intercept
    elif twostep is not None:
        twostep = _finite_control("twostep", twostep, lower=0.0)
    return M, nb, twostep, constrain_intercept


def ldsc_h2_compat(chisq, ld_scores, n_eff, *, m_snps, w_ld=None, n_blocks=200,
                   twostep=TWOSTEP_CUTOFF, constrain_intercept=None):
    """SNP heritability with the reference ldsc estimator (see module docstring).

    ``w_ld`` are the over-counting LD scores (ldsc ``--w-ld``); they default
    to ``ld_scores``, which is what ldsc does when the same files are passed
    to ``--ref-ld`` and ``--w-ld``. ``twostep=None`` disables the two-step
    estimator, and a fixed intercept never uses it, as in
    ``ldsc --h2 --intercept-h2``. ``m_snps`` is required.
    """
    y, ell, wl = _check(chisq, ld_scores, w_ld, "chisq")
    if np.any(y < 0.0):
        raise ValueError("chisq must be non-negative")
    N = _as_n_vector(n_eff, y.size)
    M, nb, twostep, fixed = _options(m_snps, n_blocks, twostep, constrain_intercept, y.size)
    h2, intercept, _, h2_se, int_se = _h2_parts(y, ell, wl, N, M, nb, fixed, twostep)
    mean_chisq = float(y.mean())
    ratio = (intercept - 1.0) / (mean_chisq - 1.0) if mean_chisq > 1.0 else float("nan")
    return LDSCResult(h2=float(h2), h2_se=h2_se, intercept=intercept, intercept_se=int_se,
                      mean_chisq=mean_chisq, ratio=ratio)


def _h2_parts(y, ell, wl, N, M, nb, fixed, twostep):
    def weights(ld, rows, hsq, intercept):
        Nr, wr = (N, wl) if rows is None else (N[rows], wl[rows])
        return _hsq_weights(ld, wr, Nr, M, hsq, 1.0 if intercept is None else intercept)
    step1 = None if twostep is None else y < twostep
    return _regression(y, ell, N, M, nb, fixed, step1, 1.0, weights)


def ldsc_rg_compat(z1, z2, ld_scores, n_eff1, n_eff2, *, m_snps, w_ld=None, n_blocks=200,
                   twostep=None, constrain_intercept=None):
    """Genetic correlation with the reference ldsc estimator (see module docstring).

    ``z1`` and ``z2`` are signed z scores aligned to the same allele and in
    genomic order. Both marginal intercepts are free; ``constrain_intercept``
    fixes the cross-trait intercept. By default all three regressions are
    one-step, as in ``ldsc --rg``; a ``twostep`` cutoff applies to all three,
    as in ``ldsc --rg --two-step``. As in ldsc, a cutoff cannot be combined
    with a fixed cross-trait intercept.
    """
    from .bivariate import LDSCRgResult, _as_sample_size

    z1, ell, wl = _check(z1, ld_scores, w_ld, "z1")
    z2 = _as_float_array("z2", z2)
    if z2.shape != z1.shape or not np.all(np.isfinite(z2)):
        raise ValueError("z2 must be finite with one value per row")
    N1, N2 = _as_sample_size(n_eff1, "n_eff1", z1.size), _as_sample_size(n_eff2, "n_eff2", z1.size)
    if twostep is not None and constrain_intercept is not None:
        raise ValueError("twostep is not compatible with a fixed cross-trait intercept (as in ldsc)")
    M, nb, twostep, fixed = _options(m_snps, n_blocks, twostep, constrain_intercept, z1.size)
    with np.errstate(over="ignore"):
        chi1, chi2, cross = z1 * z1, z2 * z2, z1 * z2
    if not all(np.all(np.isfinite(v)) for v in (chi1, chi2, cross)):
        raise ValueError("z scores are too large to form finite regression statistics")
    step1 = None if twostep is None else (chi1 < twostep) & (chi2 < twostep)
    h1, i1, d1, h1_se, _ = _h2_parts(chi1, ell, wl, N1, M, nb, None, twostep)
    del chi1
    h2, i2, d2, h2_se, _ = _h2_parts(chi2, ell, wl, N2, M, nb, None, twostep)
    del chi2

    def weights(ld, rows, rho_g, intercept):
        n1, n2, wr = (N1, N2, wl) if rows is None else (N1[rows], N2[rows], wl[rows])
        return _gencov_weights(ld, wr, n1, n2, M, h1, h2, rho_g,
                               0.0 if intercept is None else intercept, i1, i2)

    gc, ic, dg, gc_se, ic_se = _regression(cross, ell, np.sqrt(N1) * np.sqrt(N2), M, nb, fixed,
                                          step1, 0.0, weights)
    if h1 > 0.0 and h2 > 0.0:
        rg = gc / (np.sqrt(h1) * np.sqrt(h2))
        with np.errstate(invalid="ignore", divide="ignore"):
            ratio_dele = np.where((d1 > 0.0) & (d2 > 0.0), dg / (np.sqrt(d1) * np.sqrt(d2)), np.nan)
        pseudo = nb * rg - (nb - 1) * ratio_dele
        rg_se = float(np.sqrt(np.var(pseudo, ddof=1) / nb)) if np.all(np.isfinite(pseudo)) else float("nan")
    else:
        rg, rg_se = float("nan"), float("nan")
    return LDSCRgResult(rg=float(rg), rg_se=rg_se, gcov=float(gc), gcov_intercept=float(ic),
                        h2=(float(h1), float(h2)), constrain_intercept=fixed,
                        gcov_intercept_se=ic_se, n_jackknife_blocks=nb, gcov_se=gc_se,
                        h2_se=(h1_se, h2_se))
