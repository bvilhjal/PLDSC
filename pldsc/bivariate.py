"""Bivariate LDSC, adapted from bipred (commit fa211a1). bipred's ``ldsc_rg``
now runs this code (:func:`_rg_fit`).

The delete-block fits (weights refit in every deletion) and their
conservative singularity fallback match bipred, not the reference ldsc
estimator; ``ldsc_compat=True`` runs the latter (:mod:`pldsc.ldsc_compat`).
The two traits must be harmonized and sorted in genomic order.
"""
from __future__ import annotations
from dataclasses import dataclass
import warnings
import numpy as np
from ._numba import HAVE_NUMBA, _pinned_threads
from ._common import _as_float_array, _as_n_vector, _finite_control, _integer_at_least, _require_bool
from .ldsc import _identified_deletions, _jackknife_bounds, _scale_predictor, _varies, _weights, _wls
from ._ldsc_kernels import _jackknife_fits, _jackknife_fits_par

def _require_slope_information(x, constrain):
    """Raise when a slope is not identified by the selected design."""
    if x.size == 0:
        raise np.linalg.LinAlgError("LDSC regression has no observations")
    if constrain is None:
        if not _varies(x.min(), x.max()):
            raise np.linalg.LinAlgError(
                "LDSC slope and intercept require variation in LD score times N")
    elif not np.any(x != 0.0):
        raise np.linalg.LinAlgError(
            "constrained-intercept LDSC requires a nonzero slope predictor")


def _fit_slope(y, x, ell_w, n_iter, constrain, min_norm=True):
    """Iterated WLS of y on x with LDSC heteroscedasticity/overcounting weights."""
    _require_slope_information(x, constrain)
    pred = np.ones_like(y)
    slope = intercept = 0.0
    for _ in range(n_iter + 1):
        slope, intercept = _wls(x, y, _weights(pred, ell_w), constrain, min_norm=min_norm)
        pred = np.maximum(intercept + slope * x, 1.0)
    return slope, intercept


def _as_finite_vector(value, name):
    """Return a nonempty, one-dimensional finite float array."""
    value = _as_float_array(name, value)
    if value.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if value.size == 0:
        raise ValueError(f"{name} must be nonempty")
    if not np.all(np.isfinite(value)):
        raise ValueError(f"{name} must contain only finite values")
    return value


def _as_sample_size(value, name, m):
    """Bivariate LDSC follows bipred in also rejecting numeric strings."""
    return _as_n_vector(value, m, name=name, allow_strings=False)


def _z_from_standardized(beta_std, n_eff, name):
    """Recover exact signed z scores from LDpred3-standardized effects."""
    if np.any(np.abs(beta_std) >= 1.0):
        raise ValueError(
            f"{name} must contain standardized effects with absolute value < 1")
    beta2 = beta_std * beta_std
    np.subtract(1.0, beta2, out=beta2)
    np.sqrt(beta2, out=beta2)
    z = np.sqrt(n_eff)
    z *= beta_std
    z /= beta2
    return z


def _as_finite_scalar(value, name, *, positive=False):
    """Return a finite float, rejecting booleans and non-scalar arrays.

    Zero-dimensional arrays are accepted as scalars.
    ``positive=True`` also requires a value above zero.
    """
    value = _finite_control(name, value)
    if positive and value <= 0.0:
        raise ValueError(f"{name} must be positive and finite")
    return value


@dataclass
class LDSCRgResult:
    """Output of :func:`ldsc_rg`."""

    rg: float                   # genetic correlation (can fall outside [-1,1] when noisy)
    rg_se: float                # block-jackknife standard error
    gcov: float                 # genetic covariance (cross-trait slope)
    gcov_intercept: float       # sample overlap and/or correlated confounding
    # Finite-reference LD-score error and LD mismatch can shift it. The jackknife SE omits both.
    h2: tuple                   # (h2_1, h2_2) marginal heritabilities
    constrain_intercept: float | None = None  # value passed to ldsc_rg, or None if free
    gcov_intercept_se: float = float("nan")  # delete-a-block SE, independent of rg validity
    n_jackknife_blocks: int = 0
    gcov_se: float = float("nan")  # delete-a-block SE of gcov
    h2_se: tuple = (float("nan"), float("nan"))  # delete-a-block SEs of the marginal h2

    def __repr__(self):
        return (f"LDSCRgResult(rg={self.rg:+.3f} ± {self.rg_se:.3f}, "
                f"gcov={self.gcov:+.4f}, h2=({self.h2[0]:.3f}, {self.h2[1]:.3f}))")


def ldsc_rg(beta_hat1, beta_hat2, ld_scores, n_eff1, n_eff2, *, m_snps=None,
            n_blocks=200, n_iter=2, constrain_intercept=None, ncores=1,
            ldsc_compat=False, w_ld=None, ld_block_ids=None, _input_is_z=False):
    """Genetic correlation by cross-trait LD Score regression.

    ``beta_hat1`` and ``beta_hat2`` are LDpred3-standardized marginal effects,
    not original per-allele effects. Their exact signed z scores are
    ``sqrt(N) * beta_hat / sqrt(1 - beta_hat**2)``. To provide signed z scores
    directly, use :func:`ldsc_rg_z`, which sets the internal ``_input_is_z``
    switch to bypass the conversion.

    Each LD score must be positive and refer to the same full SNP map as
    ``m_snps``. If regression rows are a subset, retain the full score-map
    count in ``m_snps``; the default is the number of supplied rows. Sample
    sizes can be scalar or per variant. All arrays must be allele-aligned and
    in genomic order: contiguous rows define the jackknife blocks. Pass
    ``ld_block_ids`` (one label per row, each LD block a contiguous run) when
    the LD blocks are known: jackknife blocks then follow LD-block boundaries
    and number at most the LD blocks. Equal row ranges that split LD blocks
    understate the SE when LD blocks are fewer than ``n_blocks`` (0.76 of the
    empirical SD with 200 ranges over 48 LD blocks, in bipred's simulations).

    The fit regresses z1*z2 on sqrt(N1*N2)*ell/M and fits both marginal
    heritabilities on the common rows. The slope is genetic covariance and
    rg = gcov/sqrt(h2_1*h2_2). The cross intercept is free unless fixed by
    ``constrain_intercept``. Each regression updates its weights ``n_iter``
    times (default 2). Each of ``n_blocks`` deletions refits both marginals
    and cross-trait weights. With Numba, ``ncores`` parallelizes
    independent deletions. The reference NumPy path remains available.

    This one-step fit does not filter rows. Apply an appropriate long-range LD
    exclusion and the high-chi-square cap before fitting where warranted.
    The rg or its SE is NaN if the relevant marginal heritabilities are
    non-positive, or a required delete-block fit is invalid. Each marginal SE
    depends only on that trait's fits. A fixed cross intercept has zero SE.
    Neither the intercept nor the fit alone identifies the cause of confounding,
    overlap, or LD/reference mismatch.

    ``ldsc_compat=True`` uses the estimator of the reference ``ldsc``
    software instead (:func:`pldsc.ldsc_compat.ldsc_rg_compat`): one-step
    fits as in ``ldsc --rg``, separate ``w_ld`` scores (default
    ``ld_scores``), fixed-weight jackknife and ldsc's ratio jackknife for rg.
    It requires ``m_snps`` and ``n_iter=2``, ignores ``ncores`` and does not take
    ``ld_block_ids``.
    """
    _require_bool("ldsc_compat", ldsc_compat)
    _require_bool("_input_is_z", _input_is_z)
    b1 = _as_finite_vector(beta_hat1, "beta_hat1")
    b2 = _as_finite_vector(beta_hat2, "beta_hat2")
    ell = _as_finite_vector(ld_scores, "ld_scores")
    m = b1.shape[0]
    if b2.shape != (m,) or ell.shape != (m,):
        raise ValueError("beta_hat1, beta_hat2, and ld_scores must have equal length")
    if np.any(ell <= 0.0):
        raise ValueError("ld_scores must contain only positive values")
    N1 = _as_sample_size(n_eff1, "n_eff1", m)
    N2 = _as_sample_size(n_eff2, "n_eff2", m)
    if m_snps is None and not ldsc_compat:
        warnings.warn(
            f"ldsc_rg: m_snps not given, so M defaults to the {m} regression rows. h2 and gcov scale "
            "with M (rg does not); pass the number of variants summed into each LD score",
            UserWarning, stacklevel=3 if _input_is_z else 2)
    M = float(m) if m_snps is None else _finite_control("m_snps", m_snps, lower=1.)
    n_blocks = _integer_at_least("n_blocks", n_blocks, 1)
    if ldsc_compat and ld_block_ids is not None:
        raise ValueError("ld_block_ids is not used with ldsc_compat=True")
    starts, stops = _jackknife_bounds(m, n_blocks, ld_block_ids)
    n_iter = _integer_at_least("n_iter", n_iter, 0)
    ncores = _integer_at_least("ncores", ncores, 1)
    if constrain_intercept is not None:
        constrain_intercept = _finite_control(
            "constrain_intercept", constrain_intercept)
    if not ldsc_compat and w_ld is not None:
        raise ValueError("w_ld is used only with ldsc_compat=True")

    z1 = b1.copy() if _input_is_z else _z_from_standardized(b1, N1, "beta_hat1")
    z2 = b2.copy() if _input_is_z else _z_from_standardized(b2, N2, "beta_hat2")
    if ldsc_compat:
        from .ldsc_compat import ldsc_rg_compat
        if n_iter != 2:
            raise ValueError("ldsc_compat uses ldsc's two weight updates; leave n_iter at 2")
        return ldsc_rg_compat(z1, z2, ell, N1, N2, m_snps=m_snps, w_ld=w_ld,
                              n_blocks=n_blocks, constrain_intercept=constrain_intercept)
    design = _rg_design(z1, z2, N1, N2, ell, M)
    del z1, z2
    if not all(np.all(np.isfinite(v)) for v in design[:3]):
        raise ValueError("z scores are too large to form finite regression statistics")
    fit = _rg_fit(*design, starts, stops, n_iter, constrain_intercept, ncores)
    return LDSCRgResult(rg=fit["rg"], rg_se=fit["rg_se"], gcov=fit["gcov"],
                        gcov_intercept=fit["intercept"], h2=fit["h2"],
                        constrain_intercept=constrain_intercept,
                        gcov_intercept_se=fit["intercept_se"],
                        n_jackknife_blocks=fit["n_blocks"], gcov_se=fit["gcov_se"],
                        h2_se=fit["h2_se"])


def _rg_design(z1, z2, N1, N2, ell, M):
    """Responses ``z1^2, z2^2, z1 z2``, predictors ``N ell / M`` and weights' ``ell``."""
    sqrt_n1n2 = np.sqrt(N1) * np.sqrt(N2)
    return (z1 * z1, z2 * z2, z1 * z2, N1 * ell / M, N2 * ell / M,
            sqrt_n1n2 * ell / M, np.maximum(ell, 1.0))


def _rg_fit(chi1, chi2, cross, x1, x2, xc, ell_w, starts, stops, n_iter,
            constrain_intercept, ncores, min_norm=True):
    """Full-data fit and delete-a-block jackknife of :func:`ldsc_rg`.

    Shared by bipred's ``ldsc_rg``, which passes ``min_norm=False``. Returns
    the point estimates (``h2`` as a pair), ``rg`` and the jackknife SEs.
    ``starts``/``stops`` are :func:`pldsc.ldsc._jackknife_bounds`.
    """
    m = x1.shape[0]
    x1, scale1 = _scale_predictor(x1)
    x2, scale2 = _scale_predictor(x2)
    xc, scalec = _scale_predictor(xc)

    def fit(sel):
        # Gather each selected column exactly once. The jackknife calls this nb
        # times, so repeating ``x1[sel]`` / ``ell_w[sel]`` inline would allocate
        # and copy several extra length-m arrays per delete-a-block replicate.
        ell_s = ell_w[sel]
        x1s, x2s, xcs, cross_s = x1[sel], x2[sel], xc[sel], cross[sel]
        h1, i1 = _fit_slope(chi1[sel], x1s, ell_s, n_iter, None, min_norm)
        h2, i2 = _fit_slope(chi2[sel], x2s, ell_s, n_iter, None, min_norm)
        _require_slope_information(xcs, constrain_intercept)
        pred1 = np.maximum(i1 + h1 * x1s, 1.0)
        pred2 = np.maximum(i2 + h2 * x2s, 1.0)
        # For approximately bivariate-normal z scores,
        # Var(z1*z2) = E[z1^2] E[z2^2] + E[z1*z2]^2. ldsc's Gencov.weights
        # has the same form, but differs in detail: it clips h2 to [0, 1] and
        # the covariance to [-1, 1], floors only the LD score, and takes the
        # over-counting factor from separate w_ld scores. Here the marginal
        # means are floored at one and ell_w is the regression score.
        pred_cross = np.full_like(
            cross_s, 0.0 if constrain_intercept is None else constrain_intercept)
        for _ in range(n_iter + 1):
            variance = pred1 * pred2 + pred_cross * pred_cross
            w = 1.0 / (ell_s * np.maximum(variance, 1e-6))
            gcov, ic = _wls(xcs, cross_s, w, constrain_intercept, min_norm=min_norm)
            pred_cross = ic + gcov * xcs
        return h1, h2, gcov, ic

    try:
        # A view keeps the reference arithmetic without copying every full
        # column merely to select all rows. Deleted subsets still gather below.
        h1, h2, gcov, ic = fit(slice(None))
    except np.linalg.LinAlgError as exc:
        raise ValueError(
            "LDSC regression is singular; LD scores must vary when intercepts "
            "are estimated") from exc

    def correlation(a, b, g):
        if a > 0. and b > 0.:
            return (g / scalec) / (np.sqrt(a / scale1) * np.sqrt(b / scale2))
        return float("nan")

    rg = correlation(h1, h2, gcov)
    nb = int(starts.size)
    rg_jk = []
    intercept_jk = []
    h1_jk, h2_jk, gcov_jk = [], [], []
    free = (x1, x2, xc) if constrain_intercept is None else (x1, x2)
    jackknife_valid = nb >= 2 and all(_identified_deletions(x, starts).all() for x in free)
    if jackknife_valid:
        full = np.arange(m)
        # Keep the full-data point estimate on the reference route. Only the
        # repeated jackknife fits enter the compiled, allocation-free loop.
        native = None
        if HAVE_NUMBA:
            with _pinned_threads(min(ncores, nb)) as n_threads:
                kernel = _jackknife_fits_par if n_threads > 1 else _jackknife_fits
                native = kernel(
                    x1, x2, xc, chi1, chi2, cross, ell_w, starts, stops,
                    n_iter, constrain_intercept is not None,
                    0.0 if constrain_intercept is None else constrain_intercept)
        for b, (start, stop) in enumerate(zip(starts, stops)):
            if native is not None and np.all(np.isfinite(native[b])):
                hb1, hb2, gb, ib = native[b]
            else:
                # The reference solve owns near-singular and near-zero-slope
                # decisions. It is also the no-Numba implementation.
                keep = np.concatenate((full[:start], full[stop:]))
                try:
                    hb1, hb2, gb, ib = fit(keep)
                except np.linalg.LinAlgError:
                    jackknife_valid = False
                    break
            intercept_jk.append(ib)
            h1_jk.append(hb1)
            h2_jk.append(hb2)
            gcov_jk.append(gb)
            rg_jk.append(correlation(hb1, hb2, gb))

    if nb >= 2 and not jackknife_valid:
        # Cross weights need both marginals. Each marginal needs only its own
        # predictor, so a failed joint deletion need not cost both slope SEs.
        def marginal_deletes(y, x):
            if not _identified_deletions(x, starts).all():
                return []
            slopes = np.empty(nb)
            keep = np.ones(m, dtype=bool)
            for b, (start, stop) in enumerate(zip(starts, stops)):
                keep[start:stop] = False
                slopes[b], _ = _fit_slope(y[keep], x[keep], ell_w[keep], n_iter, None, min_norm)
                keep[start:stop] = True
            return slopes

        h1_jk = marginal_deletes(chi1, x1)
        h2_jk = marginal_deletes(chi2, x2)

    def jackknife_se(values):
        # Never condition an SE on the subset of deletions that happened to fit.
        if nb < 2 or len(values) != nb or not np.all(np.isfinite(values)):
            return float("nan")
        values = np.asarray(values)
        return float(np.sqrt((nb - 1) / nb * np.sum((values - values.mean()) ** 2)))

    return dict(rg=float(rg), gcov=float(gcov / scalec), intercept=float(ic),
                h2=(float(h1 / scale1), float(h2 / scale2)), n_blocks=nb,
                rg_se=jackknife_se(rg_jk) if np.isfinite(rg) else float("nan"),
                intercept_se=0.0 if constrain_intercept is not None else jackknife_se(intercept_jk),
                gcov_se=float(jackknife_se(gcov_jk) / scalec),
                h2_se=(float(jackknife_se(h1_jk) / scale1), float(jackknife_se(h2_jk) / scale2)))


def ldsc_rg_z(z1, z2, ld_scores, n_eff1, n_eff2, **kwargs):
    """Cross-trait LDSC on signed z scores.

    Use z scores from the original GWAS effects and standard errors. Both
    arrays must refer to the same effect allele and genomic order. See
    :func:`ldsc_rg` for the keyword options and return values.
    """
    return ldsc_rg(z1, z2, ld_scores, n_eff1, n_eff2, _input_is_z=True, **kwargs)
