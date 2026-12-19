"""Covariate-adjusted linkage-disequilibrium scores."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._common import _as_float_array, _finite_control, reject_masked


FloatMatrix = NDArray[np.float64]
FloatVector = NDArray[np.float64]
IntVector = NDArray[np.intp]


def _as_genotype_matrix(genotypes: ArrayLike, *, copy: bool = False) -> FloatMatrix:
    reject_masked("genotypes", genotypes)
    values = (np.array if copy else np.asarray)(genotypes, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("genotypes must have shape (samples, variants)")
    if values.shape[0] < 3 or values.shape[1] == 0:
        raise ValueError("genotypes must contain at least 3 samples and 1 variant")
    if not np.all(np.isfinite(values)):
        raise ValueError("genotypes must contain only finite values")
    return values


def _design_matrix(n_samples: int, covariates: ArrayLike | None) -> FloatMatrix:
    intercept = np.ones((n_samples, 1), dtype=np.float64)
    if covariates is None:
        return intercept

    values = _as_float_array("covariates", covariates)
    if values.ndim == 1:
        values = values[:, None]
    if values.ndim != 2 or values.shape[0] != n_samples:
        raise ValueError("covariates must have shape (samples, covariates)")
    if not np.all(np.isfinite(values)):
        raise ValueError("covariates must contain only finite values")
    # The intercept absorbs offsets. Fit each remaining direction in its
    # own units so a date-coded batch has the same rank as a day number.
    design = np.column_stack((intercept, values))
    x = design[:, 1:]
    x -= x[0].copy()
    scale = np.max(np.abs(x), axis=0)
    x /= np.where(scale > 0, scale, 1.)
    return design


def _center_columns(x: FloatMatrix) -> FloatMatrix:
    """Centre private columns after shifting the origin near the data."""
    x -= x[0].copy()
    x -= x.mean(axis=0)
    return x


def _project(x: FloatMatrix, design: FloatMatrix) -> int:
    """Remove a design from already centred private columns, returning its rank."""
    norm = np.sqrt(np.einsum("ij,ij->j", x, x))
    coefficients, _, rank, _ = np.linalg.lstsq(design, x, rcond=None)
    x -= design @ coefficients
    # Test resolution against the variation before projection. A raw norm
    # would make an allele flip change support at a nearly fixed site.
    tol = np.finfo(float).eps * max(design.shape) * norm
    x[:, np.einsum("ij,ij->j", x, x) <= tol * tol] = 0.
    return rank


def _residualize_in_place(
    genotypes: FloatMatrix, covariates: ArrayLike | None
) -> tuple[FloatMatrix, int]:
    residuals = _center_columns(genotypes)
    rank = 1 if covariates is None else _project(residuals, _design_matrix(len(genotypes), covariates))
    residual_df = len(genotypes) - rank
    if residual_df <= 1:
        raise ValueError("covariates leave fewer than 2 residual degrees of freedom")
    return residuals, residual_df


def residualize_genotypes(
    genotypes: ArrayLike, covariates: ArrayLike | None = None
) -> FloatMatrix:
    """Project an intercept and fixed covariates out of each variant.

    Parameters
    ----------
    genotypes
        Complete or imputed matrix with samples in rows and variants in columns.
    covariates
        Optional sample-aligned vector or matrix. An intercept is always added;
        redundant columns are handled by the least-squares rank calculation.

    Returns
    -------
    numpy.ndarray
        Residual genotypes with the same shape as ``genotypes``.
    """

    residuals, _ = _residualize_in_place(_as_genotype_matrix(genotypes, copy=True), covariates)
    return residuals


def effective_pair_df(
    relationship: ArrayLike, covariates: ArrayLike | None = None
) -> float:
    """Noise-floor denominator for unlinked-variant squared correlations.

    For two unlinked variants in a panel with relationship matrix ``A`` and LD
    covariates ``C``, the finite-sample noise floor of the squared correlation
    is ``E[r^2] ~= tr(Atilde^2) / tr(Atilde)^2`` with ``Atilde = P_C A P_C``.
    Write this floor as ``1/d``. The correction ``r2 - (1 - r2) / pair_df``
    centres it when ``pair_df = d - 1``. Pass the result directly to
    :func:`local_ld_scores`. Add one to recover the effective dimension.

    With independent samples and only an intercept, the result is ``N - 2``.
    Relatedness lowers it when the projected relationship has unequal
    eigenvalues on the residual subspace. An equicorrelated panel retains
    the independent-sample value.

    Parameters
    ----------
    relationship
        Symmetric sample-by-sample relationship matrix (a GRM, or a pedigree
        additive relationship matrix).
    covariates
        Optional sample-aligned fixed covariates. An intercept is always added,
        matching :func:`local_ld_scores`.

    Returns
    -------
    float
        The positive correction denominator. The projected relationship
        must have effective dimension greater than one.
    """

    A = _as_float_array("relationship", relationship)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("relationship must be a square matrix")
    if A.shape[0] < 3:
        raise ValueError("relationship must contain at least 3 samples")
    if not np.all(np.isfinite(A)):
        raise ValueError("relationship must contain only finite values")
    if not np.allclose(A, A.T):
        raise ValueError("relationship must be symmetric")

    design = _design_matrix(A.shape[0], covariates)
    # Match the rank convention of np.linalg.lstsq(..., rcond=None): QR
    # alone retains arbitrary extra directions for redundant covariates.
    u, s, _ = np.linalg.svd(design, full_matrices=False)
    rank = int(np.sum(s > np.finfo(s.dtype).eps * max(design.shape) * s[0]))
    if A.shape[0] - rank <= 1:
        raise ValueError("covariates leave fewer than 2 residual degrees of freedom")
    q = u[:, :rank]
    # Atilde = P A P with P = I - q q^T, formed without an explicit N x N P.
    qa = q.T @ A
    At = A - q @ qa - (A @ q) @ q.T + q @ (qa @ q) @ q.T

    trace = float(np.trace(At))
    norm = np.linalg.norm(At)
    # d > 1 requires trace > ||At||_F. Allow for roundoff from projecting A.
    tol = np.finfo(float).eps * A.shape[0] * np.linalg.norm(A)
    if norm <= tol or trace <= norm + tol:
        raise ValueError("projected relationship matrix needs effective dimension greater than one")
    return float((trace / norm) ** 2 - 1.0)


def _check_positions(positions_cm: ArrayLike, m: int, window_cm: float) -> tuple[FloatVector, float]:
    positions = _as_float_array("positions", positions_cm)
    if positions.shape != (m,):
        raise ValueError("positions must contain one value per variant")
    if not np.all(np.isfinite(positions)):
        raise ValueError("positions must contain only finite values")
    if np.any(np.diff(positions) < 0):
        raise ValueError("positions must be nondecreasing")
    return positions, _finite_control("window", window_cm, lower=0.)


def _window_bounds(
    positions: FloatVector, centers: FloatVector, window: float
) -> tuple[IntVector, IntVector]:
    # Each centre is itself a site. Binary-search the first in-window site
    # from each end, comparing the same distance both ways. Rounding the
    # two endpoints as centre +/- window can lose a tie in one direction.
    def first(sites, reverse):
        lo = np.zeros(centers.size, dtype=np.intp)
        hi = np.full_like(lo, sites.size - 1)
        for _ in range((sites.size - 1).bit_length()):
            mid = (lo + hi) // 2
            distance = sites[mid] - centers if reverse else centers - sites[mid]
            outside = distance > window
            lo = np.where(outside, mid + 1, lo)
            hi = np.where(outside, hi, mid)
        return lo

    return first(positions, False), positions.size - first(positions[::-1], True)


def _windowed_squared_scores(
    unit: FloatMatrix,
    positions: FloatVector,
    window: float,
    *,
    include_self: bool,
    clip: bool = False,
    pair_df: float | None = None,
) -> FloatVector:
    """Sum the valid entries of tiles of the windowed correlation matrix."""
    lower, upper = _window_bounds(positions, positions, window)
    m = positions.size
    scores = np.zeros(m)
    if m == 0:
        return scores
    widths = upper - lower
    if np.all(widths == 1):
        if not include_self:
            return scores
        if clip:
            return np.ones(m)
        return np.einsum("ij,ij->j", unit, unit) ** 2
    # For narrow windows, use fewer query columns to limit the number of
    # out-of-window entries computed by the matrix product.
    col_block = min(256, max(16, int(np.median(widths))))
    row_block = 2048
    for start in range(0, m, col_block):
        stop = min(start + col_block, m)
        first, last = int(lower[start]), int(upper[stop - 1])
        for lo in range(first, last, row_block):
            hi = min(lo + row_block, last)
            rows = np.arange(lo, hi)
            outside = ((rows[None, :] < lower[start:stop, None])
                       | (rows[None, :] >= upper[start:stop, None]))
            diagonal = np.arange(max(start, lo), min(stop, hi))
            self_index = (diagonal - start, diagonal - lo)

            squared = unit[:, start:stop].T @ unit[:, lo:hi]
            if clip:
                np.clip(squared, -1.0, 1.0, out=squared)
                squared[self_index] = 1.0
            # Padded entries should neither propagate NaNs nor take a
            # finite-sample correction. Their accumulated score is zero.
            squared[outside] = 0.0 if pair_df is None else 1.0
            np.square(squared, out=squared)
            if pair_df is not None:
                squared -= (1.0 - squared) / pair_df
                squared[outside] = 0.0
            if not include_self:
                squared[self_index] = 0.0
            scores[start:stop] += squared.sum(axis=1)
    return scores


def local_ld_scores(
    genotypes: ArrayLike,
    positions_cm: ArrayLike,
    *,
    covariates: ArrayLike | None = None,
    window_cm: float = 1.0,
    finite_sample_correction: bool = True,
    pair_df: float | None = None,
    include_self: bool = True,
) -> FloatVector:
    """Calculate covariate-adjusted LD scores for one chromosome.

    Correlations are computed from genotypes after projecting out an intercept
    and the supplied fixed covariates. The default correction denominator
    is the residual rank minus one (report Appendix C.10.1, Eq. M22a).
    Negative adjusted terms are retained.

    This fixed-covariate calculation does not implement LOCO or mixed-model
    adjustment. If PCs were estimated from the same genotype matrix, the
    fixed-design finite-sample argument is only approximate.

    Parameters
    ----------
    genotypes
        Complete or imputed matrix with samples in rows and variants in columns.
    positions_cm
        Finite, nondecreasing genetic positions for a single chromosome.
    covariates
        Optional sample-aligned fixed covariates used by the GWAS.
    window_cm
        Inclusive distance on either side of each variant, in centimorgans.
    finite_sample_correction
        Apply the residual-degrees-of-freedom adjustment to squared
        correlations.
    pair_df
        Denominator used in that adjustment, ``r2 - (1 - r2) / pair_df``.
        Defaults to ``residual_df - 1``, which assumes independent samples.
        For a related panel, :func:`effective_pair_df` estimates the
        denominator from the projected relationship (Appendix C.10.1).
    include_self
        Include the standard LD Score self-term, fixed exactly to one.

    Returns
    -------
    numpy.ndarray
        One LD score per input variant.
    """

    values = _as_genotype_matrix(genotypes, copy=True)
    positions, window_cm = _check_positions(positions_cm, values.shape[1], window_cm)
    reject_masked("finite_sample_correction", finite_sample_correction)
    reject_masked("include_self", include_self)
    if pair_df is not None and _finite_control("pair_df", pair_df) <= 0.0:
        raise ValueError("pair_df must be finite and positive")

    residuals, residual_df = _residualize_in_place(values, covariates)
    denominator = float(residual_df - 1) if pair_df is None else float(pair_df)
    norms = np.sqrt(np.einsum("ij,ij->j", residuals, residuals))
    invalid = np.flatnonzero(norms == 0.)
    if invalid.size:
        indices = ", ".join(map(str, invalid.tolist()))
        raise ValueError(f"variants have zero residual variance at indices: {indices}")

    residuals /= norms
    return _windowed_squared_scores(
        residuals, positions, window_cm, include_self=include_self, clip=True,
        pair_df=denominator if finite_sample_correction else None,
    )
