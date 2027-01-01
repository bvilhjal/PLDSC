"""LD scores for multi-ancestry GWAS: meta-analysed and pooled designs.

Derivations, assumptions and numbered equations are in
Appendix B of ``report/pldsc-report.pdf``. In brief, for a fixed-effect meta-analysis of
ancestry-specific GWAS with z-weights ``c_aj`` (``sum_a c_aj^2 = 1``), MA2 is

    E[chi2_j] = 1 + (N_j h^2 / M) L_j,
    L_j = sum_{a,b} omega_{ab,j} rho_ab sqrt(eta_a eta_b) ell^{ab}_j,

with ``omega_{ab,j} = c_aj c_bj sqrt(N_a N_b) / N_j`` (MA3), and ``ell^{ab}_j``
the cross-ancestry LD score ``sum_k r^a_jk r^b_jk`` (MA1). ``rho_ab`` is the
standardized-scale trans-ancestry genetic correlation, and
``eta_a = h_a^2 / h^2`` is ancestry a's heritability relative to the one
reported. A single-ancestry LD score used in place of ``L`` biases the LDSC
slope by the factor returned by :func:`single_reference_bias` (MA6).

Estimation from reference panels (MA7): the within-ancestry terms
``ell^{aa}`` carry the usual squared-correlation noise floor, so the default
finite-sample correction is applied to them. The cross terms ``ell^{ab}``
(``a != b``) are products of correlations estimated in *independent* panels,
so they carry no noise floor and are left uncorrected.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import chain
from typing import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._common import _as_float_array, _as_sample_sizes, _integer_at_least, _require_bool, reject_masked
from .ld import (_as_genotype_matrix, _center_columns, _check_positions,
                 _design_matrix, _project, _residualize_in_place, _window_bounds)

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]
IntArray = NDArray[np.intp]

__all__ = [
    "CrossAncestryScores",
    "ReferenceBias",
    "cross_ancestry_ld_scores",
    "meta_weights",
    "meta_ld_scores",
    "pooled_ld_scores",
    "single_reference_bias",
]


@dataclass(frozen=True)
class CrossAncestryScores:
    """Per-pair LD scores at the regression variants.

    Attributes
    ----------
    scores
        ``(A, A, J)`` symmetric array. ``scores[a, a]`` is ancestry a's LD
        score (noise-floor corrected unless disabled); ``scores[a, b]`` is the
        uncorrected cross-ancestry score ``sum_k r^a_jk r^b_jk``. With
        ``effect_scales``, term k of every entry is weighted by ``v_ak v_bk``.
    available
        ``(A, J)``: the regression variant has positive residual variance in
        panel a after that panel's covariates are projected out. An
        unavailable variant contributes nothing to any score.
    variances
        ``(A, J)``: residual genotype variance (``ddof = 0``) of each
        regression variant in panel a. :func:`meta_weights` multiplies it by
        ``N_a`` to form inverse-variance weights.
    index
        ``(J,)`` indices of the regression variants in the reference set.
    """

    scores: FloatArray
    available: BoolArray
    variances: FloatArray
    index: IntArray


@dataclass(frozen=True)
class ReferenceBias:
    """How a wrong LD score distorts LD Score regression (MA6).

    ``kappa`` is the ratio of the population slope on the used score to the
    slope on the correct one, i.e. ``h2_hat / h2``. ``offset`` is the intercept
    shift in LD-score units; multiply by ``N h^2 / M`` for chi-square units.
    """

    kappa: float
    offset: float


def _check_regression(regression: ArrayLike | None, m: int) -> IntArray:
    if regression is None:
        return np.arange(m)
    reject_masked("regression", regression)
    idx = np.asarray(regression)
    if idx.ndim != 1 or idx.size == 0 or not np.issubdtype(idx.dtype, np.integer):
        raise ValueError("regression must be a non-empty 1-D integer index array")
    if np.any(idx[1:] <= idx[:-1]) or idx[0] < 0 or idx[-1] >= m:
        raise ValueError("regression indices must be strictly increasing and in range")
    return idx.astype(np.intp)


def _unit_columns(residuals: FloatArray) -> tuple[FloatArray, BoolArray]:
    """Normalize private residuals in place. Unavailable columns stay zero."""
    norms = np.sqrt(np.einsum("ij,ij->j", residuals, residuals))
    ok = norms > 0.
    norms[~ok] = 1.
    residuals /= norms
    return residuals, ok


def _window_tiles(lo: IntArray, hi: IntArray, block_size: int):
    """Batch touching windows, never multiplying through a gap between them."""
    gaps = np.flatnonzero(lo[1:] > hi[:-1]) + 1
    first = 0
    for end in chain(gaps, (lo.size,)):
        for start in range(first, end, block_size):
            yield start, min(start + block_size, end)
        first = end


def cross_ancestry_ld_scores(
    panels: Sequence[ArrayLike],
    positions_cm: ArrayLike,
    *,
    window_cm: float = 1.0,
    regression: ArrayLike | None = None,
    covariates: Sequence[ArrayLike | None] | None = None,
    finite_sample_correction: bool = True,
    pair_df: Sequence[float] | None = None,
    effect_scales: Sequence[ArrayLike] | None = None,
    block_size: int = 256,
) -> CrossAncestryScores:
    """Within- and cross-ancestry LD scores from per-ancestry reference panels.

    Parameters
    ----------
    panels
        One complete or imputed genotype matrix per ancestry (samples in rows).
        Use the same variants in the same order and the same counted allele. The
        sign of every cross term depends on consistent allele coding.
    positions_cm
        Shared nondecreasing genetic positions of the reference variants.
    window_cm
        Inclusive window half-width, in centimorgans.
    regression
        Strictly increasing indices of the variants to score (LDSC's
        regression SNPs). Defaults to every reference variant. Windows always
        run over the full reference set.
    covariates
        Optional per-panel within-ancestry covariates (e.g. panel PCs); an
        intercept is always included.
    finite_sample_correction
        Subtract the squared-correlation noise floor from the within-ancestry
        terms, ``r2 - (1 - r2) / pair_df`` (MA7). Cross terms are never
        corrected.
    pair_df
        Per-panel noise-floor denominators. Defaults to ``residual_df - 1``
        (independent samples); pass :func:`pldsc.effective_pair_df` values for
        panels containing relatives.
    effect_scales
        Optional per-panel ``(variants,)`` nonnegative scales ``v_ak`` of the
        standardized causal effects. The scores become
        ``sum_k v_ak v_bk r^a_jk r^b_jk``, with the noise-floor correction
        applied to each within-ancestry term before weighting. ``None`` (all
        ones) is assumption A1. Other effect models, such as shared per-allele
        effects with variance proportional to ``[p(1 - p)]^alpha``, enter here.
    block_size
        Regression variants processed per matrix product.

    Returns
    -------
    CrossAncestryScores
    """

    if len(panels) == 0:
        raise ValueError("need at least one panel")
    mats = [_as_genotype_matrix(p, copy=True) for p in panels]
    m = mats[0].shape[1]
    if any(x.shape[1] != m for x in mats):
        raise ValueError("all panels must have the same variants (columns)")
    A = len(mats)
    positions, window_cm = _check_positions(positions_cm, m, window_cm)
    idx = _check_regression(regression, m)
    if covariates is None:
        covariates = [None] * A
    if len(covariates) != A:
        raise ValueError("covariates must have one entry per panel")
    _require_bool("finite_sample_correction", finite_sample_correction)
    reject_masked("pair_df", pair_df)
    if pair_df is not None:
        if len(pair_df) != A:
            raise ValueError("pair_df must have one entry per panel")
        if not all(np.isfinite(d) and d > 0 for d in pair_df):
            raise ValueError("pair_df entries must be finite and positive")
    block_size = _integer_at_least("block_size", block_size, 1)
    scales = None
    if effect_scales is not None:
        if len(effect_scales) != A:
            raise ValueError("effect_scales must have one entry per panel")
        reject_masked("effect_scales", effect_scales)
        scales = [np.asarray(v, dtype=np.float64) for v in effect_scales]
        if any(v.shape != (m,) or not np.all(np.isfinite(v)) or np.any(v < 0) for v in scales):
            raise ValueError("effect_scales entries must be finite, nonnegative, one per variant")

    unit, avail, dfs, var = [], [], [], []
    for a, (X, C) in enumerate(zip(mats, covariates)):
        resid, rdf = _residualize_in_place(X, C)
        # Preserve the column-wise reduction order before normalizing resid.
        variance = np.empty(idx.size)
        for start in range(0, idx.size, 512):
            part = slice(start, start + 512)
            selected = resid[:, idx[part]]
            np.square(selected, out=selected)
            variance[part] = selected.sum(axis=0) / X.shape[0]
        del selected
        Xn, ok = _unit_columns(resid)
        unit.append(Xn)
        avail.append(ok)
        dfs.append(float(rdf - 1) if pair_df is None else float(pair_df[a]))
        var.append(variance * ok[idx])

    J = idx.size
    scores = np.zeros((A, A, J))
    lo_all, hi_all = _window_bounds(positions, positions[idx], window_cm)
    for start, stop in _window_tiles(lo_all, hi_all, block_size):
        cols = idx[start:stop]
        lo, hi = int(lo_all[start]), int(hi_all[stop - 1])
        rows = np.arange(lo, hi)
        inwin = ((rows[:, None] >= lo_all[None, start:stop])
                 & (rows[:, None] < hi_all[None, start:stop]))
        self_row = cols - lo
        bcols = np.arange(stop - start)
        R = []
        for a in range(A):
            r = np.clip(unit[a][:, lo:hi].T @ unit[a][:, cols], -1.0, 1.0)
            r[self_row, bcols] = avail[a][cols].astype(np.float64)
            R.append(r * inwin)
        for a in range(A):
            sq = R[a] ** 2
            if finite_sample_correction:
                live = inwin & avail[a][lo:hi, None] & avail[a][None, cols]
                sq = sq - live * (1.0 - sq) / dfs[a]
            if scales is not None:
                sq = sq * scales[a][lo:hi, None] ** 2
            scores[a, a, start:stop] = sq.sum(axis=0)
            for b in range(a + 1, A):
                if scales is None:
                    cross = np.einsum("kj,kj->j", R[a], R[b])
                else:
                    cross = np.einsum("kj,kj,k->j", R[a], R[b],
                                      scales[a][lo:hi] * scales[b][lo:hi])
                scores[a, b, start:stop] = cross
                scores[b, a, start:stop] = cross

    available = np.stack([ok[idx] for ok in avail])
    return CrossAncestryScores(scores=scores, available=available,
                               variances=np.stack(var), index=idx)


def meta_weights(
    n_samples: ArrayLike,
    available: ArrayLike,
    *,
    variances: ArrayLike | None = None,
    scheme: str = "sample_size",
) -> tuple[FloatArray, FloatArray]:
    """Meta-analysis pair weights ``omega_{ab,j}`` (MA3) and reported ``N_j``.

    Parameters
    ----------
    n_samples
        GWAS sample size per ancestry, shape ``(A,)`` or per variant ``(A, J)``.
    available
        ``(A, J)`` booleans or numeric 0/1 flags. True means ancestry a
        contributes variant j to the meta.
    variances
        ``(A, J)`` genotype variances, required for ``scheme="ivw"``. Each
        reported variant must have positive total information.
    scheme
        ``"sample_size"`` (Stouffer / METAL SAMPLESIZE: ``c_aj^2 = N_a/N_j``)
        or ``"ivw"`` (fixed-effect inverse variance on the per-allele scale:
        ``c_aj^2 = N_a s_aj^2 / sum_b N_b s_bj^2``).

    Returns
    -------
    omega, n_total
        ``(A, A, J)`` weights and the ``(J,)`` sample size the meta reports,
        ``N_j = sum`` of contributing ``N_a``. Unreported variants have zero
        size and weights. Subset to ``n_total > 0`` before fitting a slope.
    """

    reject_masked("available", available)
    reject_masked("variances", variances)
    avail = np.asarray(available)
    if avail.dtype.kind != "b":
        if avail.dtype.kind not in "iuf" or not np.all((avail == 0) | (avail == 1)):
            raise ValueError("available must contain only booleans or 0/1 flags")
        avail = avail.astype(bool)
    if avail.ndim != 2:
        raise ValueError("available must have shape (ancestries, variants)")
    A, J = avail.shape
    n = _as_sample_sizes("n_samples", n_samples)
    if n.shape == (A,):
        n = np.broadcast_to(n[:, None], (A, J))
    if n.shape != (A, J):
        raise ValueError("n_samples must have shape (A,) or (A, J)")
    if not np.all(np.isfinite(n)) or np.any(n < 0):
        raise ValueError("n_samples must be finite and nonnegative")
    n_a = n * avail
    n_total = n_a.sum(axis=0)
    safe = np.where(n_total > 0, n_total, 1.0)

    if scheme == "sample_size":
        c2 = n_a / safe
    elif scheme == "ivw":
        if variances is None:
            raise ValueError("scheme='ivw' needs variances")
        v = np.asarray(variances, dtype=np.float64)
        if v.shape != (A, J) or not np.all(np.isfinite(v)) or np.any(v < 0):
            raise ValueError("variances must be finite, nonnegative, shape (A, J)")
        w = n_a * v
        wsum = w.sum(axis=0)
        if np.any((n_total > 0) & (wsum == 0)):
            raise ValueError("ivw requires positive information at each reported variant")
        c2 = w / np.where(wsum > 0, wsum, 1.0)
    else:
        raise ValueError("scheme must be 'sample_size' or 'ivw'")

    c_sqrt_n = np.sqrt(c2) * np.sqrt(n_a)                  # c_aj sqrt(N_a)
    omega = c_sqrt_n[:, None, :] * c_sqrt_n[None, :, :] / safe
    return omega, n_total


def _pair_factors(A: int, rho: ArrayLike | None, h2_ratio: ArrayLike | None) -> FloatArray:
    R = np.ones((A, A)) if rho is None else _as_float_array("rho", rho)
    if R.shape != (A, A) or not np.all(np.isfinite(R)):
        raise ValueError("rho must be a finite (A, A) matrix")
    if not np.allclose(R, R.T) or not np.allclose(np.diag(R), 1.0):
        raise ValueError("rho must be symmetric with unit diagonal")
    # A correlation matrix must be positive semidefinite, which also bounds
    # |rho| by 1. Allow roundoff on singular matrices such as the all-ones
    # shared-effect model.
    eigenvalues = np.linalg.eigvalsh((R + R.T) * 0.5)
    if eigenvalues[0] < -1e-10 * max(1.0, float(eigenvalues[-1])):
        raise ValueError("rho must be positive semidefinite")
    eta = np.ones(A) if h2_ratio is None else _as_float_array("h2_ratio", h2_ratio)
    if eta.shape != (A,) or not np.all(np.isfinite(eta)) or np.any(eta <= 0):
        raise ValueError("h2_ratio must be A positive finite values")
    root = np.sqrt(eta)
    return R * root[:, None] * root[None, :]


def meta_ld_scores(
    scores: CrossAncestryScores | ArrayLike,
    omega: ArrayLike,
    *,
    rho: ArrayLike | None = None,
    h2_ratio: ArrayLike | None = None,
) -> FloatArray:
    """The LD score a meta-analysed GWAS actually follows (MA2).

    ``L_j = sum_{a,b} omega_{ab,j} rho_ab sqrt(eta_a eta_b) ell^{ab}_j``.
    ``scores`` may be a :class:`CrossAncestryScores` or its ``(A, A, J)``
    score array. Supply ``omega`` of the same shape from :func:`meta_weights`.
    ``h2_ratio`` gives the A positive heritabilities relative to the reference
    (``eta``, default all ones). ``rho`` defaults to all ones (perfectly correlated standardized effects).
    ``rho = I`` returns the within-ancestry part alone, and the difference
    from ``rho = ones`` is the cross-ancestry part (MA9).
    """

    if isinstance(scores, CrossAncestryScores):
        scores = scores.scores
    S = _as_float_array("scores", scores)
    W = _as_float_array("omega", omega)
    if S.ndim != 3 or S.shape[0] != S.shape[1] or W.shape != S.shape:
        raise ValueError("scores and omega must both have shape (A, A, J)")
    F = _pair_factors(S.shape[0], rho, h2_ratio)
    return np.einsum("abj,abj,ab->j", W, S, F)


def single_reference_bias(
    true_scores: ArrayLike,
    reference_scores: ArrayLike,
    *,
    weights: ArrayLike | None = None,
    sample_sizes: ArrayLike | None = None,
) -> ReferenceBias:
    """Slope ratio and intercept shift from regressing on the wrong LD score (MA6).

    If ``E[chi2_j] = 1 + s * (N_j / Nbar) * true_scores_j`` and LDSC regresses
    on ``(N_j / Nbar) * reference_scores_j`` (LDSC scales each LD score by the
    variant's sample size), the (weighted) population slope is ``kappa * s``
    and the intercept is ``1 + s * offset``. ``sample_sizes`` is the per-variant
    ``N_j`` a meta-analysis reports. Omit it for constant ``N``. The optional
    ``weights`` give nonnegative row weights, uniform by default. Each row with
    positive weight needs positive ``N_j``. The mean ``Nbar`` uses all supplied
    rows, including zero-weight rows. The slope interpretation assumes that
    ``true_scores`` represents the GWAS expectation. If estimated from finite reference
    panels, the returned value is a plug-in sensitivity, not a calibrated
    estimate of the absolute heritability bias.
    """

    L = _as_float_array("true_scores", true_scores)
    R = _as_float_array("reference_scores", reference_scores)
    if L.ndim != 1 or L.shape != R.shape or L.size < 2:
        raise ValueError("scores must be 1-D arrays of equal length >= 2")
    if not np.all(np.isfinite(L)) or not np.all(np.isfinite(R)):
        raise ValueError("scores must contain only finite values")
    w = np.ones_like(L) if weights is None else _as_float_array("weights", weights)
    if w.shape != L.shape or not np.all(np.isfinite(w)) or np.any(w < 0) or not np.any(w):
        raise ValueError("weights must be finite, nonnegative and not all zero")
    if sample_sizes is not None:
        n = _as_sample_sizes("sample_sizes", sample_sizes)
        if n.shape != L.shape or not np.all(np.isfinite(n)) or np.any(n < 0):
            raise ValueError("sample_sizes must be finite, nonnegative, one per variant")
        if np.any((n == 0) & (w > 0)):
            raise ValueError("sample_sizes must be positive for variants with positive weight")
        scale = n / n.mean()
        L, R = L * scale, R * scale
    # Neither the centering origin nor the rank tolerance should see excluded rows.
    if np.any(w == 0):
        used = w > 0
        L, R, w = L[used], R[used], w[used]
    w = w / w.max()
    w /= w.sum()
    # Shift before centering, so identical scores give exact zeros, and treat
    # a spread no larger than rounding error as none.
    dL, dR = L - L[0], R - R[0]
    mL, mR = float(w @ dL), float(w @ dR)
    cR = dR - mR
    var = float(w @ cR ** 2)
    if np.sqrt(var) <= np.finfo(np.float64).eps * R.size * np.max(np.abs(R)):
        raise ValueError("reference_scores has no weighted variance")
    kappa = float(w @ ((dL - mL) * cR)) / var
    return ReferenceBias(kappa=kappa, offset=L[0] + mL - kappa * (R[0] + mR))


def _pooled_residuals(G: FloatArray, members: list[IntArray],
                      covariates: ArrayLike | None) -> tuple[FloatArray, bool]:
    """Project private test columns in place. Flag full group adjustment."""
    N, A = len(G), len(members)
    if covariates is None:
        return _center_columns(G), A == 1
    design = _design_matrix(N, covariates)
    # Within-group centring removes exactly A dimensions iff the design
    # spans all A indicators. In that case remove the group means before
    # the projection, so rounding in them cannot swamp a small dosage SD.
    if design.shape[1] >= A:
        rank = np.linalg.matrix_rank(design)
        within = design.copy()
        for mem in members:
            within[mem] = _center_columns(within[mem])
        if rank - np.linalg.matrix_rank(within) == A:
            if N - rank <= 1:
                raise ValueError("covariates leave fewer than 2 residual degrees of freedom")
            for mem in members:
                G[mem] = _center_columns(G[mem])
            if rank > A:
                _project(G, within)
            return G, True
    resid = _center_columns(G)
    if N - _project(resid, design) <= 1:
        raise ValueError("covariates leave fewer than 2 residual degrees of freedom")
    return resid, False


def pooled_ld_scores(
    genotypes: ArrayLike,
    groups: ArrayLike,
    positions_cm: ArrayLike,
    *,
    covariates: ArrayLike | None = None,
    window_cm: float = 1.0,
    regression: ArrayLike | None = None,
    rho: ArrayLike | None = None,
    h2_ratio: ArrayLike | None = None,
    block_size: int = 256,
) -> FloatArray:
    """The LD score of a pooled multi-ancestry GWAS, given its genotypes (MA11).

    ``L_j = sum_{a,b} f_a f_b rho_ab sqrt(eta_a eta_b) sum_{k in W_j} m^a_jk m^b_jk``
    with ``m^a_jk = (1 / (N_a s_ak)) sum_{i in a} xtilde_ij g_ik``, where
    ``xtilde_j`` is variant j residualized on the GWAS covariates and scaled to
    unit mean square over the pooled sample, and ``s_ak`` is variant k's
    standard deviation in group a. This is the exact conditional expectation
    given genotypes, with effects standardized within each group. It includes
    the structure channel: group mean differences left unadjusted by the
    covariates enter through ``sum_{i in a} xtilde_ij != 0``. With several
    groups and ``covariates=None``, the score therefore depends on which
    allele each variant counts. Including the group indicators among the
    covariates removes this dependence.

    Supply complete or imputed genotypes with samples in rows and one
    nonmissing group label per sample. The entries of ``h2_ratio`` (eta) and
    both axes of ``rho`` follow the sorted order ``np.unique(groups)``.

    No finite-sample correction is applied. Use it in-sample, or with a large
    composition-matched pooled panel. With covariates spanning exactly the
    group indicators it reproduces the inverse-variance meta score on the
    regression scale, ``N L_pool = N_j L_meta`` (MA12), so the two scores
    themselves agree only where the variant is polymorphic in every group.
    Additional covariates generally change the residualized genotypes and
    require matched meta adjustments. A focal variant with no residual
    variation has no normalized test and returns NaN. A causal variant
    fixed within a group contributes zero for that group.
    """

    block_size = _integer_at_least("block_size", block_size, 1)
    G = _as_genotype_matrix(genotypes)
    N, m = G.shape
    reject_masked("groups", groups)
    # Keep a NaN among string labels from becoming the literal string 'nan'.
    g = np.asarray(groups, dtype=object if isinstance(groups, (list, tuple)) else None)
    if g.shape != (N,):
        raise ValueError("groups must have one label per sample")
    try:
        labels, codes = np.unique(g, return_inverse=True)
        # The inverse must assign every sample to a label equal to its own.
        complete = np.array_equal(labels[codes], g)
    except (TypeError, ValueError) as exc:
        raise ValueError("groups must contain comparable, nonmissing labels") from exc
    if not complete or any(x is None or x is np.ma.masked or
                           (isinstance(x, (str, bytes)) and not x.strip()) for x in labels):
        raise ValueError("groups must contain one nonmissing label per sample")
    A = labels.size
    members = [np.flatnonzero(codes == a) for a in range(A)]
    positions, window_cm = _check_positions(positions_cm, m, window_cm)
    idx = _check_regression(regression, m)
    F = _pair_factors(A, rho, h2_ratio)

    # Only the focal tests require projection. All causal columns still
    # enter the group-specific products below.
    focal = G.copy() if idx.size == m else G[:, idx]
    resid, adjusted = _pooled_residuals(focal, members, covariates)
    unit, testable = _unit_columns(resid)
    del resid, focal
    # Unit mean square over the pooled sample, split by group once: gathering
    # a group's rows in the tile loop copied every column for every tile.
    unit *= np.sqrt(N)
    xt = [unit[mem] for mem in members]
    del unit
    f = np.array([mem.size / N for mem in members])
    scaled, means = [], []
    for a, mem in enumerate(members):
        Ga = G[mem]
        # Split the MA11 product into a centred part and a group mean.
        # Multiplying by raw g / SD first can amplify cancellation by 1/SD.
        origin = Ga[0].copy()
        Ga -= origin
        delta = Ga.mean(axis=0)
        Ga -= delta
        sd = np.sqrt(np.einsum("ij,ij->j", Ga, Ga) / mem.size)
        inv = np.divide(1., mem.size * sd, out=np.zeros(m), where=sd > 0)
        Ga *= inv
        scaled.append(Ga)
        if not adjusted:
            total = xt[a].sum(axis=0)
            # Ignore a sum indistinguishable from reduction roundoff for a
            # test vector with squared norm N. Genuine contrasts stay in MA11.
            tol = np.finfo(float).eps * mem.size * np.sqrt(N * mem.size)
            total[np.abs(total) <= tol] = 0.
            means.append(((origin + delta) * inv, total))

    J = idx.size
    out = np.zeros(J)
    lo_all, hi_all = _window_bounds(positions, positions[idx], window_cm)
    for start, stop in _window_tiles(lo_all, hi_all, block_size):
        cols = slice(start, stop)
        lo, hi = int(lo_all[start]), int(hi_all[stop - 1])
        rows = np.arange(lo, hi)
        inwin = ((rows[:, None] >= lo_all[None, start:stop])
                 & (rows[:, None] < hi_all[None, start:stop]))
        Mom = []
        for a in range(A):
            moment = scaled[a][:, lo:hi].T @ xt[a][:, cols]
            if not adjusted:
                mean, total = means[a]
                moment += mean[lo:hi, None] * total[None, cols]
            moment *= inwin
            Mom.append(moment)
        for a in range(A):
            for b in range(A):
                out[start:stop] += (f[a] * f[b] * F[a, b]
                                    * np.einsum("kj,kj->j", Mom[a], Mom[b]))
    out[~testable] = np.nan
    return out
