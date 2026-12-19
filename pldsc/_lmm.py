"""Private dense mixed-model LD-score oracle (milestone M2).

Reference-quality float64 dense implementation of the generalized residual
precision ``P_c`` and the oracle conditional moment derived in
Appendix C of ``report/pldsc-report.pdf``. This is deliberately private (underscore module): it makes
no public estimator claim and is used by the test suite and the ``experiments/``
scripts to validate the theory before any scalable or fitted-component path
exists. Use it on small problems. The precision matrix is ``N x N``, and
the LD-score calculation forms ``X.T @ P @ X`` and its elementwise square,
both ``M x M``.

All operators take the covariance and design as arrays, so the same code serves
the oracle-``V_c`` case (Sections M2-M3) and, by passing a different ``V_true``
to :func:`null_inflation`, the misspecified-``V_c`` diagnostic (Section M4).
"""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from ._common import _as_float_array, reject_masked

Float = NDArray[np.float64]


def residual_precision(V: Float, C: Float) -> Float:
    r"""Generalized residual precision (Eq. M4).

    ``P = V^{-1} - V^{-1} C (C^T V^{-1} C)^+ C^T V^{-1}``.

    Parameters
    ----------
    V
        ``(N, N)`` symmetric positive-definite null covariance.
    C
        ``(N, K)`` fixed-effect design; include the intercept column. A 1-D
        array is treated as a single column. Rank deficiency is determined
        from the whitened, column-equilibrated design.

    Returns
    -------
    numpy.ndarray
        ``(N, N)`` symmetric PSD operator satisfying ``P C = 0`` and
        ``P V P = P``.
    """
    V = _as_float_array("V", V)
    C = _as_float_array("C", C)
    if C.ndim == 1:
        C = C[:, None]
    L = np.linalg.cholesky(V)
    B = np.linalg.solve(L, C)
    norms = np.linalg.norm(B, axis=0)
    positive = norms > 0.0
    rank = 0
    U = np.empty((V.shape[0], 0))
    if np.any(positive):
        Bs = B[:, positive] / norms[positive]
        candidates, singular, _ = np.linalg.svd(Bs, full_matrices=False)
        tol = max(Bs.shape) * np.finfo(np.float64).eps * singular[0]
        rank = int(np.count_nonzero(singular > tol))
        U = candidates[:, :rank]
    Linv = np.linalg.solve(L, np.eye(V.shape[0]))
    P = Linv.T @ Linv
    if rank:
        Q = Linv.T @ U
        P = P - Q @ Q.T
    return 0.5 * (P + P.T)  # symmetrize against round-off


def score_pieces(P: Float, X: Float) -> tuple[Float, Float]:
    """Return ``PX = P @ X`` and the self-weights ``q_j = x_j^T P x_j``."""
    reject_masked("P", P)
    reject_masked("X", X)
    PX = P @ X
    q = np.einsum("ij,ij->j", X, PX)
    return PX, q


_Q_ROUNDOFF = 128.0 * np.finfo(np.float64).eps


def _valid_q(P: Float, X: Float, q: Float) -> NDArray[np.bool_]:
    """Mark tests whose ``q_j`` is not round-off in the input quadratic norm."""
    scale = np.einsum("ij,ij->j", X, X)
    return q > _Q_ROUNDOFF * max(P.shape[0], 1) * np.linalg.norm(P) * scale


def _divide(numerator: Float, q: Float, valid: NDArray[np.bool_]) -> Float:
    out = np.full(q.shape, np.nan, dtype=np.float64)
    np.divide(numerator, q, out=out, where=valid)
    return out


def ld_scores(
    P: Float,
    X: Float,
    window_mask: Float | None = None,
    *,
    PX: Float | None = None,
    q: Float | None = None,
) -> Float:
    r"""PLDSC LD score ``L_j = sum_k q_k {r_jk^{(P)}}^2`` (Eq. M7).

    Equals ``(1 / q_j) sum_k (x_j^T P x_k)^2``. With ``window_mask`` (an
    ``(M, M)`` boolean array) the sum is restricted to ``True`` entries;
    otherwise it is the full sum over all columns of ``X``.
    """
    if PX is None or q is None:
        PX, q = score_pieces(P, X)
    else:
        reject_masked("score inputs", (P, X, PX, q))
    A = X.T @ PX  # a_jk = x_j^T P x_k
    A2 = A * A
    if window_mask is not None:
        reject_masked("window_mask", window_mask)
        A2 = A2 * window_mask
    return _divide(A2.sum(axis=1), q, _valid_q(P, X, q))


def null_inflation(
    P: Float,
    X: Float,
    V_true: Float,
    *,
    PX: Float | None = None,
    q: Float | None = None,
) -> Float:
    r"""Null (``tau^2 = 0``) moment ``E[z_j^2] = x_j^T P V_true P x_j / q_j``.

    Equals 1 exactly when ``V_true`` is the covariance used to build ``P``
    (the oracle case, by the identity ``P V P = P``). Passing a different
    ``V_true`` quantifies the confounding that survives a misspecified or fitted
    ``V_c`` (the intercept-as-diagnostic use-case, Section M4/M9).
    """
    if PX is None or q is None:
        PX, q = score_pieces(P, X)
    else:
        reject_masked("score inputs", (P, X, PX, q))
    reject_masked("V_true", V_true)
    numerator = np.einsum("ij,ij->j", PX, V_true @ PX)
    return _divide(numerator, q, _valid_q(P, X, q))


def oracle_moment(
    P: Float,
    X: Float,
    tau2: float,
    V_true: Float | None = None,
    window_mask: Float | None = None,
) -> Float:
    r"""Homoscedastic conditional moment ``E[z_j^2 | X]`` (Eq. M6/M7).

    ``null_inflation + tau2 * L_j``. With ``V_true=None`` the intercept is the
    oracle value 1; pass ``V_true`` to use a (possibly misspecified) covariance.
    """
    reject_masked("tau2", tau2)
    PX, q = score_pieces(P, X)
    null = (
        np.ones_like(q)
        if V_true is None
        else null_inflation(P, X, V_true, PX=PX, q=q)
    )
    return null + tau2 * ld_scores(P, X, window_mask, PX=PX, q=q)
