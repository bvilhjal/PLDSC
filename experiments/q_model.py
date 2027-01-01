"""Moment model of a pooled statistic and its Cochran's Q, shared by the Q drivers.

A two-stratum fixed-effect meta-analysis reports Z = cE zE + cF zF and
Q = D^2 with D = cF zE - cE zF, where cE^2 + cF^2 = 1 per SNP. With stratum
moments

    E[zE^2] = aE + xE hE,  E[zF^2] = aF + xF hF,  E[zE zF] = aEF + xX g,

the rotation gives

    E[Z^2] = cE^2 aE + cF^2 aF + 2 cE cF aEF + cE^2 xE hE + cF^2 xF hF + 2 cE cF xX g,
    E[Q]   = cF^2 aE + cE^2 aF - 2 cE cF aEF + cF^2 xE hE + cE^2 xF hF - 2 cE cF xX g.

``"three"`` fits the three intercepts aE, aF and aEF through the columns
(cE^2, cF^2, 2 cE cF) and (cF^2, cE^2, -2 cE cF). ``"shared"`` is the form
recorded on 2026-11-20 (one free constant per equation). The two agree when
the weights are proportional across SNPs (fixed sample fractions), because the
intercept parts of E[Z^2] and E[Q] are then constants. Under inverse-variance
weights c can vary with allele frequency, and unequal stratum intercepts can leak
into the slopes of the shared form. On the chr22 example bundle, with
EUR/EAS inverse-variance weights, aE = 1.076 and aF = 0.983, the shared form
biases g by -9.4% in expectation and the three-intercept form is exact
(tests/test_q_heterogeneity.py).

With constant c the three intercept columns span only two dimensions, so
:func:`zq_design` returns the shared form, which then spans the same space.
"""
from __future__ import annotations

import numpy as np

INTERCEPT_FORMS = ("three", "shared")


def fit(groups, starts):
    """Stacked WLS over equations with the same SNP order.

    Require an identified full fit. A singular deletion
    invalidates the jackknife SE but leaves the full estimate intact.
    """
    p = groups[0][0].shape[1]
    A, b = np.zeros((starts.size, p, p)), np.zeros((starts.size, p))
    for X, y, w in groups:
        Xw = X * w[:, None]
        A += np.add.reduceat(np.einsum("ni,nj->nij", Xw, X), starts, axis=0)
        b += np.add.reduceat(Xw * y[:, None], starts, axis=0)
    At, bt = A.sum(0), b.sum(0)
    Ad, bd = At - A, bt - b
    # Gram matrices square the condition number. Screen for cancellation
    # here and check rank on the weighted design.
    gram = np.concatenate((At[None], Ad))
    bound = 2 * len(X) * np.finfo(float).eps * np.trace(At)
    if np.any(np.linalg.eigvalsh(gram)[:, 0] <= bound):
        return _direct_fits(groups, starts)
    return np.linalg.solve(At, bt), np.linalg.solve(Ad, bd[..., None])[..., 0]


def _direct_fits(groups, starts):
    """Check suspect fits on the weighted design without squaring it.

    A QR per block preserves the least-squares objective and singular
    values, so deletions need only stack small triangular factors.
    """
    n = len(groups[0][0])
    factors = []
    for lo, hi in zip(starts, np.r_[starts[1:], n]):
        rows = [np.column_stack((X[lo:hi], y[lo:hi])) * np.sqrt(w[lo:hi, None])
                for X, y, w in groups]
        factors.append(np.linalg.qr(np.vstack(rows), mode="r"))

    def solve(parts):
        if not parts:
            return np.full(groups[0][0].shape[1], np.nan)
        R = np.vstack(parts)
        coef, _, rank, _ = np.linalg.lstsq(R[:, :-1], R[:, -1], rcond=None)
        return coef if rank == coef.size else np.full_like(coef, np.nan)

    full = solve(factors)
    if np.isnan(full).any():
        raise np.linalg.LinAlgError("Z and Q design is rank deficient")
    return full, np.stack([solve(factors[:i] + factors[i + 1:]) for i in range(len(factors))])


def finite_json(value):
    """Represent unavailable estimates as JSON null."""
    if isinstance(value, dict):
        return {key: finite_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite_json(item) for item in value]
    if isinstance(value, (float, np.floating)):
        value = float(value)
        return value if np.isfinite(value) else None
    return value


def correlation(g, hE, hF):
    """Scale a covariance by two positive variances, for points or deletions."""
    hE, hF = np.asarray(hE), np.asarray(hF)
    valid = (hE > 0) & (hF > 0) & np.isfinite(hE) & np.isfinite(hF) & np.isfinite(g)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(valid, g / np.sqrt(hE * hF), np.nan)


def pair_correlation(tau, residual):
    """Within-ancestry covariance divided by positive cohort heritability."""
    h2 = np.asarray(tau) + residual
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(np.isfinite(h2) & (h2 > 0) & np.isfinite(tau), tau / h2, np.nan)


def weights_vary(cE, rtol=1e-10):
    """True when the stratum weight share cE^2 varies across SNPs."""
    c2 = np.asarray(cE, dtype=float) ** 2
    return bool(np.ptp(c2) > rtol * max(1.0, float(np.max(np.abs(c2)))))


def zq_design(cE, cF, xE, xF, xX, intercepts="three"):
    """Design matrices for the stacked Z^2 and Q regressions.

    Returns ``(XZ, XQ, form)``. The last three columns are always the
    slopes (hE, hF, g); the leading columns are intercepts. ``form`` is the
    intercept form actually used: ``"three"`` falls back to ``"shared"``
    when the weights do not vary, since only two intercept combinations are
    then identified.
    """
    if intercepts not in INTERCEPT_FORMS:
        raise ValueError(f"intercepts must be one of {INTERCEPT_FORMS}")
    cE, cF = np.broadcast_arrays(np.asarray(cE, dtype=float), np.asarray(cF, dtype=float))
    n = np.broadcast_shapes(cE.shape, np.shape(xE), np.shape(xF), np.shape(xX))[0]
    cE, cF = np.broadcast_to(cE, (n,)), np.broadcast_to(cF, (n,))
    sZ = (cE ** 2 * xE, cF ** 2 * xF, 2 * cE * cF * xX)
    sQ = (cF ** 2 * xE, cE ** 2 * xF, -2 * cE * cF * xX)
    if intercepts == "three" and weights_vary(cE):
        iZ = (cE ** 2, cF ** 2, 2 * cE * cF)
        iQ = (cF ** 2, cE ** 2, -2 * cE * cF)
        form = "three"
    else:
        one, zero = np.ones(n), np.zeros(n)
        iZ, iQ = (one, zero), (zero, one)
        form = "shared"
    return np.column_stack(iZ + sZ), np.column_stack(iQ + sQ), form


def zq_moments(cE, cF, xE, xF, xX, hE, hF, g, aE=1.0, aF=1.0, aEF=0.0):
    """Exact E[Z^2] and E[Q] under the stratum moment model above."""
    vE, vF, vX = aE + xE * hE, aF + xF * hF, aEF + xX * g
    return (cE ** 2 * vE + cF ** 2 * vF + 2 * cE * cF * vX,
            cF ** 2 * vE + cE ** 2 * vF - 2 * cE * cF * vX)
