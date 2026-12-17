"""Allocation-free delete-a-block IRLS for cross-trait LDSC.

Each replicate refits both marginal regressions and the cross regression with
its own weights. The NumPy implementation in :mod:`pldsc.bivariate` remains the
oracle and handles poorly conditioned systems. No fastmath: changing a small
heritability's sign changes whether the jackknife standard error is defined.
"""

import numpy as np

from ._numba import _jit, _jit_parallel, prange


@_jit
def _solve_sums(sw, swx, swxx, swy, swxy, x0, y0, n):
    """Solve two normal equations, or request the reference solve with NaNs.

    Relative determinant and slope-numerator checks avoid cancellation near
    a constant predictor or zero slope. This is a routing threshold, not a
    singularity definition: the NumPy reference solve decides those cases.
    """
    # Serial sums can lose O(n * eps) relative to their operand scale.
    # Use centered WLS if cancellation could cost half the remaining digits.
    tol = np.sqrt(n * np.finfo(np.float64).eps)
    denom = sw * swxx
    det = denom - swx * swx
    numerator = sw * swxy - swx * swy
    # Guard both the shifted sums and the original scale of the data.
    raw_xy = (swx + sw * x0) * (swy + sw * y0)
    if (not np.isfinite(det) or not np.isfinite(numerator)
            or det <= tol * max(abs(denom), (sw * x0)**2)
            or abs(numerator) <= tol * max(abs(sw * swxy) + abs(swx * swy), abs(raw_xy))):
        return np.nan, np.nan
    slope = numerator / det
    intercept = y0 + swy / sw - slope * (x0 + swx / sw)
    return slope, intercept


@_jit
def _marginal_fit(x, y, ell, lo, hi, n_iter):
    # Shift to a retained observation before summing, so small differences
    # between levels survive even when the response has a large intercept.
    first = hi if lo == 0 else 0
    x0, y0 = x[first], y[first]
    slope = intercept = 0.0
    for it in range(n_iter + 1):
        sw = swx = swxx = swy = swxy = 0.0
        for part in range(2):
            a, e = (0, lo) if part == 0 else (hi, len(x))
            for i in range(a, e):
                pred = 1.0 if it == 0 else max(intercept + slope * x[i], 1.0)
                w = (1.0 / (2.0 * pred * pred)) * (1.0 / ell[i])
                dx, dy = x[i] - x0, y[i] - y0
                sw += w
                swx += w * dx
                swxx += w * dx * dx
                swy += w * dy
                swxy += w * dx * dy
        slope, intercept = _solve_sums(sw, swx, swxx, swy, swxy, x0, y0, len(x) - (hi - lo))
        if not np.isfinite(slope) or not np.isfinite(intercept):
            break
    return slope, intercept


def _jackknife_fits_impl(x1, x2, xc, y1, y2, yc, ell, starts, stops,
                         n_iter, constrained, c):
    """Return (h1, h2, gcov, intercept) per deletion; NaNs request fallback.

    Deletions are independent: each writes only its own row of ``out`` and
    every reduction stays serial within a replicate, so the parallel twin
    below is bit-identical to the serial one at any thread count.
    """
    out = np.full((len(starts), 4), np.nan)
    for b in prange(len(starts)):
        lo, hi = starts[b], stops[b]
        if hi - lo == len(x1):
            continue
        h1, i1 = _marginal_fit(x1, y1, ell, lo, hi, n_iter)
        h2, i2 = _marginal_fit(x2, y2, ell, lo, hi, n_iter)
        if not (np.isfinite(h1) and np.isfinite(i1)
                and np.isfinite(h2) and np.isfinite(i2)):
            continue
        first = hi if lo == 0 else 0
        x0, y0 = xc[first], yc[first]
        slope = 0.0
        intercept = c if constrained else 0.0
        for _ in range(n_iter + 1):
            sw = swx = swxx = swy = swxy = 0.0
            for part in range(2):
                a, e = (0, lo) if part == 0 else (hi, len(xc))
                for i in range(a, e):
                    p1 = max(i1 + h1 * x1[i], 1.0)
                    p2 = max(i2 + h2 * x2[i], 1.0)
                    pc = intercept + slope * xc[i]
                    w = 1.0 / (ell[i] * max(p1 * p2 + pc * pc, 1e-6))
                    if constrained:
                        swxx += w * xc[i] * xc[i]
                        swxy += w * xc[i] * (yc[i] - c)
                    else:
                        dx, dy = xc[i] - x0, yc[i] - y0
                        sw += w
                        swx += w * dx
                        swxx += w * dx * dx
                        swy += w * dy
                        swxy += w * dx * dy
            if constrained:
                if swxx <= 0.0 or not np.isfinite(swxx):
                    slope = np.nan
                else:
                    slope = swxy / swxx
                intercept = c
            else:
                slope, intercept = _solve_sums(sw, swx, swxx, swy, swxy, x0, y0, len(xc) - (hi - lo))
            if not np.isfinite(slope) or not np.isfinite(intercept):
                break
        out[b] = h1, h2, slope, intercept
    return out


# Serial and parallel twins of one source, as in bipred._bivar_kernels: the
# serial compile treats ``prange`` as ``range`` and never enters a parallel
# region, so an ``ncores=1`` caller pays no threading cost.
_jackknife_fits = _jit(_jackknife_fits_impl)
_jackknife_fits_par = _jit_parallel(_jackknife_fits_impl)
