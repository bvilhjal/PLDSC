"""Bounded-memory LD scores, adapted from LDpred3 (commit 2f5d108)."""
from __future__ import annotations
import warnings
from dataclasses import dataclass
import numpy as np
from ._common import reject_masked
from ._numba import HAVE_NUMBA, _jit

_LD_SCORE_WORK_BYTES = 32 << 20
_Q8 = 127.0
# An int8 Gram entry sums products of magnitude at most 128**2 over the rows of
# a tile; every partial sum is an exact float32 integer for this many rows.
_F32_EXACT_ROWS = (1 << 24) // (128 * 128)

@_jit
def _int8_sumsq(a, out):
    for i in range(a.shape[0]):
        total = 0
        for j in range(a.shape[1]):
            x = int(a[i, j])
            total += x * x
        out[i] = total


@_jit
def _int8_valid_tiled(a):
    n = a.shape[0]
    b = 64
    for i0 in range(0, n, b):
        i1 = min(i0 + b, n)
        m1 = i1 - i0
        for j0 in range(i0, n, b):
            j1 = min(j0 + b, n)
            m2 = j1 - j0
            for r in range(m1):
                for c in range(m2):
                    x = a[i0 + r, j0 + c]
                    if x < -127 or x != a[j0 + c, i0 + r]:
                        return False
    return True


@_jit
def _float_valid_tiled(a):
    n = a.shape[0]
    b = 64
    lim = 1.0 + 2e-5
    atol = 2e-5
    for i0 in range(0, n, b):
        i1 = min(i0 + b, n)
        m1 = i1 - i0
        for j0 in range(i0, n, b):
            j1 = min(j0 + b, n)
            m2 = j1 - j0
            for r in range(m1):
                for c in range(m2):
                    x = np.float64(a[i0 + r, j0 + c])
                    y = np.float64(a[j0 + c, i0 + r])
                    if not (-lim <= x <= lim) or not (-lim <= y <= lim):
                        return False
                    if abs(x - y) > atol + atol * min(abs(x), abs(y)):
                        return False
    return True


def _int8_valid_numpy(a):
    k = a.shape[0]
    row_count = max(1, min(512, (8 << 20) // (8 * k)))
    for start in range(0, k, row_count):
        rows = a[start:start + row_count]
        transpose = a[:, start:start + row_count].T
        if rows.min() < -_Q8 or not np.array_equal(rows, transpose):
            return False
    return True


def _float_valid_numpy(a):
    k = a.shape[0]
    row_count = max(1, min(512, (8 << 20) // (8 * k)))
    for start in range(0, k, row_count):
        # Match the compiled tolerance even for float32 boundary cases.
        rows = np.asarray(a[start:start + row_count], dtype=np.float64)
        transpose = np.asarray(a[:, start:start + row_count].T, dtype=np.float64)
        if not (np.all(np.isfinite(rows))
                and np.max(np.abs(rows)) <= 1.0 + 2e-5
                and np.allclose(rows, transpose, atol=2e-5, rtol=2e-5)):
            return False
    return True


def _dense_block_valid(a):
    if a.flags.f_contiguous:
        a = a.T  # the checks are symmetric, and these rows are contiguous
    if a.dtype == np.int8:
        if HAVE_NUMBA and a.flags.c_contiguous:
            return bool(_int8_valid_tiled(a))
        return _int8_valid_numpy(a)
    if a.dtype in (np.float32, np.float64) and HAVE_NUMBA and a.flags.c_contiguous:
        return bool(_float_valid_tiled(a))
    return _float_valid_numpy(a)


def _row_sumsq(a):
    a = np.asarray(a)
    if HAVE_NUMBA and a.dtype == np.int8 and a.flags.c_contiguous:
        out = np.empty(a.shape[0], dtype=float)
        _int8_sumsq(a, out)
        return out
    return np.einsum("ij,ij->i", a, a, dtype=np.float64)


@dataclass
class LowRankLD:
    """Factor for R = scale² U U.T + diagonal, whose diagonal is one.

    Float U uses scale 1; int8 U uses a positive quantization scale. This
    representation preserves full within-block LD without materializing R.
    Rows must have scaled squared norm at most one.
    """
    U: np.ndarray
    scale: float = 1.0

    def __post_init__(self):
        reject_masked("U", self.U)
        reject_masked("scale", self.scale)
        self.U = np.asarray(self.U)

    @property
    def m(self):
        """Number of rows (variants) in the factor."""
        return self.U.shape[0]

    @property
    def is_int8(self):
        """True when the factor is stored as int8."""
        return np.asarray(self.U).dtype == np.int8

def _decodes_float32_slices(R):
    """Whether R.U, like LDpred3's LR8S factor, is packed and decodes the slices asked for."""
    U = R.U
    return (not isinstance(U, np.ndarray) and not R.is_int8
            and getattr(U, "ndim", None) == 2 and getattr(U, "dtype", None) == np.float32
            and hasattr(U, "shape") and hasattr(U, "__getitem__"))


def _lowrank_ld_scores(R, diag):
    """Float64 contractions, tiled when widening the whole factor is costly.

    On the tiled path an int8 factor's unscaled Gram tiles are formed in
    float32, which is exact for the tile height used; accumulation, scaling
    and the score pass stay float64. ``diag`` holds the scaled squared row norms.
    """
    m, rank = R.U.shape
    scale = float(R.scale) if R.is_int8 else 1.0
    if 8 * (2 * m * rank + rank * rank) <= _LD_SCORE_WORK_BYTES:
        U = np.asarray(R.U, dtype=np.float64)
        if R.is_int8:
            U *= scale
        gram = U.T @ U
        score = np.einsum("ij,ij->i", U @ gram, U)
        diag = np.einsum("ij,ij->i", U, U)
        score += 1.0 - diag ** 2
        return score

    # A score contracts U_j with every Gram tile. Off-diagonal rank tiles
    # contribute twice; the diagonal correction restores the exact self term.
    # 512-row/rank windows bound scratch independently of both block axes.
    # int8 Gram tiles are formed in float32, exactly equal to float64 ones.
    tile_dtype, rows = (np.float32, min(512, _F32_EXACT_ROWS)) if R.U.dtype == np.int8 else (float, 512)
    score = np.zeros(m)
    for a in range(0, rank, 512):
        for b in range(a, rank, 512):
            gram = np.zeros((min(512, rank-a), min(512, rank-b)))
            for start in range(0, m, rows):
                left = np.asarray(R.U[start:start+rows, a:a+512], dtype=tile_dtype)
                right = (left if a == b else np.asarray(
                    R.U[start:start+rows, b:b+512], dtype=tile_dtype))
                gram += left.T @ right
            gram *= scale**2
            for start in range(0, m, 512):
                left = np.asarray(R.U[start:start+512, a:a+512], dtype=float)
                right = (left if a == b else np.asarray(
                    R.U[start:start+512, b:b+512], dtype=float))
                term = np.einsum("ij,ij->i", left @ gram, right)
                score[start:start+512] += term * (scale**2 if a == b else 2 * scale**2)
    score += 1.0 - diag**2
    return score



def ld_scores(blocks, *, n_ref=None):
    """LD scores from a dense LD matrix or indexed, disjoint LD blocks.

    Blocks are ``(matrix_or_LowRankLD, indices)`` pairs covering 0..M-1;
    a bare dense matrix may be passed instead of a one-block list.
    Dense int8 blocks represent correlations scaled by 127; floating matrices
    contain correlations directly. A LowRankLD or LDpred3 LowRankLD factor is
    contracted without forming its dense matrix, and LDpred3's packed LR8S rows
    are decoded a tile at a time. Scores omit between-block LD. LR8 blocks that
    LDpred3 built before 0.11.40 (``construction="ppca-v1"``) give a UserWarning.
    ``n_ref`` optionally applies the conventional finite-reference correction.
    Calculate scores on the full variant map before subsetting regression rows.
    """
    if n_ref is not None:
        if isinstance(n_ref, (bool, np.bool_)) or not isinstance(n_ref, (int, np.integer)) or n_ref <= 2:
            raise ValueError("n_ref must be an integer > 2")
    if isinstance(blocks, np.ndarray):
        if blocks.ndim != 2:
            raise ValueError("LD matrix must be two-dimensional")
        blocks = [(blocks, np.arange(blocks.shape[0]))]
    else:
        blocks = list(blocks)
    if any(not isinstance(b, (list, tuple)) or len(b) != 2 for b in blocks):
        raise ValueError("blocks must contain (LD, index) pairs")
    for _, idx in blocks:
        reject_masked("block indices", idx)
    m = sum(np.asarray(idx).size for _, idx in blocks)
    if not m:
        raise ValueError("at least one variant is required")
    result = np.empty(m)
    seen = np.zeros(m, dtype=bool)
    warned_legacy = False
    for R, index in blocks:
        idx = np.asarray(index)
        if idx.ndim != 1 or idx.dtype.kind not in "iu" or not idx.size:
            raise ValueError("block indices must be nonempty integer vectors")
        if np.any(idx < 0) or np.any(idx >= m) or np.unique(idx).size != idx.size or np.any(seen[idx]):
            raise ValueError("block indices must tile 0..M-1 without duplicates")
        seen[idx] = True
        k = len(idx)
        if hasattr(R, "U") and hasattr(R, "scale") and hasattr(R, "is_int8"):
            reject_masked("U", R.U)
            reject_masked("scale", R.scale)
            packed = _decodes_float32_slices(R)
            U = R.U if packed else np.asarray(R.U)
            scale = float(R.scale)
            if U.ndim != 2 or U.shape[0] != k or not 1 <= U.shape[1] <= k:
                raise ValueError("low-rank factor has invalid shape")
            if U.dtype != np.int8 and not np.issubdtype(U.dtype, np.floating):
                raise ValueError("low-rank factor must be floating point or int8")
            if not np.isfinite(scale) or scale <= 0 or (U.dtype != np.int8 and scale != 1.0):
                raise ValueError("invalid low-rank factor scale")
            if U.dtype == np.int8:
                if U.min() == -128:
                    raise ValueError("invalid low-rank factor values")
            else:
                rows = max(1, min(512, (8 << 20) // (U.shape[1] * np.dtype(U.dtype).itemsize)))
                diag = np.empty(k)
                for start in range(0, k, rows):
                    part = np.asarray(U[start:start + rows])
                    if not np.all(np.isfinite(part)):
                        raise ValueError("invalid low-rank factor values")
                    if packed:
                        diag[start:start + rows] = _row_sumsq(part)
            if not packed:
                # Whole: NumPy's summation order depends on the shape of a Fortran array.
                diag = _row_sumsq(U) * scale**2
            if np.max(diag) > 1.0 + 2e-5:
                raise ValueError("low-rank factor has a row norm above one")
            if not warned_legacy and getattr(R, "construction", None) == "ppca-v1":
                kind = getattr(R, "kind", None)
                if kind == "LR8" or (kind is None and R.is_int8):
                    warnings.warn("LR8 blocks stamped 'ppca-v1' were built before LDpred3 0.11.40, whose rounding "
                                  "understated LD for some variants, so their LD scores can be too low. "
                                  "Only a rebuild from the source LD corrects them.", UserWarning, stacklevel=2)
                    warned_legacy = True
            score = _lowrank_ld_scores(R, diag)
        else:
            reject_masked("LD block", R)
            arr = np.asarray(R)
            if arr.shape != (k, k) or (arr.dtype != np.int8 and not np.issubdtype(arr.dtype, np.floating)):
                raise ValueError("dense LD block must be a square float or int8 matrix")
            quantized = arr.dtype == np.int8
            scale = 1.0 / _Q8 if quantized else 1.0
            if not _dense_block_valid(arr):
                raise ValueError("dense LD block must be finite, symmetric and bounded")
            if not np.allclose(np.diag(arr) * scale, 1.0, atol=2e-5, rtol=2e-5):
                raise ValueError("dense LD block must have unit diagonal")
            score = _row_sumsq(arr) * scale**2
        if n_ref is not None:
            score = score - (k - score) / (n_ref - 2.0)
        result[idx] = score
    return result
