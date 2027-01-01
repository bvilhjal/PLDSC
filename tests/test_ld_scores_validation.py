"""LD-block validation, its NumPy fallback, packed LDpred3 factors and the public docs."""
import importlib
import warnings
from types import SimpleNamespace

import numpy as np
import pytest

from pldsc import LowRankLD, ld_scores


def _dense_cases():
    k = 130
    rng = np.random.default_rng(814)
    f = rng.uniform(-0.15, 0.15, size=(k, k))
    f = (f + f.T) * 0.5
    np.fill_diagonal(f, 1.0)
    q16 = np.triu(rng.integers(-127, 128, size=(k, k)), 1)
    q16 = q16 + q16.T
    np.clip(q16, -127, 127, out=q16)
    np.fill_diagonal(q16, 127)
    q = q16.astype(np.int8)
    validation = "finite, symmetric and bounded"
    cases = [
        ("float-ok", f, None),
        ("float32-ok", f.astype(np.float32), None),
        ("float-tolerance-ok", f.copy(), None),
        ("int8-ok", q, None),
    ]
    near = f.copy()
    near[3, 70] += 5e-6
    cases.append(("float-near-symmetric-ok", near, None))
    directional = f.copy()
    directional[3, 70] = 0.5
    directional[70, 3] = 0.5 + 3.00003e-5
    cases.append(("float-directional-tolerance", directional, validation))
    for label, index, value, message in (
            ("float-asymmetric", (3, 70), 0.5, validation),
            ("float-nan-upper", (3, 70), np.nan, validation),
            ("float-nan-lower", (70, 3), np.nan, validation),
            ("float-inf-lower", (70, 3), np.inf, validation),
            ("float-out-of-bounds-upper", (3, 70), 1.1, validation),
            ("float-out-of-bounds-lower", (70, 3), -1.1, validation),
            ("float-diagonal", (5, 5), 0.9, "unit diagonal")):
        block = f.copy()
        block[index] = value
        cases.append((label, block, message))
    for label, index, value in (
            ("int8-asymmetric-upper", (3, 70), None),
            ("int8-reserved-upper", (3, 70), -128),
            ("int8-reserved-lower", (70, 3), -128)):
        block = q.copy()
        if value is None:
            original = int(block[index])
            counterpart = int(block[index[::-1]])
            for delta in (1, -1, 2, -2):
                candidate = original + delta
                if -127 <= candidate <= 127 and candidate != counterpart:
                    block[index] = candidate
                    break
        else:
            block[index] = value
            block[index[::-1]] = value
        cases.append((label, block, validation))
    big = np.zeros((2 * k, 2 * k))
    big[::2, ::2] = f
    cases.append(("float-noncontiguous-ok", big[::2, ::2], None))
    return cases


def _outcome(monkeypatch, module, block, use_numba):
    monkeypatch.setattr(module, "HAVE_NUMBA", use_numba)
    try:
        return "ok", ld_scores(block)
    except ValueError as error:
        return "error", str(error)


def test_tiled_validator_matches_numpy_fallback(monkeypatch):
    module = importlib.import_module("pldsc.ld_scores")
    assert hasattr(module, "_dense_block_valid")
    for label, block, expected in _dense_cases():
        with monkeypatch.context() as patch:
            jit = _outcome(patch, module, block, True)
        with monkeypatch.context() as patch:
            numpy = _outcome(patch, module, block, False)
        assert jit[0] == numpy[0], label
        if jit[0] == "error":
            assert jit[1] == numpy[1], label
            if expected is not None:
                assert expected in jit[1], (label, jit)
        else:
            assert expected is None, (label, expected)
            np.testing.assert_array_equal(jit[1], numpy[1])


def test_fortran_blocks_take_the_compiled_check_with_the_same_outcome(monkeypatch):
    module = importlib.import_module("pldsc.ld_scores")
    for label, block, _ in _dense_cases():
        for compiled in (True, False):
            expected = _outcome(monkeypatch, module, np.ascontiguousarray(block), compiled)
            with monkeypatch.context() as patch:
                if compiled:  # calling either fallback would raise TypeError
                    patch.setattr(module, "_float_valid_numpy", None)
                    patch.setattr(module, "_int8_valid_numpy", None)
                got = _outcome(patch, module, np.asfortranarray(block), compiled)
            assert got[0] == expected[0], label
            if got[0] == "error":
                assert got[1] == expected[1], label
            else:
                np.testing.assert_allclose(got[1], expected[1], rtol=1e-14, err_msg=label)


def test_ld_scores_docstring_documents_bare_dense_matrix():
    assert "bare dense matrix" in ld_scores.__doc__


def test_lowrank_m_property_is_public():
    assert LowRankLD(np.zeros((3, 2))).m == 3


def test_int8_lowrank_direct_path_applies_the_scale():
    module = importlib.import_module("pldsc.ld_scores")
    Q = np.random.default_rng(4).integers(-60, 60, (8, 5)).astype(np.int8)
    assert 8 * (2 * Q.size + Q.shape[1] ** 2) <= module._LD_SCORE_WORK_BYTES
    U = Q.astype(float)
    scale = .9 / np.sqrt((U ** 2).sum(axis=1).max())
    R = scale ** 2 * U @ U.T
    np.fill_diagonal(R, 1.)
    np.testing.assert_allclose(ld_scores([(LowRankLD(Q, scale), np.arange(8))]), (R ** 2).sum(axis=1))


def test_block_scores_return_to_unsorted_indices():
    rng = np.random.default_rng(4)
    R = np.zeros((8, 8))
    blocks = []
    for index in ([5, 0, 7, 2, 3], [6, 1, 4]):
        block = np.corrcoef(rng.standard_normal((len(index), 12)))
        R[np.ix_(index, index)] = block
        blocks.append((block, index))
    np.testing.assert_allclose(ld_scores(blocks), (R ** 2).sum(axis=1))


def test_float32_symmetry_tolerance_is_layout_independent(monkeypatch):
    module = importlib.import_module("pldsc.ld_scores")
    block = np.array([[1., .5288590788841248], [.5288896560668945, 1.]], np.float32)
    for B in (block, block.T):
        for compiled in (False, True):
            assert _outcome(monkeypatch, module, B, compiled)[0] == "error"


class _Staircase:
    """Stand-in for LDpred3's LR8S factor: int8 rows, each with a float32 scale, decoded when read."""
    dtype, ndim = np.dtype(np.float32), 2  # deliberately without itemsize

    def __init__(self, codes, scale):
        self.codes, self.scale, self.shape = codes, scale, codes.shape
        self.array_calls = self.most_rows = 0

    def __getitem__(self, key):
        rows, cols = key if isinstance(key, tuple) else (key, slice(None))
        out = self.codes[rows, cols] * self.scale[rows, None]
        self.most_rows = max(self.most_rows, len(out))
        return out

    def __array__(self, dtype=None, copy=None):
        self.array_calls += 1
        return np.asarray(self[:], dtype=dtype)


def _lr8s(U, kind="LR8S"):
    return SimpleNamespace(U=U, scale=1.0, is_int8=False, kind=kind)


def _dyadic_factor(m, rank):
    """Codes below 8 and power-of-two scales: every sum in the scores is exact in float64."""
    rng = np.random.default_rng(m + rank)
    codes = rng.integers(-7, 8, (m, rank)).astype(np.int8)
    return codes, np.float32(2.) ** -rng.integers(8, 10, m).astype(np.float32)


def _dense_scores(codes, scale):
    U = codes * np.asarray(scale, dtype=float)[..., None]
    R = U @ U.T
    np.fill_diagonal(R, 1.)
    return (R ** 2).sum(axis=1)


def test_packed_factor_is_decoded_by_tiles(monkeypatch):
    # 1,030 rows and 517 columns end in partial tiles on both axes.
    module = importlib.import_module("pldsc.ld_scores")
    monkeypatch.setattr(module, "_LD_SCORE_WORK_BYTES", 1)
    codes, scale = _dyadic_factor(1030, 517)
    U = _Staircase(codes, scale)
    np.testing.assert_array_equal(ld_scores([(_lr8s(U), np.arange(1030))]), _dense_scores(codes, scale))
    assert U.array_calls == 0 and U.most_rows <= 512


@pytest.mark.parametrize("value", [np.inf, np.nan])
def test_packed_factor_is_checked_to_its_last_row(value):
    codes, scale = _dyadic_factor(1030, 20)
    scale[-1] = value
    with np.errstate(invalid="ignore"), pytest.raises(ValueError, match="invalid low-rank factor values"):
        ld_scores([(_lr8s(_Staircase(codes, scale)), np.arange(1030))])


def test_packed_factor_row_norms_are_checked():
    codes, scale = _dyadic_factor(1030, 20)
    codes[-1], scale[-1] = 1, 1.
    with pytest.raises(ValueError, match="row norm above one"):
        ld_scores([(_lr8s(_Staircase(codes, scale)), np.arange(1030))])


def test_int8_factor_labelled_lr8s_keeps_the_int8_check():
    U = np.zeros((4, 2), dtype=np.int8)
    U[3, 1] = -128
    with pytest.raises(ValueError, match="invalid low-rank factor values"):
        ld_scores([(_lr8s(U), np.arange(4))])


def test_factor_that_only_converts_to_an_array_is_converted():
    class ArrayOnly:
        dtype, shape = np.dtype(np.float32), (8, 5)

        def __array__(self, dtype=None, copy=None):
            return (codes * scale[:, None]).astype(dtype or self.dtype)

    codes, scale = _dyadic_factor(8, 5)
    np.testing.assert_array_equal(ld_scores([(_lr8s(ArrayOnly()), np.arange(8))]), _dense_scores(codes, scale))


@pytest.mark.parametrize("work_bytes", [1, 32 << 20])
def test_ldpred3_quantized_factors_match_the_dense_scores(monkeypatch, work_bytes):
    representation = pytest.importorskip("ldpred3.ld_repr")
    if not hasattr(representation, "Staircase"):
        pytest.skip("this LDpred3 has no LR8S blocks")
    module = importlib.import_module("pldsc.ld_scores")
    monkeypatch.setattr(module, "_LD_SCORE_WORK_BYTES", work_bytes)
    codes, scale = _dyadic_factor(600, 517)
    index = np.arange(600)
    lr8 = representation.LowRankLD(codes, 600, scale=2. ** -9)
    # The first 400 rows store columns 0 to 299, the others 200 to 516.
    stairs = np.zeros_like(codes)
    stairs[:400, :300], stairs[400:, 200:] = codes[:400, :300], codes[400:, 200:]
    packed = representation.Staircase.from_steps(
        np.r_[stairs[:400, :300].ravel(), stairs[400:, 200:].ravel()], [[400, 0, 300], [200, 200, 317]], scale, 517)
    lr8s = representation.LowRankLD(packed, 600)
    assert (lr8.kind, lr8s.kind) == ("LR8", "LR8S")
    np.testing.assert_array_equal(ld_scores([(lr8, index)]), _dense_scores(codes, np.full(600, 2. ** -9)))
    np.testing.assert_array_equal(ld_scores([(lr8s, index)]), _dense_scores(stairs, scale))


def _stamped(construction, **attributes):
    return SimpleNamespace(U=np.full((4, 2), 10, np.int8), scale=.05, is_int8=True,
                           construction=construction, **attributes)


@pytest.mark.parametrize("construction, attributes, expected", [
    ("ppca-v1", {"kind": "LR8"}, 1), ("ppca-v1", {}, 1), ("ppca-v2", {"kind": "LR8"}, 0),
    ("ppca-v3", {"kind": "LR8"}, 0), ("unknown", {"kind": "LR8"}, 0), ("ppca-v1", {"kind": "LR32"}, 0)])
def test_old_lr8_rounding_warns_once_per_call(construction, attributes, expected):
    blocks = [(_stamped(construction, **attributes), np.arange(4)),
              (_stamped(construction, **attributes), np.arange(4, 8))]
    for given in (blocks, iter(blocks)):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            scores = ld_scores(given)
        np.testing.assert_allclose(scores, 1 + 3 * .5 ** 2)
        assert [w.category for w in caught] == [UserWarning] * expected
        assert all("0.11.40" in str(w.message) and w.filename == __file__ for w in caught)


def test_dense_matrix_has_no_construction_to_warn_about():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        np.testing.assert_array_equal(ld_scores(np.eye(3)), np.ones(3))
