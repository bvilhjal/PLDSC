"""Dense LD-block validation, its NumPy fallback and the public docs."""
import importlib

import numpy as np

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
