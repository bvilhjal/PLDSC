"""Numerical and input boundaries shared by the windowed LD scores."""

import numpy as np
import pytest

from pldsc import LowRankLD, genome, ld_scores
from pldsc import (cross_ancestry_ld_scores, local_ld_scores, meta_ld_scores,
                   load_ld_reference, meta_weights, pooled_ld_scores,
                   residualize_genotypes, single_reference_bias)
from pldsc.multiancestry import _unit_columns


@pytest.mark.parametrize("both", [False, True])
def test_near_fixed_dosage_matches_ivw_in_both_codings(both):
    n = 500
    groups = np.repeat([0, 1], n)
    G = np.full((2 * n, 1), 2, dtype=np.float32)
    G[0] = np.nextafter(np.float32(2), np.float32(0))
    if both:
        G[n] = G[0]
    for X in (G, 2 - G):
        s = cross_ancestry_ld_scores([X[:n], X[n:]], [0], finite_sample_correction=False)
        omega, nj = meta_weights([n, n], s.available, variances=s.variances, scheme="ivw")
        expected = nj * meta_ld_scores(s, omega) / len(X)
        np.testing.assert_allclose(expected, 1 if both else .5, rtol=1e-12)
        for C in (groups, 10000 + groups, 1e-17 * groups, np.column_stack((groups, 1 - groups))):
            got = pooled_ld_scores(X, groups, [0], covariates=C)
            np.testing.assert_allclose(got, expected, rtol=1e-12)


def test_group_span_with_extra_covariate_and_partial_adjustment():
    g = np.repeat([0, 1], 10)
    x = np.arange(len(g)) % 5
    # Neither covariate alone is a group indicator. Their difference is.
    C = np.column_stack((x, x + g))
    G = np.full((len(g), 1), 2.)
    G[0] -= 1e-7
    a = pooled_ld_scores(G, g, [0], covariates=C)
    b = pooled_ld_scores(2 - G, g, [0], covariates=C)
    np.testing.assert_allclose(a, b, rtol=1e-12)

    # With partial adjustment MA11 still uses the raw causal dosage.
    X = (x + g).astype(float)[:, None]
    t = residualize_genotypes(X, x).ravel()
    t /= np.linalg.norm(t)
    raw = X[:, 0] / X[:10, 0].std()
    expected = (t @ raw) ** 2 / len(g)
    np.testing.assert_allclose(pooled_ld_scores(X, g, [0], covariates=x), expected)


@pytest.mark.parametrize("method", ["local", "cross", "pooled", "residualize"])
def test_masked_calls_are_rejected_before_conversion(method):
    X = np.ma.array(np.arange(12).reshape(6, 2) % 3, mask=False)
    score = {"local": lambda: local_ld_scores(X, [0, 1]),
             "cross": lambda: cross_ancestry_ld_scores([X], [0, 1]),
             "pooled": lambda: pooled_ld_scores(X, [0] * 6, [0, 1]),
             "residualize": lambda: residualize_genotypes(X)}[method]
    score()  # An inactive mask is complete data.
    X.mask[0, 0] = True
    with pytest.raises(ValueError, match="masked"):
        score()


@pytest.mark.parametrize("groups", [[0, 0, np.nan, 1, 1, 1], [0, 0, None, 1, 1, 1],
                                    ["A", "A", np.nan, "B", "B", "B"],
                                    ["A", "A", "", "B", "B", "B"],
                                    np.ma.array([0, 0, 0, 1, 1, 1], mask=[0, 0, 1, 0, 0, 0])])
def test_groups_must_partition_the_sample(groups):
    with pytest.raises(ValueError, match="groups"):
        pooled_ld_scores(np.arange(6)[:, None], groups, [0])


def test_group_factors_follow_sorted_labels():
    X = np.random.default_rng(42).normal(size=(30, 5))
    g = np.arange(len(X)) % 3
    rho = np.array([[1., .1, .2], [.1, 1., .4], [.2, .4, 1.]])
    eta = np.array([1., .7, .3])
    names = np.array(["EUR", "AFR", "EAS"])
    order = names.argsort()
    expected = pooled_ld_scores(X, g, np.arange(5), rho=rho, h2_ratio=eta)
    got = pooled_ld_scores(X, names[g], np.arange(5), rho=rho[np.ix_(order, order)],
                           h2_ratio=eta[order])
    np.testing.assert_allclose(got, expected, rtol=1e-13)


def test_rho_allows_rounding_on_the_unit_diagonal():
    S = np.array([[3., 1., -2.], [1., 6., 2.], [-2., 2., 7.]])
    sd = np.sqrt(np.diag(S))
    rho = S / np.outer(sd, sd)
    assert np.diag(rho).max() > 1
    ones = np.ones((3, 3, 1))
    np.testing.assert_allclose(meta_ld_scores(ones, ones, rho=rho), rho.sum())
    X = np.random.default_rng(42).normal(size=(30, 2))
    assert np.all(np.isfinite(pooled_ld_scores(X, np.arange(30) % 3, [0, 1], rho=rho)))


@pytest.mark.parametrize("rho, message", [
    ([[1, 1 + 1e-6], [1 + 1e-6, 1]], "semidefinite"), ([[1, -2], [-2, 1]], "semidefinite"),
    ([[1 + 1e-3, 0], [0, 1]], "unit diagonal"), ([[1, .5], [.4, 1]], "symmetric")])
def test_rho_must_be_a_correlation_matrix(rho, message):
    ones = np.ones((2, 2, 1))
    with pytest.raises(ValueError, match=message):
        meta_ld_scores(ones, ones, rho=rho)
    with pytest.raises(ValueError, match=message):
        pooled_ld_scores(np.arange(6)[:, None], np.arange(6) % 2, [0], rho=rho)


@pytest.mark.parametrize("switches", [{"include_long_range_ld": "False"}, {"include_long_range_ld": np.nan},
                                      {"include_long_range_ld": True, "include_apoe": 0}])
def test_ld_reference_switches_are_booleans(switches):
    with pytest.raises(ValueError, match="must be a Boolean"):
        load_ld_reference(**switches)


@pytest.mark.parametrize("value", ["False", 1, None])
def test_cross_score_correction_switch_is_boolean(value):
    X = np.random.default_rng(3).integers(0, 3, (10, 2)).astype(float)
    with pytest.raises(ValueError, match="finite_sample_correction must be a Boolean"):
        cross_ancestry_ld_scores([X], [0, 1], finite_sample_correction=value)


def test_unreported_sites_cannot_identify_a_slope():
    _, n = meta_weights([100], [[True, True, False]])
    for ref in ([1, 2, 0], [1, 1, 0]):
        with pytest.raises(ValueError, match="sample_sizes"):
            single_reference_bias([4, 5, 0], ref, sample_sizes=n)
    fit = single_reference_bias([4, 5, 0], [1, 2, 0], sample_sizes=n, weights=n > 0)
    assert fit.kappa == pytest.approx(1)
    with pytest.raises(ValueError, match="no weighted variance"):
        single_reference_bias([4, 5, 0], [1, 1, 0], sample_sizes=n, weights=n > 0)


def test_ivw_needs_information_only_at_reported_sites():
    with pytest.raises(ValueError, match="information"):
        meta_weights([40, 20], [[True], [False]], variances=[[0], [1]], scheme="ivw")
    omega, n = meta_weights([40, 20], [[False], [False]], variances=[[0], [0]], scheme="ivw")
    np.testing.assert_array_equal(n, [0])
    np.testing.assert_array_equal(omega, 0)


@pytest.mark.parametrize("window", [0., 1.])
def test_window_uses_inclusive_pair_distance_in_both_directions(window):
    pos = np.array([.1, .1, 1.1, np.nextafter(1.1, np.inf)])
    X = np.tile(np.arange(9)[:, None] % 3, (1, len(pos)))
    expected = (np.abs(pos[:, None] - pos) <= window).sum(axis=1)
    np.testing.assert_allclose(local_ld_scores(X, pos, window_cm=window), expected)
    idx = np.array([0, 2, 3])
    cross = cross_ancestry_ld_scores([X], pos, regression=idx, window_cm=window)
    pooled = pooled_ld_scores(X, np.zeros(len(X)), pos, regression=idx, window_cm=window)
    np.testing.assert_allclose(cross.scores[0, 0], expected[idx])
    np.testing.assert_allclose(pooled, expected[idx])


def test_descending_unsigned_regression_is_rejected():
    X = np.arange(12).reshape(6, 2)
    idx = np.array([1, 0], dtype=np.uint32)
    with pytest.raises(ValueError, match="strictly increasing"):
        cross_ancestry_ld_scores([X], [0, 1], regression=idx)
    with pytest.raises(ValueError, match="strictly increasing"):
        pooled_ld_scores(X, np.zeros(6), [0, 1], regression=idx)


def test_normalization_reuses_only_private_residuals():
    X = np.random.default_rng(42).normal(size=(30, 5))
    X[:, 1] = 2.
    X.flags.writeable = False
    resid = residualize_genotypes(X)
    idx = np.array([0, 1, 3])
    expected = (resid[:, idx] ** 2).sum(axis=0) / len(X)
    expected[1] = 0.
    unit, _ = _unit_columns(resid)
    assert np.shares_memory(unit, resid)
    np.testing.assert_array_equal(unit[:, 1], 0.)
    s = cross_ancestry_ld_scores([X], np.arange(5), regression=idx)
    np.testing.assert_array_equal(s.variances[0], expected)
    pooled_ld_scores(X, np.arange(len(X)) % 2, np.arange(5))


def test_pooled_tiles_match_one_tile():
    rng = np.random.default_rng(0)
    X = rng.integers(0, 3, size=(40, 20))
    pos = np.cumsum(rng.uniform(.05, .5, X.shape[1]))
    groups = np.repeat([0, 1], 20)
    idx = np.arange(1, 19, 2)
    expected = pooled_ld_scores(X, groups, pos, window_cm=.25, regression=idx)
    got = pooled_ld_scores(X, groups, pos, window_cm=.25, regression=idx, block_size=2)
    np.testing.assert_allclose(got, expected, rtol=1e-13, atol=1e-13)


def test_covariate_origin_and_units_preserve_projection():
    from pldsc import effective_pair_df
    batch = np.repeat(np.arange(7), 12)
    G = np.random.default_rng(216).binomial(2, .2 + .09 * batch[:, None], size=(84, 5))
    pos = np.zeros(5)
    groups = np.arange(84) % 4
    q, _ = np.linalg.qr(np.column_stack((np.ones(84), batch)))
    R = G - q @ (q.T @ G)
    r2 = np.corrcoef(R.T) ** 2
    expected = (r2 - (1 - r2) / 81).sum(0)
    pooled = pooled_ld_scores(G, groups, pos, covariates=batch)
    for c in (20261201 + batch, 1.e-14 * batch):
        assert effective_pair_df(np.eye(84), c) == pytest.approx(81)
        np.testing.assert_allclose(local_ld_scores(G, pos, covariates=c), expected)
        s = cross_ancestry_ld_scores([G], pos, covariates=[c])
        np.testing.assert_allclose(s.scores[0, 0], expected)
        np.testing.assert_allclose(pooled_ld_scores(G, groups, pos, covariates=c), pooled)


def test_pooled_partial_adjustment_has_no_phantom_group_means():
    n = 500
    groups = np.repeat(np.arange(3), n)
    X = np.full((3 * n, 1), 2., np.float32)
    X[::n] = np.nextafter(np.float32(2), np.float32(0))
    rho = np.eye(3) * .35 + .65
    eta = np.array([1., 1.4, .6])
    # Identical distributions give zero residual mean in every group.
    expected = np.sqrt(eta) @ rho @ np.sqrt(eta) / 9
    for C in (None, groups == 0):
        for G in (X, 2 - X):
            got = pooled_ld_scores(G, groups, [0], covariates=C, rho=rho, h2_ratio=eta)
            np.testing.assert_allclose(got, expected, rtol=1e-12)


def test_pooled_support_uses_within_group_variation():
    g = np.repeat([0, 1], 500)
    X = np.column_stack((np.full(len(g), 2.), g))
    X[0, 0] -= 1.e-11
    for G in (X, 2 - X):
        s = cross_ancestry_ld_scores(np.split(G, 2), [0, 1], finite_sample_correction=False)
        np.testing.assert_array_equal(s.available, [[True, False], [False, False]])
        pooled = pooled_ld_scores(G, g, [0, 1], covariates=g)
        assert pooled[0] == pytest.approx(.5)
        assert np.isnan(pooled[1])  # zero focal information, no normalized test


@pytest.mark.parametrize("flag", [np.nan, -1, 2, .5, "False"])
def test_availability_is_binary(flag):
    with pytest.raises(ValueError, match="available"):
        meta_weights([100], [[1, flag]])
    np.testing.assert_array_equal(meta_weights([100], [[1, 0]])[1], [100, 0])


@pytest.mark.parametrize("sizes", [[True, 300], [np.array(True), 300], np.array([True, False])])
def test_sample_sizes_are_not_flags(sizes):
    with pytest.raises(ValueError, match="n_samples"):
        meta_weights(sizes, [[True], [False]])
    with pytest.raises(ValueError, match="sample_sizes"):
        single_reference_bias([1, 2], [2, 1], sample_sizes=sizes)


def test_segment_edges_use_the_same_distance_as_the_kernel(monkeypatch):
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "experiments"))
    import multiancestry_genome_kappa as genome
    import multiancestry_alpha_kappa as alpha

    # 1.1 - 0.1 == 1, but 1.1 - 1 > 0.1.
    G = np.tile(np.arange(12)[:, None] % 3, (1, 2))
    cm, maf = np.array([.1, 1.1]), np.full(2, .5)
    for driver, kwargs in [(genome.score_chromosome, {}), (alpha.score, {"scales": [np.array([2., 3.])]})]:
        got = driver([G], cm, maf, segment=1, **kwargs)
        np.testing.assert_allclose(got["scores"], 13 if kwargs else 2)


def test_sparse_tiles_skip_gaps_and_keep_touching_windows():
    import pldsc.multiancestry as ma
    assert hasattr(ma, "_window_tiles")
    lo = np.array([0, 1, 3, 10, 11, 25])
    hi = np.array([1, 4, 5, 11, 15, 26])
    assert list(ma._window_tiles(lo, hi, 3)) == [(0, 3), (3, 5), (5, 6)]
    assert list(ma._window_tiles(lo, hi, 2)) == [(0, 2), (2, 3), (3, 5), (5, 6)]


@pytest.mark.parametrize("call", [
    lambda a: local_ld_scores(list(a), [0, 1]),
    lambda a: local_ld_scores(a.data, [0, 1], covariates=a[:, 0]),
    lambda a: pooled_ld_scores(a.data, np.arange(6) % 2, a[0]),
    lambda a: cross_ancestry_ld_scores([a.data], [0, 1], effect_scales=[a[0]]),
    lambda a: meta_weights(a[0], np.ones((2, 1), bool)),
    lambda a: meta_weights([100], a[:1]),
    lambda a: meta_ld_scores(a[None, :1], np.ones((1, 1, 2))),
    lambda a: single_reference_bias(np.arange(6), a[:, 0]),
    lambda a: genome.standardize(a),
    lambda a: ld_scores(a[:2].astype(float)),
    lambda a: LowRankLD(a),
    lambda a: ld_scores([(np.eye(2), a[0])]),
])
def test_masked_score_inputs(call):
    a = np.ma.array(np.tile(np.eye(2, dtype=int), (3, 1)), mask=False)
    a.mask[0, 0] = True
    with pytest.raises(ValueError, match="masked"):
        call(a)


def test_masked_dosage_in_nested_sequence():
    from collections import deque
    rows = deque([np.ma.array([1., 1.], mask=[True, False]), [1., 0.], [2., 2.], [0., 1.], [0., 1.]])
    with pytest.raises(ValueError, match="mask"):
        local_ld_scores(rows, np.zeros(2))
