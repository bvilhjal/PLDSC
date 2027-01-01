"""Known-truth, provider-parity and file-workflow checks for LDSC."""
from dataclasses import asdict

import allelign
import numpy as np
import pytest

import pldsc
from pldsc import LowRankLD, ld_scores, ldsc_h2, ldsc_rg, ldsc_rg_z


def _data(m=160):
    rng = np.random.default_rng(723)
    ell = rng.uniform(1, 5, m)
    n1 = rng.uniform(8000, 12000, m)
    n2 = rng.uniform(9000, 13000, m)
    scale1 = np.sqrt(1.1 + n1 * 0.25 * ell / m)
    scale2 = np.sqrt(1.2 + n2 * 0.31 * ell / m)
    shared, noise = rng.normal(size=(2, m))
    z1 = shared * scale1
    z2 = (0.7 * shared + np.sqrt(1 - 0.7**2) * noise) * scale2
    return ell, n1, n2, z1, z2


# Fields PLDSC reports that the sibling providers' results do not.
PLDSC_ONLY_FIELDS = {"gcov_se", "h2_se"}


def _assert_results_close(a, b):
    """Compare every field of ``a`` (PLDSC) that ``b`` also has."""
    a, b = asdict(a), asdict(b)
    assert set(a) - set(b) <= PLDSC_ONLY_FIELDS, set(a) - set(b)
    for name in a.keys() & b.keys():
        v, other = a[name], b[name]
        if v is None:
            assert other is None
        else:
            np.testing.assert_allclose(v, other, rtol=2e-9, atol=2e-10, equal_nan=True)


def test_shared_workqueue_lock():
    import threading
    from pldsc import _numba

    assert isinstance(getattr(_numba, "WORKQUEUE_LOCK", None), type(threading.Lock()))
    if _numba.HAVE_NUMBA:
        assert _numba.WORKQUEUE_LOCK is _numba._launch_lock


def test_dense_and_lowrank_scores_and_reference_correction():
    rng = np.random.default_rng(91)
    u = rng.normal(size=(30, 4)) * 0.09
    R = u @ u.T
    np.fill_diagonal(R, 1.0)
    expected = (R * R).sum(axis=1)
    np.testing.assert_allclose(ld_scores(R), expected, atol=1e-12)
    np.testing.assert_allclose(ld_scores([(LowRankLD(u), np.arange(30))]), expected, atol=1e-12)
    np.testing.assert_allclose(ld_scores(R, n_ref=100), expected - (30 - expected) / 98, atol=1e-12)
    q = np.rint(R * 127).astype(np.int8)
    np.testing.assert_allclose(ld_scores(q), ((q.astype(float) / 127)**2).sum(axis=1), atol=1e-12)
    with pytest.raises(ValueError, match="duplicates"):
        ld_scores([(np.eye(2), np.array([0, 0]))])
    with pytest.raises(ValueError, match="symmetric"):
        ld_scores(np.array([[1.0, 0.5], [0.0, 1.0]]))


def test_dense_int8_validation_rejects_one_step_asymmetry_and_reserved_value():
    with pytest.raises(ValueError, match="symmetric"):
        ld_scores(np.array([[127, -127], [-126, 127]], dtype=np.int8))
    with pytest.raises(ValueError, match="bounded"):
        ld_scores(np.array([[127, -128], [-128, 127]], dtype=np.int8))


def test_lowrank_tiled_and_quantized_scores(monkeypatch):
    import importlib
    score_module = importlib.import_module("pldsc.ld_scores")
    rng = np.random.default_rng(61)
    q = rng.integers(-20, 21, size=(80, 9), dtype=np.int8)
    scale = 1 / 127.0
    u = q.astype(float) * scale
    R = u @ u.T
    np.fill_diagonal(R, 1)
    monkeypatch.setattr(score_module, "_LD_SCORE_WORK_BYTES", 1)
    np.testing.assert_allclose(ld_scores([(LowRankLD(q, scale), np.arange(80))]),
                               np.sum(R * R, axis=1), atol=1e-12)


def test_known_line_univariate_and_varying_n():
    ell, n1, _, _, _ = _data()
    chi = 1.2 + n1 * ell / 1000 * 0.35
    r = ldsc_h2(chi, ell, n1, m_snps=1000, n_blocks=10, n_iter=2)
    assert r.h2 == pytest.approx(0.35, abs=1e-12)
    assert r.intercept == pytest.approx(1.2, abs=1e-12)
    assert r.h2_se < 1e-12


@pytest.mark.parametrize("scale", [.5, 1.])
def test_h2_interval_and_undefined_ratio(scale):
    ell = np.arange(1., 9.)
    y = scale * np.array([.25, 1., .5, 1., 1., 1.25, 1., 2.])
    fit = ldsc_h2(y, ell, 10000, m_snps=10000, n_blocks=4)
    assert fit.h2_se > 0.
    assert fit.h2_ci == (fit.h2 - 1.96 * fit.h2_se, fit.h2 + 1.96 * fit.h2_se)
    assert fit.mean_chisq == scale and np.isnan(fit.ratio)


def test_univariate_jackknife_parallel_and_numpy_agree(monkeypatch):
    from pldsc import ldsc as module

    ell, n1, _, z, _ = _data(161)
    cases = []
    for intercept in (None, 1.0):
        args = (z * z, ell, n1)
        kwargs = dict(m_snps=400, n_blocks=9, constrain_intercept=intercept)
        serial = ldsc_h2(*args, **kwargs)
        assert ldsc_h2(*args, ncores=2, **kwargs) == serial
        cases.append((args, kwargs, serial))
    # Deleting the first variant leaves a constant predictor: that deletion
    # has no estimate on any path, so both SEs are NaN.
    args = (np.array([2.0, 3.0, 4.0]), np.array([4.0, 2.0, 2.0]), 1000)
    kwargs = dict(m_snps=20, n_blocks=3)
    serial = ldsc_h2(*args, **kwargs)
    assert np.isnan(serial.h2_se) and np.isnan(serial.intercept_se)
    _assert_results_close(ldsc_h2(*args, ncores=2, **kwargs), serial)
    cases.append((args, kwargs, serial))

    monkeypatch.setattr(module, "HAVE_NUMBA", False)
    for args, kwargs, serial in cases:
        _assert_results_close(ldsc_h2(*args, ncores=2, **kwargs), serial)


def test_univariate_jackknife_floors_weak_trait_means(monkeypatch):
    from pldsc import ldsc

    ell = np.tile([1., 2., 3., 4.], 8)
    y = .2 + .1 * ell + np.random.default_rng(42).uniform(-.15, .15, ell.size)
    kw = dict(m_snps=10000, n_blocks=5)
    fit = ldsc_h2(y, ell, 10000, **kw)
    # All predictions are below one, so even the deletion weights stay fixed.
    assert np.max(fit.intercept + fit.h2 * ell) < 1.
    _assert_results_close(fit, ldsc_h2(y, ell, 10000, n_iter=0, **kw))
    monkeypatch.setattr(ldsc, "HAVE_NUMBA", False)
    _assert_results_close(fit, ldsc_h2(y, ell, 10000, **kw))


def test_provider_parity():
    l = pytest.importorskip("ldpred3.ldsc")
    b = pytest.importorskip("bipred.ldsc")
    representation = pytest.importorskip("ldpred3.ld_repr")
    factor = np.random.default_rng(91).normal(size=(30, 4)) * .09
    reference_block = representation.LowRankLD(factor, m=30)
    blocks = [(reference_block, np.arange(30))]
    np.testing.assert_allclose(ld_scores(blocks, n_ref=100), l.ld_scores(blocks, n_ref=100),
                               rtol=1e-12, atol=1e-12)
    ell, n1, n2, z1, z2 = _data()
    beta1, beta2 = z1 / np.sqrt(n1 + z1*z1), z2 / np.sqrt(n2 + z2*z2)
    for c in (None, 0.0):
        kwargs = dict(m_snps=400, n_blocks=10, n_iter=2, constrain_intercept=c)
        _assert_results_close(ldsc_h2(z1*z1, ell, n1, **kwargs), l.ldsc_h2(z1*z1, ell, n1, **kwargs))
        ours = ldsc_rg(beta1, beta2, ell, n1, n2, **kwargs)
        _assert_results_close(ours, b.ldsc_rg(beta1, beta2, ell, n1, n2, **kwargs))


def test_standardized_effects_match_signed_z():
    ell, n1, n2, z1, z2 = _data()
    beta1, beta2 = z1 / np.sqrt(n1 + z1*z1), z2 / np.sqrt(n2 + z2*z2)
    for c in (None, 0.0):
        kw = dict(m_snps=400, n_blocks=10, constrain_intercept=c)
        fit = ldsc_rg(beta1, beta2, ell, n1, n2, **kw)
        _assert_results_close(fit, ldsc_rg_z(z1, z2, ell, n1, n2, **kw))
        _assert_results_close(fit, ldsc_rg_z(z1, z2, ell, n1, n2, ncores=2, **kw))


def test_ldsc_chi2_keep():
    n = np.array([10_000, 200_000, 800_000])
    caps = np.array([80., 200., 800.])
    for size, limit in zip(n, caps):
        chi = [limit - 1, limit, np.nextafter(limit, np.inf), np.nan, np.inf, -np.inf]
        keep, cap = pldsc.ldsc_chi2_keep(chi, size)
        assert np.isscalar(cap) and cap == limit
        np.testing.assert_array_equal(keep, [True, True, False, False, False, False])
    keep, cap = pldsc.ldsc_chi2_keep([100., 100., 700.], n)
    np.testing.assert_array_equal(cap, caps)
    np.testing.assert_array_equal(keep, [False, True, True])


def test_chi2_cap_rejects_broadcasting_and_invalid_n():
    v = np.ones(4)
    for chi in (1., v[:, None], v[None, :]):
        with pytest.raises(ValueError, match="chisq"):
            pldsc.ldsc_chi2_keep(chi, v)
    for n in (v[:, None], v[None, :], v[:1], 0, -1, np.inf, np.nan, True,
              [1, 2, True, 4], [1, 2, 0, 4], [1, 2, np.inf, 4], np.ma.masked_equal(v, 1)):
        with pytest.raises(ValueError, match="n_eff"):
            pldsc.ldsc_chi2_keep(v, n)


@pytest.mark.parametrize("intercept,expected", [
    (None, (0.71495856233018, 0.09020330907998576, 0.5328799356978597,
            -2.5706086028385933, 5.467449792050247)),
    (0.0, (0.6435873464940464, 0.09524830366994964, 0.4796848403324965, 0.0, 0.0)),
])
def test_bivariate_against_recorded_bipred(intercept, expected):
    # Reference values from bipred fa211a1; the signed-z route is independent of
    # a runtime dependency on that package.
    ell, n1, n2, z1, z2 = _data()
    r = ldsc_rg_z(z1, z2, ell, n1, n2, m_snps=400, n_blocks=10,
                  constrain_intercept=intercept)
    np.testing.assert_allclose((r.rg, r.rg_se, r.gcov, r.gcov_intercept,
                                r.gcov_intercept_se), expected, rtol=2e-9, atol=2e-10)


def test_cross_weights_floor_both_deflated_marginals():
    # Exact marginal lines straddle one. The cross response is nonlinear,
    # so lowering either floor changes the weighted projection.
    ell = np.arange(1., 9.)
    mu1, mu2 = .2 + .15 * ell, .4 + .1 * ell
    z1 = np.sqrt(mu1)
    z2 = np.sqrt(mu2) * [1, -1, 1, 1, -1, 1, -1, 1]
    X = np.column_stack((ell, np.ones_like(ell)))
    cross = np.zeros_like(ell)
    for _ in range(3):
        variance = np.maximum(1., mu1) * np.maximum(1., mu2) + cross**2
        root = 1. / np.sqrt(ell * variance)
        beta = np.linalg.lstsq(root[:, None] * X, root * z1 * z2, rcond=None)[0]
        cross = X @ beta
    fit = ldsc_rg_z(z1, z2, ell, 10000, 10000, m_snps=10000, n_blocks=4)
    np.testing.assert_allclose([fit.gcov, fit.gcov_intercept], beta, rtol=0, atol=1e-14)
    assert fit.rg == pytest.approx(beta[0] / np.sqrt(.15 * .1), abs=1e-14)


@pytest.mark.parametrize("compat", [False, True])
def test_large_m_keeps_self_correlation_and_deletions(compat):
    ell = np.tile([1., 2., 3., 5.], 4)
    z = np.sqrt(1. + .25 * ell)
    kw = dict(n_blocks=4, ldsc_compat=compat)
    with np.errstate(over="raise"):
        fit = ldsc_rg_z(z, z, ell, 1e4, 1e4, m_snps=1e165, **kw)
        marginal = ldsc_h2(z*z, ell, 1e4, m_snps=1e165, **kw)
    assert fit.rg == pytest.approx(1., abs=1e-14)
    assert fit.rg_se == pytest.approx(0., abs=1e-14)
    np.testing.assert_allclose([*fit.h2, fit.gcov, marginal.h2], 2.5e160, rtol=1e-14)
    # A nonzero SE distinguishes correct ratios from all-zero deletions.
    z2 = z.copy()
    z2[:3] *= -1
    small = ldsc_rg_z(z, z2, ell, 1e4, 1e4, m_snps=1e145, **kw)
    large = ldsc_rg_z(z, z2, ell, 1e4, 1e4, m_snps=1e165, **kw)
    assert small.rg_se > 0.
    np.testing.assert_allclose([large.rg, large.rg_se], [small.rg, small.rg_se], rtol=1e-13)


def test_bivariate_nearly_constant_design_falls_back_stably(monkeypatch):
    import importlib
    module = importlib.import_module("pldsc.bivariate")
    t = np.linspace(-1, 1, 80)
    ell = 1 + 1e-8*t
    z1, z2 = np.sqrt(4 + 2*t), np.sqrt(3 + t)
    args = (z1, z2, ell, 10000, 12000)
    accelerated = ldsc_rg_z(*args, m_snps=400, n_blocks=8)
    monkeypatch.setattr(module, "HAVE_NUMBA", False)
    reference = ldsc_rg_z(*args, m_snps=400, n_blocks=8)
    _assert_results_close(accelerated, reference)
    with pytest.raises(ValueError, match="singular"):
        ldsc_rg_z(z1, z2, np.ones(80), 10000, 12000, m_snps=400)


def test_siblings_delegate_to_this_regression():
    # ldpred3.ldsc_h2 and bipred.ldsc_rg run pldsc's fit and jackknife, so on
    # identified data they agree with pldsc to the last bit.
    l = pytest.importorskip("ldpred3.ldsc")
    b = pytest.importorskip("bipred.ldsc")
    ell, n1, n2, z1, z2 = _data(1003)
    beta1, beta2 = z1 / np.sqrt(n1 + z1*z1), z2 / np.sqrt(n2 + z2*z2)
    ids = np.repeat(np.arange(23), np.diff(np.r_[0, np.linspace(0, 1003, 24).astype(int)[1:]]))
    for c in (None, 1.0):
        kwargs = dict(m_snps=4000, n_blocks=50, constrain_intercept=c)
        assert l.ldsc_h2(z1*z1, ell, n1, **kwargs) == ldsc_h2(z1*z1, ell, n1, **kwargs)
    for c, block_ids, ncores in ((None, None, 1), (0.0, None, 2), (None, ids, 3)):
        kwargs = dict(m_snps=4000, constrain_intercept=c, ncores=ncores, ld_block_ids=block_ids)
        ours = asdict(ldsc_rg(beta1, beta2, ell, n1, n2, **kwargs))
        theirs = asdict(b.ldsc_rg(beta1, beta2, ell, n1, n2, **kwargs))
        for name in ours.keys() & theirs.keys():
            np.testing.assert_array_equal(ours[name], theirs[name], err_msg=name)


def test_ld_block_ids_set_the_jackknife_blocks(monkeypatch):
    """Known LD blocks set the jackknife blocks; point estimates do not move."""
    from pldsc import bivariate, ldsc as univariate
    from pldsc.ldsc import _jackknife_bounds

    sizes = [37, 80, 12, 55, 101, 23, 64, 9, 70, 41, 33]
    m = sum(sizes)
    ids = np.repeat(np.arange(len(sizes)) * 7 + 3, sizes)     # any labels, contiguous runs
    edges = np.r_[0, np.cumsum(sizes)]
    starts, stops = _jackknife_bounds(m, 200, ids)
    np.testing.assert_array_equal(starts, edges[:-1])
    np.testing.assert_array_equal(stops, edges[1:])
    ell, n1, n2, z1, z2 = _data(m)
    nb = len(sizes)

    def jackknife(values):
        values = np.asarray(values)
        return np.sqrt((nb - 1) / nb * np.sum((values - values.mean()) ** 2))

    default = ldsc_h2(z1*z1, ell, n1, m_snps=m)
    aligned = ldsc_h2(z1*z1, ell, n1, m_snps=m, ld_block_ids=ids)
    assert (aligned.h2, aligned.intercept) == (default.h2, default.intercept)
    deletes = []
    for a, b in zip(edges[:-1], edges[1:]):
        keep = np.r_[0:a, b:m]
        deletes.append(ldsc_h2(z1[keep]**2, ell[keep], n1[keep], m_snps=m, n_blocks=1))
    assert aligned.h2_se == pytest.approx(jackknife([d.h2 for d in deletes]), rel=1e-9)
    assert aligned.intercept_se == pytest.approx(jackknife([d.intercept for d in deletes]), rel=1e-9)
    assert aligned.ratio == pytest.approx((aligned.intercept - 1) / (np.mean(z1**2) - 1))

    default = ldsc_rg_z(z1, z2, ell, n1, n2, m_snps=m)
    aligned = ldsc_rg_z(z1, z2, ell, n1, n2, m_snps=m, ld_block_ids=ids)
    assert default.n_jackknife_blocks == 200 and aligned.n_jackknife_blocks == nb
    assert (aligned.rg, aligned.gcov, aligned.h2) == (default.rg, default.gcov, default.h2)
    deletes = []
    for a, b in zip(edges[:-1], edges[1:]):
        keep = np.r_[0:a, b:m]
        deletes.append(ldsc_rg_z(z1[keep], z2[keep], ell[keep], n1[keep], n2[keep],
                                 m_snps=m, n_blocks=1))
    assert aligned.rg_se == pytest.approx(jackknife([d.rg for d in deletes]), rel=1e-9)
    assert aligned.gcov_se == pytest.approx(jackknife([d.gcov for d in deletes]), rel=1e-9)
    np.testing.assert_allclose(aligned.h2_se, [jackknife([d.h2[t] for d in deletes]) for t in (0, 1)],
                               rtol=1e-9)

    monkeypatch.setattr(univariate, "HAVE_NUMBA", False)
    monkeypatch.setattr(bivariate, "HAVE_NUMBA", False)
    assert ldsc_rg_z(z1, z2, ell, n1, n2, m_snps=m, ld_block_ids=ids).rg_se == pytest.approx(
        aligned.rg_se, rel=1e-9)
    with pytest.raises(ValueError, match="ldsc_compat"):
        ldsc_rg_z(z1, z2, ell, n1, n2, m_snps=m, ld_block_ids=ids, ldsc_compat=True)
    with pytest.raises(ValueError, match="ldsc_compat"):
        ldsc_h2(z1*z1, ell, n1, m_snps=m, ld_block_ids=ids, ldsc_compat=True)


def test_ld_block_ids_merge_whole_blocks_and_are_validated():
    from pldsc.ldsc import _jackknife_bounds

    # Starts 0, 1, 2, 7, 9 fall into row bins [0,4), [4,8), [8,12).
    uneven = np.repeat(np.arange(5), [1, 1, 5, 2, 3])
    np.testing.assert_array_equal(_jackknife_bounds(12, 3, uneven), [[0, 7, 9], [7, 9, 12]])

    sizes = np.random.default_rng(2).integers(1, 40, 300)
    m = int(sizes.sum())
    ids = np.repeat(np.arange(sizes.size), sizes)
    edges = set(np.r_[0, np.cumsum(sizes)].tolist())
    for n_blocks in (1, 7, 50, 299, 300, 1000):
        starts, stops = _jackknife_bounds(m, n_blocks, ids)
        assert 1 <= starts.size <= min(n_blocks, sizes.size)
        assert starts[0] == 0 and stops[-1] == m
        np.testing.assert_array_equal(starts[1:], stops[:-1])
        assert set(starts.tolist()) <= edges          # no LD block is split
    assert _jackknife_bounds(m, 300, ids)[0].size == 300
    # Without LD blocks the layout is np.array_split's.
    starts, stops = _jackknife_bounds(m, 200)
    splits = np.array_split(np.arange(m), 200)
    np.testing.assert_array_equal(starts, [s[0] for s in splits])
    np.testing.assert_array_equal(stops, [s[-1] + 1 for s in splits])
    with pytest.raises(ValueError, match="one label per row"):
        _jackknife_bounds(5, 10, np.array([0, 0, 1, 1]))
    with pytest.raises(ValueError, match="contiguous"):
        _jackknife_bounds(5, 10, np.array([0, 0, 1, 1, 0]))


@pytest.mark.parametrize("ids", [
    [9, "9"], [2**54, 2**54 + 1, 1.], [True, 1], np.array([9, "9"], dtype=object),
    np.array([1., np.nan, 2.]), np.array([1, np.nan, np.nan, 2], dtype=object),
    np.array([1., complex(1, np.nan)]), [None, None], [1, np.ma.masked],
])
def test_block_ids_reject_mixed_or_missing_labels(ids):
    from pldsc.ldsc import _jackknife_bounds

    with pytest.raises(ValueError, match="ld_block_ids"):
        _jackknife_bounds(len(ids), 10, ids)


@pytest.mark.parametrize("dtype", [int, np.uint64, str, bytes, float, object])
def test_block_ids_preserve_homogeneous_runs(dtype):
    from pldsc.ldsc import _jackknife_bounds

    ids = np.array([9, 9, 1, 2, 2], dtype=dtype)
    for labels in (ids, ids.tolist()):
        np.testing.assert_array_equal(_jackknife_bounds(5, 10, labels), [[0, 2, 3], [2, 3, 5]])
    with pytest.raises(ValueError, match="contiguous"):
        _jackknife_bounds(3, 10, ids[[0, 2, 0]])


def _tables():
    ell, n1, n2, z1, z2 = _data()
    m = len(ell)
    pos = 1000 + np.arange(m)
    ids = np.array([f"rs{i}" for i in range(m)])
    ref = allelign.Variants(np.full(m, "1"), ids, pos, np.full(m, "A"), np.full(m, "C"))
    def table(z, n):
        return allelign.Sumstats(ids.copy(), np.full(m, "1"), pos.copy(),
                                 np.full(m, "A"), np.full(m, "C"), z * 0.01,
                                 np.full(m, 0.01), n, np.full(m, 0.2), np.ones(m))
    s1, s2 = table(z1, n1), table(z2, n2)
    # These are the same biological effects recorded against the other allele.
    s2.ea[::2], s2.oa[::2] = "C", "A"
    s2.beta[::2] *= -1
    return ref, ell, s1, s2


def test_allelign_file_qc_and_bivariate_allele_flips(tmp_path):
    ref, ell, s1, s2 = _tables()
    # A duplicate is removed entirely, and a second row fails MAF QC.
    s2 = s2.subset(np.r_[np.arange(len(s2)), 7])
    s2.eaf[10] = .001
    f1, f2 = tmp_path / "trait1.tsv.gz", tmp_path / "trait2.tsv.gz"
    allelign.write_sumstats(f1, s1)
    allelign.write_sumstats(f2, s2)
    out = pldsc.ldsc_rg_sumstats(f1, f2, ref, ell, m_snps=500,
                                 n_blocks=10, chi2_cap=False)
    ix = np.delete(np.arange(len(ref)), [7, 10])
    np.testing.assert_array_equal(out.reference_index, ix)
    assert out.n_common == len(ix)
    assert out.qc[1]["n_drop_duplicate"] >= 2
    z1 = s1.beta[ix] / s1.se[ix]
    z2 = s2.beta[ix] / s2.se[ix]
    z2[ix % 2 == 0] *= -1
    expected = ldsc_rg_z(z1, z2, ell[ix], s1.n_eff[ix], s2.n_eff[ix], m_snps=500, n_blocks=10)
    _assert_results_close(out.estimate, expected)
    single = pldsc.ldsc_h2_sumstats(f1, ref, ell, m_snps=500, n_blocks=10, chi2_cap=False)
    direct = ldsc_h2((s1.beta/s1.se)**2, ell, s1.n_eff, m_snps=500, n_blocks=10)
    _assert_results_close(single.estimate, direct)


def test_allelign_realistic_formats_and_sample_size_sources(tmp_path):
    ref, ell, s1, s2 = _tables()
    ref.a2[6] = s1.oa[6] = s2.oa[6] = "T"  # palindromic: dropped by default
    s2.ea[6] = "A"
    n_cases = np.linspace(3000, 3500, len(ref))
    n_controls = np.linspace(5000, 5500, len(ref))
    n2 = 4 / (1 / n_cases + 1 / n_controls)
    n1 = s1.n_eff.copy()
    n1[9] = 100  # below the default relative-N filter
    bim = tmp_path / "reference.bim"
    bim.write_text("".join(f"chr1 {ref.id[i]} 0 {ref.pos[i]} {ref.a1[i]} {ref.a2[i]}\n"
                           for i in range(len(ref))))
    f1, f2 = tmp_path / "custom.tsv", tmp_path / "case_control.csv"
    lines1 = ["SNP\tCHR\tBP\tALT\tREF\tBETA\tEFFECT_USED\tSE_USED\tACTUAL_N\tEFFECTIVE_N\tEAF\tINFO\tTEST\n"]
    lines2 = ["SNP,CHR,BP,EA,OA,OR,SE,N,COUNT_CASE,COUNT_CONTROL,EAF,INFO,TEST\n"]
    for i in range(len(ref)):
        test = "DOM" if i == 4 else ("ADD-CONDTL" if i == 8 else "ADD")
        info = 0.1 if i == 7 else 0.9
        lines1.append(f"{s1.id[i]}\t1\t{s1.pos[i]}\t{s1.ea[i]}\t{s1.oa[i]}\t5\t{s1.beta[i]}\t{s1.se[i]}\t{n1[i]}\t9999\t0.2\t{info}\t{test}\n")
        ea, oa = ("T", "G") if i == 11 else (s2.ea[i], s2.oa[i])
        pos = s2.pos[i] + (10000 if i == 10 else 0)
        lines2.append(f"{s2.id[i]},1,{pos},{ea},{oa},{np.exp(s2.beta[i])},{s2.se[i]},123456,{n_cases[i]},{n_controls[i]},0.2,0.9,ADD\n")
    lines1.append(lines1[6])  # duplicate rs5: both copies are excluded
    f1.write_text("".join(lines1))
    f2.write_text("".join(lines2))
    opts = {"beta": "EFFECT_USED", "se": "SE_USED", "n_eff": "ACTUAL_N"}
    with pytest.warns(RuntimeWarning):
        single = pldsc.ldsc_h2_sumstats(f1, bim, ell, m_snps=500, read_options=opts,
                                        n_blocks=10, chi2_cap=False)
    ix1 = np.delete(np.arange(len(ref)), [4, 5, 6, 7, 9])
    np.testing.assert_array_equal(single.reference_index, ix1)
    _assert_results_close(single.estimate, ldsc_h2((s1.beta[ix1] / s1.se[ix1]) ** 2,
                          ell[ix1], n1[ix1], m_snps=500, n_blocks=10))
    assert single.qc[0]["sumstats_parse"]["n_eff_source"].startswith("column")
    assert single.qc[0]["sumstats_parse"]["n_dropped_test"] == 1
    assert single.qc[0]["n_drop_duplicate"] == 2
    with pytest.warns(RuntimeWarning):
        out = pldsc.ldsc_rg_sumstats(f1, f2, bim, ell, m_snps=500, read_options1=opts,
                                     read_options2={"n_cases": "COUNT_CASE", "n_controls": "COUNT_CONTROL"},
                                     n_blocks=10, chi2_cap=False)
    ix = np.delete(ix1, np.flatnonzero(ix1 == 10))  # coordinate disagreement
    np.testing.assert_array_equal(out.reference_index, ix)
    assert out.alignment[1]["n_strand_flipped"] == 1
    assert out.qc[1]["sumstats_parse"]["n_eff_source"] == "case_control"
    z2 = s2.beta[ix] / s2.se[ix]
    z2[ix % 2 == 0] *= -1
    expected = ldsc_rg_z(s1.beta[ix] / s1.se[ix], z2, ell[ix], n1[ix], n2[ix],
                         m_snps=500, n_blocks=10)
    _assert_results_close(out.estimate, expected)


def test_sumstats_cap_order_and_explicit_variant_count():
    ref, ell, s1, _ = _tables()
    s1.beta[4] = 0.2
    out = pldsc.ldsc_h2_sumstats(s1, ref, ell, m_snps=500, n_blocks=10)
    assert 4 not in out.reference_index
    assert out.n_chi2_dropped >= 1
    with pytest.raises(ValueError, match="m_snps"):
        pldsc.ldsc_h2_sumstats(s1, ref, ell, m_snps=None)
    ref.pos[[3, 4]] = ref.pos[[4, 3]]
    with pytest.raises(ValueError, match="sorted"):
        pldsc.ldsc_h2_sumstats(s1, ref, ell, m_snps=500)


@pytest.mark.parametrize("compat", [False, True])
def test_rounding_in_per_snp_n_times_ld_does_not_identify_a_slope(compat):
    ell = np.linspace(1., 150., 100)
    n = 1e7 / ell
    z = np.sqrt(np.linspace(1., 2., len(ell)))
    kw = dict(m_snps=1e7, n_blocks=5, ldsc_compat=compat)
    assert np.ptp(n * ell) > 0  # one ulp of apparent spread
    with pytest.raises(ValueError, match="identif"):
        ldsc_h2(z*z, ell, n, **kw)
    with pytest.raises(ValueError, match="singular|identif"):
        ldsc_rg_z(z, z, ell, n, n, **kw)
    assert np.isfinite(ldsc_h2(z*z, ell, n, constrain_intercept=1., **kw).h2_se)
    n[:20] *= .5
    for func, args, attr in ((ldsc_h2, (z*z, ell, n), "h2_se"),
                             (ldsc_rg_z, (z, z, ell, n, n), "gcov_se")):
        assert np.isnan(getattr(func(*args, **kw), attr))


@pytest.mark.parametrize("compat", [False, True])
def test_replicating_rows_preserves_ldsc_rank(compat):
    # Both levels and the linear response are exact binary fractions.
    n = 2**20
    kw = dict(m_snps=n, n_blocks=4, ldsc_compat=compat)
    for repeats in (8, 4096):
        ell = np.tile([1., 1. + 2.**-40], repeats)
        y = 1. + .25 * ell
        assert ldsc_h2(y, ell, n, **kw).h2 == pytest.approx(.25)
        z = np.sqrt(y)
        slope = (z[1]**2 - z[0]**2) / (ell[1] - ell[0])
        fit = ldsc_rg_z(z, z, ell, n, n, **kw)
        # BLAS rounding is amplified by the 2^-40 spread in the compatibility solve.
        np.testing.assert_allclose(fit.h2, [slope, slope], rtol=1e-5 if compat else 1e-7, atol=1e-10)
        # Only the first deletion has the narrow range.
        ell[:len(ell)//4] = 1.25
        assert ldsc_h2(1. + .25 * ell, ell, n, **kw).h2_se < 1e-10


@pytest.mark.parametrize("gap", [.00022, .02, .1])
def test_bivariate_two_levels_have_invariant_ratio(monkeypatch, gap):
    from pldsc import bivariate

    # Every deletion retains both levels. All positive weights fit the same line.
    x = np.repeat([1., 1. + gap], 32768)
    z = np.sqrt(1. + .02 * x)
    args = (z, z, 100 * x, 1e5, 1e5)
    fit = ldsc_rg_z(*args, m_snps=1e7, n_blocks=4)
    monkeypatch.setattr(bivariate, "HAVE_NUMBA", False)
    ref = ldsc_rg_z(*args, m_snps=1e7, n_blocks=4)
    assert fit.rg_se < 1e-10
    _assert_results_close(fit, ref)


@pytest.mark.parametrize("singular", ["cross", "first", "second"])
def test_bivariate_singular_deletion_keeps_independent_ses(singular):
    x1 = np.tile([1., 2., 4., 8.], 10)
    x2 = 8 / x1
    x2[:8] *= 2  # Outside block one only the geometric mean is constant.
    if singular == "first":
        x1[8:] = 4.
    if singular == "second":
        x2[8:] = 4.
    ell = np.full(40, 4.)
    n1, n2 = 2500 * x1, 2500 * x2
    z1 = np.sqrt(1. + .2 * x1 + np.linspace(.01, .08, 40))
    z2 = np.sqrt(1. + .32 * x2 + np.linspace(.25, .05, 40))
    kw = dict(m_snps=10000, ld_block_ids=np.repeat(np.arange(4), [8, 9, 10, 13]))
    fit = ldsc_rg_z(z1, z2, ell, n1, n2, **kw)
    expected = [ldsc_h2(z*z, ell, n, **kw).h2_se for z, n in ((z1, n1), (z2, n2))]
    assert np.isfinite(expected).sum() == (2 if singular == "cross" else 1)
    np.testing.assert_allclose(fit.h2_se, expected, atol=1e-12)
    assert np.isnan([fit.gcov_se, fit.gcov_intercept_se, fit.rg_se]).all()


@pytest.mark.parametrize("blocks", [1, 3])
def test_fixed_cross_intercept_has_zero_se(blocks):
    ell, n1, n2, z1, z2 = _data()
    fit = ldsc_rg_z(z1, z2, ell, n1, n2, m_snps=400, n_blocks=blocks, constrain_intercept=.1)
    assert fit.gcov_intercept_se == 0.


@pytest.mark.parametrize("compat", [False, True])
def test_univariate_rejects_mixed_boolean_sample_sizes(compat):
    ell = np.arange(1., 5.)
    kw = dict(m_snps=10000, n_blocks=2, ldsc_compat=compat)
    for n in ([True, 1e4, 1e4, 1e4], (1e4, np.bool_(True), 1e4, 1e4),
              np.array([1e4, 1e4, True, 1e4], dtype=object), [np.array(True), 1e4, 1e4, 1e4]):
        with pytest.raises(ValueError, match="n_eff"):
            ldsc_h2(1. + .2 * ell, ell, n, **kw)
    assert ldsc_h2(1. + .2 * ell, ell, ["1e4"] * 4, **kw).h2 == pytest.approx(.2)


def test_ldsc_rejects_masked_entries_before_conversion():
    ell = np.tile([1., 2., 4., 8.], 4)
    y = 1. + .2 * ell
    z = np.sqrt(y)
    kw = dict(m_snps=10000, n_blocks=4)
    clear = np.ma.array(y, mask=False)
    assert ldsc_h2(clear, ell, 10000, **kw).h2 == pytest.approx(.2)
    for hidden in (1., 6.):
        masked = clear.copy()
        masked[0] = hidden
        masked[0] = np.ma.masked
        for fit, args, opts in (
            (ldsc_h2, (masked, ell, 10000), kw),
            (ldsc_h2, (y, masked, 10000), kw),
            (ldsc_h2, (y, ell, masked), kw),
            (ldsc_h2, (y, ell, 10000), dict(kw, ld_block_ids=masked)),
            (pldsc.ldsc_chi2_keep, (masked, 10000), {}),
            (ldsc_rg_z, (masked, z, ell, 10000, 10000), kw),
            (pldsc.ldsc_rg_compat, (z, masked, ell, 10000, 10000), kw),
            (pldsc.ldsc_h2_compat, (masked, ell, 10000), kw),
            (pldsc.ldsc_h2_compat, (y, ell, 10000), dict(kw, w_ld=masked)),
            (pldsc.ld_score_regression, (y, ell), dict(weights=masked)),
            (ldsc_h2, (y, ell, [masked[:1].reshape(())] + [10000] * 15), kw),
        ):
            with pytest.raises(ValueError, match="masked"):
                fit(*args, **opts)


def test_univariate_jackknife_centers_on_retained_levels():
    # Deleting block one leaves two close levels on an exact dyadic line.
    ell = np.tile([1., 1. + 2.**-40], 4096)
    ell[:ell.size // 4] = .25
    fit = ldsc_h2(1. + .375 * ell, ell, 2**20, m_snps=2**20, n_blocks=4)
    assert fit.h2 == pytest.approx(.375)
    assert fit.h2_se < 1e-10 and fit.intercept_se < 1e-10


def test_narrow_grouped_null_has_exact_zero_jackknife_se(monkeypatch):
    from pldsc import ldsc

    ell = np.repeat(1. + np.arange(4) * 2.**-40, 600)
    y = np.tile(np.repeat([.25, 2.25], 300), 4)
    for backend, cores in ((ldsc.HAVE_NUMBA, 1), (ldsc.HAVE_NUMBA, 2), (False, 1)):
        monkeypatch.setattr(ldsc, "HAVE_NUMBA", backend)
        fit = ldsc_h2(y, ell, 2**20, m_snps=2**20, n_blocks=4, ncores=cores)
        assert (fit.h2, fit.h2_se, fit.intercept, fit.intercept_se) == (0., 0., 1.25, 0.)


def test_default_balanced_marginal_is_order_independent():
    ell = np.repeat([1., 2., 3., 4.], 40000)
    z2 = np.sqrt(1. + .25 * ell)
    for z in (np.tile(np.repeat([1., 1.5], 20000), 4), np.tile([1., 1.5], 80000)):
        fit = ldsc_rg_z(z, z2, ell, 2**20, 2**20, m_snps=2**20, n_blocks=4)
        assert fit.h2[0] == fit.h2_se[0] == 0.
        assert np.isnan([fit.rg, fit.rg_se]).all()


@pytest.mark.parametrize("compat", [False, True])
def test_balanced_marginal_does_not_identify_a_correlation(compat):
    ell = np.repeat([1., 2., 3., 5., 8.], 4)
    z = np.tile([.5, -.5, 1.5, -1.5], 5)  # mean z² = 1.25 at each LD level
    z2 = np.sqrt(1. + .25 * ell) * np.tile([1., 1., -1., -1.], 5)

    def fit():
        return ldsc_rg_z(z, z2, ell, 2**20, 2**20, m_snps=2**20, n_blocks=5, ldsc_compat=compat)

    balanced = fit()
    assert balanced.h2[0] == 0.
    assert np.isnan(balanced.rg) and np.isnan(balanced.rg_se)
    z[-1] = -2.  # Positive full slope, balanced again after the last deletion.
    partial = fit()
    assert np.isfinite(partial.rg) and np.isnan(partial.rg_se)
    z[:] = np.sqrt(1. + 1e-14 * ell)
    tiny = fit()
    assert tiny.h2[0] > 0 and np.isfinite(tiny.rg_se)


@pytest.mark.parametrize("compat", [False, True])
def test_ldsc_validates_scalar_arrays_and_variant_count(compat):
    ell = np.arange(1., 9.)
    z = np.sqrt(1. + .2 * ell)
    for fit, args in ((ldsc_h2, (z*z, ell, 10000)), (ldsc_rg_z, (z, z, ell, 10000, 10000))):
        kw = dict(n_blocks=2, ldsc_compat=compat)
        for value in (np.array(True), np.array(True, dtype=object), .25):
            with pytest.raises(ValueError, match="m_snps"):
                fit(*args, m_snps=value, **kw)
        with pytest.raises(ValueError, match="constrain_intercept"):
            fit(*args, m_snps=10000, constrain_intercept=np.array(False), **kw)
        assert np.isfinite(fit(*args, m_snps=np.array(10000), **kw).h2).all()


@pytest.mark.parametrize("compat", [False, True])
def test_ldsc_rejects_nested_boolean_and_nonreal_controls(compat):
    ell = np.arange(1., 9.)
    y = 1. + .2 * ell
    z = np.sqrt(y)
    nested = np.empty((), dtype=object)
    nested[()] = np.array(True)
    kw = dict(n_blocks=2, ldsc_compat=compat)
    for bad in (nested, np.datetime64("2025-01-01"), np.timedelta64(5, "ns"), np.complex128(3 + 1j)):
        for fit, args in ((ldsc_h2, (y, ell, 10000)), (ldsc_rg_z, (z, z, ell, 10000, 10000))):
            with pytest.raises(ValueError, match="m_snps"):
                fit(*args, m_snps=bad, **kw)
        for n in (bad, np.repeat(bad, len(ell))):
            with pytest.raises(ValueError, match="n_eff"):
                ldsc_h2(y, ell, n, m_snps=10000, **kw)
            with pytest.raises(ValueError, match="n_eff1"):
                ldsc_rg_z(z, z, ell, n, 10000, m_snps=10000, **kw)


def test_ldsc_compat_switch_requires_boolean_scalar():
    ell = np.tile([1., 2., 4., 8.], 8)
    z = np.sqrt(1. + .2 * ell)
    z[-1] = 8.
    for fit, args in ((ldsc_h2, (z*z, ell, 10000)), (ldsc_rg_z, (z, z, ell, 10000, 10000))):
        kw = dict(m_snps=10000, n_blocks=4)
        for bad in ("False", np.nan, 1, [False], np.array(False), np.ma.masked):
            with pytest.raises(ValueError, match="ldsc_compat"):
                fit(*args, ldsc_compat=bad, **kw)
        assert fit(*args, ldsc_compat=np.bool_(True), **kw).h2 != fit(*args, **kw).h2


def test_bivariate_uses_serial_kernel_at_one_effective_worker(monkeypatch):
    from contextlib import nullcontext
    from pldsc import bivariate
    ell, n1, n2, z1, z2 = _data()
    monkeypatch.setattr(bivariate, "HAVE_NUMBA", True)
    monkeypatch.setattr(bivariate, "_pinned_threads", lambda _: nullcontext(1))
    monkeypatch.setattr(bivariate, "_jackknife_fits_par", lambda *args: pytest.fail("parallel launch"))
    kw = dict(m_snps=400, n_blocks=5)
    args = z1, z2, ell, n1, n2
    assert ldsc_rg_z(*args, ncores=4, **kw) == ldsc_rg_z(*args, ncores=1, **kw)
