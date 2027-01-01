"""Parity of the ldsc-compatible estimator with the reference ldsc code.

``tests/data/ldsc_parity.npz`` holds synthetic inputs and the estimates of
bulik/ldsc's own estimator code (commit 2fdeeb3) on them; it is written by
``scripts/make_ldsc_parity_fixture.py``, which documents the Python 3 port.
Its ``onestep`` r_g case is what ``ldsc --rg`` runs by default and its
``twostep`` case is ``ldsc --rg --two-step 30``; ``ldsc --h2`` runs the
``twostep`` h2 case by default.
"""
from pathlib import Path

import numpy as np
import pytest

from pldsc import ldsc_h2, ldsc_h2_compat, ldsc_rg_compat, ldsc_rg_z

FIXTURE = Path(__file__).resolve().parent / "data" / "ldsc_parity.npz"


@pytest.fixture(scope="module")
def ref():
    with np.load(FIXTURE, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


H2_CASES = {"twostep": {}, "onestep": {"twostep": None}, "fixed": {"constrain_intercept": 1.0}}
RG_CASES = {"twostep": {"twostep": 30.0}, "onestep": {}, "fixed": {"constrain_intercept": 0.0}}


@pytest.mark.parametrize("case", sorted(H2_CASES))
def test_h2_matches_reference_ldsc(ref, case):
    r = ldsc_h2_compat(ref["z1"] ** 2, ref["ld"], ref["N1"], m_snps=float(ref["M"]), w_ld=ref["w_ld"],
                       **H2_CASES[case])
    np.testing.assert_allclose([r.h2, r.h2_se, r.intercept, r.intercept_se], ref[f"h2_{case}"],
                               rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("case", sorted(RG_CASES))
def test_rg_matches_reference_ldsc(ref, case):
    r = ldsc_rg_compat(ref["z1"], ref["z2"], ref["ld"], ref["N1"], ref["N2"], m_snps=float(ref["M"]),
                       w_ld=ref["w_ld"], **RG_CASES[case])
    got = [r.rg, r.rg_se, r.gcov, r.gcov_intercept, r.gcov_intercept_se, *r.h2, r.gcov_se, *r.h2_se]
    np.testing.assert_allclose(got, ref[f"rg_{case}"], rtol=1e-9, atol=1e-12)


def test_public_entry_points_dispatch_and_guard(ref):
    chisq, ell, N, M = ref["z1"] ** 2, ref["ld"], ref["N1"], float(ref["M"])
    a = ldsc_h2(chisq, ell, N, m_snps=M, ldsc_compat=True, w_ld=ref["w_ld"])
    assert a.h2 == pytest.approx(ref["h2_twostep"][0], rel=1e-12)
    b = ldsc_rg_z(ref["z1"], ref["z2"], ell, N, ref["N2"], m_snps=M, ldsc_compat=True, w_ld=ref["w_ld"])
    assert b.rg == pytest.approx(ref["rg_onestep"][0], rel=1e-12)          # ldsc --rg runs one-step
    with pytest.raises(ValueError, match="m_snps"):
        ldsc_h2(chisq, ell, N, ldsc_compat=True)
    with pytest.raises(ValueError, match="w_ld"):
        ldsc_h2(chisq, ell, N, m_snps=M, w_ld=ref["w_ld"])
    with pytest.raises(ValueError, match="n_iter"):
        ldsc_h2(chisq, ell, N, m_snps=M, ldsc_compat=True, n_iter=3)
    # Default mode is unchanged: 100 blocks, one-step, no w_ld.
    default = ldsc_h2(chisq, ell, N, m_snps=M)
    assert default.h2 == pytest.approx(ldsc_h2(chisq, ell, N, m_snps=M, n_blocks=100).h2)
    assert default.h2_se == pytest.approx(ldsc_h2(chisq, ell, N, m_snps=M, n_blocks=100).h2_se)


def test_h2_compat_dispatch_defaults_to_200_blocks():
    ell = np.linspace(1., 5., 400)
    y = 1. + .2 * ell + np.random.default_rng(42).uniform(-.5, .5, ell.size)
    args = y, ell, 10000
    fit = ldsc_h2(*args, m_snps=10000, ldsc_compat=True)
    assert fit == ldsc_h2_compat(*args, m_snps=10000, n_blocks=200)
    assert fit.h2_se != pytest.approx(ldsc_h2_compat(*args, m_snps=10000, n_blocks=100).h2_se)


@pytest.mark.parametrize("scale1,scale2", [(1., 1e156), (1e156, 1.), (1e156, 1e156)])
def test_compat_rejects_overflow_before_constant_shortcut(scale1, scale2):
    ell = np.arange(1., 9.)
    with np.errstate(over="raise"), pytest.raises(ValueError, match="finite regression statistics"):
        ldsc_rg_compat(ell * scale1, ell * scale2, ell, 10000, 10000, m_snps=10000, n_blocks=4)


def test_compat_large_sample_sizes_preserve_self_correlation():
    ell = np.tile([1., 2., 3., 5.], 4)
    z = np.sqrt(1. + .25 * ell)
    with np.errstate(over="raise"):
        fit = ldsc_rg_compat(z, z, ell, 1e160, 1e160, m_snps=1e160, n_blocks=4)
    np.testing.assert_allclose([fit.rg, fit.rg_se, fit.gcov], [1., 0., .25], rtol=0, atol=1e-14)


def test_two_step_drops_large_chi_squares_from_the_intercept_only(ref):
    chisq = ref["z1"] ** 2
    assert np.sum(chisq >= 30) > 0
    full = ldsc_h2_compat(chisq, ref["ld"], ref["N1"], m_snps=float(ref["M"]), w_ld=ref["w_ld"])
    one = ldsc_h2_compat(chisq, ref["ld"], ref["N1"], m_snps=float(ref["M"]), w_ld=ref["w_ld"], twostep=None)
    assert full.intercept != pytest.approx(one.intercept)


def test_rg_defaults_follow_ldsc_rg_and_refuse_two_step_with_fixed_intercept(ref):
    # ldsc --rg applies its two-step default only to --h2: estimate_rg tests
    # ``intercept_h2 is None`` after turning it into a list. Through the ldsc
    # CLI on this fixture (2026-11-23): --rg 0.3924, --rg --two-step 30 0.3284.
    kw = dict(m_snps=float(ref["M"]), w_ld=ref["w_ld"])
    default = ldsc_rg_compat(ref["z1"], ref["z2"], ref["ld"], ref["N1"], ref["N2"], **kw)
    assert default.rg == pytest.approx(0.3924, abs=5e-5) and default.rg_se == pytest.approx(0.0900, abs=5e-5)
    assert default.h2[0] == pytest.approx(ref["h2_onestep"][0], rel=1e-9)   # the rg log's h2 is one-step too
    two = ldsc_rg_compat(ref["z1"], ref["z2"], ref["ld"], ref["N1"], ref["N2"], twostep=30, **kw)
    assert two.rg == pytest.approx(0.3284, abs=5e-5)
    assert two.h2[0] == pytest.approx(ref["h2_twostep"][0], rel=1e-9)
    with pytest.raises(ValueError, match="fixed cross-trait intercept"):
        ldsc_rg_compat(ref["z1"], ref["z2"], ref["ld"], ref["N1"], ref["N2"], twostep=30,
                       constrain_intercept=0.0, **kw)


@pytest.mark.parametrize("one_block", [False, True])
def test_compat_nearly_flat_full_fit_or_deletion_keeps_the_slope(one_block):
    # The uncentered normal equations can lose the entire signal in float64.
    ld = 100. * (1. + np.linspace(-1e-7, 1e-7, 400))
    if one_block:
        ld[:40] = 50.
    for cutoff in (None, 30.):
        fit = ldsc_h2_compat(1. + .1 * ld / 100., ld, 1e5, m_snps=1e7, n_blocks=10, twostep=cutoff)
        np.testing.assert_allclose([fit.h2, fit.intercept, fit.h2_se, fit.intercept_se],
                                   [.1, 1., 0., 0.], atol=2e-7, rtol=0)


def test_compat_clips_only_the_working_heritability():
    ell = np.tile([1., 2., 3., 4.], 4)
    y = 1. + 2. * ell + (ell == 2.)
    kw = dict(m_snps=10000, n_blocks=4)
    # Every fixed-intercept fit has slope > 1, so the weights use h² = 1.
    fit = ldsc_h2_compat(y, ell, 10000, constrain_intercept=1., **kw)
    w = 1. / (ell * (1. + ell)**2)
    assert fit.h2 > 1.
    assert fit.h2 == pytest.approx((w * ell) @ (y - 1.) / (w @ ell**2), rel=1e-12)
    # The negative step-one slope gives weights proportional to 1 / ell.
    y = .9 - .1 * ell + .1 * (ell == 2.)
    fit = ldsc_h2_compat(y, ell, 10000, twostep=30., **kw)
    slope, intercept = np.polyfit(ell, y, 1, w=1. / np.sqrt(ell))
    assert slope < 0.
    assert fit.intercept == pytest.approx(intercept, rel=1e-12)


@pytest.mark.parametrize("sign", [-1., 1.])
def test_compat_clips_marginals_and_covariance_in_cross_weights(sign):
    ell = np.tile([1., 2., 3., 4.], 4)
    z = np.sqrt(1. + 2. * ell + (ell == 2.))
    kw = dict(m_snps=10000, n_blocks=4)
    marginal = ldsc_h2_compat(z*z, ell, 10000, twostep=None, **kw)
    fit = ldsc_rg_compat(z, sign * z, ell, 10000, 10000, constrain_intercept=0., **kw)
    assert min(fit.h2) > 1. and sign * fit.gcov > 1.
    # Both clipped marginal slopes are one, and the clipped cross slope is ±1.
    w = 1. / (ell * ((marginal.intercept + ell)**2 + ell**2))
    assert fit.gcov == pytest.approx(sign * ((w * ell) @ (z*z)) / (w @ ell**2), rel=1e-12)


def test_compat_rejects_nonpositive_working_variances_and_weights():
    ell = np.tile(np.repeat([1., 2., 3.], 2), 4)
    z1 = (ell == 3.).astype(float)
    z2 = np.sqrt(1. + .2 * ell) * np.tile([1., -1.], 12)
    kw = dict(m_snps=10000, n_blocks=4)
    with np.errstate(all="raise"):
        with pytest.raises(ValueError, match="cross-trait.*variance"):
            ldsc_rg_compat(z1, z2, ell, 10000, 10000, **kw)
        with pytest.raises(ValueError, match="heritability.*variance"):
            ldsc_h2_compat(ell - 1., ell, 10000, constrain_intercept=-1., **kw)
        with pytest.raises(ValueError, match="heritability.*weight"):
            ldsc_h2_compat(ell, ell, 10000, constrain_intercept=1e100,
                           w_ld=np.full_like(ell, 1e200), **kw)


def test_constant_marginal_does_not_identify_rg():
    ell = np.arange(1., 1001.)
    z = np.ones_like(ell)
    fit = ldsc_rg_compat(z, z, ell, 1e5, 1e5, m_snps=1e6, n_blocks=4)
    assert fit.h2 == (0., 0.)
    assert np.isnan(fit.rg) and np.isnan(fit.rg_se)
    # A small but nonzero slope is not a constant response.
    z = np.sqrt(1. + 1e-14 * ell)
    fit = ldsc_rg_compat(z, z, ell, 1e5, 1e5, m_snps=1e6, n_blocks=4)
    assert min(fit.h2) > 0 and np.isfinite(fit.rg_se)


def test_constant_retained_marginal_invalidates_rg_se():
    ell = np.tile([1., 2.], 6)
    z1 = np.ones_like(ell)
    z1[1:4:2] = 1.25  # Dropping the first block leaves chi-square exactly one.
    z2 = np.sqrt(1. + .2 * ell)
    fit = ldsc_rg_compat(z1, z2, ell, 1e5, 1e5, m_snps=1e5, n_blocks=3)
    assert np.isfinite(fit.rg) and np.isnan(fit.rg_se)
    # The marginal delete slopes are 0, 9/32, 9/32.
    assert fit.h2_se[0] == pytest.approx(3/16)


def test_constant_cross_response_respects_two_step_rows():
    ell = np.arange(1., 13.)
    z1 = np.tile([8., .5, 1., 2.], 3)
    # The cross response is constant, but only nine rows enter step one.
    kw = dict(m_snps=1e5, twostep=30)
    fit = ldsc_rg_compat(z1, 1/z1, ell, 1e5, 1e5, n_blocks=5, **kw)
    assert (fit.gcov, fit.gcov_intercept, fit.gcov_se) == (0., 1., 0.)
    with pytest.raises(ValueError, match="More blocks"):
        ldsc_rg_compat(z1, 1/z1, ell, 1e5, 1e5, n_blocks=10, **kw)


def test_zero_trait_with_fixed_zero_cross_intercept():
    ell = np.arange(1., 13.)
    z = np.zeros_like(ell)
    with np.errstate(all="raise"):
        fit = ldsc_rg_compat(z, np.sqrt(1. + .2 * ell), ell, 1e5, 1e5,
                             m_snps=1e5, n_blocks=3, constrain_intercept=0.)
    assert fit.h2[0] == fit.gcov == fit.gcov_se == 0.
    assert np.isnan(fit.rg) and np.isnan(fit.rg_se)


def test_zero_chisq_below_cutoff_uses_exact_first_step():
    ell = np.tile([2., 4., 6., 8.], 32)
    y = np.tile([0., 0., 0., 36.], 32)
    kw = dict(m_snps=2**20, n_blocks=4)
    with np.errstate(divide="raise"):
        fit = ldsc_h2_compat(y, ell, 2**20, **kw)
    # Intercept zero makes step-two weights proportional to 1/ell³ at N=M.
    assert fit.h2 == pytest.approx(np.sum(y / ell**2) / np.sum(1. / ell))
    assert fit.intercept == fit.intercept_se == 0.
    ell[32:] = 4.  # Removing block one destroys identification below the cutoff.
    singular = ldsc_h2_compat(y, ell, 2**20, **kw)
    assert np.isfinite(singular.h2)
    assert np.isnan(singular.h2_se) and np.isnan(singular.intercept_se)


def test_balanced_marginal_in_both_stages_leaves_rg_undefined():
    ell = np.repeat([1., 2., 3., 5., 8.], 40)
    z = np.tile(np.repeat([.5, -.5, 1.5, -1.5], 10), 5)
    fit = ldsc_rg_compat(z, np.sqrt(1. + .25 * ell), ell, 10000, 10000,
                         m_snps=10000, n_blocks=5, twostep=30)
    assert fit.h2[0] == 0.
    assert np.isnan(fit.rg) and np.isnan(fit.rg_se)


def test_two_step_rounding_of_balanced_mean_does_not_identify_rg():
    # Mean chi-square 1601/1536 at every level rounds down in binary64.
    ell = np.repeat([1., 2., 3., 5.], 3)
    z = np.tile([1., 33/32, 33/32], 4)
    kw = dict(m_snps=2**20, n_blocks=4, twostep=30)
    fit = ldsc_rg_compat(z, np.sqrt(1. + .25 * ell), ell, 2**20, 2**20, **kw)
    assert fit.h2[0] == fit.h2_se[0] == 0.
    assert np.isnan([fit.rg, fit.rg_se]).all()
    # A coherent change of one ulp per LD unit still carries information.
    eps = np.finfo(float).eps
    tiny = ldsc_h2_compat(1. + eps * ell, ell, 2**20, **kw)
    assert tiny.h2 == pytest.approx(eps, rel=1e-12, abs=0.)


@pytest.mark.parametrize("cutoff", [None, 30.])
def test_compat_balanced_marginal_is_order_independent(cutoff):
    ell = np.repeat([2., 3., 4.], 600)
    z2 = np.sqrt(1. + .25 * ell)
    for z in (np.tile(np.repeat([1., 1.5], 300), 3), np.tile([1., 1.5], 900)):
        for blocks in (3, 200):
            fit = ldsc_rg_compat(z, z2, ell, 2**20, 2**20, m_snps=2**20,
                                 n_blocks=blocks, twostep=cutoff)
            assert fit.h2[0] == 0.
            assert np.isnan([fit.rg, fit.rg_se]).all()
            if blocks == 3:  # Every deletion retains two balanced LD levels.
                assert fit.h2_se[0] == 0.
