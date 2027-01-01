"""Checks of the Cochran's Q simulation: exact scores, the rotation and the stacked fit."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from q_heterogeneity_sim import BLOCK, draw_z, fit, jk_se, ld_scores  # noqa: E402
from q_model import correlation, weights_vary, zq_design, zq_moments  # noqa: E402


def panels(rng, blocks=3, n=(60, 75)):
    out = []
    for size in n:
        X = rng.normal(size=(blocks, size, BLOCK)).cumsum(axis=2)        # correlated neighbours
        X = (X - X.mean(axis=1, keepdims=True)) / X.std(axis=1, keepdims=True)
        out.append(X.astype(np.float32))
    return out


def test_scores_match_direct_block_correlations():
    XE, XF = panels(np.random.default_rng(3))
    lEE, lFF, lEF = ld_scores(XE, XF, chunk=2)
    RE = np.einsum("bni,bnj->bij", XE, XE, dtype=np.float64) / XE.shape[1]
    RF = np.einsum("bni,bnj->bij", XF, XF, dtype=np.float64) / XF.shape[1]
    np.testing.assert_allclose(lEE, (RE ** 2).sum(-1).ravel(), rtol=1e-5)
    np.testing.assert_allclose(lFF, (RF ** 2).sum(-1).ravel(), rtol=1e-5)
    np.testing.assert_allclose(lEF, (RE * RF).sum(-1).ravel(), rtol=1e-5, atol=1e-5)
    corrected = ld_scores(XE, XF, correct=True)[0]
    np.testing.assert_allclose(corrected, (RE ** 2 - (1 - RE ** 2) / (XE.shape[1] - 2)).sum(-1).ravel(), rtol=1e-5)


def test_association_statistics_have_the_block_ld_as_covariance():
    rng = np.random.default_rng(5)
    X = panels(rng, blocks=1, n=(400,))[0][:, :, :6].repeat(BLOCK // 6, axis=2)[:, :, :BLOCK]
    X = np.ascontiguousarray(np.concatenate([X, X[:, :, :BLOCK - X.shape[2]]], axis=2))
    R = (X[0].T @ X[0]).astype(np.float64) / X.shape[1]
    beta = np.zeros((1, BLOCK), dtype=np.float32)
    beta[0, 0] = 0.02
    z = np.array([draw_z(X, beta, 5_000.0, rng) for _ in range(4_000)])
    np.testing.assert_allclose(z.mean(0)[:6], np.sqrt(5_000.0) * R[:6, 0] * 0.02, atol=0.06)
    np.testing.assert_allclose(np.cov(z[:, :6].T), R[:6, :6], atol=0.08)


def test_pooled_statistic_and_q_are_a_rotation_of_the_strata():
    rng = np.random.default_rng(7)
    zE, zF = rng.normal(size=(2, 500))
    seE, seF = rng.uniform(0.01, 0.2, (2, 500))
    wE, wF = 1 / seE ** 2, 1 / seF ** 2
    cE, cF = np.sqrt(wE / (wE + wF)), np.sqrt(wF / (wE + wF))
    Z, Q = cE * zE + cF * zF, (cF * zE - cE * zF) ** 2
    np.testing.assert_allclose(Z ** 2 + Q, zE ** 2 + zF ** 2)
    bE, bF = zE * seE, zF * seF                                  # the inverse-variance meta-analysis itself
    pooled = (wE * bE + wF * bF) / (wE + wF)
    np.testing.assert_allclose(Z, pooled * np.sqrt(wE + wF))
    np.testing.assert_allclose(Q, wE * (bE - pooled) ** 2 + wF * (bF - pooled) ** 2)


def test_stacked_fit_recovers_exact_moments_and_deletes_whole_groups():
    rng = np.random.default_rng(11)
    n, starts = 400, np.arange(0, 400, 40)
    cE = np.sqrt(rng.uniform(0.3, 0.9, n))
    cF = np.sqrt(1 - cE ** 2)
    xE, xF, xX = rng.uniform(1, 9, (3, n))
    one, zero = np.ones(n), np.zeros(n)
    XZ = np.column_stack((one, zero, cE ** 2 * xE, cF ** 2 * xF, 2 * cE * cF * xX))
    XQ = np.column_stack((zero, one, cF ** 2 * xE, cE ** 2 * xF, -2 * cE * cF * xX))
    truth = np.array([1.0, 1.1, 0.3, 0.2, 0.15])
    w = rng.uniform(0.5, 2, n)
    full, dele = fit([(XZ, XZ @ truth, w), (XQ, XQ @ truth, w)], starts)
    np.testing.assert_allclose(full, truth, atol=1e-9)
    np.testing.assert_allclose(dele, np.tile(truth, (starts.size, 1)), atol=1e-8)
    noisy = XZ @ truth + rng.normal(size=n)
    _, dele = fit([(XZ[:, [0, 2, 3, 4]], noisy, w)], starts)
    keep = np.arange(n) >= 40
    A = XZ[keep][:, [0, 2, 3, 4]] * np.sqrt(w[keep, None])
    direct = np.linalg.lstsq(A, noisy[keep] * np.sqrt(w[keep]), rcond=None)[0]
    np.testing.assert_allclose(dele[0], direct, atol=1e-8)
    assert jk_se(dele).shape == (4,)


MINI = Path(__file__).resolve().parents[1] / "examples" / "mini" / "chr22_ldscores.npz"


def test_correlation_checks_each_variance_in_points_and_deletions():
    assert np.isnan(correlation(.15, -.1, -.4))
    deleted = correlation(.15, [.1, -.1, .1, 0, np.inf], [.4, -.4, -.4, .4, .4])
    np.testing.assert_allclose(deleted, [.75, np.nan, np.nan, np.nan, np.nan])
    assert np.isnan(jk_se(deleted[:2]))


def _expected_fit(XZ, XQ, yZ, yQ, dW):
    """Weighted least squares on exact moments, with the LDSC weights at the truth."""
    wz, wq = 1.0 / (dW * yZ ** 2), 1.0 / (dW * yQ ** 2)
    A = (XZ * wz[:, None]).T @ XZ + (XQ * wq[:, None]).T @ XQ
    b = (XZ * wz[:, None]).T @ yZ + (XQ * wq[:, None]).T @ yQ
    return np.linalg.solve(A, b)


def _chr22_asthma_like():
    """chr22 EUR/EAS example scores with the GBMI asthma sizes and strata estimates."""
    d = np.load(MINI, allow_pickle=False)
    S, V, maf, av = d["scores"], d["variances"], d["maf"], d["available"]
    e, f = 0, 2                                                    # EUR, EAS
    sel = av[e] & av[f] & (maf[e] >= 0.05) & (maf[f] >= 0.05)
    lE, lF, lX = S[e, e][sel], S[f, f][sel], S[e, f][sel]
    NE, NF = 354909.05, 61243.12                                   # report/asthma_heterogeneity.json
    M = 1664534 * lE.mean() / 23.7949                              # match the asthma per-SNP signal
    x = (NE * lE / M, NF * lF / M, np.sqrt(NE * NF) * lX / M)
    return x, (NE * V[e][sel], NF * V[f][sel]), (NE, NF), np.maximum(lE, 1.0)


def test_shared_intercepts_leak_under_inverse_variance_weights_and_three_do_not():
    (xE, xF, xX), (wE, wF), _, dW = _chr22_asthma_like()
    assert xE.size == 6415
    cE, cF = np.sqrt(wE / (wE + wF)), np.sqrt(wF / (wE + wF))
    hE, hF, g = 0.1451, 0.1976, 0.1250
    yZ, yQ = zq_moments(cE, cF, xE, xF, xX, hE, hF, g, aE=1.076, aF=0.983)
    XZ, XQ, form = zq_design(cE, cF, xE, xF, xX, "shared")
    shared = _expected_fit(XZ, XQ, yZ, yQ, dW)
    assert form == "shared"
    np.testing.assert_allclose(shared[-1] / g - 1.0, -0.0936, atol=0.001)     # -9.4% of g
    np.testing.assert_allclose(shared[:2], [1.060, 0.997], atol=0.001)       # close to the asthma fit's 1.063, 0.996
    XZ, XQ, form = zq_design(cE, cF, xE, xF, xX, "three")
    three = _expected_fit(XZ, XQ, yZ, yQ, dW)
    assert form == "three"
    np.testing.assert_allclose(three, [1.076, 0.983, 0.0, hE, hF, g], atol=1e-9)
    # Equal intercepts: no leak in either form.
    yZ, yQ = zq_moments(cE, cF, xE, xF, xX, hE, hF, g)
    XZ, XQ, _ = zq_design(cE, cF, xE, xF, xX, "shared")
    np.testing.assert_allclose(_expected_fit(XZ, XQ, yZ, yQ, dW)[-1], g, rtol=1e-9)


def test_sample_size_weights_have_no_leak_and_three_falls_back_to_shared():
    (xE, xF, xX), _, (NE, NF), dW = _chr22_asthma_like()
    n = xE.size
    cE, cF = np.full(n, np.sqrt(NE / (NE + NF))), np.full(n, np.sqrt(NF / (NE + NF)))
    assert not weights_vary(cE)
    yZ, yQ = zq_moments(cE, cF, xE, xF, xX, 0.1451, 0.1976, 0.1250, aE=1.076, aF=0.983)
    XZ, XQ, form = zq_design(cE, cF, xE, xF, xX, "three")
    assert form == "shared" and XZ.shape[1] == 5
    est = _expected_fit(XZ, XQ, yZ, yQ, dW)
    np.testing.assert_allclose(est[-3:], [0.1451, 0.1976, 0.1250], rtol=1e-9)


def test_unequal_intercept_arm_runs_and_reports_both_forms():
    from q_heterogeneity_sim import part1_cell
    rng = np.random.default_rng(13)
    XE, XF = panels(rng, blocks=200, n=(24, 26))
    P = {"XE": XE, "XF": XF, "sdE": rng.uniform(0.2, 0.7, 200 * BLOCK), "sdF": rng.uniform(0.2, 0.7, 200 * BLOCK)}
    P["scores"] = ld_scores(XE, XF)
    P["N"] = 2_000.0
    out = part1_cell(P, 0.85, 0.74, "inf", 2, np.random.default_rng(1), intE=1.08)
    assert out["ZQ3_intercept_form"] == "three" and out["stratum_intercepts"] == [1.08, 1.0]
    for key in ("strata", "ZQ", "ZQ3", "Z"):
        assert np.isfinite(out[key]["g_mean"])


def test_tied_deviations_enter_both_covariance_terms():
    from q_heterogeneity_sim import part2_cell
    rng = np.random.default_rng(42)
    xe, xf = panels(rng, blocks=6)
    panel = dict(XE=xe, XF=xf, scores=ld_scores(xe, xf), N=50000)
    f, g = np.array([.5, .3, .2]), np.array([.6, .4])
    s = np.array([1., .8, 1.2])
    out = part2_cell(panel, .5, f, g, .8, .9, 2, rng, shared_pair=True, scales=s**2)
    r = .8 + .2 * np.eye(3)
    r[0, 1] = r[1, 0] = 1
    v = f * s
    expected = .9 * .8 * v.sum() / np.sqrt((v @ r @ v) * (g @ (.8 + .2 * np.eye(2)) @ g))
    np.testing.assert_allclose(out["naive_truth"], expected)


def test_pair_correlation_excludes_nonpositive_cohort_variance():
    import q_model
    assert hasattr(q_model, "pair_correlation")
    values = q_model.pair_correlation(np.array([.1, -.2, .2, .2]), np.array([.1, .1, -.2, np.inf]))
    np.testing.assert_allclose(values, [.5, np.nan, np.nan, np.nan])
    assert np.isnan(jk_se(values[:2]))


def test_three_intercepts_require_identified_covariance_in_points_and_deletions():
    rng = np.random.default_rng(20261219)
    u = rng.uniform(1, 4, 400)
    starts = np.arange(0, u.size, 40)
    truth = np.array([1., 1., 0., .3, .3, .2])
    w = rng.uniform(.5, 1., u.size)

    def inputs(delta):
        v = u / (u + 1) * (1 + delta)
        a, b = np.sqrt(u / (u + v)), np.sqrt(v / (u + v))
        X, Y, form = zq_design(a, b, u, v, np.sqrt(u * v))
        assert form == "three"
        return [(X, X @ truth, w), (Y, Y @ truth, w)]

    # Shares vary, but the g column equals twice the intercept difference.
    with np.testing.assert_raises(np.linalg.LinAlgError):
        fit(inputs(0.), starts)
    delta = rng.uniform(-.01, .01, u.size)
    point, deleted = fit(inputs(delta * (np.arange(u.size) < 40)), starts)
    np.testing.assert_allclose(point[-1], truth[-1], atol=1e-8)
    np.testing.assert_allclose(deleted[1:, -1], truth[-1], atol=1e-8)
    assert np.isnan(deleted[0, -1]) and np.isnan(jk_se(deleted[:, -1]))

    # Weak but identifiable even when the normal equations lose precision.
    point, deleted = fit(inputs(delta * 1e-6), starts)
    np.testing.assert_allclose(point[-1], truth[-1], atol=1e-6)
    np.testing.assert_allclose(deleted[:, -1], truth[-1], atol=1e-6)


def test_shared_intercepts_require_identified_covariance():
    rng = np.random.default_rng(20261222)
    u = rng.uniform(1, 4, 400)
    starts = np.arange(0, u.size, 40)
    truth = np.array([1., 1., .3, .3, .2])
    w = rng.uniform(.5, 1., u.size)

    def inputs(v):
        X, Y, form = zq_design(np.sqrt(.85), np.sqrt(.15), u, v, np.sqrt(u * v))
        assert form == "shared"
        return [(X, X @ truth, w), (Y, Y @ truth, w)]

    # Constant weights and proportional scores leave rank 4 of 5.
    with np.testing.assert_raises(np.linalg.LinAlgError):
        fit(inputs(2 * u), starts)
    point, deleted = fit(inputs(2 * u * (1 + rng.uniform(-.1, .1, u.size) * (np.arange(u.size) < 40))), starts)
    np.testing.assert_allclose(point[-1], truth[-1], atol=1e-8)
    np.testing.assert_allclose(deleted[1:, -1], truth[-1], atol=1e-8)
    assert np.isnan(deleted[0, -1])


@pytest.mark.parametrize("identified", [False, True])
def test_z_only_design_checks_rank_for_points_and_deletions(identified):
    rng = np.random.default_rng(42)
    n = 120
    starts = np.arange(0, n, 30)
    u, v, perturbation = rng.uniform(1., 3., (3, n))
    w = rng.uniform(.5, 1., n)
    target = np.array([1., .3, .2, .15])
    X = np.column_stack((np.ones(n), u, v, u + v))
    if not identified:
        with np.testing.assert_raises(np.linalg.LinAlgError):
            fit([(X, X @ target, w)], starts)
        return
    X[:30, -1] += perturbation[:30]
    fitted, deleted = fit([(X, X @ target, w)], starts)
    np.testing.assert_allclose(fitted, target, atol=1e-8)
    np.testing.assert_allclose(deleted[1:], np.tile(target, (3, 1)), atol=1e-8)
    assert np.isnan(deleted[0]).all()
    assert np.isnan(jk_se(deleted)).all()


def test_simulation_json_uses_null_for_unavailable_results(tmp_path, monkeypatch):
    import q_heterogeneity_sim as sim

    xe, xf = panels(np.random.default_rng(8))
    x = dict(E=xe, F=xf, Egen=xe, Fgen=xf, Eref=xe, Fref=xf)
    sd = {key: np.ones(value.shape[0] * BLOCK) for key, value in x.items()}
    monkeypatch.setattr(sim.GK, "read_superpops", lambda p: None)
    monkeypatch.setattr(sim, "panel", lambda *args: (x, sd))
    monkeypatch.setattr(sim, "part1_cell", lambda *args: {"rho": [float("nan"), float("inf"), -.5], "invalid": 2})
    dest = tmp_path / "out.json"
    monkeypatch.setattr(sys, "argv", ["sim", "--quick", "--out", str(dest), "--cells", "^P1 EUR-EAS share 0.85 rho 1.0 inf$"])
    sim.main()

    def reject_constant(token):
        pytest.fail(f"invalid JSON token {token}")

    result = json.loads(dest.read_text(), parse_constant=reject_constant)
    assert result["P1 EUR-EAS share 0.85 rho 1.0 inf"] == {"rho": [None, None, -.5], "invalid": 2}
