"""Regressions for the numerical and inference defects in the review."""
import gzip
import sys
from pathlib import Path

import numpy as np
import pytest

from pldsc import (cross_ancestry_ld_scores, effective_pair_df, ld_score_regression,
                   meta_ld_scores, meta_weights, pooled_ld_scores, single_reference_bias)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import gbmi_asthma_casualty as G  # noqa: E402
import multiancestry_genome_kappa as GK  # noqa: E402


def test_gbmi_uses_allelign_with_original_selection_and_orientation(tmp_path, monkeypatch):
    header = ("#CHR\tPOS\tREF\tALT\trsid\tall_meta_AF\tinv_var_meta_beta\t"
              "inv_var_meta_sebeta\tN_case\tN_ctrl\tis_strand_flip\tis_diff_AF_gnomAD\n")
    def row(rs, ref="A", alt="C", beta=.2, se=.1, af=.2, flag="no", pos=100):
        return f"1\t{pos}\t{ref}\t{alt}\t{rs}\t{af}\t{beta}\t{se}\t99999\t99999\t{flag}\tno\n"
    all_rows = [row("rs1"), row("rs2", alt="T", se=.2, af=.4),
                row("rs3"), row("rs3", flag="yes"), row("rs4"),
                row("rs5", flag="yes"), row("rs6", af=0),
                row("rs7", se=1), row("rs8", ref="AA")]
    eur_rows = [row("rs1", ref="C", alt="A", beta=-.3, pos=999),
                row("rs2", ref="T", alt="A", beta=-.4),
                row("rs4", ref="T", alt="G"),  # complement only: excluded
                row("rs7", beta=.4, se=1), row("rs9"), row("other")]
    for name, rows in (("all", all_rows), ("eur", eur_rows)):
        with gzip.open(tmp_path / f"{name}.tsv.gz", "wt") as out:
            out.write(header + "".join(rows))
    monkeypatch.setattr(G, "GBMI_DIR", str(tmp_path))
    monkeypatch.setattr(G, "PATTERN", "{}.tsv.gz")
    monkeypatch.setattr(G, "STRATA", {"ALL": "all", "EUR": "eur"})
    ids = np.array([f"rs{i}" for i in range(1, 10)])
    z, n = G.load_gbmi({"rsid": ids})
    np.testing.assert_array_equal(np.flatnonzero(np.isfinite(z[0])), [0, 1, 3, 6])
    np.testing.assert_array_equal(np.flatnonzero(np.isfinite(z[1])), [0, 1, 6])
    np.testing.assert_allclose(z[0, [0, 1, 3, 6]], [2, 1, 2, .2])
    np.testing.assert_allclose(z[1, [0, 1, 6]], [3, 4, .4])
    expected_n = 4 / (np.array([.1, .2, .1, 1.0]) ** 2 * 2 *
                      np.array([.2, .4, .2, .2]) * (1 - np.array([.2, .4, .2, .2])))
    np.testing.assert_allclose(n[0, [0, 1, 3, 6]], expected_n)
    assert n[0, 6] < 0.7 * np.median(expected_n)  # historical rule has no relative-N filter


def test_rank_deficient_covariates_do_not_change_pair_df():
    n = 20
    rng = np.random.default_rng(48)
    a = rng.normal(size=(n, n))
    A = a @ a.T
    c = rng.normal(size=n)
    redundant = np.column_stack((c, c, np.ones((n, 9))))
    assert effective_pair_df(np.eye(n), redundant) == pytest.approx(n - 3)
    assert effective_pair_df(A, redundant) == pytest.approx(effective_pair_df(A, c), rel=1e-12)
    with pytest.raises(ValueError, match="residual degrees"):
        effective_pair_df(np.eye(n), np.eye(n))


def test_wls_nearly_constant_design_and_nonfinite_bias():
    x = 1 + 1e-8 * np.linspace(-1, 1, 200)
    y = 2 + .7 * (x - 1) / 1e-8
    fit = ld_score_regression(y, x, n_blocks=10)
    assert fit.slope == pytest.approx(7e7, rel=1e-10)
    np.testing.assert_allclose(fit.intercept + fit.slope * x, y, atol=2e-8)
    with pytest.raises(ValueError, match="finite"):
        single_reference_bias([1, np.nan, 3], [1, 2, 3])
    with pytest.raises(ValueError, match="finite"):
        single_reference_bias([1, 2, 3], [1, np.inf, 3])


def test_rejects_invalid_correlation_matrix_but_accepts_singular():
    scores = np.ones((3, 3, 1))
    omega = scores / 9
    rho = np.full((3, 3), -.9)
    np.fill_diagonal(rho, 1)
    with pytest.raises(ValueError, match="positive semidefinite"):
        meta_ld_scores(scores, omega, rho=rho)
    assert meta_ld_scores(scores, omega, rho=np.ones((3, 3)))[0] == pytest.approx(1)


def test_pooled_identity_with_and_without_an_extra_covariate():
    rng = np.random.default_rng(420)
    n, m = 1000, 8
    group = np.repeat([0, 1], n)
    c = rng.normal(size=2*n)
    effect = np.array([1.4, 1.2, .7, .4, 0, 0, 0, 0])
    p = 1 / (1 + np.exp(-(-.4 + c[:, None] * effect)))
    geno = rng.binomial(2, p).astype(float)
    scores = cross_ancestry_ld_scores([geno[:n], geno[n:]], np.arange(m),
                                      window_cm=10, finite_sample_correction=False)
    omega, _ = meta_weights([n, n], scores.available, variances=scores.variances, scheme="ivw")
    meta = meta_ld_scores(scores, omega)
    one = pooled_ld_scores(geno, group, np.arange(m), covariates=(group == 1), window_cm=10)
    two = pooled_ld_scores(geno, group, np.arange(m),
                           covariates=np.column_stack((group == 1, c)), window_cm=10)
    np.testing.assert_allclose(one, meta, atol=1e-12)
    assert np.max(np.abs(two - meta)) > .5


def test_joint_jackknife_sufficient_sums_match_brute_refit():
    rng = np.random.default_rng(627)
    m, B, k = 150, 10, 3
    starts = np.arange(0, m, m//B)
    x = rng.uniform(.5, 5, m)
    y = .8 + .3*x + rng.normal(size=m)
    w = rng.uniform(.2, 1, m)
    derivatives = rng.normal(size=(k, m)) * .3
    deltas = rng.normal(size=(B, k)) * .05
    got = G.varying_predictor_deletions(x, y, w, starts, derivatives, deltas)
    expected = []
    for b, lo in enumerate(starts):
        keep = np.ones(m, bool)
        keep[lo:lo+m//B] = False
        xb = x + deltas[b] @ derivatives
        X = np.column_stack([np.ones(keep.sum()), xb[keep]])
        beta = np.linalg.lstsq(X*np.sqrt(w[keep, None]), y[keep]*np.sqrt(w[keep]), rcond=None)[0]
        expected.append(beta[1])
    np.testing.assert_allclose(got, expected, atol=1e-12)


def test_bracket_respects_estimated_and_deleted_correlations():
    rho = np.eye(5)
    usable = np.eye(5, dtype=bool)
    rho[0, 2] = rho[2, 0] = .755
    usable[0, 2] = usable[2, 0] = True
    deleted = np.repeat(rho[None, :, :], 2, axis=0)
    deleted[0, 0, 2] = deleted[0, 2, 0] = .74
    upper = G.largest_psd_bracket(rho, usable, deleted)
    assert .89 < upper < .92
    for matrix in (rho, *deleted):
        assert np.linalg.eigvalsh(np.where(usable, matrix, upper))[0] >= -1e-10
        assert np.linalg.eigvalsh(np.where(usable, matrix, 1))[0] < 0


def test_cache_binding_rejects_mixed_or_changed_maps(tmp_path, monkeypatch):
    out, maps = tmp_path / "out", tmp_path / "maps"
    out.mkdir(); maps.mkdir()
    prefix = tmp_path / "panel"
    for ext in GK.CHECKSUMS:
        Path(f"{prefix}.{ext}").write_bytes(ext.encode())
    for c in range(1, 23):
        (maps / f"chr{c}.b37.gmap.gz").write_bytes(f"map{c}".encode())
    monkeypatch.setattr(GK, "OUT", str(out))
    monkeypatch.setattr(GK, "MAPS", str(maps))
    monkeypatch.setattr(GK, "BFILE", str(prefix))
    import hashlib
    hashes = {k: GK.sha256(f"{prefix}.{k}") for k in GK.CHECKSUMS}
    data = hashlib.sha256("".join(hashes[k] for k in sorted(hashes)).encode()).hexdigest()
    for c in range(1, 23):
        np.savez(out / f"chr{c}.npz", config=np.array(GK.config(data, c)),
                 scores=np.ones((5, 5, 1)), available=np.ones((5, 1), bool),
                 variances=np.ones((5, 1)), maf=np.full((5, 1), .2),
                 maf_full=np.array([.2]), pos=np.array([c]), rsid=np.array([f"rs{c}"]),
                 n_reference=np.array(1))
    assert G.load_scores()["M"] == 22
    (maps / "chr7.b37.gmap.gz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="chr7"):
        G.load_scores()
    for c in range(1, 23):
        path = out / f"chr{c}.npz"
        with np.load(path, allow_pickle=False) as d:
            payload = {key: d[key] for key in d.files if key != "config"}
        np.savez(path, config=np.array(GK.legacy_config(data)), **payload)
    with pytest.raises(ValueError, match="legacy"):
        G.load_scores()
    assert G.load_scores(allow_legacy=True)["M"] == 22


def _float64_tiled_lowrank_scores(U, scale):
    """The tiled low-rank path as it was, every tile widened to float64."""
    m, rank = U.shape
    score = np.zeros(m)
    for a in range(0, rank, 512):
        for b in range(a, rank, 512):
            gram = np.zeros((min(512, rank-a), min(512, rank-b)))
            for start in range(0, m, 512):
                left = np.asarray(U[start:start+512, a:a+512], dtype=float)
                right = left if a == b else np.asarray(U[start:start+512, b:b+512], dtype=float)
                gram += left.T @ right
            gram *= scale**2
            for start in range(0, m, 512):
                left = np.asarray(U[start:start+512, a:a+512], dtype=float)
                right = left if a == b else np.asarray(U[start:start+512, b:b+512], dtype=float)
                score[start:start+512] += np.einsum("ij,ij->i", left @ gram, right) * (scale**2 if a == b else 2 * scale**2)
    diag = np.einsum("ij,ij->i", U, U, dtype=np.float64) * scale**2
    return score + (1.0 - diag**2)


def _lowrank_factor(m, rank, values, seed):
    rng = np.random.default_rng(seed)
    if values == "float32":
        U = rng.normal(size=(m, rank)).astype(np.float32)
        return U / np.float32(1.01 * np.sqrt(np.max(np.sum(U.astype(float)**2, axis=1)))), 1.0
    if values == "extreme":
        U = rng.choice(np.array([-127, 127], dtype=np.int8), size=(m, rank))
        U[:, 0] = 127  # each 512-row tile's self product reaches 512 * 127**2
    else:
        U = rng.integers(-127, 128, size=(m, rank), dtype=np.int8)
    return U, 1.0 / (127.0 * np.sqrt(rank))


@pytest.mark.parametrize("m,rank,values,exact_rows", [
    (512, 1, "extreme", None), (512, 3, "extreme", None), (1030, 517, "extreme", None),
    (1030, 517, "uniform", None), (2101, 3, "extreme", None), (1, 1, "extreme", None), (700, 40, "uniform", 7),
    (1030, 517, "float32", None)],
    ids=["bound-rank1", "bound-rank3", "ragged-extreme", "ragged-uniform", "past-float32-exact-height", "single-row",
         "split-tiles", "float32-factor"])
def test_int8_lowrank_gram_tiles_match_the_float64_path(monkeypatch, m, rank, values, exact_rows):
    import importlib
    from pldsc import LowRankLD, ld_scores
    module = importlib.import_module("pldsc.ld_scores")
    monkeypatch.setattr(module, "_LD_SCORE_WORK_BYTES", 1)
    if exact_rows is not None:
        monkeypatch.setattr(module, "_F32_EXACT_ROWS", exact_rows, raising=False)
    U, scale = _lowrank_factor(m, rank, values, seed=m + rank)
    got = ld_scores([(LowRankLD(U, scale), np.arange(m))])
    assert got.tobytes() == _float64_tiled_lowrank_scores(U, scale).tobytes()


def test_int8_lowrank_gram_tiles_are_formed_in_float32(monkeypatch):
    import importlib
    from pldsc import LowRankLD, ld_scores
    module = importlib.import_module("pldsc.ld_scores")
    requested = []

    class Spy:
        def __getattr__(self, name):
            return getattr(np, name)

        def asarray(self, a, dtype=None, **kwargs):
            if dtype is not None:
                requested.append((np.asarray(a).dtype, np.dtype(dtype)))
            return np.asarray(a, dtype=dtype, **kwargs)

    monkeypatch.setattr(module, "_LD_SCORE_WORK_BYTES", 1)
    monkeypatch.setattr(module, "np", Spy())
    U, scale = _lowrank_factor(1030, 517, "extreme", seed=3)
    ld_scores([(LowRankLD(U, scale), np.arange(1030))])
    assert (np.dtype(np.int8), np.dtype(np.float32)) in requested
    requested.clear()
    U, _ = _lowrank_factor(1030, 517, "float32", seed=3)
    ld_scores([(LowRankLD(U), np.arange(1030))])
    assert requested and {d for _, d in requested} == {np.dtype(np.float64)}


# ----------------------------------------------------------------------------
# Review of 2026-12-14 (outputs/reviews/PLDSC/2026-12-14-methods).

def _target_h2_inputs(tmp_path, m=240):
    """A reference with chi-square means 1 + 0.1 N ell / M exactly (h2 0.1, intercept 1)."""
    M, stored = 9_997_231, 132_366          # COVID-HGI R7: floor(sum a b / (a + b)) over 100 cohorts
    ell = np.linspace(10, 110, m)
    z = np.sqrt(1 + .1 * (4 * stored) * ell / M)
    ref = tmp_path / "ref.bim"
    ref.write_text("".join(f"1\trs{i}\t0\t{100000 + i}\tA\tC\n" for i in range(m)))
    return ref, ell, z, stored, M


def test_covid_hgi_effective_n_is_put_on_the_balanced_scale_once(tmp_path):
    from pldsc import ldsc_h2_sumstats
    from pldsc.sumstats import _read
    ref, ell, z, stored, M = _target_h2_inputs(tmp_path)
    path = tmp_path / "hgi.tsv"
    path.write_text("#CHR\tPOS\tREF\tALT\tSNP\tall_inv_var_meta_beta\tall_inv_var_meta_sebeta\t"
                    "all_inv_var_meta_effective\trsid\n"
                    + "".join(f"1\t{100000 + i}\tC\tA\t1:{100000 + i}:C:A\t{v * .01:.17g}\t0.01\t{stored}\trs{i}\n"
                              for i, v in enumerate(z)))
    data = _read(path, None)
    np.testing.assert_array_equal(data.n_eff, np.full(ell.size, 4.0 * stored))
    fit = ldsc_h2_sumstats(path, ref, ell, m_snps=M, n_blocks=12)
    assert fit.estimate.h2 == pytest.approx(.1, abs=1e-10)
    for scale in (None, {"column": "all_inv_var_meta_effective", "factor": 1}):
        data.parse_log["n_eff_scale"] = scale
        with pytest.raises(ValueError, match="unverified COVID-HGI"):
            ldsc_h2_sumstats(data, ref, ell, m_snps=M)
        np.testing.assert_array_equal(data.n_eff, np.full(ell.size, 4.0 * stored))


@pytest.mark.filterwarnings("ignore:ignored 20 of 240 rows")
def test_z_only_file_applies_every_rule_of_the_ordinary_reader(tmp_path):
    # Rows 160-239 carry twice the signal and must go: low INFO, low MAF, a
    # dominance TEST and a position absent from the reference, 20 rows each.
    from pldsc import ldsc_h2_sumstats
    ref, ell, z, stored, M = _target_h2_inputs(tmp_path)
    for effect in ("Z", "BETA SE"):
        lines = [f"SNP A1 A2 N CHR BP INFO EAF TEST {effect}"]
        for i, v in enumerate(z):
            v = v if i < 160 else 2 * v
            value = f"{v:.17g}" if effect == "Z" else f"{v * .01:.17g} .01"
            lines.append(f"rs{i} A C {4 * stored} 1 {100000 + i + int(i >= 220)} {.2 if 160 <= i < 180 else 1.} "
                         f"{.001 if 180 <= i < 200 else .3} {'DOM' if 200 <= i < 220 else 'ADD'} {value}")
        path = tmp_path / f"{effect[0]}.txt"
        path.write_text("\n".join(lines) + "\n")
        fit = ldsc_h2_sumstats(path, ref, ell, m_snps=M, n_blocks=12)
        np.testing.assert_array_equal(np.sort(fit.reference_index), np.arange(160))
        assert fit.estimate.h2 == pytest.approx(.1, abs=1e-10)


def test_z_only_file_prefers_an_effective_n_column(tmp_path):
    from pldsc import ldsc_h2_sumstats
    from pldsc.sumstats import _read
    ref, ell, z, stored, M = _target_h2_inputs(tmp_path)
    path = tmp_path / "z.tsv"
    path.write_text("SNP\tA1\tA2\tN\tNEFF\tZ\n"
                    + "".join(f"rs{i}\tA\tC\t{8 * stored}\t{4 * stored}\t{v:.17g}\n" for i, v in enumerate(z)))
    assert _read(path, None).parse_log["n_eff_source"] == "column:neff"
    fit = ldsc_h2_sumstats(path, ref, ell, m_snps=M, n_blocks=12)
    assert fit.estimate.h2 == pytest.approx(.1, abs=1e-10)


def test_pooled_scores_treat_rounding_level_spread_as_monomorphic():
    # A constant non-integer dosage has a per-group SD of order 1e-17, not 0.
    n = 10
    A = np.column_stack([np.full(n, .1), np.arange(n) % 3, np.arange(n) % 2])
    B = np.roll(A, 1, axis=1)
    g = np.repeat([0, 1], n)
    pos = np.array([0., .1, .2])
    X = np.vstack([A, B])
    z = cross_ancestry_ld_scores([A, B], pos, finite_sample_correction=False)
    W, N = meta_weights([n, n], z.available, variances=z.variances, scheme="ivw")
    np.testing.assert_allclose(pooled_ld_scores(X, g, pos, covariates=g),
                               N * meta_ld_scores(z, W) / len(X), atol=1e-13, rtol=0)

    def direct():                       # unadjusted, from the definition (MA11)
        T = X - X.mean(0)
        T /= np.sqrt((T * T).mean(0))
        data = np.zeros_like(X)
        for group, Z in enumerate([A, B]):
            data[g == group] = np.divide(Z, Z.std(axis=0), out=np.zeros_like(Z), where=np.ptp(Z, axis=0) > 0)
        return ((T.T @ data / len(X)) ** 2).sum(1)
    np.testing.assert_allclose(pooled_ld_scores(X, g, pos), direct(), atol=1e-13, rtol=0)


@pytest.mark.parametrize("case", ["flat", "flat_below_cutoff", "fewer_step_one_rows_than_blocks", "rg_flat"])
def test_compat_rejects_an_unidentified_free_intercept_fit(case):
    from pldsc import ldsc_h2_compat, ldsc_rg_compat
    rng = np.random.default_rng(42)
    n = 200 if case == "fewer_step_one_rows_than_blocks" else 400
    ell = np.full(n, 100.)
    y = rng.standard_normal(n) ** 2
    if case == "flat_below_cutoff":
        ell[:20], y[:20] = 50., 36.     # the only variation lies above the two-step cutoff
    if case == "fewer_step_one_rows_than_blocks":
        ell, y[30] = np.linspace(1., 90., n), 36.
    with pytest.raises(ValueError, match="identif|blocks than"):
        if case == "rg_flat":
            ldsc_rg_compat(rng.standard_normal(n), rng.standard_normal(n), ell, 1e5, 1e5, m_snps=6e6)
        else:
            ldsc_h2_compat(y, ell, 1e5, m_snps=6e6)
    fixed = ldsc_h2_compat(y, ell, 1e5, m_snps=6e6, constrain_intercept=1.0)
    assert np.isfinite(fixed.h2) and np.isfinite(fixed.h2_se) and fixed.h2_se > 0


def test_compat_withholds_ses_when_a_deletion_is_unidentified():
    from pldsc import ldsc_h2_compat, ldsc_rg_compat
    rng = np.random.default_rng(42)
    n = 2000
    ell = np.full(n, 100.)
    ell[:10] = 50.                      # all variation in the first of 200 blocks
    z1, z2 = rng.standard_normal((2, n))
    for twostep in (30.0, None):
        fit = ldsc_h2_compat(z1 * z1, ell, 1e5, m_snps=6e6, twostep=twostep)
        assert np.isfinite(fit.h2) and np.isfinite(fit.intercept)
        assert np.isnan(fit.h2_se) and np.isnan(fit.intercept_se)
    rg = ldsc_rg_compat(z1, .6 * z1 + .8 * z2, ell, 1e5, 1e5, m_snps=6e6)
    assert np.isfinite(rg.gcov) and np.isnan(rg.gcov_se) and np.isnan(rg.gcov_intercept_se)


@pytest.mark.parametrize("M", [5e6, 1e7])
def test_default_h2_withholds_ses_when_a_deletion_is_unidentified(M):
    from pldsc import ldsc_h2
    N, ell = 1e5, np.r_[np.full(20, 60.), np.full(80, 10.)]       # variation in one of five blocks
    fit = ldsc_h2(1 + .2 * ell * N / 5e6, ell, N, m_snps=M, n_blocks=5)
    assert fit.h2 == pytest.approx(.2 * M / 5e6, rel=1e-12)
    assert np.isnan(fit.h2_se) and np.isnan(fit.intercept_se)


def test_default_h2_rejects_a_one_row_free_intercept_fit():
    from pldsc import ldsc_h2
    with pytest.raises(ValueError, match="identified"):
        ldsc_h2(np.array([2.0]), np.array([3.0]), 1000, m_snps=20)


@pytest.mark.parametrize("n", [21, 24, 29, 1000])
def test_single_reference_bias_rejects_a_constant_reference(n):
    with pytest.raises(ValueError, match="variance"):
        single_reference_bias(np.linspace(1., 5., n), np.ones(n))
    R = 1 + 1e-6 * np.linspace(-1, 1, n)    # small but resolvable spread
    fit = single_reference_bias(2 + 3 * R, R)
    assert fit.kappa == pytest.approx(3, rel=1e-6)


def test_reference_projection_ignores_zero_weight_outliers():
    fit = single_reference_bias([1e30, 5, 8, 11], [1e30, 1, 2, 3], weights=[0, 1, 2, 1])
    assert fit.kappa == pytest.approx(3)
    assert fit.offset == pytest.approx(2)
    with pytest.raises(ValueError, match="variance"):
        single_reference_bias([2, 3, 5], [2, 1, 1], weights=[0, 1, 1])


def test_compat_rg_se_is_unavailable_when_both_marginal_deletions_are_negative():
    from pldsc import ldsc_rg_compat
    from pldsc.ldsc_compat import _h2_parts
    rng = np.random.default_rng(244)
    n, nb, M = 1000, 50, 6e6
    ell = rng.uniform(1, 200, n)
    z1, w = rng.normal(size=(2, n))
    z2 = .9 * z1 + np.sqrt(1 - .81) * w
    d1, d2 = (_h2_parts(z * z, ell, ell, np.full(n, 1e5), M, nb, None, None)[2] for z in (z1, z2))
    assert np.any((d1 < 0) & (d2 < 0)) and np.all(d1 * d2 > 0)      # a product check passes
    fit = ldsc_rg_compat(z1, z2, ell, 1e5, 1e5, m_snps=M, n_blocks=nb)
    assert min(fit.h2) > 0 and np.isfinite(fit.rg)
    assert np.isnan(fit.rg_se)


def test_q_simulation_tests_need_positive_heritabilities_and_ses():
    import q_heterogeneity_sim as QS
    rho, _ = QS.derived(np.array([-.1, .1]), np.array([-.2, .2]), np.array([.05, .05]))
    assert np.isnan(rho[0]) and rho[1] == pytest.approx(.05 / np.sqrt(.02))
    est = [(.1, .02, .5, .1, .3, .1),       # rejects rho < 1 and v > 0
           (.1, .02, .5, 0., .3, 0.),       # zero SEs: no test
           (.1, .02, .95, .1, .1, .1)]      # rejects neither
    s = QS.summarise(est, .1)
    assert (s["rho_invalid"], s["reject_rho_lt_1"], s["yield_rho_lt_1"]) == (1, .5, pytest.approx(1 / 3))
    assert (s["v_invalid"], s["reject_v_gt_0"], s["yield_v_gt_0"]) == (1, .5, pytest.approx(1 / 3))


def test_q_simulation_deletes_distinct_groups_with_few_ld_blocks(monkeypatch):
    import q_heterogeneity_sim as QS
    rng = np.random.default_rng(11)
    B = 3                               # fewer LD blocks than the 200 jackknife groups
    XE, XF = (rng.normal(size=(B, k, QS.BLOCK)).astype(np.float32) for k in (60, 75))
    P = {"XE": XE, "XF": XF, "sdE": np.full(B * QS.BLOCK, .4), "sdF": np.full(B * QS.BLOCK, .4), "N": 2000.0}
    P["scores"] = QS.ld_scores(XE, XF)
    seen, fit = [], QS.fit
    def recorded(groups, starts):
        seen.append(np.array(starts))
        return fit(groups, starts)
    monkeypatch.setattr(QS, "fit", recorded)
    QS.part1_cell(P, .85, 1.0, "inf", 2, np.random.default_rng(1))
    assert seen and all(s[0] == 0 and s.size == B and np.all(np.diff(s) > 0) for s in seen)
    with pytest.raises(ValueError, match="two LD blocks"):
        QS.jackknife_starts(1)


def test_meta_weights_reject_a_size_vector_of_the_wrong_length():
    with pytest.raises(ValueError, match="n_samples"):
        meta_weights([100], np.ones((2, 3), bool))


@pytest.mark.parametrize("block_size", [0, -3, 2.5])
def test_multi_ancestry_scores_reject_a_bad_block_size(block_size):
    A = np.column_stack([np.arange(10) % 3, np.arange(10) % 2, np.arange(10) % 5]).astype(float)
    pos = np.array([0., .1, .2])
    with pytest.raises(ValueError, match="block_size"):
        pooled_ld_scores(np.vstack([A, A[::-1]]), np.repeat([0, 1], 10), pos, block_size=block_size)
    with pytest.raises(ValueError, match="block_size"):
        cross_ancestry_ld_scores([A, A[::-1]], pos, block_size=block_size)


def test_effective_pair_df_centres_the_noise_floor():
    # Equicorrelated full sibs project to d = tr(A~)^2 / tr(A~^2) = n - 1 dimensions;
    # an orthonormal basis of them has mean squared correlation 1/d over all pairs.
    from itertools import product
    from pldsc import local_ld_scores
    n = 10
    D = effective_pair_df(.5 * (np.eye(n) + np.ones((n, n))))
    G = np.linalg.qr(np.c_[np.ones(n), np.eye(n)])[0][:, 1:]
    floor = np.mean([local_ld_scores(G[:, [i, j]], np.zeros(2), pair_df=D, include_self=False)[0]
                     for i, j in product(range(n - 1), repeat=2)])
    assert floor == pytest.approx(0, abs=1e-14)
    # Projecting out the common component leaves a scaled rank-four projector.
    assert effective_pair_df(np.ones((5, 5)) + 1e-3 * np.eye(5)) == pytest.approx(3)


def test_effective_pair_df_needs_more_than_one_effective_dimension():
    v = np.arange(5.)
    for A in (np.ones((5, 5)), np.outer(v, v)):
        with pytest.raises(ValueError, match="relationship"):
            effective_pair_df(A)
    # Two positive eigenvalues may give a dimension strictly between 1 and 2.
    u = np.array([1., -1., 0., 0.])
    v = np.array([0., 0., 1., -1.])
    assert effective_pair_df(np.outer(u, u) + 2 * np.outer(v, v)) == pytest.approx(.8)


def test_bivariate_sample_size_rejects_booleans_before_coercion():
    """A Boolean inside a list or tuple must not become N = 1 (family review 12-14, finding 3)."""
    from pldsc.bivariate import _as_sample_size

    m = 4
    bad = {"mixed list": [True, 1e4, 1e4, 1e4], "mixed tuple": (1e4, False, 1e4, 1e4),
           "numpy bool_ in list": [np.bool_(True), 1e4, 1e4, 1e4],
           "bool array": np.ones(m, bool), "object array": np.array([True, 1e4, 1e4, 1e4], dtype=object),
           "bool scalar": True, "string list": ["1e4"] * m}
    for label, n in bad.items():
        with pytest.raises(ValueError, match="n_eff1"):
            _as_sample_size(n, "n_eff1", m)
            pytest.fail(label)
    np.testing.assert_array_equal(_as_sample_size([1, 2, 3, 4], "n_eff1", m), [1., 2., 3., 4.])
    np.testing.assert_array_equal(_as_sample_size(np.array([1., 2., 3., 4.]), "n_eff1", m), [1., 2., 3., 4.])
    np.testing.assert_array_equal(_as_sample_size(np.arange(1, 5, dtype=np.int32), "n_eff1", m), [1., 2., 3., 4.])
    np.testing.assert_array_equal(_as_sample_size(5e3, "n_eff1", m), np.full(m, 5e3))
    np.testing.assert_array_equal(_as_sample_size(np.int64(5000), "n_eff1", m), np.full(m, 5e3))


def test_ldsc_rg_compat_rejects_a_boolean_sample_size():
    from pldsc import ldsc_rg_compat

    rng = np.random.default_rng(3)
    m = 200
    z1, z2, ell = rng.normal(size=m), rng.normal(size=m), rng.uniform(1, 5, m)
    with pytest.raises(ValueError, match="n_eff1"):
        ldsc_rg_compat(z1, z2, ell, [True] + [1e4] * (m - 1), [1e4] * m, m_snps=m, n_blocks=20)
