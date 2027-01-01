"""Regressions for the experiment-driver fixes of 17 and 19 December 2026."""
from pathlib import Path
import sys
import inspect
import numpy as np
import pytest

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "experiments"))
import within_family_killtest as wf
import local_adaptation_channel as power
import d1_annotation_loading_gate as gate
import m4_fitted_vc as m4
import identifiability_aliasing as alias
import raw_loading_control as raw
import m3_relatedness_admixture as m3
import m_spike_kill_or_continue as spike
import map_ldsc_miscalibration as sweep
from pldsc import genome, simulate


def test_X3_family_variance(monkeypatch):
    panels, fits = [], []
    build, fit = wf.build, wf.fit
    def records(*args, **kwargs):
        panels.append(build(*args, **kwargs))
        return panels[-1]
    def collect(x, y):
        fits.append(x.copy())
        return fit(x, y)
    monkeypatch.setattr(wf, 'build', records)
    monkeypatch.setattr(wf, 'fit', collect)
    wf.part2_slope_calibration(np.random.default_rng(132), [40,35,35])
    G, chrom = panels[0]
    X = genome.standardize(G[:, chrom == 0])
    V = .7 * simulate.grm(G[:, chrom != 0]) + .3 * np.eye(len(G))
    M = np.kron(np.eye(120), np.array([[.5,-.5],[-.5,.5]]))
    overlap = (X.T @ M @ X)**2
    v = np.diag(X.T @ M @ V @ M @ X)
    for mask in [wf.windowed_mask(len(v)), 1.]:
        correct = (mask * overlap).sum(1) / v
        assert any(np.allclose(L, correct, atol=1e-10, rtol=1e-11) for L in fits)


def test_X4_individual_rates(monkeypatch):
    rng = np.random.default_rng(44)
    X = rng.normal(size=(45,15))
    X -= X.mean(0)
    X /= X.std(0)
    a = rng.uniform(size=15)
    L = rng.normal(size=15)
    u = rng.normal(size=len(X))
    monkeypatch.setattr(power, "REPS_PHENO", 7)
    t, _ = power.run_arm(X,u,a,L,1.,2.5,35)
    assert np.shape(t) == (7,)
    z = rng.normal(size=(15,7)) ** 2
    A = np.column_stack([np.ones(15),a,a*L])
    inv = np.linalg.inv(A.T @ A)
    expect = []
    for y in z.T:
        b = inv @ A.T @ y
        expect.append(b[2]/np.sqrt(inv[2,2]*np.sum((y-A@b)**2)/12))
    np.testing.assert_allclose(power.fit3(a,L,z), expect, atol=1e-11)
    panels = []
    streams = []
    def panel(rng,npops,n_pop):
        panels.append(rng.random())
        return rng.binomial(2,.5,(45,25)), np.repeat([0,1],[15,10])
    def arm(X,direction,c2,Lc,kappa,target_chi2,seed):
        np.testing.assert_allclose(X.std(0),1.,atol=1e-12)
        streams.append(np.random.default_rng(seed).random())
        return np.arange(7.) + (0 if direction is not None else 1), 2.5
    monkeypatch.setattr(power, 'simulate', panel)
    monkeypatch.setattr(power, 'run_arm', arm)
    result = power.run_setting("small",3,15,1.,2.5,4)
    assert len(set(panels)) == 8
    assert len(set(streams)) >= 12
    assert result["power"] == pytest.approx(1/7)


def test_X5_squared_pearson(monkeypatch):
    rng = np.random.default_rng(91)
    G = rng.binomial(2,.43,(44,55))
    A = rng.normal(size=(55,3))
    def run(G22):
        def load(chrom):
            return list(range(44)), G if chrom == 21 else G22, np.arange(55)
        observed = []
        def ann(pos):
            frame = sys._getframe(1).f_locals
            observed.extend([frame['loadings'],frame['U']])
            return list("abc"),A,np.ones(55,dtype=bool)
        monkeypatch.setattr(gate.bench,"load_chrom",load)
        monkeypatch.setattr(gate,"load_annotations",ann)
        gate.main()
        L,U = observed
        target = np.corrcoef(np.column_stack([G22,U]).T)[:55,55:]**2
        np.testing.assert_allclose(L,target,atol=1e-12)
        return L
    np.testing.assert_allclose(run(G.copy()),run(np.where(rng.random(55)<.5, G, 2-G)),atol=1e-12)


def test_X6_redraw_and_observed(capsys):
    m4.main()
    s = capsys.readouterr().out
    for name,mean,sd in [('fixed-operator redraw',1.01042,.07768),('same phenotype',.98073,.18506)]:
        row = next((x for x in s.splitlines() if name in x), '')
        assert f'mean={mean:.5f}' in row and f'sd={sd:.5f}' in row


def test_X7_sample_scale(monkeypatch):
    def check(X):
        np.testing.assert_allclose(X.T @ X/len(X),np.corrcoef(X.T),atol=1e-12)
        raise StopIteration
    monkeypatch.setattr(alias,'windowed_ldscore',check)
    with pytest.raises(StopIteration):
        alias.main()
    def check_grm(Z):
        np.testing.assert_allclose(Z.std(0),1.,atol=1e-12)
        raise StopIteration
    monkeypatch.setattr(raw,'grm_eigh',check_grm)
    monkeypatch.setattr(raw,'CHROMS',[41,29])
    with pytest.raises(StopIteration):
        raw.part1(np.random.default_rng(99),60,1.,1.8,5)


def test_X10_comparator_labels(capsys):
    m3.main()
    out = capsys.readouterr().out
    assert 'PC-adjusted OLS' in out and 'cov-LDSC' not in out
    assert 'intercept-only OLS' in inspect.getsource(m4.main)
    assert all('cov-LDSC' not in name for name in sweep.METHODS)


def test_X12_raw_control_invariance(monkeypatch):
    monkeypatch.setattr(raw,'CHROMS',[75,85])
    result,*_ = raw.part1(np.random.default_rng(19),110,1.,1.8,6)
    for arm in result.values():
        assert 'RAW+FULL' in arm
        np.testing.assert_allclose(arm['SPLIT'],arm['RAW+FULL'],rtol=0.,atol=1e-11)
        assert not np.allclose(arm['SLDSC'],arm['RAW+FULL'])


def test_L3_imports_and_identity():
    assert spike.bn_freqs is simulate.bn_freqs
    assert spike.standardize is genome.standardize
    assert m3.standardize is genome.standardize
    assert not any('def '+name+'(' in inspect.getsource(m3) for name in ['ndtri','ar1_haps','bn_freqs'])
    for a,b,kwargs in [(m3.build_relatedness,simulate.simulate_relatedness,dict(n_fam=8,sibs=4,rho=.6)),
                       (m3.build_admixture,simulate.simulate_admixture,dict(n_indiv=32,fst=.15,rho=.6,families=True))]:
        for old,new in zip(a(np.random.default_rng(8),[17,20],**kwargs),b(np.random.default_rng(8),[17,20],**kwargs)):
            np.testing.assert_array_equal(old,new)


def test_pc_magnitude_is_invariant_to_panel_signs(monkeypatch, capsys):
    import detect_pc_inflation as scan

    def summary(signs):
        it = iter(signs * 3)
        monkeypatch.setattr(scan, "run", lambda rng, key: (np.full(6, next(it)), np.ones(6)))
        scan.main()
        return capsys.readouterr().out

    assert summary([3, -3, 3] * 5) == summary([3] * 15)


def test_cohort_targets_require_sample_variation():
    from realdata_genome_loco import cohort_common

    # The first column has MAF 0.5 but zero variance within this cohort.
    G = np.array([[1, 0, 0], [1, 1, 0], [1, 2, 0], [0, 1, 1]])
    x, pos = cohort_common(G, np.arange(4) < 3, np.arange(3))
    np.testing.assert_array_equal(pos, [1])
    np.testing.assert_array_equal(x, G[:3, 1:2])


def test_gc_paired_mcse_uses_independent_panels(monkeypatch, capsys):
    import gc_vs_stratification as gc

    panels = iter([1., 5.])
    def realization(rng, reps):
        shift = next(panels)
        arms = {(g, s): [(shift * s, -shift * s, 0., 0.)] * reps
                for g in (False, True) for s in (False, True)}
        return arms, 100, 1., 0., 0.

    monkeypatch.setattr(gc, "one_realization", realization)
    monkeypatch.setattr(sys, "argv", ["gc", "--realizations", "2", "--reps", "4"])
    gc.main()
    # Panel differences 1 and 5 give mean 3 and MCSE 2, regardless of rep count.
    assert "two-term intercept +3.000 (se 2.000)" in capsys.readouterr().out


def test_loco_reports_both_amr_panels():
    from realdata_1000g_benchmarks import cohort_masks
    from realdata_genome_loco import COHORTS

    pop = dict(a="CLM", b="MXL", c="PEL", d="PUR", e="FIN")
    groups = {i: "EUR" if i == "e" else "AMR" for i in pop}
    masks = cohort_masks(list(pop), pop, groups)
    assert {"AMR", "AMRall"} <= set(COHORTS)
    np.testing.assert_array_equal(masks["AMR"], [True, True, False, True, False])
    np.testing.assert_array_equal(masks["AMRall"], [True, True, True, True, False])


def test_parity_bench_names_effective_workers(monkeypatch, capsys):
    numba = pytest.importorskip("numba")
    import types
    import pldsc
    from pldsc import ldsc
    import ldsc_provider_parity_bench as bench
    for package, function in (("ldpred3", pldsc.ldsc_h2), ("bipred", pldsc.ldsc_rg)):
        parent = types.ModuleType(package)
        child = types.ModuleType(package + ".ldsc")
        parent.__version__, parent.ldsc, parent.__file__ = "stub", child, ldsc.__file__
        child.__file__ = ldsc.__file__
        setattr(child, function.__name__, function)
        monkeypatch.setitem(sys.modules, package, parent)
        monkeypatch.setitem(sys.modules, child.__name__, child)
    monkeypatch.setattr(bench, "check_power", lambda: None)
    monkeypatch.setattr(sys, "argv", ["bench", "--variants", "240", "--blocks", "12", "--repeats", "2"])
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        monkeypatch.setenv(name, "1")
    monkeypatch.delenv("VECLIB_MAXIMUM_THREADS", raising=False)
    with pytest.raises(RuntimeError, match="VECLIB_MAXIMUM_THREADS"):
        bench.main()
    monkeypatch.setenv("VECLIB_MAXIMUM_THREADS", "1")
    if not bench.HAVE_NUMBA:
        pytest.skip("Numba JIT disabled")
    monkeypatch.setattr(numba.config, "NUMBA_NUM_THREADS", 1)
    bench.main()
    assert "bivariate (4 requested, 1 effective workers)" in capsys.readouterr().out


@pytest.fixture
def kappa_inputs(tmp_path, monkeypatch):
    import multiancestry_genome_kappa as kappa

    n = 12
    a = len(kappa.ANCESTRIES)
    diagonal = np.linspace(2., 4., n)
    scores = np.broadcast_to(np.linspace(.5, 1., n) ** 2, (a, a, n)).copy()
    scores[np.arange(a), np.arange(a)] = diagonal
    data = dict(scores=scores, available=np.ones((a, n), dtype=bool),
                variances=np.ones((a, n)), maf=np.full((a, n), .2), maf_full=np.full(n, .2),
                n_reference=n, pos=np.arange(n))
    monkeypatch.setattr(kappa, "OUT", str(tmp_path))
    monkeypatch.setattr(kappa, "sha256", lambda p: kappa.CHECKSUMS[Path(p).suffix[1:]])
    monkeypatch.setattr(kappa, "read_bim", lambda p: (data["pos"],))
    monkeypatch.setattr(kappa, "read_superpops", lambda p: np.array(kappa.ANCESTRIES))
    return kappa, data


@pytest.mark.parametrize("chroms, g1, g2", [
    ([1], False, False), ([10, 22], False, False),
    ([10, 21, 22], False, True), (list(range(1, 23)), True, True),
])
def test_genome_verdicts_require_complete_chromosome_sets(kappa_inputs, monkeypatch, capsys, chroms, g1, g2):
    kappa, data = kappa_inputs
    path = Path(kappa.OUT) / "scores.npz"
    np.savez(path, **data)
    with np.load(path) as cache:
        monkeypatch.setattr(kappa, "bigsnpr_chromosome", lambda *args: cache)
        monkeypatch.setattr(kappa, "vcf_chromosome", lambda *args: cache)
        jackknife = kappa.jackknife
        monkeypatch.setattr(kappa, "jackknife", lambda *args: jackknife(*args, n_blocks=3))
        monkeypatch.setattr(sys, "argv", ["kappa", "--chroms", *map(str, chroms)])
        kappa.main()
    output = capsys.readouterr().out
    evaluated = ("G1: genome-wide rule-cell" in output, "G2: largest bridge" in output)
    assert evaluated == (g1, g2)
    assert ("G1: genome-wide rule-cell" if g1 else "G1: NOT EVALUATED (subset") in output
    assert ("G2: largest bridge" if g2 else "G2: NOT EVALUATED") in output
    assert "Chromosomes: " + ", ".join(map(str, chroms)) in output


def test_genome_rejects_duplicate_chromosomes(kappa_inputs, monkeypatch):
    kappa, _ = kappa_inputs
    monkeypatch.setattr(sys, "argv", ["kappa", "--chroms", "1", "1"])
    monkeypatch.setattr(kappa, "read_bim", lambda p: pytest.fail("read inputs with duplicate chromosomes"))
    with pytest.raises(ValueError, match="duplicate"):
        kappa.main()


@pytest.mark.parametrize("chroms, control, base, expected", [
    ([22], False, (.56, .56), "R1: NOT EVALUATED"),
    ([22], True, (.56, .56), "A1-ROBUST"),
    (list(range(1, 23)), True, (.56, .56), "R2: NOT EVALUATED"),
    (list(range(1, 23)), True, (.737, .726), "caveat closed genome-wide"),
])
def test_alpha_verdicts_require_controls(kappa_inputs, monkeypatch, capsys, chroms, control, base, expected):
    import multiancestry_alpha_kappa as alpha

    kappa, data = kappa_inputs
    a = len(alpha.ANC)
    def chromosome(c, *_):
        return dict(arms={arm: data for arm in ("A1", *alpha.ALPHAS)},
                    sumsq={arm: np.full(a, data["n_reference"]) for arm in alpha.ALPHAS},
                    n_reference=data["n_reference"], pos=data["pos"], chrom=np.full(data["pos"].size, c))

    if control:
        np.savez(Path(kappa.OUT) / "chr22.npz", scores=data["scores"])
    monkeypatch.setattr(alpha, "chromosome", chromosome)
    monkeypatch.setattr(alpha, "penalty", lambda *args, **kwargs: (base, base, (1., 1.)))
    monkeypatch.setattr(sys, "argv", ["alpha", "--chroms", *map(str, chroms)])
    alpha.main()
    output = capsys.readouterr().out
    assert expected in output
    if not control:
        assert "A1-ROBUST" not in output and "A1-CONDITIONAL" not in output
    if base != (.737, .726):
        assert "caveat closed genome-wide" not in output


@pytest.mark.parametrize("b", [.7, -.7, .704])
def test_uniform_correlation_bracket_finds_interior(b):
    from gbmi_asthma_casualty import largest_psd_bracket

    a = .999999 if b == .704 else .999
    rho = np.array([[1., a, b], [a, 1., np.nan], [b, np.nan, 1.]])
    usable = np.isfinite(rho)
    # Nonnegative determinant bounds the free entry in a 3x3 correlation matrix.
    upper = a * b + np.sqrt((1 - a ** 2) * (1 - b ** 2))
    got = largest_psd_bracket(rho, usable)
    assert got == pytest.approx(upper, abs=1e-8)
    assert np.linalg.eigvalsh(np.where(usable, rho, got))[0] >= -1e-10


def test_casualty_runs_fixed_sensitivity_without_a_uniform_bracket(tmp_path, monkeypatch, capsys):
    import json
    import gbmi_asthma_casualty as asthma
    import score_shape

    rng = np.random.default_rng(42)
    a, n = len(asthma.ANC), 32
    scores = np.tile(np.linspace(2., 4., n), (a, a, 1))
    data = dict(M=n, rsid=np.arange(n), scores=scores, available=np.ones((a, n), dtype=bool),
                variances=np.ones((a, n)), chrom=np.repeat([10, 22], n // 2))
    z = np.sqrt(scores[0, 0] + rng.uniform(0., .1, (a + 1, n)))
    shape_out = tmp_path / "shape.json"
    monkeypatch.setattr(sys, "argv", ["asthma", "--shape-out", str(shape_out)])
    monkeypatch.setattr(asthma, "sha256", lambda p: "")
    monkeypatch.setattr(asthma, "SHA256", {})
    monkeypatch.setattr(asthma, "load_scores", lambda **kwargs: data)
    monkeypatch.setattr(asthma.GK, "regression_set", lambda d: np.ones(n, dtype=bool))
    monkeypatch.setattr(asthma, "load_gbmi", lambda d: (z, np.full_like(z, 500.)))
    monkeypatch.setattr(asthma, "Z_MIN", np.inf)
    monkeypatch.setattr(asthma, "block_starts", lambda m: np.arange(0, m, 8))
    def infeasible(*args):
        raise ValueError("no valid uniform bracket for the estimated correlations")
    monkeypatch.setattr(asthma, "largest_psd_bracket", infeasible)
    monkeypatch.setattr(score_shape, "asthma_result", lambda *args: {"summary": "synthetic"})
    asthma.main()
    assert "all pairs rho = 0.8 (bracket)" in capsys.readouterr().out
    assert json.loads(shape_out.read_text())["summary"] == "synthetic"
