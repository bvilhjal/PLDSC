"""Summary-statistics reader dispatch."""

import gzip

import allelign
import numpy as np
import pytest

from pldsc.sumstats import _read, _reference, read_ldsc_munged


def test_munged_fallback_uses_columns_when_allelign_error_changes(tmp_path, monkeypatch):
    read_sumstats = allelign.read_sumstats

    def renamed_error(*args, **kwargs):
        try:
            return read_sumstats(*args, **kwargs)
        except ValueError:
            raise ValueError("could not read summary statistics") from None

    monkeypatch.setattr(allelign, "read_sumstats", renamed_error)
    munged = tmp_path / "munged.sumstats"
    munged.write_text("SNP A1 A2 N Z\nrs1 A C 1000 2\n")
    data = _read(munged, None)
    assert data.parse_log["format"] == "ldsc-munged"
    assert data.beta.tolist() == [2.0]
    assert data.n_eff.tolist() == [1000.0]

    ordinary = tmp_path / "missing_n.tsv"
    ordinary.write_text("SNP A1 A2 BETA SE Z\nrs1 A C .2 .1 2\n")
    with pytest.raises(ValueError, match="^could not read summary statistics$"):
        _read(ordinary, None)


def test_hgi_effective_sizes_follow_the_selected_column_and_scale(tmp_path):
    from pldsc.sumstats import read_ldsc_munged
    path = tmp_path / "varying.tsv"
    path.write_text("SNP A1 A2 N all_inv_var_meta_effective Z\n"
                    "rs1 A C 4000 300 1.1\nrs2 A G 5000 400 1.2\n")
    for ss in (_read(path, None), read_ldsc_munged(path, n_eff="all_inv_var_meta_effective")):
        assert ss.n_eff.tolist() == [1200, 1600]
        assert ss.parse_log["n_eff_scale"]["factor"] == 4
    for source, expected in ((1100, [1100, 1100]), ("N", [4000, 5000])):
        ss = _read(path, {"n_eff": source})
        assert ss.n_eff.tolist() == expected
        assert "n_eff_scale" not in ss.parse_log


def test_munged_reader_keeps_original_missing_row_contract(tmp_path):
    from pldsc.sumstats import read_ldsc_munged
    path = tmp_path / "scores.tsv"
    path.write_text("SNP\tA1\tA2\tN\tZ\nrs1\tA\tG\t100\t1\nrs2\tA\tG\t100\t\nrs3\tA\tG\t0\t2\n")
    ss = read_ldsc_munged(path)
    assert ss.id.tolist() == ["rs1"]
    assert ss.parse_log["n_dropped_missing_z_or_n"] == 2
    path.write_text("SNP A1 A2 N Z ZSCORE\nrs1 A G 100 1 -1\n")
    with pytest.raises(ValueError, match="multiple Z"):
        _read(path, None)


def test_munged_reader_requires_match_keys_and_a_clear_effective_size(tmp_path):
    path = tmp_path / "ambiguous.tsv"
    path.write_text("A1 A2 Z N\nA C 1 4000\n")
    with pytest.raises(ValueError, match="identifier"):
        _read(path, None)
    path.write_text("CHR BP A1 A2 Z N N_EFF NEFF\n1 120 A C 1 4000 3000 2000\n")
    with pytest.raises(ValueError, match="multiple effective"):
        _read(path, None)
    ss = _read(path, {"n_eff": "NEFF"})
    assert ss.n_eff.tolist() == [2000] and ss.pos.tolist() == [120]
    assert ss.parse_log["n_eff_source"] == "column:neff"


def test_munged_reader_respects_indexed_column_overrides(tmp_path):
    path = tmp_path / "duplicate.tsv"
    path.write_text("SNP A1 A2 Z NEFF NEFF\nrs0 A C 2 1000 2000\n")
    assert read_ldsc_munged(path, n_eff="5").n_eff.tolist() == [2000.]
    assert _read(path, {"n_eff": "4"}).n_eff.tolist() == [1000.]


@pytest.mark.parametrize("suffix,sep", [(".txt", " "), (".gz", "\t"), (".bgz", ",")])
def test_indexed_eaf_cannot_hide_ambiguous_n(tmp_path, suffix, sep):
    path = tmp_path / ("joined" + suffix)
    raw = ("SNP A1 A2 BETA SE EAF EAF NEFF N_EFF\nrs0 A C .2 .1 .3 .4 50000 100000\n"
           .replace(" ", sep).encode("utf-8-sig"))
    path.write_bytes(raw if suffix == ".txt" else gzip.compress(raw))
    with pytest.raises(ValueError, match=r"multiple effective N columns \(NEFF, N_EFF\)"):
        _read(path, {"eaf": "5"})
    assert _read(path, {"eaf": "5", "n_eff": "NEFF"}).n_eff.tolist() == [50000.]


def test_ambiguous_n_checked_even_if_inspection_fails(tmp_path):
    path = tmp_path / "joined.bgzip"
    path.write_bytes(gzip.compress(b"SNP A1 A2 BETA SE EAF EAF NEFF N_EFF\n"))
    with pytest.raises(ValueError, match="multiple effective N columns"):
        _read(path, {"eaf": "5"})


@pytest.mark.parametrize("effect,value", [("BETA", ".2"), ("OR", "1.2")])
def test_incomplete_effect_with_z_names_explicit_reader(tmp_path, effect, value):
    path = tmp_path / "mixed.tsv"
    path.write_text(f"SNP A1 A2 N {effect} Z\nrs0 A C 4000 {value} -3\n")
    with pytest.raises(ValueError, match=r"mixed.tsv.*SE.*read_ldsc_munged"):
        _read(path, None)
    assert read_ldsc_munged(path).beta.tolist() == [-3.]
    path.write_text(f"SNP A1 A2 N {effect} SE Z\nrs0 A C 4000 {value} .1 -3\n")
    ss = _read(path, None)
    assert ss.beta[0] == pytest.approx(.2 if effect == "BETA" else np.log(1.2))
    assert ss.se[0] == .1


def _empty_fit_inputs(tmp_path, m=40):
    """A reference of m variants and LD scores for it."""
    ids = [f"rs{i}" for i in range(m)]
    pos = [1_000_000 + 1000 * i for i in range(m)]
    bim = tmp_path / "reference.bim"
    bim.write_text("".join(f"1\t{ids[i]}\t0\t{pos[i]}\tA\tC\n" for i in range(m)))
    return bim, np.linspace(1.0, 4.0, m), ids, pos


def _gwas(path, ids, pos, *, shift=0, se=0.01, beta=0.05):
    """A GWAS file; omit SE to have QC remove every row."""
    columns = {"SNP": ids, "CHR": ["1"] * len(ids), "POS": [p + shift for p in pos],
               "A1": ["A"] * len(ids), "A2": ["C"] * len(ids), "BETA": [beta] * len(ids),
               "N": [20000] * len(ids)}
    if se is not None:
        columns["SE"] = [se] * len(ids)
    path.write_text("\t".join(columns) + "\n" + "".join(
        "\t".join(str(columns[key][i]) for key in columns) + "\n" for i in range(len(ids))))
    return path


def test_empty_fit_reports_the_qc_counts_and_the_coverage_reason(tmp_path):
    from pldsc import ldsc_h2_sumstats, ldsc_rg_sumstats
    bim, ell, ids, pos = _empty_fit_inputs(tmp_path)
    shifted = _gwas(tmp_path / "shifted.tsv", ids, pos, shift=1)
    good = _gwas(tmp_path / "good.tsv", ids, pos)
    with pytest.raises(ValueError, match="build_mismatch") as caught:
        ldsc_h2_sumstats(shifted, bim, ell, m_snps=len(ids), n_blocks=8)
    assert "no variant survived QC and alignment" in str(caught.value)
    assert "alignment matched 0 of 40 offered rows" in str(caught.value)
    assert "vs reference" in str(caught.value)          # an example unmatched row
    with pytest.raises(ValueError, match="shifted.tsv.*build_mismatch"):
        ldsc_rg_sumstats(good, shifted, bim, ell, m_snps=len(ids), n_blocks=8)
    no_se = _gwas(tmp_path / "no_se.tsv", ids, pos, se=None)
    with pytest.raises(ValueError, match="nonfinite=40") as caught:
        ldsc_h2_sumstats(no_se, bim, ell, m_snps=len(ids), n_blocks=8)
    assert "40 rows read, 0 kept by QC" in str(caught.value)
    with pytest.raises(ValueError, match="no_se.tsv.*nonfinite=40"):
        ldsc_rg_sumstats(good, no_se, bim, ell, m_snps=len(ids), n_blocks=8)


def test_empty_fit_separates_the_chi_square_cap_from_qc_and_alignment(tmp_path):
    from pldsc import ldsc_h2_sumstats, ldsc_rg_sumstats
    bim, ell, ids, pos = _empty_fit_inputs(tmp_path)
    loud = _gwas(tmp_path / "loud.tsv", ids, pos, beta=0.5, se=0.005)   # z = 100, over the cap
    with pytest.raises(ValueError, match="chi-square cap removed all 40 aligned variants") as caught:
        ldsc_h2_sumstats(loud, bim, ell, m_snps=len(ids), n_blocks=8)
    assert "chi2_cap=False" in str(caught.value)
    with pytest.raises(ValueError, match="both traits.*chi-square cap removed all 40"):
        ldsc_rg_sumstats(loud, loud, bim, ell, m_snps=len(ids), n_blocks=8)
    fit = ldsc_h2_sumstats(loud, bim, ell, m_snps=len(ids), n_blocks=8, chi2_cap=False)
    assert len(fit.reference_index) == 40 and fit.n_chi2_dropped == 0


def test_ordinary_reader_refuses_several_effective_n_columns(tmp_path):
    path = tmp_path / "two_sizes.tsv"
    path.write_text("SNP A1 A2 BETA SE N NEFF all_inv_var_meta_effective\n"
                    "rs1 A C 0.2 0.1 4000 2000 500\n")
    with pytest.raises(ValueError, match=r"multiple effective N columns \(NEFF, all_inv_var_meta_effective\)"):
        _read(path, None)
    assert _read(path, {"n_eff": "NEFF"}).n_eff.tolist() == [2000.0]
    assert _read(path, {"n_eff": 4000.0}).n_eff.tolist() == [4000.0]
    munged = tmp_path / "two_sizes_z.tsv"
    munged.write_text("SNP A1 A2 N NEFF all_inv_var_meta_effective Z\n"
                      "rs1 A C 4000 2000 500 2.0\n")
    with pytest.raises(ValueError, match="multiple effective N columns"):
        read_ldsc_munged(munged)
    for file in (path, munged):
        with pytest.raises(ValueError, match="multiple effective N columns"):
            _read(file, {"n_cases": None, "n_controls": None})
    # The HGI conversion still applies when its column is the only effective size.
    only = tmp_path / "hgi.tsv"
    only.write_text("SNP A1 A2 BETA SE N all_inv_var_meta_effective\n"
                    "rs1 A C 0.2 0.1 4000 500\n")
    assert _read(only, None).n_eff.tolist() == [2000.0]


@pytest.mark.parametrize("bivariate", [False, True], ids=["h2", "rg"])
def test_invalid_effects_do_not_set_n_anchor(tmp_path, bivariate):
    from pldsc import ldsc_h2_sumstats, ldsc_rg_sumstats
    bim, ell, ids, _ = _empty_fit_inputs(tmp_path, 48)
    z, beta = tmp_path / "z", tmp_path / "beta"
    values = np.sqrt(1 + ell * np.random.default_rng(42).uniform(1, 2, len(ids)))
    rows = [f"{snp} A C {14000 if i < 22 else 22000} {v if i < 40 else 'NA'}"
            for i, (snp, v) in enumerate(zip(ids, values))]
    z.write_text("SNP A1 A2 N Z\n" + "\n".join(rows) + "\n")
    beta.write_text("SNP A1 A2 N BETA SE\n" + "\n".join(r + " 1" for r in rows) + "\n")
    kwargs = dict(m_snps=24000, n_blocks=4)
    def fit(path):
        if bivariate:
            return ldsc_rg_sumstats(path, z, bim, ell, **kwargs)
        return ldsc_h2_sumstats(path, bim, ell, **kwargs)
    a, b = fit(beta), fit(z)
    assert a.qc[0]["n_anchor_value"] == b.qc[0]["n_anchor_value"] == 14000
    np.testing.assert_array_equal(a.reference_index, np.arange(40))
    assert (a.estimate.rg if bivariate else a.estimate.h2) == (b.estimate.rg if bivariate else b.estimate.h2)


def test_coverage_counts_only_offered_rows(tmp_path):
    from pldsc import ldsc_h2_sumstats
    bim, ell, ids, pos = _empty_fit_inputs(tmp_path)
    ss = _read(_gwas(tmp_path / "gwas", ids, pos), None)
    ss.info[:10] = .2
    fit = ldsc_h2_sumstats(ss, bim, ell, m_snps=40, n_blocks=4)
    assert fit.qc[0]["reference_coverage"]["n_sumstats_offered"] == 30


def test_masked_wrapper_inputs(tmp_path):
    from pldsc import ldsc_h2_sumstats
    bim, ell, ids, pos = _empty_fit_inputs(tmp_path)
    ss = _read(_gwas(tmp_path / "gwas", ids, pos), None)
    masked = np.ma.masked_where(ell < 2, ell)
    for x, w in [(masked, None), (ell, masked)]:
        with pytest.raises(ValueError, match="mask"):
            ldsc_h2_sumstats(ss, bim, x, m_snps=40, w_ld=w, ldsc_compat=True)
    ss.beta = np.ma.array(ss.beta, mask=masked.mask)
    with pytest.raises(ValueError, match="mask"):
        ldsc_h2_sumstats(ss, bim, ell, m_snps=40)


@pytest.mark.parametrize("name", ["drop_ambiguous", "chi2_cap", "ldsc_compat"])
def test_masked_fit_options_do_not_select_rows(tmp_path, name):
    from pldsc import ldsc_h2_sumstats, ldsc_rg_sumstats
    bim, ell, ids, pos = _empty_fit_inputs(tmp_path)
    ss = _read(_gwas(tmp_path / "gwas", ids, pos), None)
    for fit, traits in [(ldsc_h2_sumstats, (ss,)), (ldsc_rg_sumstats, (ss, ss))]:
        for flag in (False, True):
            with pytest.raises(ValueError, match=name + ".*mask"):
                fit(*traits, bim, ell, m_snps=40, n_blocks=4,
                    **{name: np.ma.array(flag, mask=True)})


@pytest.mark.parametrize("name", ["drop_ambiguous", "chi2_cap", "ldsc_compat"])
@pytest.mark.parametrize("value", ["False", "no", 1])
def test_fit_switches_require_booleans(tmp_path, name, value):
    from pldsc import ldsc_h2_sumstats, ldsc_rg_sumstats
    bim, ell, *_ = _empty_fit_inputs(tmp_path)
    path = tmp_path / "not-yet-read.tsv"
    for fit, traits in [(ldsc_h2_sumstats, (path,)), (ldsc_rg_sumstats, (path, path))]:
        with pytest.raises(ValueError, match=name + ".*Boolean"):
            fit(*traits, bim, ell, m_snps=40, **{name: value})


def test_palindromes_and_rg_fit_controls_match_aligned_arrays(tmp_path):
    from pldsc import ldsc_h2_sumstats, ldsc_rg_sumstats, ldsc_rg_z
    bim, ell, ids, pos = _empty_fit_inputs(tmp_path, 600)
    variants = allelign.read_variants(bim)
    a = _read(_gwas(tmp_path / "a.tsv", ids, pos), None)
    b = a.subset(np.arange(len(a)))
    variants.a2[::6] = a.oa[::6] = b.oa[::6] = "T"
    rng = np.random.default_rng(42)
    a.beta = rng.normal(size=len(ids)) * np.sqrt(1 + .8 * ell)
    b.beta = .8 * a.beta + rng.normal(size=len(ids))
    a.se[:] = b.se[:] = 1.
    opts = dict(m_snps=24000, chi2_cap=False, drop_ambiguous=False)
    h2 = ldsc_h2_sumstats(a, variants, ell, **opts)
    rg = ldsc_rg_sumstats(a, b, variants, ell, n_iter=5, **opts)
    for fit in (h2, rg):
        np.testing.assert_array_equal(fit.reference_index, np.arange(len(ids)))
    assert variants.id.flags.writeable
    expected = ldsc_rg_z(a.beta, b.beta, ell, a.n_eff, b.n_eff,
                         m_snps=24000, n_iter=5, n_blocks=200)
    assert rg.estimate.n_jackknife_blocks == 200
    assert rg.estimate.rg == expected.rg
    assert rg.estimate.rg_se == expected.rg_se


def test_reference_positions_are_finite_integers(tmp_path):
    bim, ell, *_ = _empty_fit_inputs(tmp_path)
    variants = allelign.read_variants(bim)
    variants.pos = variants.pos.astype(float)
    for value in (100.25, np.nan, np.inf):
        variants.pos[0] = value
        with pytest.raises(ValueError, match="positions.*integer"):
            _reference(variants, ell)


def test_prefilter_preserves_original_status_indices(tmp_path):
    from allelign import status
    from pldsc import ldsc_h2_sumstats
    bim, ell, ids, pos = _empty_fit_inputs(tmp_path)
    ss = _read(_gwas(tmp_path / "gwas", ids, pos), None)
    ss.beta[0], ss.n_eff[1], ss.n_eff[2], ss.info[3] = np.nan, 0, 3000, .1
    ss.id[0] = ss.id[4]  # the invalid row cannot eliminate the usable duplicate
    reasons = status.new_status(len(ss))
    fit = ldsc_h2_sumstats(ss, bim, ell, m_snps=40, n_blocks=4, qc_options={"status": reasons})
    assert reasons[:4].tolist() == [status.NONFINITE, status.NONPOSITIVE_N, status.LOW_N, status.LOW_INFO]
    assert not reasons[4:].any()
    assert fit.qc[0]["n_input"] == 40 and fit.qc[0]["n_drop_nonfinite"] == 2
    assert fit.qc[0]["n_drop_nonpositive_n"] == 1
    np.testing.assert_array_equal(fit.reference_index, np.arange(4, 40))


@pytest.mark.parametrize("bivariate", [False, True], ids=["h2", "rg"])
def test_signed_z_qc_status_uses_original_row_order(tmp_path, bivariate):
    from allelign import status
    from pldsc import ldsc_h2_sumstats, ldsc_rg_sumstats
    bim, ell, ids, _ = _empty_fit_inputs(tmp_path)
    ordinary, signed = tmp_path / "beta.tsv", tmp_path / "signed.tsv"
    z = np.where(np.arange(ell.size) % 2, -1, 1) * np.sqrt(1 + .2 * ell)
    n = np.full(len(z), 20000.)
    z[0], n[2], n[4] = np.nan, np.nan, 0
    rows = [f"{snp} A C {size} {value}" for snp, size, value in zip(ids, n, z)]
    signed.write_text("SNP A1 A2 N Z\n" + "\n".join(rows) + "\n")
    ordinary.write_text("SNP A1 A2 N BETA SE\n" + "".join(row + " 1\n" for row in rows))
    for path in (ordinary, signed):
        codes = status.new_status(len(ids))
        opts = {"status": codes}
        if bivariate:
            fit = ldsc_rg_sumstats(ordinary, path, bim, ell, m_snps=2000, n_blocks=4, qc_options2=opts)
        else:
            fit = ldsc_h2_sumstats(path, bim, ell, m_snps=2000, n_blocks=4, qc_options=opts)
        assert codes[[0, 2, 4]].tolist() == [status.NONFINITE, status.NONFINITE, status.NONPOSITIVE_N]
        assert np.count_nonzero(codes) == 3
        np.testing.assert_array_equal(fit.reference_index, np.flatnonzero(codes == 0))
        assert fit.qc[-1]["n_input"] == len(ids)
        assert fit.qc[-1]["n_drop_nonfinite"] == 3
        assert fit.qc[-1]["n_drop_nonpositive_n"] == 1
    assert len(read_ldsc_munged(signed)) == len(ids) - 3


@pytest.mark.parametrize("effect,values", [("Z", "2"), ("BETA SE", "2 1")])
def test_empty_fit_labels_nonpositive_n_as_subset(tmp_path, effect, values):
    from pldsc import ldsc_h2_sumstats
    bim, ell, *_ = _empty_fit_inputs(tmp_path)
    path = tmp_path / "zero-n.tsv"
    path.write_text(f"SNP A1 A2 N {effect}\nrs0 A C 0 {values}\n")
    with pytest.raises(ValueError, match=r"nonfinite=1 \(including nonpositive_n=1\)"):
        ldsc_h2_sumstats(path, bim, ell, m_snps=40, n_blocks=4)


def test_compat_sumstats_subset_weight_scores_in_reference_order(tmp_path):
    from pldsc import ldsc_h2_sumstats, ldsc_rg_sumstats
    from pldsc.ldsc_compat import ldsc_h2_compat, ldsc_rg_compat
    bim, ell, ids, pos = _empty_fit_inputs(tmp_path, 120)
    a = _read(_gwas(tmp_path / "trait.tsv", ids, pos), None)
    b = a.subset(np.ones(len(a), dtype=bool))
    rng = np.random.default_rng(42)
    z1 = rng.normal(size=len(ids)) * np.sqrt(1 + .8 * ell)
    z2 = .8 * z1 + rng.normal(size=len(ids))
    a.beta, a.se = z1, np.ones(len(ids))
    b.beta, b.se = z2, np.ones(len(ids))
    weights = rng.uniform(1, 15, len(ids))
    keep = np.arange(1, len(ids))
    both = {"m_snps": 24000, "n_blocks": 8}
    for actual, expected in (
        (ldsc_h2_sumstats(a.subset(keep), bim, ell, w_ld=weights, ldsc_compat=True, **both),
         ldsc_h2_compat(z1[keep] ** 2, ell[keep], a.n_eff[keep], w_ld=weights[keep], **both)),
        (ldsc_rg_sumstats(a, b.subset(keep), bim, ell, w_ld=weights, ldsc_compat=True, **both),
         ldsc_rg_compat(z1[keep], z2[keep], ell[keep], a.n_eff[keep], b.n_eff[keep],
                        w_ld=weights[keep], **both)),
    ):
        np.testing.assert_array_equal(actual.reference_index, keep)
        for field in ("h2", "h2_se"):
            np.testing.assert_allclose(getattr(actual.estimate, field), getattr(expected, field), rtol=1e-12)
        if hasattr(expected, "gcov"):
            assert actual.estimate.gcov == pytest.approx(expected.gcov, rel=1e-12)


def test_rg_drops_rows_over_the_chi_square_cap_in_either_trait(tmp_path):
    from pldsc import ldsc_rg_sumstats
    bim, ell, ids, pos = _empty_fit_inputs(tmp_path)
    one = _read(_gwas(tmp_path / "one.tsv", ids, pos), None)
    two = _read(_gwas(tmp_path / "two.tsv", ids, pos), None)
    one.beta[0] = two.beta[1] = 100 * one.se[0]
    fit = ldsc_rg_sumstats(one, two, bim, ell, m_snps=40, n_blocks=4)
    assert fit.n_common == len(ids) and fit.n_chi2_dropped == 2
    np.testing.assert_array_equal(fit.reference_index, np.arange(2, len(ids)))


def test_sumstats_rejects_recurring_reference_chromosomes(tmp_path):
    from pldsc import ldsc_h2_sumstats
    bim, ell, ids, pos = _empty_fit_inputs(tmp_path)
    path = _gwas(tmp_path / "one.tsv", ids, pos)
    bim.write_text("".join(f"{2 if i == 1 else 1} {snp} 0 {p} A C\n"
                           for i, (snp, p) in enumerate(zip(ids, pos))))
    with pytest.raises(ValueError, match="chromosomes must form contiguous blocks"):
        ldsc_h2_sumstats(path, bim, ell, m_snps=40, n_blocks=4)
