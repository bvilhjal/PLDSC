"""Summary-statistics reader dispatch."""

import allelign
import pytest

from pldsc.sumstats import read_ldsc_munged

from pldsc.sumstats import _read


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


def _empty_fit_inputs(tmp_path, m=40):
    """A reference of m variants and LD scores for it."""
    import numpy as np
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
    assert _read(path, {"n_eff": 4000.0}).n_eff.tolist() == [4000.0]
    # The HGI conversion still applies when its column is the only effective size.
    only = tmp_path / "hgi.tsv"
    only.write_text("SNP A1 A2 BETA SE N all_inv_var_meta_effective\n"
                    "rs1 A C 0.2 0.1 4000 500\n")
    assert _read(only, None).n_eff.tolist() == [2000.0]
