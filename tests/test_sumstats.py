"""Summary-statistics reader dispatch."""

import allelign
import pytest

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
