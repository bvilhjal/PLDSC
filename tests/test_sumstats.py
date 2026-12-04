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
