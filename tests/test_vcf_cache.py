"""Small phased VCFs exercise the same cache as the download script."""
import gzip
from pathlib import Path

import numpy as np
import pytest


def test_vcf_cache_tracks_content(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "experiments"))
    import realdata_1000g_benchmarks as bench
    monkeypatch.setattr(bench, "CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(bench, "SCRATCH", str(tmp_path))
    monkeypatch.setitem(bench.THIN, 22, 1)
    source = Path(bench.vcf_path(22))
    def write(gt):
        with gzip.open(source, "wt") as f:
            f.write("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\ta\tb\n"
                    f"22\t101\t.\tA\tG\t.\t.\t.\tGT\t0|0\t{gt}\n")
    write("1|1")
    assert bench.load_chrom(22)[1][1, 0] == 2
    dest = Path(bench.cache_paths(22)[0])
    before = dest.stat().st_mtime_ns
    bench.parse_and_cache(22)
    assert dest.stat().st_mtime_ns == before
    write("0|1")
    np.testing.assert_array_equal(bench.load_chrom(22)[1], [[0], [1]])
    source.unlink()
    np.testing.assert_array_equal(bench.load_chrom(22)[1], [[0], [1]])
    monkeypatch.setattr(bench, "MAF_CACHE", .4)
    with pytest.raises(ValueError, match="cache"):
        bench.load_chrom(22)
    write("0|1")
    assert bench.load_chrom(22)[1].shape == (2, 0)
