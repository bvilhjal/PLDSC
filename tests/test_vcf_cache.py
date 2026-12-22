"""Small phased VCFs exercise the same cache as the download script."""
import gzip
import io
from pathlib import Path
import tarfile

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


def _bench(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "experiments"))
    import realdata_1000g_benchmarks as bench
    monkeypatch.setattr(bench, "CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(bench, "SCRATCH", str(tmp_path))
    monkeypatch.setitem(bench.THIN, 22, 1)
    return bench


def _write_vcf(path, pos, gt):
    with gzip.open(path, "wt") as f:
        f.write("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\ta\tb\n"
                f"22\t{pos}\t.\tA\tG\t.\t.\t.\tGT\t0|0\t{gt}\n")


def test_vcf_cache_parses_the_bytes_it_hashed(tmp_path, monkeypatch):
    bench = _bench(tmp_path, monkeypatch)
    source = Path(bench.vcf_path(22))
    _write_vcf(source, 101, "1|1")
    newer = tmp_path / "newer.vcf.gz"
    _write_vcf(newer, 102, "0|1")
    makedirs = bench.os.makedirs

    def publish_between_hash_and_parse(*args, **kwargs):
        newer.replace(source)
        makedirs(*args, **kwargs)

    monkeypatch.setattr(bench.os, "makedirs", publish_between_hash_and_parse)
    bench.parse_and_cache(22)
    _, pos_path, _ = bench.cache_paths(22)
    assert not newer.exists()
    np.testing.assert_array_equal(np.load(pos_path), [101])


@pytest.mark.parametrize("existing", [False, True])
def test_interrupted_map_conversion_publishes_nothing(tmp_path, monkeypatch, existing):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import fetch_1000g
    maps = tmp_path / "maps"
    maps.mkdir()
    member = tmp_path / "chr22.b37.gmap.gz"
    with gzip.open(member, "wt") as f:
        f.write("pos\tchr\tcM\n101\t22\t0.1\n202\t22\t0.2\n303\t2")
    archive = tmp_path / "maps.tar.gz"
    with tarfile.open(archive, "w:gz") as tf:
        tf.add(member, arcname=member.name)
    names = [member.name, "plink.chr22.GRCh37.map"]
    if existing:
        for name in names:
            (maps / name).write_text("previous")
    monkeypatch.setattr(fetch_1000g, "MAPS", str(maps))
    monkeypatch.setattr(fetch_1000g, "fetch", lambda *a, **k: str(archive))
    with pytest.raises(ValueError):
        fetch_1000g.fetch_maps([22])
    assert sorted(p.name for p in maps.iterdir()) == (sorted(names) if existing else [])
    assert all((maps / name).read_text() == "previous" for name in names if existing)


def test_writers_leave_each_others_staging_files(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "scripts"))
    monkeypatch.syspath_prepend(str(root / "experiments"))
    import fetch_1000g
    import multiancestry_genome_kappa as kappa
    monkeypatch.setattr(fetch_1000g.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(b"new"))
    dest, cache = tmp_path / "data", tmp_path / "chr22.npz"
    others = [tmp_path / "data.part", tmp_path / "chr22.tmp.npz"]
    for other in others:
        other.write_text("other writer")
    fetch_1000g.fetch("url", str(dest), [("size", "3")])
    kappa.save(str(cache), "cfg", x=np.arange(3))
    assert dest.read_bytes() == b"new" and str(kappa.cached(str(cache), "cfg")["config"]) == "cfg"
    assert all(other.read_text() == "other writer" for other in others)
    with pytest.raises(SystemExit):
        fetch_1000g.fetch("url", str(dest), [("size", "4")])
    assert sorted(tmp_path.iterdir()) == sorted([dest, cache, *others])


def test_unrestricted_scores_use_the_sample_gram(tmp_path, monkeypatch):
    bench = _bench(tmp_path, monkeypatch)
    spectral, calls = bench.spectral_full_scores, []
    monkeypatch.setattr(bench, "spectral_full_scores", lambda Xn: calls.append(1) or spectral(Xn))
    X = np.random.default_rng(20261222).standard_normal((20, 90))
    X[:, [3, 50]] = 0
    pos = np.arange(90) * 1000
    striped = bench.ld_scores(X, pos, (5,), block=16)
    assert not calls
    full = bench.ld_scores(X, pos)
    assert calls and full["n_excluded"] == striped["n_excluded"] == 2
    np.testing.assert_allclose(full["full"], striped["full"], rtol=0, atol=1e-12)
