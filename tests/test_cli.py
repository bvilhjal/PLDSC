"""End-to-end checks of command-line LDSC against the Python API."""
import gzip
import hashlib
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys

import allelign
import numpy as np
import pytest
from _pldsc_cli import command as _command

from pldsc import ldsc_h2_sumstats, ldsc_rg_sumstats, load_ld_reference
from pldsc.cli import main


@pytest.fixture
def gwas_files(tmp_path):
    rng = np.random.default_rng(901)
    m = 120
    ids = np.array([f"rs{i}" for i in range(m)])
    pos = np.r_[1_000_000 + 1000 * np.arange(60), 30_000_000 + 1000 * np.arange(20),
                36_000_000 + 1000 * np.arange(40)]
    ell = rng.uniform(1, 4, m)
    n1, n2 = 8000., 7000.
    z1 = rng.normal(size=m) * np.sqrt(1 + n1 * .12 * ell / m)
    z2 = .6 * z1 + rng.normal(size=m) * np.sqrt(1 + n2 * .08 * ell / m)
    reference = tmp_path / "reference.bim"
    reference.write_text("".join(f"6\t{ids[i]}\t0\t{pos[i]}\tA\tC\n" for i in range(m)))
    scores = tmp_path / "scores.npy"
    np.save(scores, ell)
    def write(path, z, n, swap):
        ss = allelign.Sumstats(ids, np.full(m, "6"), pos, np.where(swap, "C", "A"),
                                np.where(swap, "A", "C"), np.where(swap, -z, z) * .01,
                                np.full(m, .01), np.full(m, n), np.full(m, .2), np.ones(m))
        ss.eaf[3] = .001
        allelign.write_sumstats(path, ss)
    one, two = tmp_path / "one.tsv.gz", tmp_path / "two.tsv.gz"
    write(one, z1, n1, np.zeros(m, bool))
    write(two, z2, n2, np.arange(m) % 2 == 0)
    return reference, scores, one, two, ell


def test_cli_fits_match_python_and_record_processing(gwas_files, tmp_path):
    reference, scores, one, two, ell = gwas_files
    common = ["--reference", reference, "--ld-scores", scores, "--m-snps", "120",
              "--n-blocks", "8", "--no-chi2-cap", "--include-long-range-ld-grch37", "--allow-low-coverage"]
    run = _command("h2", "--sumstats", one, "--column", "n_eff=N_EFF", "--ncores", "2", *common)
    assert run.returncode == 0, run.stderr
    out = json.loads(run.stdout)
    expected = ldsc_h2_sumstats(one, reference, ell, m_snps=120, n_blocks=8,
                                 read_options={"n_eff": "N_EFF"}, chi2_cap=False)
    assert out["estimate"]["h2"] == pytest.approx(expected.estimate.h2)
    assert out["estimate"]["h2_se"] == pytest.approx(expected.estimate.h2_se)
    assert out["n_retained"] == len(expected.reference_index)
    assert out["qc"][0]["n_drop_lowMAF"] == 1
    assert out["options"]["read_options"][0]["n_eff"] == "N_EFF"
    assert out["options"]["ncores"] == 2
    assert out["inputs"]["reference_sha256"] == hashlib.sha256(reference.read_bytes()).hexdigest()
    assert out["inputs"]["ld_scores_sha256"] == hashlib.sha256(scores.read_bytes()).hexdigest()
    assert "w_ld_scores_sha256" not in out["inputs"]

    target = tmp_path / "rg.json"
    run = _command("rg", "--sumstats1", one, "--sumstats2", two, "--n-eff2", "7000",
                   "--ncores", "2", "--out", target, *common)
    assert run.returncode == 0, run.stderr
    assert run.stdout == ""
    out = json.loads(target.read_text())
    expected = ldsc_rg_sumstats(one, two, reference, ell, m_snps=120, n_blocks=8,
                                 read_options2={"n_eff": 7000}, ncores=2, chi2_cap=False)
    assert out["estimate"]["rg"] == pytest.approx(expected.estimate.rg)
    assert out["estimate"]["rg_se"] == pytest.approx(expected.estimate.rg_se)
    assert out["estimate"]["gcov"] == pytest.approx(expected.estimate.gcov)
    assert out["alignment"][1]["n_flipped"] == expected.alignment[1]["n_flipped"]
    assert out["n_common"] == expected.n_common
    assert out["qc"][1]["sumstats_parse"]["n_eff_source"] == "scalar"
    previous = target.read_bytes()
    again = _command("rg", "--sumstats1", one, "--sumstats2", two, "--out", target, *common)
    assert again.returncode != 0
    assert target.read_bytes() == previous


def test_cli_leaves_out_long_range_ld_by_default(gwas_files):
    reference, scores, one, two, ell = gwas_files
    args = ["--reference", reference, "--ld-scores", scores, "--m-snps", "120", "--n-blocks", "8",
            "--no-chi2-cap", "--allow-low-coverage"]
    run = _command("rg", "--sumstats1", one, "--sumstats2", two, *args, "--include-apoe")
    assert run.returncode == 0, run.stderr
    out = json.loads(run.stdout)
    # The fixture puts 20 of its 120 reference variants in the MHC.
    assert out["long_range_ld"] == {"genome_build": "GRCh37", "include_apoe": True, "n_dropped": 20,
                                    "reference_build": "not declared; GRCh37 assumed"}
    variants = allelign.read_variants(reference)
    keep = ~allelign.in_long_range_ld(variants.chrom, variants.pos, genome_build="GRCh37",
                                      include_apoe=True)
    expected = ldsc_rg_sumstats(one, two, variants.subset(keep), ell[keep],
                                 m_snps=120, n_blocks=8, chi2_cap=False)
    assert out["estimate"]["rg"] == pytest.approx(expected.estimate.rg)
    # 100 variants outside the region, less one removed by QC (EAF 0.001).
    assert out["n_retained"] == len(expected.reference_index) == 99
    kept = _command("rg", "--sumstats1", one, "--sumstats2", two, *args,
                    "--include-long-range-ld-grch37")
    assert kept.returncode == 0, kept.stderr
    out = json.loads(kept.stdout)
    assert out["long_range_ld"] is None and out["n_retained"] == 119


@pytest.fixture
def joined_gwas(tmp_path):
    reference, scores, trait = (tmp_path / name for name in ("ref.bim", "ld.npy", "joined.tsv"))
    ell = np.linspace(1., 5., 80)
    np.save(scores, ell)
    # One low-INFO row and one APOE row, at opposite ends of the LD range.
    reference.write_text("".join(f"1 rs{i} 0 {100 + i} A C\n" for i in range(79))
                         + "19 rs79 0 45412079 A C\n")
    z = np.sqrt(1 + .22 * ell)
    z[0], z[-1] = 2., 3.
    trait.write_text("SNP A1 A2 BETA SE EAF EAF NEFF N_EFF INFO\n" + "".join(
        f"rs{i} A C {v if i % 2 else -v} 1 .3 .4 50000 100000 {.8 if i == 0 else 1}\n"
        for i, v in enumerate(z)))
    return list(map(str, ["h2", "--sumstats", trait, "--reference", reference, "--ld-scores", scores,
                          "--m-snps", 50000, "--column", "eaf=5", "--allow-low-coverage"]))


def test_cli_indexed_eaf_still_requires_explicit_n(joined_gwas, capsys):
    assert main(joined_gwas) == 2
    error = capsys.readouterr().err
    assert "multiple effective N columns" in error and "n_eff=... On the command line" in error
    assert main([*joined_gwas, "--column", "n_eff=NEFF"]) == 0
    assert json.loads(capsys.readouterr().out)["qc"][0]["sumstats_parse"]["n_eff_source"] == "column:neff"


def test_cli_refuses_to_hash_a_replaced_reference(joined_gwas, monkeypatch, capsys):
    read = allelign.read_variants
    def replace_after_read(path):
        variants = read(path)
        Path(path).write_text("1 rs0 0 100 A C\n")
        return variants
    monkeypatch.setattr(allelign, "read_variants", replace_after_read)
    assert main([*joined_gwas, "--column", "n_eff=NEFF"]) == 2
    result = capsys.readouterr()
    assert not result.out and "ref.bim: input changed" in result.err


@pytest.mark.parametrize("flags", [("--include-apoe",), ("--min-info", ".9")], ids=["apoe", "info"])
def test_cli_explicit_reference_filters_change_h2(joined_gwas, capsys, flags):
    args = [*joined_gwas, "--column", "n_eff=NEFF"]
    assert main(args) == 0
    full = json.loads(capsys.readouterr().out)
    assert main([*args, *flags]) == 0
    filtered = json.loads(capsys.readouterr().out)
    assert full["n_retained"] == 80 and filtered["n_retained"] == 79
    assert filtered["long_range_ld"]["n_dropped"] == int(flags[0] == "--include-apoe")
    assert filtered["qc"][0]["n_drop_lowINFO"] == int(flags[0] == "--min-info")
    assert filtered["estimate"]["h2"] != pytest.approx(full["estimate"]["h2"])


@pytest.mark.parametrize("flag,value,extra", [
    ("--ncores", "0", []), ("--n-blocks", "0", []), ("--n-iter", "-1", []),
    ("--n-blocks", "1", ["--ldsc-compat"]), ("--n-iter", "1", ["--ldsc-compat"]),
    ("--m-snps", "0", []), ("--min-n-ratio", "0", []), ("--min-n-ratio", "1.1", []),
    ("--min-maf", "-.1", []), ("--min-maf", ".51", []),
    ("--min-info", "-.1", []), ("--min-info", "1.1", []), ("--min-info", "nan", []),
])
def test_cli_numeric_preflight_precedes_file_reads(capsys, flag, value, extra):
    args = ["h2", "--sumstats", "missing.tsv", "--reference", "missing.bim", "--ld-scores", "missing.npy"]
    if flag != "--m-snps":
        args += ["--m-snps", "100"]
    assert main([*args, flag, value, *extra]) == 2
    error = capsys.readouterr().err
    assert flag in error and "missing" not in error


def test_cli_rejects_conflicting_inputs_and_writes_strict_json(gwas_files, tmp_path):
    reference, scores, one, _, _ = gwas_files
    common = ["h2", "--sumstats", one, "--reference", reference, "--ld-scores", scores, "--m-snps", "120",
              "--allow-low-coverage"]
    run = _command(*common, "--n-eff", "9000", "--column", "n_eff=N_EFF")
    assert run.returncode == 2 and "one sample-size source" in run.stderr
    run = _command(*common, "--column", "beta=BETA", "--column", "or=BETA")
    assert run.returncode == 2 and "single effect source" in run.stderr
    run = _command(*common, "--include-apoe", "--include-long-range-ld-grch37")
    assert run.returncode == 2 and "no effect" in run.stderr
    run = _command(*common, "--n-blocks", "1")
    assert run.returncode == 0, run.stderr
    out = json.loads(run.stdout, parse_constant=lambda value: pytest.fail(f"nonstandard JSON: {value}"))
    assert out["estimate"]["h2_se"] is None
    bad = tmp_path / "bad.npz"
    np.savez(bad, values=np.ones(120))
    run = _command("h2", "--sumstats", one, "--reference", reference, "--ld-scores", bad, "--m-snps", "120")
    assert run.returncode == 2 and ".npy" in run.stderr


def test_cli_region_filter_uses_reference_coordinates(gwas_files, tmp_path):
    # GWAS rows matched by ID need no positions: regions are found in the reference.
    reference, scores, one, _, ell = gwas_files
    lines = gzip.open(one, "rt").read().splitlines()
    header = lines[0].split("\t")
    keep_columns = [i for i, name in enumerate(header) if name not in ("CHR", "POS")]
    ids_only = tmp_path / "ids_only.tsv"
    ids_only.write_text("".join("\t".join(line.split("\t")[i] for i in keep_columns) + "\n"
                                for line in lines))
    run = _command("h2", "--sumstats", ids_only, "--reference", reference, "--ld-scores", scores,
                   "--m-snps", "120", "--n-blocks", "8", "--no-chi2-cap", "--allow-low-coverage")
    assert run.returncode == 0, run.stderr
    out = json.loads(run.stdout)
    assert out["long_range_ld"]["n_dropped"] == 20
    variants = allelign.read_variants(reference)
    keep = ~allelign.in_long_range_ld(variants.chrom, variants.pos, genome_build="GRCh37")
    expected = ldsc_h2_sumstats(ids_only, variants.subset(keep), ell[keep], m_snps=120,
                                n_blocks=8, chi2_cap=False)
    assert out["estimate"]["h2"] == pytest.approx(expected.estimate.h2)
    assert out["n_retained"] == len(expected.reference_index) == 99


def test_prepare_standard_ldsc_scores_aligns_and_rejects_bad_joins(gwas_files, tmp_path):
    reference, _, _, _, ell = gwas_files
    variants = allelign.read_variants(reference)
    order = np.random.default_rng(37).permutation(len(variants))
    def lines(indices):
        return "CHR SNP BP L2\n" + "".join(
            f"chr6 {variants.id[i]} {variants.pos[i]} {ell[i]}\n" for i in indices)
    first, second = tmp_path / "chr-a.ldscore.gz", tmp_path / "chr-b.ldscore"
    with gzip.open(first, "wt") as stream:
        stream.write(lines(order[:60]))
    second.write_text(lines(order[60:]) + "6 rs_other 42 1.5\n")
    out = tmp_path / "aligned.npy"
    args = ["prepare-scores", "--reference", reference, "--score-files", first, second, "--out", out]
    run = _command(*args)
    assert run.returncode == 0, run.stderr
    np.testing.assert_allclose(np.load(out), ell)
    assert json.loads(run.stdout)["n_ignored_score_rows"] == 1
    assert _command(*args).returncode == 2  # do not overwrite a score vector

    duplicate = tmp_path / "duplicate.ldscore"
    duplicate.write_text(lines([order[0]]))
    bad_out = tmp_path / "bad.npy"
    run = _command("prepare-scores", "--reference", reference, "--score-files", first, second, duplicate,
                   "--out", bad_out)
    assert run.returncode == 2 and "duplicate LD score" in run.stderr
    assert not bad_out.exists()
    run = _command("prepare-scores", "--reference", reference, "--score-files", first, "--out", bad_out)
    assert run.returncode == 2 and "missing for 60" in run.stderr
    mismatch = tmp_path / "mismatch.ldscore"
    i = order[0]
    mismatch.write_text(f"CHR SNP BP L2\n6 {variants.id[i]} {variants.pos[i] + 1} 1.0\n")
    run = _command("prepare-scores", "--reference", reference, "--score-files", mismatch, "--out", bad_out)
    assert run.returncode == 2 and "coordinates disagree" in run.stderr


def test_notebook_code_runs_in_a_fresh_python_process():
    project = Path(__file__).resolve().parents[1]
    notebook = project / "examples" / "ldsc_notebook.ipynb"
    program = """
import json, math, sys
notebook = json.load(open(sys.argv[1], encoding='utf-8'))
scope = {'__name__': '__main__'}
for cell in notebook['cells']:
    if cell['cell_type'] == 'code':
        exec(compile(''.join(cell['source']), '<notebook>', 'exec'), scope)
assert math.isfinite(scope['h2'].estimate.h2)
assert math.isfinite(scope['rg'].estimate.rg)
assert scope['rg'].alignment[1]['n_flipped'] > 0
assert len(scope['rg'].reference_index) > 3000
"""
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    run = subprocess.run([sys.executable, "-c", program, str(notebook)], cwd=project / "examples",
                         text=True, capture_output=True, env=env, check=False)
    assert run.returncode == 0, run.stderr


@pytest.mark.parametrize("filter_regions", [False, True])
def test_cli_ldsc_compat_matches_python_and_requires_explicit_m(gwas_files, tmp_path, filter_regions):
    reference, scores, one, two, ell = gwas_files
    w = np.linspace(1., 15., ell.size)
    weights = tmp_path / "weights.npy"
    np.save(weights, w)
    common = ["--w-ld-scores", weights, "--reference", reference, "--ld-scores", scores, "--n-blocks", "8",
              "--allow-low-coverage"]
    variants = allelign.read_variants(reference)
    if filter_regions:
        keep = ~allelign.in_long_range_ld(variants.chrom, variants.pos, genome_build="GRCh37")
        variants, ell, w = variants.subset(keep), ell[keep], w[keep]
    else:
        common.append("--include-long-range-ld-grch37")
        run = _command("h2", "--sumstats", one, "--column", "n_eff=N_EFF", "--ldsc-compat", *common)
        assert run.returncode == 2 and "--m-snps" in run.stderr
    run = _command("h2", "--sumstats", one, "--column", "n_eff=N_EFF", "--ldsc-compat", "--m-snps", "120", *common)
    assert run.returncode == 0, run.stderr
    out = json.loads(run.stdout)
    expected = ldsc_h2_sumstats(one, variants, ell, m_snps=120, n_blocks=8,
                                read_options={"n_eff": "N_EFF"}, ldsc_compat=True, w_ld=w)
    assert out["estimate"]["h2"] == pytest.approx(expected.estimate.h2)
    assert out["estimate"]["h2_se"] == pytest.approx(expected.estimate.h2_se)
    assert out["options"]["ldsc_compat"] is True and out["options"]["chi2_cap"] is False
    assert out["options"]["estimator"].startswith("ldsc-compatible (two-step")
    assert out["inputs"]["w_ld_scores_sha256"] == hashlib.sha256(weights.read_bytes()).hexdigest()
    if filter_regions:
        assert out["long_range_ld"]["n_dropped"] == 20
    # r_g follows ldsc --rg, which is one-step unless --two-step is given.
    run = _command("rg", "--sumstats1", one, "--sumstats2", two, "--ldsc-compat", "--m-snps", "120", *common)
    assert run.returncode == 0, run.stderr
    out = json.loads(run.stdout)
    expected = ldsc_rg_sumstats(one, two, variants, ell, m_snps=120, n_blocks=8, ldsc_compat=True, w_ld=w)
    assert out["estimate"]["rg"] == pytest.approx(expected.estimate.rg)
    assert out["estimate"]["gcov"] == pytest.approx(expected.estimate.gcov)
    assert out["options"]["estimator"].startswith("ldsc-compatible (one-step")


def _munged_copy(src, dst):
    """Write an ldsc munge_sumstats-style copy (SNP A1 A2 N Z) of an allelign file."""
    ss = allelign.read_sumstats(src)
    z = ss.beta / ss.se
    rows = ["SNP\tA1\tA2\tN\tZ"] + [f"{i}\t{a}\t{b}\t{n:.0f}\t{v:.6f}" for i, a, b, n, v
                                     in zip(ss.id, ss.ea, ss.oa, ss.n_eff, z)]
    rows.append(f"rs_missing\tA\tC\t{ss.n_eff[0]:.0f}\t")                # munge writes NaN as empty
    dst.write_text("\n".join(rows) + "\n")


def test_cli_accepts_ldsc_munged_sumstats(gwas_files, tmp_path):
    reference, scores, one, _, _ = gwas_files
    munged = tmp_path / "one.sumstats"
    _munged_copy(one, munged)
    common = ["--reference", reference, "--ld-scores", scores, "--m-snps", "120", "--n-blocks", "8",
              "--no-chi2-cap", "--include-long-range-ld-grch37", "--allow-low-coverage", "--min-maf", "0"]
    a = _command("h2", "--sumstats", one, *common)
    b = _command("h2", "--sumstats", munged, *common)
    assert a.returncode == 0 and b.returncode == 0, (a.stderr, b.stderr)
    a, b = json.loads(a.stdout), json.loads(b.stdout)
    assert b["qc"][0]["sumstats_parse"]["format"] == "ldsc-munged"
    assert b["qc"][0]["sumstats_parse"]["n_dropped_missing_z_or_n"] == 1
    assert b["n_retained"] == a["n_retained"] == 120
    assert b["estimate"]["h2"] == pytest.approx(a["estimate"]["h2"], rel=1e-5)


def test_cli_fails_closed_on_low_coverage_build_and_out(gwas_files, tmp_path):
    reference, scores, one, two, _ = gwas_files
    base = ["--reference", reference, "--ld-scores", scores, "--m-snps", "120", "--n-blocks", "8"]
    run = _command("h2", "--sumstats", one, *base)
    assert run.returncode == 2 and "--min-snps" in run.stderr and "--allow-low-coverage" in run.stderr
    run = _command("h2", "--sumstats", one, *base, "--min-snps", "50", "--reference-build", "GRCh37")
    assert run.returncode == 0, run.stderr
    out = json.loads(run.stdout)
    assert out["coverage"]["n_regression_snps"] == out["n_retained"] <= 99
    assert out["coverage"]["n_reference_variants"] == 100
    assert out["m_snps"] == {"value": 120, "convention": "user-supplied (--m-snps)"}
    assert out["build_check"] == {"declared": None, "reference": "GRCh37", "status": "unchecked"}
    run = _command("h2", "--sumstats", one, *base, "--allow-low-coverage", "--sumstats-build", "GRCh38",
                   "--reference-build", "GRCh37")
    assert run.returncode == 2 and "GRCh38" in run.stderr
    run = _command("h2", "--sumstats", one, *base, "--allow-low-coverage", "--reference-build", "GRCh38")
    assert run.returncode == 2 and "long-range" in run.stderr
    existing = tmp_path / "exists.json"
    existing.write_text("{}")
    run = _command("h2", "--sumstats", one, *base, "--allow-low-coverage", "--out", existing)
    assert run.returncode == 2 and "already exists" in run.stderr and existing.read_text() == "{}"
    run = _command("h2", "--sumstats", one, *base, "--allow-low-coverage", "--out", tmp_path / "no" / "x.json")
    assert run.returncode == 2 and "does not exist" in run.stderr
    run = _command("rg", "--sumstats1", one, "--sumstats2", two, *base, "--allow-low-coverage")
    assert run.returncode == 0, run.stderr
    est = json.loads(run.stdout)["estimate"]
    assert est["gcov_se"] > 0 and len(est["h2_se"]) == 2 and all(v > 0 for v in est["h2_se"])


def test_cli_explains_build_mismatch_and_small_reference(gwas_files, capsys, monkeypatch):
    reference, scores, one, _, _ = gwas_files
    args = list(map(str, ["h2", "--sumstats", one, "--reference", reference, "--ld-scores", scores,
                         "--m-snps", "120", "--n-blocks", "8", "--reference-build", "GRCh37"]))
    assert main(args) == 2
    low = capsys.readouterr().err
    assert "reference itself has fewer than --min-snps" in low and "adequate_coverage" not in low
    for version in ("0.3.0", "0.3.6", "0.3.10", "unknown"):
        monkeypatch.setattr(allelign, "__version__", version)
        assert main([*args, "--sumstats-build", "GRCh38"]) == 2
        mismatch = capsys.readouterr().err
        assert "Lift the summary statistics" in mismatch
        available = "liftover" in inspect.signature(allelign.harmonize).parameters
        assert ("omit --sumstats-build" in mismatch) == (available and version in ("0.3.6", "0.3.10"))


def test_cli_prepare_scores_error_names_the_column_flags(gwas_files, tmp_path):
    reference, _, _, _, ell = gwas_files
    variants = allelign.read_variants(reference)
    odd = tmp_path / "odd.ldscore"
    odd.write_text("CHR RSID BP LDSCORE" + "".join(
        f"\n6 {variants.id[i]} {variants.pos[i]} {ell[i]}" for i in range(len(variants))) + "\n")
    out = tmp_path / "odd.npy"
    run = _command("prepare-scores", "--reference", reference, "--score-files", odd, "--out", out)
    assert run.returncode == 2 and not out.exists()
    assert "SNP, CHR, BP, L2" in run.stderr
    for flag in ("--id-column", "--chrom-column", "--pos-column", "--score-column"):
        assert flag in run.stderr
    run = _command("prepare-scores", "--reference", reference, "--score-files", odd,
                   "--id-column", "RSID", "--pos-column", "BP", "--score-column", "LDSCORE",
                   "--out", out)
    assert run.returncode == 0, run.stderr
    np.testing.assert_allclose(np.load(out), ell)


def test_cli_help_names_the_column_fields_and_the_compat_iterations():
    from pldsc.cli import _parser
    sub = next(action for action in _parser()._actions if action.dest == "analysis")
    for analysis, fields in (("h2", ("column",)), ("rg", ("column1", "column2"))):
        helps = {action.dest: action.help for action in sub.choices[analysis]._actions}
        for field in fields:
            assert "FIELD is one of" in helps[field] and "log10p" in helps[field]
        assert "fixed at 2 with --ldsc-compat" in helps["n_iter"]


def test_array_api_warns_when_m_snps_defaults_to_rows():
    from pldsc import ldsc_h2, ldsc_rg_z
    rng = np.random.default_rng(2)
    ell = rng.uniform(1, 5, 400)
    z = rng.normal(size=400) * np.sqrt(1 + 0.2 * ell)
    with pytest.warns(UserWarning, match="m_snps"):
        ldsc_h2(z * z, ell, 1000.0, n_blocks=10)
    with pytest.warns(UserWarning, match="m_snps"):
        ldsc_rg_z(z, z + rng.normal(size=400), ell, 1000.0, 1000.0, n_blocks=10)


@pytest.mark.parametrize("flag", ["--ld-scores", "--w-ld-scores"])
def test_empty_score_file_names_flag(gwas_files, tmp_path, flag):
    reference, scores, one, _, _ = gwas_files
    empty = tmp_path / "empty.npy"
    empty.touch()
    args = ["--ld-scores", scores] if flag == "--w-ld-scores" else []
    run = _command("h2", "--sumstats", one, "--reference", reference, "--ldsc-compat",
                   "--m-snps", "120", *args, flag, empty)
    assert run.returncode == 2 and "Traceback" not in run.stderr
    assert flag in run.stderr and str(empty) in run.stderr


@pytest.mark.parametrize("analysis", ["h2", "rg"])
def test_matching_build_declarations_disable_auto_liftover(tmp_path, monkeypatch, capsys, analysis):
    if "liftover" not in inspect.signature(allelign.harmonize).parameters:
        pytest.skip("allelign lacks automatic liftover")
    from allelign import lift

    reference, scores, moved = (tmp_path / name for name in ("ref.bim", "scores.npy", "other-build.tsv"))
    ell = np.linspace(1., 5., 1200)
    pos = 1_000_000 + 1000 * np.arange(ell.size)
    reference.write_text("".join(f"1 rs{i} 0 {p} A G\n" for i, p in enumerate(pos)))
    np.save(scores, ell)
    z = np.where(np.arange(ell.size) % 2, -1, 1) * np.sqrt(1 + .2 * ell)
    moved.write_text("SNP CHR BP A1 A2 N Z\n" + "".join(
        f"rs{i} 1 {p + 50} A G 10000 {v}\n" for i, (p, v) in enumerate(zip(pos, z))))
    chains = {}
    for source, target, offset in (("GRCh37", "GRCh38", 0), ("GRCh38", "GRCh37", 50)):
        chain = tmp_path / f"{source}.chain"
        chain.write_text(f"chain 1 chr1 10000000 + {offset} {offset + 5000000} "
                         f"chr1 10000000 + {50 - offset} {5000050 - offset} 1\n5000000\n")
        chains[source, target] = lift.read_chain(chain)
    monkeypatch.setattr(lift, "load_chain", lambda source, target, **kw: chains[source, target])
    traits = ["--sumstats", moved] if analysis == "h2" else ["--sumstats1", moved, "--sumstats2", moved]
    args = list(map(str, [analysis, *traits, "--reference", reference, "--ld-scores", scores,
                         "--m-snps", ell.size, "--n-blocks", 12, "--reference-build", "GRCh37",
                         "--allow-low-coverage"]))
    with pytest.warns(RuntimeWarning, match="liftover"):
        assert main(args) == 0
    unchecked = json.loads(capsys.readouterr().out)
    assert all(record["liftover"]["applied"] for record in unchecked["alignment"])
    assert unchecked["n_retained"] == ell.size
    code = main([*args, "--sumstats-build", "GRCh37"])
    declared = capsys.readouterr()
    assert code == 2, declared.out
    assert "no variant survived QC and alignment" in declared.err


def test_cli_fit_controls_reach_bundled_fits(tmp_path):
    reference = load_ld_reference()
    variants = reference.variants
    n = 256
    selected = np.r_[np.flatnonzero((variants.chrom == "1") & (reference.maf >= .05))[:n],
                     np.flatnonzero(allelign.in_long_range_ld(variants.chrom, variants.pos,
                                                            genome_build="GRCh37", include_apoe=True))[0]]
    maf = reference.maf[selected]
    sample_size = np.full(n + 1, 50_000.)
    sample_size[0] = 10_000.
    ell = reference.scores[selected]
    rng = np.random.default_rng(42)
    z1 = rng.normal(size=n + 1) * np.sqrt(1 + .05 * ell)
    z2 = .75 * z1 + rng.normal(size=n + 1)
    one, two = tmp_path / "one.tsv", tmp_path / "two.tsv"
    for path, z in ((one, z1), (two, z2)):
        ss = allelign.Sumstats(variants.id[selected], variants.chrom[selected], variants.pos[selected],
                              variants.a1[selected], variants.a2[selected], z, np.ones(n + 1),
                              sample_size, maf, np.ones(n + 1))
        allelign.write_sumstats(path, ss)
    filtered = load_ld_reference(include_apoe=True)
    args = ["--ld-reference", "hm3-eur", "--m-snps", "24000", "--n-iter", "1",
            "--constrain-intercept", ".3", "--allow-ambiguous", "--min-n-ratio", ".1",
            "--include-apoe", "--allow-low-coverage", "--no-chi2-cap"]
    fits = (("h2", ["--sumstats", one], ldsc_h2_sumstats, (one,), 100, ("h2", "h2_se", "intercept")),
            ("rg", ["--sumstats1", one, "--sumstats2", two], ldsc_rg_sumstats, (one, two), 200,
             ("rg", "rg_se", "gcov", "gcov_intercept")))
    for analysis, flags, fit, paths, blocks, fields in fits:
        run = _command(analysis, *flags, *args)
        assert run.returncode == 0, run.stderr
        out = json.loads(run.stdout)
        qc = {"min_n_ratio": .1}
        qc_options = {"qc_options": qc} if analysis == "h2" else {"qc_options1": qc, "qc_options2": qc}
        expected = fit(*paths, filtered.variants, filtered.scores, m_snps=24_000, n_iter=1,
                       constrain_intercept=.3, drop_ambiguous=False, n_blocks=blocks, chi2_cap=False,
                       **qc_options)
        for field in fields:
            assert out["estimate"][field] == pytest.approx(getattr(expected.estimate, field))
        assert out["options"]["n_iter"] == 1
        assert out["options"]["constrain_intercept"] == .3
        assert out["options"]["drop_ambiguous"] is False
        assert out["options"]["qc_options"]["min_n_ratio"] == .1
        assert out["options"]["n_blocks"] == blocks
        assert out["long_range_ld"] == filtered.long_range_ld
        assert out["n_retained"] == len(expected.reference_index) == n
        if analysis == "rg":
            assert out["estimate"]["n_jackknife_blocks"] == 200


@pytest.mark.parametrize("flag", ["--ld-scores", "--w-ld-scores"])
def test_score_matrix_names_flag(gwas_files, tmp_path, flag):
    reference, scores, one, _, ell = gwas_files
    matrix = tmp_path / "matrix.npy"
    np.save(matrix, ell[None, :])
    options = ["--ld-scores", scores] if flag == "--w-ld-scores" else []
    run = _command("h2", "--sumstats", one, "--reference", reference, "--ldsc-compat",
                   "--m-snps", "120", *options, flag, matrix)
    assert run.returncode == 2 and "Traceback" not in run.stderr
    assert flag in run.stderr and str(matrix) in run.stderr and "one-dimensional" in run.stderr


@pytest.mark.parametrize("case", ["truncated-bim", "truncated-scores", "bad-gzip", "bad-unicode", "truncated-gwas",
                                  "deflate-bim", "deflate-scores", "bad-zip"])
def test_cli_read_errors_name_input(gwas_files, tmp_path, case):
    reference, scores, one, _, _ = gwas_files
    invalid_block = gzip.compress(b"")[:10] + b"\x07"  # reserved DEFLATE block type
    if case == "bad-zip":
        bad = tmp_path / "bad.npy"
        bad.write_bytes(b"PK\x03\x04broken")
        run = _command("h2", "--sumstats", one, "--reference", reference, "--ld-scores", bad,
                       "--m-snps", "120")
    elif case in ("truncated-bim", "deflate-bim"):
        bad = tmp_path / "bad.bim.gz"
        bad.write_bytes(invalid_block if case == "deflate-bim" else gzip.compress(reference.read_bytes())[:-6])
        run = _command("h2", "--sumstats", one, "--reference", bad, "--ld-scores", scores,
                       "--m-snps", "120", "--include-long-range-ld-grch37")
    elif case == "truncated-gwas":
        bad = tmp_path / "bad.gwas.gz"
        bad.write_bytes(one.read_bytes()[:-6])
        run = _command("h2", "--sumstats", bad, "--reference", reference, "--ld-scores", scores,
                       "--m-snps", "120")
    else:
        bad = tmp_path / ("bad.tsv" if case == "bad-unicode" else "bad.tsv.gz")
        contents = {"truncated-scores": gzip.compress(b"CHR SNP BP L2\n6 rs0 1000000 2\n")[:-6],
                    "deflate-scores": invalid_block,
                    "bad-gzip": b"not gzip", "bad-unicode": b"\xff"}[case]
        bad.write_bytes(contents)
        run = _command("prepare-scores", "--reference", reference, "--score-files", bad,
                       "--out", tmp_path / "unused.npy")
    assert run.returncode == 2 and "Traceback" not in run.stderr
    assert str(bad) in run.stderr


@pytest.mark.parametrize("header,row", [
    ("SNP WRONG A2 BETA SE N", "rs0 A C .2 .1 4000"),
    ("SNP A1 A2 BETA SE", "rs0 A C .2 .1"),
    ("SNP A1 A2 BETA SE N_EFF NEFF", "rs0 A C .2 .1 4000 3000"),
])
def test_cli_read_errors_name_cli_options(gwas_files, tmp_path, header, row):
    reference, scores, *_ = gwas_files
    path = tmp_path / "bad.tsv"
    path.write_text(f"{header}\n{row}\n")
    run = _command("h2", "--sumstats", path, "--reference", reference, "--ld-scores", scores, "--m-snps", "120")
    assert run.returncode == 2
    assert "On the command line use --column FIELD=COLUMN or --n-eff." in run.stderr
    if "NEFF" in header:
        assert "select one with n_eff=... On the command line" in run.stderr


@pytest.mark.parametrize("competing_writer", [False, True])
def test_cli_score_output_is_published_exclusively(gwas_files, tmp_path, monkeypatch, capsys, competing_writer):
    reference, _, _, _, ell = gwas_files
    variants = allelign.read_variants(reference)
    source, target = tmp_path / "scores.tsv", tmp_path / "output.npy"
    source.write_text("CHR SNP BP L2\n" + "".join(
        f"6 {snp} {pos} {score}\n" for snp, pos, score in zip(variants.id, variants.pos, ell)))
    args = list(map(str, ["prepare-scores", "--reference", reference, "--score-files", source, "--out", target]))
    before = set(tmp_path.iterdir())
    with monkeypatch.context() as patch:
        def interrupted(stream, *args, **kwargs):
            stream.write(b"partial output")
            if competing_writer:
                # Another process wins after the write starts, before publication.
                with target.open("xb") as winner:
                    winner.write(b"winner")
                return
            raise OSError("write interrupted")

        patch.setattr(np, "save", interrupted)
        assert main(args) == 2
    err = capsys.readouterr().err
    if competing_writer:
        assert target.read_bytes() == b"winner"
        assert "already exists" in err
    else:
        assert not target.exists()
        assert "write interrupted" in err
    assert set(tmp_path.iterdir()) == before | ({target} if competing_writer else set())
    if not competing_writer:
        assert main(args) == 0
        np.testing.assert_array_equal(np.load(target), ell)
