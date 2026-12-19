"""End-to-end checks of command-line LDSC against the Python API."""
import gzip
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys

import allelign
import numpy as np
import pytest

from pldsc import ldsc_h2_sumstats, ldsc_rg_sumstats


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


def _command(*args):
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    return subprocess.run([sys.executable, "-m", "pldsc.cli", *map(str, args)],
                          text=True, capture_output=True, env=env, check=False)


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


def test_cli_ldsc_compat_matches_python_and_requires_explicit_m(gwas_files, tmp_path):
    reference, scores, one, two, ell = gwas_files
    w = np.linspace(1., 15., ell.size)
    weights = tmp_path / "weights.npy"
    np.save(weights, w)
    common = ["--w-ld-scores", weights, "--reference", reference, "--ld-scores", scores, "--n-blocks", "8",
              "--include-long-range-ld-grch37", "--allow-low-coverage"]
    run = _command("h2", "--sumstats", one, "--column", "n_eff=N_EFF", "--ldsc-compat", *common)
    assert run.returncode == 2 and "--m-snps" in run.stderr
    run = _command("h2", "--sumstats", one, "--column", "n_eff=N_EFF", "--ldsc-compat", "--m-snps", "120", *common)
    assert run.returncode == 0, run.stderr
    out = json.loads(run.stdout)
    expected = ldsc_h2_sumstats(one, reference, ell, m_snps=120, n_blocks=8,
                                read_options={"n_eff": "N_EFF"}, ldsc_compat=True, w_ld=w)
    assert out["estimate"]["h2"] == pytest.approx(expected.estimate.h2)
    assert out["estimate"]["h2_se"] == pytest.approx(expected.estimate.h2_se)
    assert out["options"]["ldsc_compat"] is True and out["options"]["chi2_cap"] is False
    assert out["options"]["estimator"].startswith("ldsc-compatible (two-step")
    # r_g follows ldsc --rg, which is one-step unless --two-step is given.
    run = _command("rg", "--sumstats1", one, "--sumstats2", two, "--ldsc-compat", "--m-snps", "120", *common)
    assert run.returncode == 0, run.stderr
    out = json.loads(run.stdout)
    expected = ldsc_rg_sumstats(one, two, reference, ell, m_snps=120, n_blocks=8, ldsc_compat=True, w_ld=w)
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
    if "liftover" in inspect.signature(allelign.harmonize).parameters:   # allelign >= 0.3 lifts over itself
        assert "leave out --sumstats-build" in run.stderr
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


def test_cli_ld_reference_prints_the_dropped_ids():
    run = _command("ld-reference")
    assert run.returncode == 0, run.stderr
    reference = json.loads(run.stdout)["reference"]
    ids = reference["dropped_nonpositive_score_ids"]
    assert reference["n_dropped_nonpositive_score"] == len(ids) == 53
    assert ids[0] == "rs12046770"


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
