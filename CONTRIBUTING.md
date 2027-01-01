# Contributing

Use Python 3.10 or newer. From a PLDSC checkout, install the package in
editable mode with the test and optional acceleration dependencies:

```bash
python -m pip install -e ".[test,fast]"
python -m pip install ruff
```

This installs the public `allelign` package from PyPI; for liftover, see the
[pinned install](docs/LDSC.md#use-your-own-files). To develop
against a sibling checkout instead, install `../allelign` in editable mode
first. Add the `plot` extra when working on plots.

## Checks

The main CI matrix tests Python 3.10, 3.11, 3.13 and 3.14 with a pinned
allelign revision. It covers NumPy 1.x on Python 3.10 and plotting on Python 3.13.
A separate Python 3.10 job checks the core estimators without Numba on
NumPy 1.21.6 and allelign 0.1.0.dev8. Run the following checks from the
repository root.

```bash
ruff check .
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 pytest -q
```

Ruff checks pyflakes rules only; long lines and multi-statement lines are
intentional. Pin BLAS threads when comparing numerical results. When changing
an accelerated path, also check its fallback:

```bash
NUMBA_DISABLE_JIT=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  pytest -q tests/test_ldsc_port.py tests/test_review_fixes.py
```

## Experiments and results

The [experiment index](experiments/README.md) describes the current
simulations, real-data inputs and historical results. The committed
[aggregate chromosome 22 bundle](examples/mini) reproduces selected tables
without downloads. Individual-level genotypes and GWAS data belong in
gitignored scratch directories, not in the repository.

Before a fresh chromosome 22 analysis, preserve historical files in
`.scratch_1000g/`. The following command can replace both the VCF and
its derived cache.

```bash
python scripts/fetch_1000g.py --maps 22 --chrom 22 --panel --build-cache 22
```

The default download uses S3 `v5a` with an MD5 check. The EBI fallback
uses `v5b` with a size check and a SHA-256 check where available.
The archived chromosome 22 results used EBI `v5b`. For an exact replay,
verify the local VCF against `VCF_B_SHA256[22]` in
[the fetch script](scripts/fetch_1000g.py) and run `--build-cache 22`
without `--chrom` to avoid replacing it.

For each experiment, record the source, inputs, settings, seed and outcome,
including any pre-stated criteria the experiment failed. Add new outcomes
to [Appendix D](report/chapters/appD-experiment-record.tex) and preserve
the historical results. Distinguish measured performance from projections.

Versions are single-sourced from `pldsc.__version__`; update `CITATION.cff`
and `CHANGELOG.md` with a release. Keep benchmarks separate from tests.
