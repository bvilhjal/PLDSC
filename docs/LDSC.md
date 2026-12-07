# LDSC and bivariate LDSC

PLDSC estimates SNP heritability with univariate LD Score regression (LDSC)
and genetic correlation with bivariate LDSC, using allelign to read, filter
and harmonize the GWAS summary statistics. The default estimators adapt the
regression kernels of LDpred3 and bipred and differ from the reference
`ldsc` software; an optional compat mode reproduces ldsc's estimator
([LDSC equivalence](#ldsc-equivalence)). The
[unified report](../report/methods.md) ([PDF](../report/methods.pdf))
explains the regressions and how their interpretation changes with study
design and reference population.

## Install and try it

With Python 3.10 or newer, clone the repository and install PLDSC; pip
installs allelign automatically:

```bash
git clone https://github.com/bvilhjal/PLDSC.git
cd PLDSC
python -m pip install ".[fast]"
python examples/ordinary_ldsc.py
```

The example estimates h² and r_g on temporary synthetic files and prints QC
and allele-alignment counts. Its z scores are independent across variants, so
it shows the API but says nothing about calibration. `.[fast]` installs Numba,
which compiles the jackknife on the first call and lets it run blocks in
parallel; without it PLDSC uses NumPy.

## Bundled HapMap3 reference (EUR, GRCh37)

For European-ancestry GWAS on GRCh37 coordinates, PLDSC bundles the HapMap3
LD scores published for LDSC, so no score files are needed:

```python
from pldsc import load_ld_reference, ldsc_rg_sumstats

ref = load_ld_reference("hm3-eur")
rg = ldsc_rg_sumstats("trait1.tsv.gz", "trait2.tsv.gz",
                      ref.variants, ref.scores, m_snps=ref.m_snps, ncores=4)
```

```bash
pldsc rg --sumstats1 trait1.tsv.gz --sumstats2 trait2.tsv.gz \
  --ld-reference hm3-eur --ncores 4 --out rg.json
pldsc h2 --sumstats trait1.tsv.gz --ld-reference hm3-eur --m-snps 5961159
pldsc ld-reference   # provenance of the bundle, as JSON
```

The bundle holds 1,190,268 HapMap3 regression SNPs with LD scores from the
1000 Genomes Phase 3 EUR QC panel (489 people, 1 cM windows), as published
for LD Score regression (Zenodo record 7768714; `scripts/build_ld_reference.py`
rebuilds it). Fifty-three printed SNPs whose published score is not positive
are excluded and listed in the provenance. Its `m_snps` is 9,997,231, the
number of panel variants summed into each score; the original LDSC software
uses the MAF 5–50% count (5,961,159, `ref.m_snps_5_50`, passed with
`--m-snps` in the second example). The choice rescales h² and the genetic
covariance but leaves r_g unchanged when the same count is used in all three
regressions, so state which count a reported h² used.

By default the bundle also leaves out the 30,437 variants in allelign's GRCh37
long-range LD regions, including the MHC, and records the count in
`ref.long_range_ld` (`m_snps` is unchanged). To keep the regions, pass
`include_long_range_ld=True` or `--include-long-range-ld-grch37`;
`include_apoe=True` or `--include-apoe` also leaves out the APOE region. For
other ancestries or GRCh38, supply matched scores, as below.

## Command-line walkthrough

Create synthetic files in a new directory:

```bash
python examples/ordinary_ldsc.py --out-dir demo-data
```

It contains `trait1.tsv.gz`, `trait2.tsv.gz`, `reference.bim` and
`reference.ldscores.npy`, whose scores were summed over 4000 variants, so
`M = 4000`. Fit h² and r_g:

```bash
pldsc h2 --sumstats demo-data/trait1.tsv.gz \
  --reference demo-data/reference.bim \
  --ld-scores demo-data/reference.ldscores.npy --m-snps 4000 \
  --n-blocks 40 --allow-low-coverage --out demo-data/h2.json

pldsc rg --sumstats1 demo-data/trait1.tsv.gz --sumstats2 demo-data/trait2.tsv.gz \
  --reference demo-data/reference.bim \
  --ld-scores demo-data/reference.ldscores.npy --m-snps 4000 \
  --n-blocks 40 --ncores 2 --allow-low-coverage --out demo-data/rg.json
```

The output JSON records the estimates (for r_g also `gcov_se` and both
marginal `h2_se`), versions, inputs, settings, QC and alignment logs, variant
counts before and after the chi-square cap, `coverage`, `m_snps` with its
convention (such as `M_5_50`) and `build_check`. An undefined estimate or SE
is `null`:

```bash
python -m json.tool demo-data/rg.json
```

`--out` refuses to overwrite an existing file and is checked before any data
are read. Without it the JSON goes to standard output; warnings, such as an
undeclared reference build, go to standard error.

The commands stop with exit status 2 when fewer than 200,000 SNPs remain for
the regression, the count below which ldsc warns that estimates are
unreliable. Change the threshold with `--min-snps`, or add
`--allow-low-coverage` to report the fit anyway, as the 4,000-variant demo
does. `--ncores` sets the Numba jackknife threads (default one).
`pldsc h2 --help` and `pldsc rg --help` list all options.

### Use your own files

You need a `.bim` or `.pvar` reference variant table, sorted by position
within contiguous chromosome blocks; a one-dimensional `.npy` vector with one
LD score per reference row, in the same order; and one or two GWAS files
(delimited text, gzipped or not). The scores must suit the GWAS populations
and variant set; PLDSC cannot check this.

GWAS and reference must share a genome build. We recommend declaring both,
with `--sumstats-build` (e.g. `GRCh38`, `hg19`) and, for an explicit
reference, `--reference-build`; a declared mismatch is an error. Undeclared
builds are left to allelign: from version 0.3 it detects a file on the other
build when it matches less than half of the reference, lifts it over
(downloading a UCSC chain file once) and records this under `liftover` in
the alignment log. With older allelign such a file fails the `--min-snps`
check.

The scores must also match the ancestry of the GWAS. For a GWAS or
meta-analysis that pools ancestries, a single-population reference such as
`hm3-eur` mis-scales h² and the genetic covariance, and the estimate becomes a
composition-weighted combination of the groups' heritabilities and
cross-ancestry covariances; see [MULTI_ANCESTRY.md](MULTI_ANCESTRY.md).

Set `--m-snps` as described in
[LD scores and the variant count](#ld-scores-and-the-variant-count). The
fitting commands read `.npy` scores only; to convert LDSC score files with
`CHR`, `SNP`, `BP` and `L2` columns:

```bash
pldsc prepare-scores --reference reference.bim \
  --score-files ldscores/*.l2.ldscore.gz --out reference.ldscores.npy
```

The converter joins by unique variant ID, checks chromosome and position,
and writes the scores in reference order. It rejects missing or duplicated
matches and non-positive scores, and ignores (but counts) score-file rows
outside the reference. Filtering the reference rows to the regression
variants you want does not change `M`. The converter neither infers `M` nor
checks builds: take `M` from the score construction or the matching LDSC
`.M` or `.M_5_50` file.

`allelign inspect trait1.tsv.gz` shows the columns allelign detects. Output
of ldsc's `munge_sumstats.py` (`SNP`, `A1`, `A2`, `N`, `Z`) is also read, as
z scores with unit SE; rows missing Z or N are dropped and counted, and the
parse log reports the format as `ldsc-munged`. These files have no
positions, MAF or INFO, so those filters do not apply. Their `N` is ldsc's
total sample size, which for a case-control GWAS puts h² on the observed
scale at the sample's case fraction φ, 4φ(1 − φ) times the balanced-scale
value. We therefore recommend a constant effective N with `--n-eff`
(`--n-eff1`, `--n-eff2` for r_g).

For nonstandard column names, map each field with `--column` for h², or
`--column1`/`--column2` independently for r_g:

```bash
pldsc h2 --sumstats trait1.tsv.gz --reference reference.bim \
  --ld-scores reference.ldscores.npy --m-snps 1000000 \
  --column beta=EFFECT --column se=STDERR --column n_eff=NEFF --out h2.json

pldsc rg --sumstats1 trait1.tsv.gz --sumstats2 trait2.tsv.gz \
  --reference reference.bim --ld-scores reference.ldscores.npy --m-snps 1000000 \
  --column1 n_eff=NEFF --column2 n_cases=CASES --column2 n_controls=CONTROLS \
  --ncores 4 --out rg.json
```

Fields include `id`, `chrom`, `pos`, `ea`, `oa`, `beta`, `or`, `se`, `pval`,
`n_eff`, `n_cases`, `n_controls`, `eaf` and `info`. A constant effective N
(`--n-eff 100000`) replaces every per-variant N, and conflicting explicit N
sources are rejected; case/control-derived N needs care in meta-analyses
([below](#fit-gwas-files-in-python)).

By default the commands apply allelign's file QC, drop strand-ambiguous
variants, apply the LDSC chi-square cap and leave out the GRCh37 long-range
LD regions, found from the reference coordinates (so GWAS files matched by
ID need no positions). A declared `--reference-build` other than GRCh37 is
therefore an error unless you keep the regions with
`--include-long-range-ld-grch37` (and, if needed, filter with a matching
region list in Python); an undeclared build draws a warning.

`--min-n-ratio`, `--min-maf` and `--min-info` adjust both traits' file QC.
`--allow-ambiguous` and `--no-chi2-cap` change variant selection and need a
specific justification. For `--constrain-intercept`, see
[Interpretation and performance](#interpretation-and-performance).

## Notebook walkthrough

Install Jupyter in the same environment and launch the
[notebook](../examples/ldsc_notebook.ipynb) from the repository root:

```bash
python -m pip install jupyterlab ipykernel
python -m ipykernel install --user --name pldsc --display-name "Python (PLDSC)"
python -m jupyterlab examples/ldsc_notebook.ipynb
```

Choose the Python (PLDSC) kernel and run all cells. The notebook fits both
models on synthetic files and explains how to substitute real paths and `M`.

## Fit GWAS files in Python

Suppose `reference.bim` is a sorted variant table, `reference.ldscores.npy`
holds one LD score per row in the same order, and the GWAS files are on the
same build (these functions do not check builds). Here the scores were
summed over exactly the variants in the table:

```python
import allelign
import numpy as np
from pldsc import ldsc_h2_sumstats, ldsc_rg_sumstats

reference = allelign.read_variants("reference.bim")
scores = np.load("reference.ldscores.npy", allow_pickle=False)
M = len(reference)  # valid here because this is the full score-sum set

h2 = ldsc_h2_sumstats("trait1.tsv.gz", reference, scores, m_snps=M)
rg = ldsc_rg_sumstats("trait1.tsv.gz", "trait2.tsv.gz", reference, scores,
                      m_snps=M, ncores=4)

print("h²:", h2.estimate.h2, "SE:", h2.estimate.h2_se)
print("r_g:", rg.estimate.rg, "SE:", rg.estimate.rg_se)
print("genetic covariance:", rg.estimate.gcov)
print("trait 1 QC:", rg.qc[0])
print("trait 2 alignment:", rg.alignment[1])
print("common before chi-square filter:", rg.n_common,
      "retained:", len(rg.reference_index),
      "removed by chi-square filter:", rg.n_chi2_dropped)
```

The reference can also be a path to a `.bim` or `.pvar` file. If you load
scores from another format, check variant identities and alleles, not just
the vector length.

Each GWAS file needs effect and other alleles, a signed effect (beta or odds
ratio) with its standard error or a p-value, and a per-variant N column or
case/control columns from which allelign derives effective N; the
`sumstats_parse` entry in the QC log names the source used. Column aliases
are listed under `allelign.read_sumstats`; pass other names explicitly, for
example `read_options={"beta": "EFFECT", "se": "STDERR", "n_eff": "NEFF"}`.
When a `TEST` column is present, only `ADD` and `ADD-CONDTL` rows are kept.
For a file with no N column and a justified constant sample size:

```python
h2 = ldsc_h2_sumstats("trait1.tsv.gz", reference, scores, m_snps=M,
                       read_options={"n_eff": 100_000})
```

Note that a numeric `n_eff` overrides every row, even when the file has an N
column; `read_options={"n_eff": "column_name"}` selects a column instead. The
bivariate wrapper takes `read_options1` and `read_options2`. For a
case-control study the usual effective sample size is
`4 / (1 / N_cases + 1 / N_controls)`. For a meta-analysis of non-overlapping
studies with different case fractions, sum the studies' effective sample
sizes rather than applying this formula to pooled counts.

## QC and variant selection

The file wrappers use allelign to remove non-finite effects, non-positive
standard errors or sample sizes and duplicated identifiers, and to filter N
below 70% of the median and, when available, MAF below 0.01 and INFO below
0.7. They then align alleles to the reference, flip effects as needed and
drop ambiguous A/T and C/G sites. Overrides go in `qc_options`, or
`qc_options1` and `qc_options2` (see `allelign.qc_sumstats`). We recommend
reading the alignment logs (one per trait in the `alignment` tuple) for
unmatched variants and allele mismatches before interpreting the estimates.
When both files have coordinates, allelign checks them even for matching
rsIDs, which catches some build mismatches. Use `drop_ambiguous=False` only
when the orientation of palindromic alleles is known independently.

After alignment, the wrappers keep variants with chi-square at most
`max(80, 0.001 * N)` per trait, using each variant's own effective `N`; set
`chi2_cap=False` only when a justified selection has already been made. The
wrappers do not exclude long-range LD regions (a `load_ld_reference` bundle
already lacks them). For your own GRCh37 reference:

```python
ss = allelign.read_sumstats("trait1.tsv.gz")
in_region = allelign.in_long_range_ld(ss.chrom, ss.pos,
                                      genome_build="GRCh37", include_apoe=True)
h2 = ldsc_h2_sumstats(ss.subset(~in_region), reference, scores, m_snps=M)
```

For another build, pass a matching `regions` list to
`allelign.in_long_range_ld`. Both wrappers accept an in-memory
`allelign.Sumstats`; `read_options` apply only to file paths.

## LD scores and the variant count

`m_snps` is the number of variants summed into each LD score, not the number
of GWAS rows that survive QC or enter the regression, and it stays fixed when
regression rows are removed. If the scores sum over one million variants and
800,000 remain, use `m_snps=1_000_000` (`--m-snps 1000000`). Scores of zero or
less, including those made non-positive by a finite-reference correction,
cannot be used; we recommend investigating the reference or variant selection
rather than clipping them.

PLDSC can calculate scores from an LD correlation matrix:

```python
import numpy as np
from pldsc import ld_scores

R = np.array([[1.0, 0.3, 0.1], [0.3, 1.0, 0.2], [0.1, 0.2, 1.0]])
scores = ld_scores(R, n_ref=1_000)  # n_ref is optional
```

For large data, pass disjoint `(matrix, indices)` blocks covering the full
variant map, as dense float or scaled int8 matrices or as `LowRankLD`
factors, which avoid the dense matrix. Block scores omit between-block LD;
`n_ref` applies a finite-reference correction. Scores from a small or
arbitrarily partitioned example are not a validated LDSC reference.
`local_ld_scores` computes windowed scores from genotypes, one chromosome at
a time.

## Use arrays directly

For arrays that are already QC'd, allele-aligned and in genomic order, the
low-level functions skip file processing. Here `z1`, `z2` and `ell` are
aligned one-dimensional arrays and `M` is the count used to construct `ell`:

```python
import numpy as np
from pldsc import ldsc_chi2_keep, ldsc_h2, ldsc_rg_z

N1 = np.full(len(z1), 100_000.0)  # replace with the actual per-variant N
N2 = np.full(len(z2), 80_000.0)
keep1, _ = ldsc_chi2_keep(z1**2, N1)
keep2, _ = ldsc_chi2_keep(z2**2, N2)
keep = keep1 & keep2

h2 = ldsc_h2(z1[keep]**2, ell[keep], N1[keep], m_snps=M)
rg = ldsc_rg_z(z1[keep], z2[keep], ell[keep], N1[keep], N2[keep],
               m_snps=M, ncores=4)
print(h2.h2, h2.h2_se, rg.rg, rg.rg_se)
```

They take scalar or per-variant sample sizes. `ldsc_rg_z` takes signed z
scores; `ldsc_rg` takes LDpred3-standardized effects rather than GWAS betas.
Without `m_snps` the array functions use the number of supplied rows and warn
(`UserWarning`), since that is wrong whenever the scores sum over a larger
set; the compat functions require it.

## LDSC equivalence

Two estimators are available, and neither changes the other's defaults.

| | Default (`ldsc_h2`, `ldsc_rg`, `pldsc h2/rg`) | `ldsc_compat=True`, `--ldsc-compat` | Reference `ldsc` |
|:--|:--|:--|:--|
| Free-intercept h² | one-step IRWLS on all rows | two-step: intercept from χ² < 30, slope on all rows | `--h2`: two-step at 30 |
| r_g and its marginal h² | one-step IRWLS | one-step | `--rg`: one-step unless `--two-step` is given |
| Over-counting weights | regression scores | separate `w_ld` / `--w-ld-scores` (default: regression scores) | `--w-ld` |
| Fitted mean in the weights | floored at 1 | h² clipped to [0, 1], no floor | same as compat |
| Jackknife | weights refit in each deletion | final weights fixed | fixed |
| Blocks | 100 (h²), 200 (r_g) | 200 | 200 |
| χ² cap max(80, 0.001 N) | on in the sumstats functions and CLI | off | off for one-annotation h² and r_g |
| M | bundled count 9,997,231 unless `--m-snps` | must be given | `M_5_50` in published runs |

The compat mode agrees with the estimator code of `bulik/ldsc` (commit
2fdeeb3, run under Python 3 with import changes only) to about 1e-15 for h²,
intercept, r_g, genetic covariance and every SE. We checked this on the
committed fixture `tests/data/ldsc_parity.npz` (3,000 SNPs with per-SNP N,
`w_ld` different from the regression scores, and outliers that trigger the
two-step filter) and on 1,159,831 bundled HapMap3 scores with simulated z.
It does not reproduce ldsc's file handling, allele merging or `.sumstats`
munging. The bundle has no separate `weights_hm3_no_MHC` scores, so with
`--ld-reference` the regression scores also serve as `w_ld` and the
long-range LD filter removes the MHC.

ldsc applies its default two-step cutoff to `--h2` only. In `--rg` it tests
`intercept_h2 is None` after turning that option into a list, so the test
always fails and every r_g regression, including the marginal h² in an r_g
log, is one-step unless `--two-step` is given. Compat mode follows what the
program does: on the parity fixture `ldsc --rg` gives r_g 0.3924
(SE 0.0900), as does `ldsc_rg_compat`, and `ldsc --rg --two-step 30` gives
0.3284 (0.0895), as does `ldsc_rg_compat(..., twostep=30)`. As in ldsc, a
two-step cutoff cannot be combined with a fixed cross-trait intercept.

On equal inputs (`w_ld` equal to the regression scores, the same N and M, no
χ² cap) the default estimator and ldsc's one-step fit agree to about 1e-4 in
h², but their standard errors differ more: 0.0592 against 0.0512 with 200
blocks each on the parity fixture, because the default jackknife refits the
weights in every deletion.

In practice the M convention is the largest difference, since at a given
slope h² and the genetic covariance scale with M. The bundled count
9,997,231 is 1.677 times `M_5_50` = 5,961,159, so default h² from
`--ld-reference hm3-eur` is 1.677 times what the same fit gives with ldsc's
convention; r_g is unchanged. In a review run on 2026-11-23 (not part of the
test suite; regression scores used as `w_ld`), the 2010 GIANT height GWAS
gave h² 0.325 with the default settings and 0.193 with ldsc's estimator and
`M_5_50`, a factor of 1.68. For the 2010 HDL GWAS the factor was 1.19,
because for traits with large loci the two-step estimator and the χ² cap
also matter. We therefore recommend reporting which M and which estimator an
h² used.

The two jackknives also differ in cost. The default refits the weights in
every deletion, whereas the compat jackknife solves one small system per
block with fixed weights. Warm timings on 1,159,831 rows (the bundled scores
with simulated z), 8 cores, Numba 0.62+, 2026-11-23:

| | h², 100 blocks | h², 200 blocks | r_g, 200 blocks |
|:--|--:|--:|--:|
| Default (one core) | 1.2 s | 2.3 s | 5.4 s |
| `ldsc_compat=True` | — | 0.23 s | 0.39 s |
| `bulik/ldsc` estimator code, same inputs | — | 0.32 s | 0.46 s |

The r_g timings for compat mode and ldsc are one-step fits, as `ldsc --rg`
runs by default; with a two-step cutoff of 30 they were 0.69 s and 0.82 s,
measured separately the same day. The default estimator is therefore slower
than ldsc's, and its cost grows linearly with the number of blocks.

## Interpretation and performance

`n_blocks` and `n_iter` (default two weight updates) set the jackknife
blocks and reweighting of the default fits (see the table above). Intercepts
are free by default. `constrain_intercept` (`--constrain-intercept`) fixes
the univariate intercept for h² and the cross-trait intercept for r_g, whose
marginal intercepts stay free. A cross-trait intercept can reflect sample
overlap, correlated confounding or model/reference mismatch, and on its own
it does not separate these.

The estimates are not clipped: a noisy h² can be negative and r_g can fall
outside [-1, 1]. r_g is NaN if a marginal h² is non-positive, and its SE is
NaN if a required jackknife replicate is invalid or fewer than two blocks are
available. Binary-trait h² is not transformed to the liability scale, and
neither estimator implements partitioned h².

`ncores` (or `--ncores`) runs deletions of the default fits in parallel; the
NumPy fallback and the compat mode are serial. Each univariate worker uses
one float64 weight per regression variant as scratch space. Compilation and
cache setup slow the first call. `ldpred3.ldsc_h2` and `bipred.ldsc_rg` call
pldsc; when both are installed, a paired warm timing driver measures their
wrapper overhead and checks that they return pldsc's results unchanged. On
macOS it requires AC power and Low Power Mode off:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python experiments/ldsc_provider_parity_bench.py
```
