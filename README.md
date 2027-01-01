# PLDSC

PLDSC estimates SNP heritability with LD Score regression (LDSC) and genetic
correlation with bivariate LDSC from GWAS summary statistics. We adapted its
default regression kernels from LDpred3 and bipred, so they differ from the
reference `ldsc` estimator. The opt-in `--ldsc-compat` mode follows that
estimator on well-identified inputs and is tested against `ldsc`'s own code
([what differs](docs/LDSC.md#ldsc-equivalence)).
[Allelign](https://github.com/bvilhjal/allelign) loads, filters and aligns
the summary statistics, and optional Numba compilation speeds up the block
jackknife.

**[Which LD score matches a GWAS?](report/pldsc-report.pdf)** examines
how reference choice affects the estimated heritability and how well the
scores predict associations on held-out chromosomes. The report connects
ordinary LDSC to multi-ancestry meta-analysis through simulations, 1000
Genomes panels and the GBMI asthma study. The [report guide](report/README.md)
links the derivations, experiment record and data behind each figure.
The API may still change before version 1.0.

## Install and run

With Python 3.10 or newer, clone the repository and install it:

```bash
git clone https://github.com/bvilhjal/PLDSC.git
cd PLDSC
python -m pip install ".[fast]"
```

Allelign and NumPy are installed as dependencies. The `fast` extra installs
Numba; without it, `python -m pip install .` uses the NumPy implementation.
The first accelerated call includes compilation overhead.

Create synthetic inputs in a new directory and run both analyses:

```bash
python examples/ordinary_ldsc.py --out-dir demo-data

pldsc h2 --sumstats demo-data/trait1.tsv.gz \
  --reference demo-data/reference.bim \
  --ld-scores demo-data/reference.ldscores.npy --m-snps 4000 \
  --n-blocks 40 --allow-low-coverage --out demo-data/h2.json

pldsc rg --sumstats1 demo-data/trait1.tsv.gz --sumstats2 demo-data/trait2.tsv.gz \
  --reference demo-data/reference.bim \
  --ld-scores demo-data/reference.ldscores.npy --m-snps 4000 \
  --n-blocks 40 --ncores 2 --allow-low-coverage --out demo-data/rg.json
```

The example also prints the estimates and QC logs, and the JSON files record
the processing and alignment counts. Its z scores are synthetic and
independent, so the run demonstrates the workflow only.

For real data, check four things before interpreting an estimate:

- The reference LD scores must match the GWAS populations and genome build,
  in exactly the order of the reference variants.
- `--m-snps` sets the variant count M used to scale the slope. The bundled
  `--ld-reference hm3-eur` count (9,997,231 variants summed into the scores)
  is 1.677 times the MAF 5–50% count (5,961,159) used in published `ldsc`
  analyses. At fixed regression weights, h² scales with M and M cancels in
  the genetic correlation. In `--ldsc-compat` mode, clipping can also change
  the weights. For the published count use `--m-snps 5961159`; adding
  `--ldsc-compat` also switches to `ldsc`'s estimator.
- The command line refuses runs with fewer than 200,000 regression SNPs
  (`--min-snps`, `--allow-low-coverage`) and, when `--sumstats-build` is
  given, a build that differs from the reference's. When builds are
  undeclared, allelign 0.3 or later can retry alignment after lifting
  coordinates to the reference build. Check the alignment log for
  `liftover` and the match counts. The PyPI `allelign` may be unable to
  lift over without a cached chain; see
  [the fix](docs/LDSC.md#use-your-own-files).
- Check the sample-size source in the QC log, especially for case-control
  traits. PLDSC reads signed Z files, including ldsc `munge_sumstats` output,
  and converts COVID-HGI `all_inv_var_meta_effective` to balanced N. See
  [the LDSC guide](docs/LDSC.md#use-your-own-files).

At biobank sample sizes, the bundled reference raises both intercepts above
their null values without any confounding or overlap
([size of the bias](docs/LDSC.md#intercepts-with-the-bundled-reference)).

The QC and alignment logs show what was dropped and why. For a GWAS that
pools ancestries, a single-population reference can change the scale of h²
and genetic covariance. See [Multi-ancestry research](#multi-ancestry-research).

## Guides

- [LDSC guide](docs/LDSC.md): real-data inputs, command-line options,
  allelign QC, Python APIs, interpretation and performance.
- [Runnable notebook](examples/ldsc_notebook.ipynb): create example GWAS,
  preprocess them with allelign and fit both models.
- [Contributing](CONTRIBUTING.md): development setup and checks.

## Multi-ancestry research

The matched LD score for a multi-ancestry GWAS combines within- and
cross-ancestry LD using the meta-analysis weights, assumed effect correlations
and relative heritabilities. The baseline assumes the same M causal variants
segregate in every ancestry, with equal standardized effect variance across
variants within each ancestry. Under these assumptions the slope on
`N_j L_j / M` estimates the reference heritability. If all ratios are one,
this is the common heritability. With different sets of causal variants,
normalize the effect variances to sum to each ancestry's heritability
(report Equation 3 and Section B.1).

On 1000 Genomes chromosome 22, a 75% EUR, 25% AFR study with equal
heritabilities and effect correlation 0.8 gives a predicted EUR-to-matched
slope ratio of 0.750. This measures sensitivity to the chosen panels and
assumptions. Only 1.98% of the matched score's variation remains after
rescaling the European score.

In GBMI asthma the balanced observed-scale h² rose from 0.133 to 0.156
with the matched score when we used the estimated EUR–EAS correlation
of 0.755 and set the others to 0.8 (Table 5). For prediction we fixed
all correlations at 0.8, giving h² of 0.155 (Figure 2). Both analyses
assumed equal heritabilities. On 953,596 SNPs, pooled prediction error
fell by 0.0007% (95% interval −0.020% to +0.022%). The interval includes
zero and the 0.0082% gain predicted by the fitted model.

How often would a study detect signal beyond the EUR score? In simulations with known
LD, a test of the matched score after adjusting for the EUR score had 12%
power at a 90:10 mix and 99% at 50:50, holding total sample size fixed
(report Chapter 10).

A fixed-effect meta-analysis can also report Cochran's Q. In eleven
simulation settings with exact LD scores, standardized effects and equal stratum
intercepts, the pooled statistic and Q recovered the cross-ancestry genetic
covariance to within 1.7%. At 85% EUR and genetic correlation 0.74, the SD
was 1.7 times that of the two-strata estimate, or 2.0 times with three
intercepts. The latter fit needs a full-rank design. On the 937,544 SNPs
in the EUR–EAS asthma comparison, the pooled fit was close to the
two-strata estimate under sample-size weights. Under
inverse-variance weights it stayed 19% (1.6 SE) below it even with three
intercepts. The contribution of varying cohort weights remains uncertain
(report Chapter 11).

The Q analysis fits the two ancestry-specific heritabilities and their
covariance separately. The estimated pairwise genetic correlation among
EUR datasets assumes that each cohort's inverse-variance weight share
equals its effective sample-size share. The released counts cannot verify this
assumption (report Method S7). Asthma heritabilities use the balanced
observed scale and need a prevalence-based conversion for comparison
with liability-scale values.

![Estimated asthma heritability rises from 0.133 to 0.155. Prediction-error changes vary in sign across held-out chromosomes.](report/figures/asthma_prediction.png)

Changing the reference raises the asthma estimate without a clear gain in
held-out prediction (report Figure 2). The left panel shows estimates with
95% chromosome-jackknife intervals. Each point on the right holds out a whole
chromosome, and the diamond pools the errors on all 953,596 SNPs.

Reproduce the chromosome 22 tables from the committed aggregate LD-score
bundle, without downloading genotypes:

```bash
python examples/reproduce_chr22_tables.py
```

See the [experiment index](experiments/README.md) for simulations and data
requirements, and [STRATEGY.md](docs/STRATEGY.md) for the open questions and
their gates.
