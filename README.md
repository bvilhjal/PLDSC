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

The package also holds our research on LD scores for structured and
multi-ancestry GWAS. The report
**[Which LD score matches a GWAS?](report/pldsc-report.pdf)** is the one
report. Its twelve chapters connect ordinary LDSC to multi-ancestry
meta-analysis, with simulations, the GBMI asthma application and the earlier
work on mixed models, relatedness, enrichment, assortative mating and
parental effects; its appendices hold the derivations, the record of every
experiment and the directions we dropped. The API may still change before version 1.0.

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
  the weights. For the published convention use `--ldsc-compat --m-snps 5961159`.
- The command line refuses runs with fewer than 200,000 regression SNPs
  (`--min-snps`, `--allow-low-coverage`) and, when `--sumstats-build` is
  given, a build that differs from the reference's. Without that option,
  allelign 0.3 or later detects a GWAS on the other build during alignment,
  lifts it over and records this in the alignment log.
- Check the sample-size source in the QC log, especially for case-control
  traits. PLDSC reads signed Z files, including ldsc `munge_sumstats` output,
  and converts COVID-HGI `all_inv_var_meta_effective` to balanced N. Refit
  analyses that used the raw column as N. See [the LDSC guide](docs/LDSC.md#use-your-own-files).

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
rescaling the European score. In the GBMI asthma prediction analysis we
fixed all cross-ancestry correlations at 0.8 and assumed equal heritabilities.
The estimated h² rose from 0.133 to 0.155. On 953,596 SNPs the pooled
prediction error fell by 0.0007% (95% interval −0.020% to +0.022%), and the
matched score did better on 13 of 22 chromosomes. In simulations with known
LD, the power to tell the two scores apart rose from 12% at a 90:10 mix to
99% at 50:50, holding total sample size fixed
(report Section 6.1 and Chapter 10).

A fixed-effect meta-analysis also reports Cochran's Q. In simulations on
1000 Genomes LD, the pooled statistic and Q together recovered the
cross-ancestry genetic covariance, at 1.7 times the standard deviation of the
two-strata estimate for an 85% EUR study (2.0 times with the three stratum
intercepts that allow for varying inverse-variance weights). In asthma this
fit was close to the two-strata estimate under sample-size weights. Under
inverse-variance weights it stayed 19% (1.6 SE) below it even with three
intercepts, and we do not yet know why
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
