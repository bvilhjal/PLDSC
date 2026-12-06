# PLDSC

PLDSC estimates SNP heritability with LD Score regression (LDSC) and genetic
correlation with bivariate LDSC from GWAS summary statistics. We adapted its
default regression kernels from LDpred3 and bipred, so they differ from the
reference `ldsc` estimator; the opt-in `--ldsc-compat` mode reproduces that
estimator and is tested against `ldsc`'s own code
([what differs](docs/LDSC.md#ldsc-equivalence)).
[Allelign](https://github.com/bvilhjal/allelign) loads, filters and aligns
the summary statistics, and optional Numba compilation speeds up the block
jackknife.

The package also holds our research on LD scores for structured and
multi-ancestry GWAS. The report
**[Which LD score matches a GWAS?](report/methods.pdf)**
([read online](report/methods.md)) connects ordinary LDSC to multi-ancestry
meta-analysis, with simulations, the GBMI asthma application and the earlier
work on mixed models, relatedness, enrichment, assortative mating and
parental effects. The API may still change before version 1.0.

## Install and run

With Python 3.11 or newer, clone the repository and install it:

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
- `--m-snps` is the number of variants summed into each LD score, not the
  number of GWAS rows kept after filtering, and h² scales with it. The
  bundled `--ld-reference hm3-eur` count (9,997,231) gives h² 1.677 times
  that of the MAF 5–50% count (5,961,159) that published `ldsc` results use.
  To compare with them, pass `--m-snps 5961159`, and add `--ldsc-compat` to
  use ldsc's estimator as well.
- The command line refuses runs with fewer than 200,000 regression SNPs
  (`--min-snps`, `--allow-low-coverage`) and, when `--sumstats-build` is
  given, a build that differs from the reference's. Without that option,
  allelign 0.3 or later detects a GWAS on the other build during alignment,
  lifts it over and records this in the alignment log.
- It reads allelign-supported files and ldsc `munge_sumstats` output (SNP,
  A1, A2, N, Z). The latter's N is a total sample size, so for case-control
  traits see [the LDSC guide](docs/LDSC.md#use-your-own-files).

The QC and alignment logs show what was dropped and why. For a GWAS that
pools ancestries, a single-population reference mis-scales h² and the
genetic covariance; see [Multi-ancestry research](#multi-ancestry-research).

## Guides

- [LDSC guide](docs/LDSC.md): real-data inputs, command-line options,
  allelign QC, Python APIs, interpretation and performance.
- [Runnable notebook](examples/ldsc_notebook.ipynb): create example GWAS,
  preprocess them with allelign and fit both models.
- [Contributing](CONTRIBUTING.md): development setup and checks.

## Multi-ancestry research

When a GWAS meta-analyses several ancestries, the LD score that matches it
combines within- and cross-ancestry scores with weights set by each group's
share of the sample (or its inverse-variance weight). Its slope estimates the
heritability of the meta-analysed GWAS itself, a composition-weighted
combination of the groups' heritabilities and cross-ancestry covariances,
rather than the heritability of any one population.

On 1000 Genomes chromosome 22, a study of 75% EUR and 25% AFR ancestry with
effect correlation 0.8 gives a European-reference estimate 0.750 times the
matched one, yet only 1.98% of the matched score's variation remains after
rescaling the European score. The GBMI asthma data behave the same way. The
matched score moved the heritability estimate from 0.133 to 0.155, but it did
not predict held-out chromosomes better: on 953,596 SNPs the pooled
prediction error fell by 0.0007% (95% interval −0.020% to +0.022%), and the
matched score did better on 13 of 22 chromosomes. In simulations with known
LD, the power to tell the two scores apart rose from 12% at a 90:10 mix to
99% at 50:50, holding total sample size fixed
([prediction test](report/methods.md#61-can-the-scores-predict-an-unseen-chromosome),
[power study](report/methods.md#10-when-can-the-two-scores-be-distinguished)).

A fixed-effect meta-analysis also reports Cochran's Q. In simulations on
1000 Genomes LD, the pooled statistic and Q together recovered the
cross-ancestry genetic covariance, at 1.7 times the standard deviation of the
two-strata estimate for an 85% EUR study (2.0 times with the three stratum
intercepts that inverse-variance weights need). In asthma this fit matched
the two-strata estimate under sample-size weights, but under
inverse-variance weights it stayed 19% (1.6 SE) below it even with three
intercepts, and we do not yet know why
([Section 11](report/methods.md#11-what-does-cochrans-q-add)).

The asthma fits assume equal heritabilities across groups and fixed or
bracketed cross-ancestry correlations. Their estimates are on the balanced
observed scale of a case-control study, so they need a prevalence-based
conversion before comparison with liability-scale values. The
[multi-ancestry notes](docs/MULTI_ANCESTRY.md) give the full derivation.

![Estimated asthma heritability rises from 0.133 to 0.155. Prediction-error changes vary in sign across held-out chromosomes.](report/figures/asthma_prediction.png)

Changing the reference raises the asthma estimate but does not improve
prediction of held-out chromosomes (report Figure 2). Left: estimates with
95% chromosome-jackknife intervals. Right: each point holds out a whole
chromosome, and the diamond pools the errors on all 953,596 SNPs.

Reproduce the chromosome 22 tables from the committed aggregate LD-score
bundle, without downloading genotypes:

```bash
python examples/reproduce_chr22_tables.py
```

See the [experiment index](experiments/README.md) for simulations, data
requirements and historical results, and the [reading guide](docs/READING_ORDER.md)
for the current research and the archived estimator line.
