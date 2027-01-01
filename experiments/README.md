# Experiments

The scripts here support the multi-ancestry research and the earlier,
concluded estimator investigation. The [report](../report/pldsc-report.pdf) explains what the experiments
establish; its Appendix D keeps each experiment's protocol, outcome,
corrections and negative findings, and Appendix B the multi-ancestry model
and its limitations. Run commands from the repository root with PLDSC installed.

## Multi-ancestry studies

- [Monte Carlo validation](multiancestry_meta_sim.py):
  `python experiments/multiancestry_meta_sim.py --n-ref 6000`. The default
  400-person reference-panel run failed its original calibration checks.
  The 6,000-person rerun met the revised tolerances of 5% for absolute
  recovery and 0.03 for the slope ratio (report Chapter 3, Table 2 and
  Section D.23).
- [Chromosome 22 panel analysis](multiancestry_1000g_meta.py): requires the
  1000 Genomes scratch data described below. The aggregate bundle reproduces
  selected tables without a download: `python examples/reproduce_chr22_tables.py`.
- [Genome-wide analysis](multiancestry_genome_kappa.py): requires the
  bigsnpr 1000 Genomes genotype files and maps described in the script.
- [Effect-model sensitivity](multiancestry_alpha_kappa.py): kappa under
  shared per-allele effects with variance proportional to `[p(1-p)]^alpha`;
  same data as the genome-wide analysis, chr22 by default.
- [GBMI asthma](gbmi_asthma_casualty.py): requires six GBMI summary-statistics
  files and the genome-wide score cache. The script records their sources,
  checksums and analysis rules. With `--shape-out /tmp/asthma_score_shape.json`
  it also compares models on held-out chromosomes with all correlations fixed at 0.8.
- [Power to distinguish the two scores](score_shape_sim.py) uses independent
  Gaussian LD blocks, independent reference samples and known null and matched
  GWAS means. Run `python experiments/score_shape_sim.py --out /tmp/score_shape_simulation.json`.
  Report Chapter 10 gives coverage, power and design implications.
- [Reference-score noise](reference_score_noise.py): a known-truth simulation
  illustrating the limitations of panel plug-in slope comparisons.
- [Cochran's Q as a second summary](q_heterogeneity_sim.py): a known-truth
  simulation on 1000 Genomes block LD, with four rules stated in the driver
  (three before the full run, a fourth before the unequal-intercept arm).
  It asks whether a pooled statistic with its Q recovers cross-ancestry
  covariance, and whether within-ancestry Q corrects a cross-ancestry
  correlation for differences between cohorts. Requires the bigsnpr genotype
  files. Run `python experiments/q_heterogeneity_sim.py --out /tmp/q_simulation.json`
  (about an hour); `--quick` uses chr22.
- [Asthma heterogeneity](gbmi_asthma_heterogeneity.py): the same two
  questions on the GBMI EUR and EAS releases. Exploratory; requires SciPy,
  the two GBMI files and the genome-wide score cache. Run
  `python experiments/gbmi_asthma_heterogeneity.py --out /tmp/q_asthma.json`.
  Report Chapter 11 gives both sets of results.

Write reruns to new paths: the JSON files under `report/` are the archived
inputs of Figures 2–4 and Chapters 10–11, so keep new output separate from
them (see [report/README.md](../report/README.md)).

For the chromosome 22 genotype-based analysis, fetch the sources using
`python scripts/fetch_1000g.py --maps 22 --chrom 22 --panel --build-cache 22`.
The data and caches live in gitignored scratch directories. The
`--build-cache` step requires the source VCF. With that file present,
the parser rebuilds a cache if its recorded VCF SHA-256, thinning interval
or MAF cutoff is missing or differs. Preserve historical caches separately
before rerunning. Without the VCF, analyses can read a complete cache and
warn if it lacks a source digest. See [CONTRIBUTING.md](../CONTRIBUTING.md)
and each script for prerequisites. The committed aggregate bundle's
provenance is in [examples/mini](../examples/mini).

`q_heterogeneity_sim.py` and the GBMI drivers import their shared code from
[q_model.py](q_model.py) (pooled statistic and Q) and
[score_shape.py](score_shape.py) (comparison of two scores).

## Other investigations

Report Appendix D describes the structure decomposition, annotation
and relatedness studies and the concluded mixed-model estimator line, and
Chapters 7–9 summarize them. The scripts remain here so that the recorded
configurations can be inspected and rerun.

Sections D.19 ([effective dimension](relatedness_d2_killtest.py)) and D.20
([intercept sensitivity](d2_intercept_propagation.py)) need chromosomes 21 and
22. D.20 skips its cross-chromosome control when the chr21 cache is absent, so
build it first (see [CONTRIBUTING.md](../CONTRIBUTING.md) before replacing
existing files):

```bash
python scripts/fetch_1000g.py --maps 22 --chrom 21 22 --panel --build-cache 21 22
python experiments/relatedness_d2_killtest.py
python experiments/d2_intercept_propagation.py
```

To repeat the three-chromosome comparison in Section D.17, run
`python experiments/realdata_genome_loco.py` with thinned caches and
GRCh37 maps for chromosomes 10, 21 and 22. Check that the output lists
all three chromosomes. The driver uses each as the target in turn and
builds the relationship matrix from the other two. The historical AMR
subset (CLM, MXL and PUR) appears as `AMR`. The `AMRall` row also
includes PEL. The same filters give different SNP sets in the two
panels. The source releases for chromosomes 10 and 21 remain unknown.

`ldpred3.ldsc_h2` and `bipred.ldsc_rg` call pldsc.
[ldsc_provider_parity_bench.py](ldsc_provider_parity_bench.py) times these
wrappers against direct calls and checks that they return pldsc's results
unchanged. It is for maintainers: install the sibling `ldpred3` and `bipred`
packages and Numba first. On macOS it requires AC power with Low Power Mode off.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  python experiments/ldsc_provider_parity_bench.py
```
