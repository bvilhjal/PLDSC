# Experiments

The scripts here support the multi-ancestry research and the earlier,
concluded estimator investigation. The [report](../report/pldsc-report.pdf) explains what the experiments
establish; its Appendix D keeps each experiment's protocol, outcome,
corrections and negative findings, and Appendix B the multi-ancestry model
and its limitations. Run commands from the repository root with PLDSC installed.

## Multi-ancestry studies

- [Monte Carlo validation](multiancestry_meta_sim.py):
  `python experiments/multiancestry_meta_sim.py --n-ref 6000`. The default
  400-person reference-panel run failed its original calibration gate; the
  larger-panel rerun and its separately stated gates are documented in
  report Section B.6.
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
  checksums and analysis rules. With `--shape-out report/asthma_score_shape.json`
  it also compares models on held-out chromosomes with all correlations fixed at 0.8.
- [Power to distinguish the two scores](score_shape_sim.py) uses independent
  Gaussian LD blocks, independent reference samples and known null and matched
  GWAS means. Run `python experiments/score_shape_sim.py --out report/score_shape_simulation.json`.
  Report Chapter 10 gives coverage, power and design implications.
- [Reference-score noise](reference_score_noise.py): a known-truth simulation
  illustrating the limitations of panel plug-in slope comparisons.
- [Cochran's Q as a second summary](q_heterogeneity_sim.py): a known-truth
  simulation on 1000 Genomes block LD, with three rules stated in the driver.
  It asks whether a pooled statistic with its Q recovers cross-ancestry
  covariance, and whether within-ancestry Q corrects a cross-ancestry
  correlation for differences between cohorts. Requires the bigsnpr genotype
  files. Run `python experiments/q_heterogeneity_sim.py --out report/q_heterogeneity_simulation.json`
  (about 15 minutes); `--quick` uses chr22.
- [Asthma heterogeneity](gbmi_asthma_heterogeneity.py): the same two
  questions on the GBMI EUR and EAS releases. Exploratory; requires SciPy,
  the two GBMI files and the genome-wide score cache. Run
  `python experiments/gbmi_asthma_heterogeneity.py --out report/asthma_heterogeneity.json`.
  Report Chapter 11 gives both sets of results.

For the chromosome 22 genotype-based analysis, fetch the sources using
`python scripts/fetch_1000g.py --maps 22 --chrom 22 --panel --build-cache 22`.
The data and caches live in gitignored scratch directories. See
[CONTRIBUTING.md](../CONTRIBUTING.md) and each script for prerequisites;
the committed aggregate bundle's provenance is in [examples/mini](../examples/mini).

## Other investigations

Report Appendix D describes the structure decomposition, annotation
and relatedness studies and the concluded mixed-model estimator line, and
Chapters 7–9 summarize them. The scripts remain here so that the recorded
configurations can be inspected and rerun.

For the overhead of the LDpred3 and bipred wrappers over pldsc's regression,
and a check that they pass its results through unchanged, see [ldsc_provider_parity_bench.py](ldsc_provider_parity_bench.py)
and the [LDSC guide](../docs/LDSC.md#interpretation-and-performance).
