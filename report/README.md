# Which LD score matches a GWAS?

The [PLDSC 0.1.9 report](pldsc-report.pdf) opens with a summary.
Chapters 1–12 cover ordinary LDSC, the multi-ancestry
meta-analysis score, known-truth simulations, the 1000 Genomes panels, the
GBMI asthma application with its held-out-chromosome test (Section 6.1),
the earlier work on mixed models, relatives, enrichment and family
mechanisms (Chapters 7–9), power against known truth (Chapter 10),
Cochran's Q (Chapter 11) and reproduction (Chapter 12). Equations (1)–(10),
Figures 1–4 and Tables 1–11 keep the numbers they had in the earlier
`methods.pdf`, whose Section n is now Chapter n.

The appendices hold what the chapters draw on:

| Appendix | Contents |
|:--|:--|
| A | Supplementary Methods S1–S7, equations (S1)–(S11a) with regression details, derivations and proofs |
| B | Multi-ancestry derivations MA1–MA12 and the complete chromosome 22 grid (Tables B.1–B.7) |
| C | Theory of the mixed-model-matched LD score (Sections C.1–C.15, equations M1–M22a, D1–D3) |
| D | Experiment designs, outcomes and corrections (D.1–D.29), followed by the unrun GEMMA score-test protocol (D.30) |
| E | Directions considered, their gates and their prior art |
| F | The documents this report replaced, each linked in full at commit `90b9eed` |

The [reproduction record](reproduction.txt) preserves the archived runs and
input digests. The [experiment index](../experiments/README.md) explains
how to repeat the revised three-chromosome analysis. Section D.17 gives
the 262-person AMR subset and all 347 AMR participants separately. The
chromosome 22 grid in Appendix B uses all 347.

## Rebuild the report

The source is [pldsc-report.tex](pldsc-report.tex) with one file per
chapter in [chapters/](chapters). From the `report` directory, build with
Tectonic into a scratch directory and copy the PDF back:

```bash
mkdir -p /tmp/pldsc-report
tectonic -X compile --outdir /tmp/pldsc-report pldsc-report.tex
cp /tmp/pldsc-report/pldsc-report.pdf .
```

New results go into the chapter they belong to, and new experiments into
Appendix D. Cite chapters as "Chapter n" and appendix sections as
"Section B.6"; code docstrings cite the report the same way.

## Reproduce the figures

From the repository root, install PLDSC with its `plot` extra and run
`python report/reference_figure.py`. It draws each figure at its printed
width, 183 mm, and writes three files to [figures](figures): the vector PDF
that the LaTeX build includes unscaled, a 300 dpi PNG for the
repository README and the talk, and a CSV of every plotted value. Unchanged inputs give identical
files on the same plotting stack.

Each figure can be rebuilt from inputs distributed in the repository:

| Figure | Inputs |
|:--|:--|
| [1. Reference composition](figures/reference_composition.pdf) | The [chr22 score bundle](../examples/mini) contains the two scores for every plotted SNP. |
| [2. Asthma prediction](figures/asthma_prediction.pdf) | [22 chromosome cross-products and held-out errors](asthma_score_shape.json) reproduce both fits and their uncertainty. |
| [3. False positives and power](figures/score_shape_power.pdf) | [Simulation counts](score_shape_simulation.json) cover all 18 cells, with 1,000 replicates per cell. |
| [4. Cochran's Q](figures/heterogeneity.pdf) | [Simulation summaries](q_heterogeneity_simulation.json) for every cell and the [asthma estimates](asthma_heterogeneity.json) with their standard errors. |

To regenerate the simulation counts, run `python experiments/score_shape_sim.py --out /tmp/score_shape_simulation.json` and compare it with the archived JSON.
To regenerate the chromosome summaries, first build the genome-wide scores as described in the
[experiment index](../experiments/README.md), then run
`python experiments/gbmi_asthma_casualty.py --shape-out /tmp/asthma_score_shape.json`.
Use `--score-dir` for a separate directory of source- and map-bound chromosome scores.

Figure 4 uses the 23 November 2026 [drivers and results at c7383b0](https://github.com/bvilhjal/PLDSC/tree/c7383b05cd7f79cf7aa11f9e0a6765f5c06e77e4).
The [reproduction record](reproduction.txt) gives the input and driver hashes.
To repeat that analysis, use that revision with the original inputs and rebuilt scores.
Keep new output separate from the archived summaries.

```bash
python experiments/q_heterogeneity_sim.py --out /tmp/q_simulation.json
python experiments/gbmi_asthma_heterogeneity.py --score-dir "$SCORE_DIR" --out /tmp/q_asthma.json
```

Set `SCORE_DIR` to the directory of rebuilt genome-wide scores. In 0.1.9,
a three-intercept Z and Q fit stops if the full design lacks rank. If a
jackknife deletion loses rank, the fit retains the estimate and withholds
the SE. Each correlation requires two positive, finite variances. The current
simulation also reports missing tests, rejection among valid tests and
rejections per replicate separately (Chapter 11). The archive retains
the original target for the arm in which two EUR datasets share a
definition. Their correlated deviations give an uncorrected target of
0.866 once both covariance terms enter the calculation. The distinct
exchangeable setting in Figure 4b still has target 0.892 when the
shared-effect correlation is one. The plotted CSV identifies the target
for each estimate.

## The talk

The [talk directory in the Git repository](https://github.com/bvilhjal/PLDSC/tree/main/report/talk)
contains the PowerPoint, PDF, speaker notes and builder. The source distribution
omits the talk. From the root of a Git checkout run
`python report/talk/build_deck.py --pdf --previews` in an environment with
python-pptx, LibreOffice and Tectonic. The slides and notes draw on the
report, the archived estimates and the chromosome 22 bundle.
