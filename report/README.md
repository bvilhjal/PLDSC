# Which LD score matches a GWAS?

Read the [PDF](methods.pdf) or the [Markdown edition](methods.md).
Sections 1–6 cover ordinary LDSC, multi-ancestry meta-analysis, known-truth
simulations, the 1000 Genomes panels and the GBMI asthma application,
including a prediction test on held-out chromosomes (Section 6.1).
Sections 7–9 cover the earlier work on mixed models, relatives, enrichment
and family mechanisms. Section 10 measures power against known truth and
plans an independent-cohort test, Section 11 asks what Cochran's Q adds, and
Section 12 lists the drivers and inputs. The main text keeps the key
equations, numbered (1)–(10), and what they mean; the appended
[Supplementary Methods S1–S7](methods.md#supplementary-methods), with
equations (S1)–(S11), hold the regression details, derivations and proofs.
The [reproduction record](reproduction.txt) contains the numerical output of
the rerun analyses and the SHA-256 digests of the empirical inputs.

## Rebuild the report

Edit [methods.md](methods.md). From the `report` directory, generate the
[standalone LaTeX source](methods.tex) with Pandoc 3.8 and build the PDF
with Tectonic. The second command also works on its own with the distributed
source and the four figure PDFs.

```bash
pandoc --from=markdown-implicit_figures+gfm_auto_identifiers --to=latex --template=layout.tex \
  --lua-filter=pdf_figures.lua --wrap=preserve methods.md -o methods.tex
tectonic methods.tex
```

## Reproduce the figures

From the repository root, install PLDSC with its `plot` extra and run
`python report/reference_figure.py`. It draws each figure at its printed
width, 183 mm, and writes three files to [figures](figures): the vector PDF
that the LaTeX build includes unscaled, a 300 dpi PNG for the Markdown
edition, and a CSV of every plotted value. Unchanged inputs give identical
files on the same plotting stack.

Each figure can be rebuilt from inputs distributed in the repository:

| Figure | Inputs |
|:--|:--|
| [1. Reference composition](figures/reference_composition.pdf) | The [chr22 score bundle](../examples/mini) contains the two scores for every plotted SNP. |
| [2. Asthma prediction](figures/asthma_prediction.pdf) | [22 chromosome cross-products and held-out errors](asthma_score_shape.json) reproduce both fits and their uncertainty. |
| [3. False positives and power](figures/score_shape_power.pdf) | [Simulation counts](score_shape_simulation.json) cover all 18 cells, with 1,000 replicates per cell. |
| [4. Cochran's Q](figures/heterogeneity.pdf) | [Simulation summaries](q_heterogeneity_simulation.json) for every cell and the [asthma estimates](asthma_heterogeneity.json) with their standard errors. |

To regenerate the simulation counts, run `python experiments/score_shape_sim.py --out report/score_shape_simulation.json`.
To regenerate the chromosome summaries, first build the genome-wide scores as described in the
[experiment index](../experiments/README.md), then run
`python experiments/gbmi_asthma_casualty.py --shape-out report/asthma_score_shape.json`.
Use `--score-dir` for a separate directory of source- and map-bound chromosome scores.
For Figure 4, run `python experiments/q_heterogeneity_sim.py --out report/q_heterogeneity_simulation.json`
and `python experiments/gbmi_asthma_heterogeneity.py --out report/asthma_heterogeneity.json`.

## The talk

[talk/](talk) holds a methods talk built from this report: `PLDSC_talk.pptx`,
its PDF and speaker notes. Rebuild it from the repository root with
`~/anaconda3/bin/python report/talk/build_deck.py --pdf --previews` (python-pptx,
LibreOffice for the PDF, Tectonic for new equations). Every number on a slide is
read from the evidence files above or the chromosome 22 bundle; `[STORY: ...]`
marks what only the authors can supply.
