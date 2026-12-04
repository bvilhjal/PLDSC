# PLDSC strategy: LD Score regression on multi-ancestry data

Date: 2026-09-25; §2, §4 and §7 updated 2026-12-04. This file keeps the
research question, the order of work and the pre-stated gates; the
[unified report](../report/methods.md) holds the results and
[MULTI_ANCESTRY.md](MULTI_ANCESTRY.md) the derivations. The 2026-09-24
version is in git history, and the GC-versus-stratification probe it ran is
recorded in [the experiment results](../experiments/RESULTS.md).

## 1. The direction

PLDSC asks what goes wrong when LDSC-based tools run on multi-ancestry data,
how large the error is, and what the fix is. We chose this for four reasons.

1. It is the only regime where our own measurements are material: the
   windowed structure share is about 0% in EUR and 29% in the 1000G
   multi-ancestry panel (METHOD §10).
2. Multi-ancestry meta-analyses routinely run LDSC with European LD scores;
   GBMI did so with a heuristic justification.
3. The sibling family is going there: LDpred3-atw is cross-ancestry,
   SMARTpred gates on the LDSC intercept with UKB-EUR references, and LDpred3
   initializes h² from LDSC.
4. Measurements and corrections are the only claims that have survived this
   project's prior-art sweeps.

## 2. Where it stands

Table 1. Built and measured (2026-12-04).

| piece | status |
|---|---|
| Math: MA2, MA6, MA8, MA12 ([MULTI_ANCESTRY.md](MULTI_ANCESTRY.md)) | derived; 17 unit tests, two exact in-sample identities |
| Simulation (report Table 2) | default run FAILED its calibration rule; the larger-panel rerun passed, predicted κ within 0.004 |
| 1000G chr22 (report §4) | kill rule: KEEP |
| Step 1, genome-wide κ, 2026-10-08 (report §5) | gate PASS (AFR κ 0.737 / 0.726); bridge FAILED (0.039 > 0.03), so the headline stays chr22's |
| Effect model, 2026-11-17 (report Table 4) | genome-wide rule PASS (α = −0.38 moves AFR κ by −0.020 / −0.015, tolerance 0.03); A1 is conservative |
| Step 3, GBMI asthma, 2026-10-08 (report §6) | gate missed: 0.133 to 0.156 is 1.9 EUR-fit SEs (1.8–2.2 across the ρ bracket); EUR–EAS ρ 0.755 (SE 0.046) |
| Held-out chromosomes, 2026-11-19 (report §6.1) | no improvement: error fell by 0.0007% (95% interval −0.020% to +0.022%) |
| Power, 2026-11-19 (report §10) | 57.8% at a 25% second group; only a balanced mixture reached 80% |
| Cochran's Q, 2026-11-23 (report §11) | simulation rules passed. Asthma (no prior rule): Z and Q matched the two-strata covariance under sample-size weights but fell 22% below it under IVW, 19% (1.6 SE) with three stratum intercepts; cause unknown |

The headline so far. For a meta-analysis of 75% EUR and 25% from one other
1000G superpopulation, with ρ = 0.8, the chr22 panel plug-in κ is
0.75 / 0.84 / 0.87 / 0.90–0.91 for AFR / EAS / SAS / AMR (slope differences
of 25%, 16%, 13% and 9–10%). These are stable to SNP density (±0.015) and
weights, and persist at ρ = 1 (κ = 0.79 for EUR + AFR). The reference choice
therefore rescales reported h² predictably; as a panel plug-in value, κ does
not calibrate absolute bias (MULTI_ANCESTRY §7).

Choosing between the scores is much harder. Only 1.98% of the matched
predictor's chr22 variation remains after rescaling the EUR predictor, and
even an exact matched score would gain only 0.0082% in asthma prediction. In
other words, a study dominated by one group can show a large slope change yet
not tell the scores apart. That needs a balanced cohort (report §10.1) or
Cochran's Q (report §11), because the pooled statistic alone barely
identifies ρ (MULTI_ANCESTRY Table 5).

## 3. The project

Table 2. One question, three parts.

| part | question | status |
|---|---|---|
| 1. LD scores (core) | Which LD score does a multi-ancestry GWAS follow, and what does the EUR score cost in h² and r_g? | h² done (report §2–6, 10–11); r_g and the cohort test open |
| 2. Enrichment | Do ancestry-informative annotations (LLD_AFR, allele age) show false S-LDSC enrichment in multi-ancestry data? | pending the D1(b) kill-test with the raw-loading control ([D1_ANNOTATION_GATE](D1_ANNOTATION_GATE.md)) |
| 3. Intercept | How much do relatives in the LD panel shift the intercept? | small: ~0.005 typical, ~0.03 at biobank slope (report §8; `effective_pair_df`) |

## 4. Next steps, each with its gate

Table 3. Order of work; steps 7–8 come from report §10–11.

| # | task | status | gate |
|---|---|---|---|
| 1 | κ genome-wide | done. Open: the thinned-VCF bridge, which needs the ~15 GB download (`scripts/fetch_1000g.py`) and a fast VCF→cache parser (1a) | rule-cell AFR κ ≤ 0.90 |
| 2 | Prior-art sweep on MA2, MA6, MA8 and κ (generalize `workflows/scripts/pldsc-prior-art-sweep.js`) | partial: Xue & Zhao 2025 has the phenomenon but neither MA2 nor κ ([PRIOR_ART](PRIOR_ART.md)) | if MA2/κ are in print, the paper becomes the measurement plus the casualty |
| 3 | GBMI casualty | asthma done (1.9 SE). Open: COPD, Gout, HF, IPF, Stroke, VTE, with traits and multiplicity rule fixed first | h² moves by more than 2 SE |
| 4 | Cross-trait version of MA2 for r_g | on hold: step 3's gate was missed | only if step 3 survives |
| 5 | Part 2, the D1(b) kill-test | open | as in D1_ANNOTATION_GATE |
| 6 | SMARTpred "reference fit" and LDpred3-atw Phase 0 | open | after steps 1–3 |
| 7 | Independent-cohort test, e.g. All of Us (report §10.1) | open | SE(θ⊥) ≤ \|s\|/2.8 planned before outcomes |
| 8 | Cochran's Q beyond asthma (report §11) | open: the IVW shortfall, between- versus within-ancestry Q | a rule stated before each new trait |

## 5. Landscape (single-agent check, 2026-09-24; snippet-level unless noted)

- **LD mismatch in meta-analyses: partial.** GBMI used UKB-EUR LD scores on
  its multi-ancestry meta. A 2026 bioRxiv preprint is now citable:
  *"LDSC regression-based heritability estimates can be biased when summary
  statistics are obtained from meta-analysis or imputed variants"*
  (doi 10.64898/2026.07.05.736573, PMID 42465239) — it reports the phenomenon
  and one magnitude (AD 0.265 → 0.160 with imputed variants) but, on the
  available record, neither the composition-matched score MA2 nor the
  panel-only κ. Popcorn and S-LDXR use cross-population LD for ancestry-specific
  summary statistics and distinguish effect scales. [Momin et al.](https://www.nature.com/articles/s41467-023-36281-x)
  estimate cross-ancestry genetic correlation from individual-level data.
  [Luo et al.](https://pubmed.ncbi.nlm.nih.gov/33987664/) developed cov-LDSC
  for GWAS in admixed samples. Both are relevant comparators when defining
  the target of a multi-ancestry meta-analysis.
- **Relatives in LD panels: open.** Pan-UKB's LD code uses raw n in its r²
  correction (code read). The NYGC 3,202-sample 1000G set includes 602 trios.
- **False S-LDSC enrichment on ancestry-correlated annotations: mostly open.**
  Bhatia 2016 is prior art for the raw-loading control.
- **Admixture LD under global PCs: partial.** cov-LDSC recommends 20 cM
  windows for admixed samples. HAMSTA's LAD score is the nearest
  local-ancestry analogue.

## 6. What we stop

We stop new estimators and constructions, including the local-ancestry LD
score and `P_c`, because four sweeps have closed every construction claim this
project made. We also stop prior-art sweeps on theory claims and the
standalone WHEN_STRUCTURE_MATTERS note, which folds into Part 1's pooled case
(MA11–MA12).

## 7. Risks

| risk | status and mitigation |
|---|---|
| chr22 is unrepresentative | genome-wide κ is within 0.025 of chr22 (MULTI_ANCESTRY Table 6); bridge open |
| MA2 or κ is already in print | the phenomenon is (Xue & Zhao 2025); step 2 |
| No published meta moves by > 2 SE | realized for asthma: a practice note with the κ table and a `pldsc` function, unless step 3 changes it |
| One group dominates, so the scores cannot be told apart | confirmed (report §6.1, §10); step 7 |
| ρ is unknown for most traits | stratified estimates or positive-semidefinite brackets; Q for pooled releases (step 8) |
| Model assumptions (A1, η = 1, one map) | effect model within 0.03; η = 0.8 / 1.25 gives AFR 0.716 / 0.761; the map remains |
