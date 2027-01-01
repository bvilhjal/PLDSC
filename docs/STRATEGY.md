# PLDSC strategy: LD Score regression on multi-ancestry data

Started 2026-09-25. Updated through 2026-12-22. This file keeps the
research question, the order of work and the pre-stated gates. The
[report](../report/pldsc-report.pdf) holds the results, with the
derivations in its Appendix B. The 2026-09-24 version is in git history, and
the GC-versus-stratification probe it ran is recorded in report Section D.22.

## 1. The direction

PLDSC asks what goes wrong when LDSC-based tools run on multi-ancestry data,
how large the error is, and what the fix is. We chose this for four reasons.

1. In 1000 Genomes, adjusting for structure with a LOCO relationship matrix
   reduced the mean LD score within ±1 cM by 31.1% in the full panel.
   In EUR it rose by 0.1% (chromosomes 10, 21 and 22, report Chapter 8).
2. The GBMI multi-ancestry meta-analysis used UK Biobank LD scores.
3. The sibling family is going there: LDpred3-atw is cross-ancestry,
   SMARTpred gates on the LDSC intercept with UKB-EUR references, and LDpred3
   initializes h² from LDSC.
4. Measurements and corrections are the only claims that have survived this
   project's prior-art sweeps.

## 2. Where it stands

Table 1. Results through 2026-12-22.

| piece | status |
|---|---|
| Math: MA2, MA6, MA8, MA12 (report Appendix B) | Derived and checked against two exact in-sample identities and direct covariance calculations. |
| Simulation (report Table 2) | default run FAILED its calibration rule; the larger-panel rerun passed, predicted κ within 0.004 |
| 1000G chr22 (report §4) | kill rule: KEEP |
| Step 1, genome-wide κ, 2026-10-08 (report §5) | gate PASS (AFR κ 0.737 / 0.726); bridge FAILED (0.039 > 0.03), so the headline stays chr22's |
| Effect model, 2026-11-17 (report Table 4) | genome-wide rule PASS (α = −0.38 moves AFR κ by −0.020 / −0.015, tolerance 0.03); A1 is conservative |
| Step 3, GBMI asthma, 2026-10-08 (report §6) | gate missed: 0.133 to 0.156 is 1.9 EUR-fit SEs (1.8–2.2 across the ρ bracket); EUR–EAS ρ 0.755 (SE 0.046) |
| Held-out chromosomes, 2026-11-19 (report §6.1) | With all correlations fixed at 0.8, h² rose from 0.133 to 0.155. The error reduction interval (−0.020% to +0.022%) includes zero and the predicted 0.0082% gain. |
| Power, 2026-11-19 (report §10) | At fixed sample size with exact LD, power was 11.8%, 57.8% and 99.0% at second-group shares of 10%, 25% and 50%. |
| Cochran's Q, 2026-11-23 (report §11) | In 11 exact-LD settings with equal intercepts the largest deviation of mean covariance from truth was 1.7%. On 937,544 asthma SNPs the IVW estimate fell 22% below the two-strata estimate, or 19% (1.6 SE) with three intercepts. The cause remains open. |
| Earlier-line drivers corrected and rerun, 2026-12-17 (report §7–8, App. C–E) | local-adaptation power 7.7% for one phenotype (target 80%: FAILED); annotation screen led by background selection (0.281) and MAF-adjusted LLD_AFR (0.104); 1000G LOCO mean score −31.1% within ±1 cM; the 37% spectral-capture claim withdrawn |
| Reference composition (report §8 and D.17) | On chromosomes 10, 21 and 22 the mean score within ±1 cM fell by 1.7% in the historical AMR subset (262 people) and 7.1% in all 347 AMR participants. The chromosome 22 κ grid uses all 347. |

The headline so far. For a meta-analysis of 75% EUR and 25% from one other
1000G superpopulation, with ρ = 0.8, the chr22 panel plug-in κ is
0.75 / 0.84 / 0.87 / 0.90–0.91 for AFR / EAS / SAS / AMR (slope differences
of 25%, 16%, 13% and 9–10%). These are stable to SNP density (±0.015) and
weights, and persist at ρ = 1 (κ = 0.79 for EUR + AFR). The reference choice
therefore rescales reported h² predictably; as a panel plug-in value, κ does
not calibrate absolute bias (report Section B.7).

Only 1.98% of the matched predictor's chr22 variation remains after
rescaling the EUR predictor. If the fitted matched model gave the exact
mean in GBMI asthma, its expected advantage over the best affine EUR
prediction would be 0.0082% of the observed EUR prediction error (report
§6.1). A study dominated by one group can therefore show a large slope
change with little power to distinguish the scores. Section 10.1 proposes
an independent cohort test. To estimate ρ, the pooled statistic alone carries
little information here (Table B.5). Chapter 11 tests what Cochran's Q adds.

## 3. The project

Table 2. One question, three parts.

| part | question | status |
|---|---|---|
| 1. LD scores (core) | Which LD score does a multi-ancestry GWAS follow, and what does the EUR score cost in h² and r_g? | h² done (report §2–6, 10–11); r_g and the cohort test open |
| 2. Enrichment | Do ancestry-informative annotations (background selection, MAF-adjusted LLD_AFR) show false S-LDSC enrichment in multi-ancestry data? | pending the D1(b) kill-test with the raw-loading control (report Section D.21) |
| 3. Intercept | How much do relatives in the LD panel shift the intercept? | Open. The single-chr22 shifts (0.005–0.007 at slope 0.05, 0.033–0.044 at 0.3) measure sensitivity to an imposed denominator, confounded by finite-GRM noise and LD; with a cross-chromosome GRM they fall below 0.001 (report §8; function `pldsc.ld.effective_pair_df`) |

## 4. Next steps, each with its gate

Table 3. Order of work; steps 7–8 come from report §10–11.

| # | task | status | gate |
|---|---|---|---|
| 1 | κ genome-wide | done. Open: the thinned-VCF bridge, which needs the ~15 GB download (`scripts/fetch_1000g.py`) and a fast VCF→cache parser (1a) | rule-cell AFR κ ≤ 0.90 |
| 2 | Prior-art sweep on MA2, MA6, MA8 and κ | partial: Xue & Zhao 2025 has the phenomenon but neither MA2 nor κ (report Section B.8) | if MA2/κ are in print, the paper becomes the measurement plus the casualty |
| 3 | GBMI casualty | asthma done (1.9 SE). Open: COPD, Gout, HF, IPF, Stroke, VTE, with traits and multiplicity rule fixed first | h² moves by more than 2 SE |
| 4 | Cross-trait version of MA2 for r_g | on hold: step 3's gate was missed | only if step 3 survives |
| 5 | Part 2, the D1(b) kill-test | open | as in report Section D.21 |
| 6 | SMARTpred "reference fit" and LDpred3-atw Phase 0 | open | after steps 1–3 |
| 7 | Independent-cohort test, e.g. All of Us (report §10.1) | open | SE(θ⊥) ≤ \|s\|/2.8 planned before outcomes |
| 8 | Cochran's Q beyond asthma (report §11) | open: the IVW shortfall, between- versus within-ancestry Q | a rule stated before each new trait |

## 5. Landscape (single-agent check, 2026-09-24; snippet-level unless noted)

- **LD mismatch in meta-analyses: partial.** GBMI used UK Biobank LD scores on
  its multi-ancestry meta. A 2026 bioRxiv preprint is now citable:
  *"LDSC regression-based heritability estimates can be biased when summary
  statistics are obtained from meta-analysis or imputed variants"*
  (Dong et al., doi 10.64898/2026.07.05.736573, PMID 42465239). It reports
  lower h² after meta-analysis and, separately, after adding imputed variants
  (INFO > 0.9) to array variants (AD 0.265, SE 0.148 → 0.160, SE 0.041) but, on
  the available record, neither the composition-matched score MA2 nor the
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
standalone structure note (report Section E.3), which folds into Part 1's pooled case
(MA11–MA12).

## 7. Risks

Table 4. Limits of the evidence and proposed follow-up.

| risk | status and mitigation |
|---|---|
| chr22 is unrepresentative | Genome-wide κ was within 0.025 of chr22 in all eight fits at 75% EUR and ρ = 0.8. The largest difference across all 72 fits was 0.056 (report Table B.6). The thinned-VCF comparison remains open. |
| MA2 or κ is already in print | the phenomenon is (Xue & Zhao 2025); step 2 |
| No published meta moves by > 2 SE | realized for asthma: a practice note with the κ table and a `pldsc` function, unless step 3 changes it |
| One group dominates, reducing power to distinguish the scores | The asthma comparison was inconclusive. Only the balanced mixture reached 80% power in the simulation (report §6.1, §10). See step 7. |
| ρ is unknown for most traits | stratified estimates or positive-semidefinite brackets; Q for pooled releases (step 8) |
| Model assumptions (A1, η = 1, one map) | The genome-wide α = −0.38 comparison met the 0.03 tolerance. The chr22 comparison across two exponents missed at 0.039 (Table 4 of the report). At η = 0.8 / 1.25, AFR κ was 0.716 / 0.761. Map sensitivity remains open. |
