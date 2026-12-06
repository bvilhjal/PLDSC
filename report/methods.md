# Which LD score matches a GWAS?

**PLDSC methods, simulations and applications**\
PLDSC 0.1.4, 6 December 2026

A variant can show association because it tags causal variants nearby, and an LD score measures how much tagging each variant does. The same variant, however, tags different neighbours in different populations, and a GWAS can combine those populations in several ways. In this report we ask how much the choice of LD reference changes what we learn about SNP heritability from the resulting summary statistics.

Consider a study with 75% European and 25% African participants and a cross-ancestry effect correlation of 0.8. On 1000 Genomes chromosome 22, regressing the matched score for this study on the European score gives a slope of 0.750, so a European-reference estimate is 0.75 times the matched one. Yet only 2% of the matched score's variation remains after fitting an intercept and rescaling the European score. In other words, the reference can change the reported heritability substantially while the data hold little information about which model describes the GWAS better (Figure 1).

The GBMI asthma data show the same pattern on a real trait. Changing the reference moved the heritability estimate from 0.133 to 0.156 under our central assumptions about sharing between ancestries. In predicting association statistics on chromosomes left out of the fit, the matched score reduced the error by only 0.0007% (95% interval $-0.020\%$ to +0.022%); an exactly correct one would have gained 0.008%. A known-truth experiment shows why even a genome-wide study struggles to choose between the scores when one ancestry group dominates. In practice, the LD reference for a mixed-ancestry meta-analysis is an assumption that sets the scale of the reported heritability, and we recommend reporting it with the estimate.

A fixed-effect meta-analysis usually also reports Cochran's $Q$, and $Q$ carries much of the information that the pooled statistic lacks. In simulations on 1000 Genomes LD, the pooled statistic and $Q$ together recovered the cross-ancestry genetic covariance without ancestry-specific files. For asthma, the same fit matched the estimate from the two ancestry strata under sample-size weights, but under the inverse-variance weights that consortia use it fell 19% (1.6 SE) below, even with a separate intercept for each stratum, and we do not know why. Within one ancestry, $Q$ measures how much datasets differ: the 14 European asthma datasets shared 0.91 (SE 0.04) of a dataset's heritability, and averaged over 14 datasets that is too little to explain why the EUR–EAS correlation is 0.74 rather than one.

Table 1 maps the questions to the sections; [Supplementary Methods S1–S7](#supplementary-methods) hold the derivations, proofs and fitting details.

: **Table 1. Research questions and evidence.**

| Question | Evidence in this report |
|:----------------|:------------------------|
| What does the software estimate? | Univariate and cross-trait slopes, their scale and uncertainty. [Section 1](#1-ordinary-ldsc-and-its-estimands) |
| Which score describes a meta-analysis? | Matched score, simulation against known truth and two reference protocols. [Sections 2–5](#2-how-a-meta-analysis-changes-the-score) |
| Does it matter for a real trait? | Asthma fitted with both scores, then a chromosome prediction test. [Section 6](#6-what-changed-in-the-gbmi-asthma-analysis) |
| What else can create the same signal? | Mixed models, relatives, enrichment, assortative mating and parental effects. [Sections 7–9](#7-a-matched-mixed-model-score-and-the-reason-to-archive-it) |
| How could the model be falsified? | Power and false positives against known truth; a cohort test. [Section 10](#10-when-can-the-two-scores-be-distinguished) |
| What does Cochran's $Q$ add? | A second moment equation, a simulation with stated rules, and asthma. [Section 11](#11-what-does-cochrans-q-add) |

## 1. Ordinary LDSC and its estimands

Let $z_{tj}$ be the signed association statistic for variant $j$ and trait $t$, and $N_{tj}$ its effective sample size. In a matched reference, $r_{jk}$ is the correlation between genotypes at $j$ and $k$. Write $\mathcal M$ for the modeled variant set, $M$ for its size, and take each phenotype to have unit variance. If standardized effects have common variance $h_t^2/M$ and are uncorrelated across loci, the ordinary LDSC approximation is

$$
\ell_j=\sum_{k\in\mathcal M} r_{jk}^2,\qquad
E[z_{tj}^2\mid\ell_j]\simeq a_t+\frac{N_{tj}\ell_j}{M}h_t^2. \tag{1}
$$

Equation (1) predicts larger test statistics at variants that tag more neighbours, and its slope estimates additive SNP heritability on the scale of the phenotype, provided the effect and reference assumptions hold. With two traits, we align both effects to the same allele and fit the marginal and cross moments on the same variants. For genetic covariance $g_{12}$ and genetic correlation $r_g$, the corresponding equations are

$$
E[z_{1j}z_{2j}\mid\ell_j]\simeq a_{12}
+\frac{\sqrt{N_{1j}N_{2j}}\,\ell_j}{M}g_{12},\qquad
r_g=\frac{g_{12}}{\sqrt{h_1^2h_2^2}}. \tag{2}
$$

The free intercepts absorb LD-independent shifts. Both sample overlap and correlated confounding contribute to $a_{12}$, and its value alone cannot tell them apart. Note also that a one-trait fit may retain a different set of SNPs from the two-trait fit and so return a different marginal estimate. [Univariate LDSC](https://doi.org/10.1038/ng.3211) and [cross-trait LDSC](https://doi.org/10.1038/ng.3406).

**Fitting and uncertainty.** PLDSC fits a weighted regression and estimates its uncertainty with a block jackknife. We leave out contiguous genomic blocks (100 for one trait, 200 for two) and refit the weights and, for $r_g$, all three slopes in each deletion, so that nearby SNPs move together instead of counting as independent observations. Estimates can fall outside their population ranges, and a nonpositive marginal heritability makes $r_g$ undefined. The opt-in `--ldsc-compat` mode instead reproduces the reference ldsc estimator, including its two-step univariate fit and fixed-weight jackknife; on a committed fixture it agrees with ldsc's own regression code to rounding error. [Supplementary Method S1](#s1-regression-weights-and-uncertainty) gives the weights, the jackknife formula and how the two estimators differ, and the [LDSC guide](../docs/LDSC.md#ldsc-equivalence) compares them in practice.

**Choosing a scale.** $M$ counts the variants summed into each LD score, so removing regression rows leaves it unchanged. For the bundled GRCh37 HapMap3 EUR scores PLDSC uses $M=9{,}997{,}231$, whereas published ldsc results use the common-variant count, 5,961,159. At identical fitted slopes, the ratio of the two counts (1.677) rescales both $h^2$ and $g_{12}$ and cancels in $r_g$. Binary traits need an explicit prevalence, sampling convention and conversion before their estimates can be reported on the liability scale. Section 12 gives the software entry points.

## 2. How a meta-analysis changes the score

We now consider one trait measured in independent ancestry strata. Within each stratum we assume that population structure is controlled, phenotypes are standardized and all panels count the same allele, and that effects at different variants are uncorrelated. Write $h_a^2$ for the heritability in group $a$, $h_a=\sqrt{h_a^2}$, and $\rho_{ab}$ for the correlation of that trait's standardized effects between groups $a$ and $b$. Equation (2) instead compares two traits.

The score needs both within-group tagging and tagging shared across groups. Let $r^a_{jk}$ be the signed genotype correlation in group $a$, and define the cross-group score $\ell_j^{ab}=\sum_k r^a_{jk}r^b_{jk}$. Its diagonal is the ordinary LD score. An off-diagonal score is large when the same alleles tag the same causal variants in both groups with concordant signs.

Popcorn distinguishes effects per allele from effects per genotype SD. PLDSC's baseline uses the latter (genetic-impact scale). S-LDXR models per-allele effects, with allele-frequency factors in its scores. Its reported correlation cannot in general be inserted unchanged into the baseline. [Brown et al.](https://doi.org/10.1016/j.ajhg.2016.05.001) and [Shi et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC7889654/).

The central phenomenon of this report is already in print: in simulations of EUR- and EAS-like data, [Xue and Zhao](https://doi.org/10.1214/25-AOS2523) (Annals of Statistics, 2025, Section 5.3) found that LD scores from pooled samples bias LDSC heritability and genetic correlation, and that heritability from meta-analysed statistics is biased. Our increment is the composition-weighted score for a given meta-analysis, and a measurement of how large the change is on real panels and a real trait.

Let the meta-analysis report $z_j=\sum_a c_{aj}z_{aj}$, where $\sum_a c_{aj}^2=1$, and $N_a$ is the effective size contributed by group $a$ at variant $j$, with total $N_j$. Set $\eta_a=h_a^2/h^2$ relative to a specified reference heritability $h^2$. The matched score in Equation (3) combines the within- and cross-group tagging with these weights:

$$
\begin{aligned}
 E[z_j^2]&\simeq 1+\frac{N_jh^2}{M} L_j,\\
 L_j&=\sum_{a,b}c_{aj}c_{bj}\frac{\sqrt{N_aN_b}}{N_j}
      \rho_{ab}\sqrt{\eta_a\eta_b}\,\ell_j^{ab}.
\end{aligned}\tag{3}
$$

Equation (3) says that a meta-analysis tags a causal variant through every contributing group and every pair of groups. In a two-group study, simply averaging the two ordinary LD scores misses the shared tagging term and gives the wrong within-group weights. Sample-size weights depend on each group's share of participants. Inverse-variance weights for per-allele effects (IVW) also depend on genotype variance, so the composition can change from SNP to SNP. Availability, imputation and effective $N$ can change it further.

[Supplementary Method S2](#s2-deriving-the-meta-analysis-score) gives the derivation, the two-group formula and bounds on the score at a SNP (which do not determine the slope across SNPs). Overlapping samples need an extra cross-stratum noise covariance. A pooled analysis of individuals agrees with IVW meta-analysis if it adjusts exactly for group indicators and uses the same genotypes and uncorrected LD. Partial adjustment can leave between-group allele-frequency differences in, and other covariates or continuous admixture need their actual residualization. [Pooled-score derivation, MA10–MA12](../docs/MULTI_ANCESTRY.md) and [Lin and Zeng](https://pubmed.ncbi.nlm.nih.gov/19847795/).

## 3. A wrong reference and a known-truth experiment

Let $x_L=(N_j/\bar N)L_j$ be the correct predictor and $x_R=(N_j/\bar N)\ell_j^R$ the predictor actually used. If the expected statistic is $1+s x_L$ with $s=\bar Nh^2/M$, a regression with an intercept and fixed weights $w$ gives

$$
\kappa=\frac{\operatorname{Cov}_w(x_R,x_L)}{\operatorname{Var}_w(x_R)},\qquad
b_R=s\kappa. \tag{4}
$$

Equation (4) describes a change of scale: the wrong-reference slope follows how strongly its predictor tracks the correct one across SNPs, and the intercept absorbs the remaining mean difference. [Supplementary Method S3](#s3-projection-and-predictive-information) derives both coefficients and the prediction benchmark. Substituting a finite-panel estimate for $L$ gives a *panel plug-in* $\kappa$. Because the same EUR genomes contribute errors to both predictors, a ratio close to that plug-in is only a weak test that the underlying $h^2$ is recovered.

For unrelated individuals and an intercept-only model, PLDSC subtracts $(1-\hat r^2)/(n-2)$ from each within-panel squared correlation, which removes the familiar positive null floor under independent Gaussian data. Off-diagonal terms multiply signed correlations from independent panels and have no such additive floor. In both cases noisy estimates of nonzero LD remain. To see how much this noise matters, we ran a control in which both populations had identical block LD and perfectly correlated effects, so the true mismatch factor was exactly one. Across 30 independent draws of two 500-person panels, the plug-in averaged 0.969, while slopes against the known expectation recovered 0.917 (EUR) and 0.959 (matched) of the truth. [Noise-control experiment](../experiments/reference_score_noise.py) and the theory of finite-reference LDSC in [Xue and Zhao](https://doi.org/10.1214/25-AOS2523).

Table 2 asks whether a fitted GWAS slope recovers known heritability as the reference panel grows.

: **Table 2. Mean estimated heritability divided by true heritability in independent-reference simulations.** The final columns use 6,000-person panels and compare the observed ratio of mean slopes to its plug-in prediction. E and F denote simulated groups.

| GWAS composition | True $\rho$ | Weights | Matched, 400 | Matched, 6,000 | E-only / matched | Plug-in |
|:-------|---:|:------|----:|----:|------:|---:|
| E only | 1.0 | Sample size | 0.797 | 1.041 | 1.000 | 1.000 |
| 2 E to 1 F | 1.0 | Sample size | 0.822 | 0.966 | 0.608 | 0.610 |
| 2 E to 1 F | 0.6 | Sample size | 0.821 | 1.047 | 0.547 | 0.548 |
| 2 E to 1 F | 1.0 | IVW | 0.852 | 0.994 | 0.738 | 0.742 |
| 2 E to 1 F | 0.6 | IVW | 0.866 | 0.962 | 0.679 | 0.681 |

Table 2 uses 2,000 SNPs, 3,000 E and up to 1,500 F participants, $h^2=0.5$, shared ancestral frequencies, different LD lengths and OLS. Each of three independently generated genotype and reference sets had 100 phenotype draws per arm. The displayed driver SEs for the large-panel matched fits are 0.022–0.031 when pooling phenotype draws. Only three independent panel realizations contribute to each mean.

With 400 reference individuals per group, both original absolute-calibration checks failed; even the E-only control was attenuated. The agreement of the ratios with the plug-in, seen afterwards, motivated a new rule, and with 6,000 per group the rerun met its separately stated tolerances (5% for absolute recovery, 0.03 for the slope ratio). Large panels therefore recovered the truth in these arms, whereas panels of a few hundred people, the size of the 1000 Genomes superpopulations, attenuated it. [Simulation protocol and driver](../experiments/multiancestry_meta_sim.py).

## 4. What the chromosome 22 panels show

The first empirical study uses phased 1000 Genomes phase 3 genotypes, every tenth biallelic SNP, and windows of $\pm1$ cM on a common GRCh37 map. EUR, AFR, EAS, SAS and AMR are the panel's European, African, East Asian, South Asian and admixed American superpopulation labels. These labels name reference groups and do not imply that a group is homogeneous. The bundle has 9,654 regression candidates with full-panel minor allele frequency (MAF) at least 0.05. The corrected EUR-reference comparison retains 7,837 that are also common in EUR. The assumed GWAS reports a SNP in a group when it is polymorphic with MAF at least 0.01.

Mean within-panel scores across the 9,654 candidates are 9.76 in EUR, 7.32 in AFR and 8.64 in EAS. The EUR–AFR cross score averages 5.08, compared with 6.68 for EUR–EAS. These means illustrate the tagging differences, but the slope in Equation (4) depends on how the scores covary across variants rather than on their means. Figure 1 shows the two scores for individual SNPs and how much the matched pattern changes as the EUR share declines, holding $\rho=0.8$, $\eta=1$ and the sample-size weighting scheme fixed.

![On chromosome 22 the 75% EUR and 25% AFR score lies close to a line of slope 0.750. A matrix shows residual variation for twelve compositions.](figures/reference_composition.png)

**Figure 1. A large slope change can leave little variation with which to test the choice of reference.** a, Matched against EUR LD score for 7,837 chromosome 22 SNPs, for a study of 75% EUR and 25% AFR participants with $\rho=0.8$; both scores include the factor $N_j/\bar N$. Grey dashed line, equal scores; rust line, ordinary least-squares fit with a free intercept. b, Percentage of the matched score's variation that remains after fitting an intercept and rescaling the EUR score, $100[1-\operatorname{corr}(x_L,x_R)^2]$, for twelve compositions; the outlined cell is the study in a. Points and cells come from the [distributed bundle](../examples/mini) and the [figure code](reference_figure.py); [plotted values](figures/reference_composition_source_data.csv).

At 25% AFR the slope is 0.750, but only 1.98% of matched-score variation is distinct from the EUR predictor. At 50% AFR the figures are 0.592 and 8.54%. A small slope and a high correlation are compatible because correlation ignores changes in scale. Residual score variance measures the opportunity to compare predicted patterns. It includes sampling noise from the panel and does not by itself measure power or biological signal.

Our pre-stated rule required $|\kappa-1|\geq0.10$ in at least one 75% EUR comparison, and it passed. The first implementation treated $N$ as constant and admitted SNPs that are rare or missing in EUR; correcting both moved the AFR value from 0.716 to 0.750 and left the decision unchanged. With $\rho=1$ the corrected value is still 0.788. A denser 1-in-3 panel gives 0.743 at $\rho=0.8$. [Complete grid, corrections and panel provenance](../docs/MULTI_ANCESTRY.md).

## 5. From one chromosome to 22 autosomes

A second protocol used the bigsnpr set of 2,490 people, with roughly 1.66 million common reference variants. It retained 1,190,723 EUR-common regression SNPs outside the MHC on the 22 autosomes. Table 3 compares the protocols at the original rule cell. Simplified LDSC weights downweight high-LD and high-expected-$\chi^2$ SNPs. The reported standard errors describe variation across 200 genomic blocks conditional on the panel.

: **Table 3. EUR-reference plug-in slopes for 75% EUR plus one other group.** Standardized effects have equal variance across SNPs and groups, with cross-group correlation 0.8.

| Other 25% | Chr22 OLS | Chr22 weighted | Autosomes OLS (SE) | Autosomes weighted |
|:--|--:|--:|--:|--:|
| AFR | 0.750 | 0.750 | 0.737 (0.005) | 0.726 |
| EAS | 0.841 | 0.845 | 0.846 (0.008) | 0.837 |
| SAS | 0.868 | 0.870 | 0.877 (0.005) | 0.866 |
| AMR | 0.907 | 0.896 | 0.896 (0.004) | 0.891 |

The genome-wide AFR criterion ($\kappa\leq0.90$ under both fits) passed. The bridge between the two protocols did not: when we compared them on the same chromosomes, the largest OLS discrepancy was 0.039 (chromosome 10, AFR), above the prespecified 0.03 tolerance. Each column therefore describes its own variant set, and their close genome-wide values do not make the protocols interchangeable. Fixing the regression set alone at HapMap3 changed the reported genome-wide ratios by at most 0.002; changing which variants enter the tagging sum is a different intervention. [Genome-wide protocol](../experiments/multiancestry_genome_kappa.py).

**Effect-scale sensitivity.** Common standardized-effect variance implies larger per-allele effects at low frequencies. An alternative makes per-allele effect variance proportional to $[\bar p_k(1-\bar p_k)]^\alpha$, with $\bar p_k$ the pooled reference frequency. Each population then scales the effect by its own genotype SD. The assumed $\rho$ is now a per-allele parameter. We report $\pi=\kappa_{\rm meta}/\kappa_{\rm EUR}$ under the same architecture, which removes the shift that the architecture alone causes in a EUR-only study. We use the empirical $\alpha=-0.38$ as a sensitivity analysis, not as a parameter that holds for every trait. [Schoech et al.](https://doi.org/10.1038/s41467-019-08424-6).

Table 4 compares the original architecture with two frequency-dependent alternatives.

: **Table 4. Effect-model sensitivity for 75% EUR and 25% AFR.** Both columns use bigsnpr variants, so the chromosome 22 baseline differs from Table 3. Each entry gives OLS / weighted $\pi$.

| Effect model | Chr22 | All autosomes |
|:--|--:|--:|
| Constant standardized-effect variance | 0.732 / 0.732 | 0.737 / 0.726 |
| Per-allele variance, $\alpha=-1$ | 0.693 / 0.700 | 0.707 / 0.703 |
| Per-allele variance, $\alpha=-0.38$ | 0.699 / 0.709 | 0.716 / 0.711 |

On chromosome 22, the rule covering both $\alpha$ values and both fits missed its tolerance (largest difference 0.039); the genome-wide rule for $\alpha=-0.38$, specified afterwards, passed its 0.03 tolerance. Every frequency-dependent architecture gave a slightly lower ratio, so if anything the constant-variance model understates the mismatch. Relative heritability matters about as much: taking $\eta_{\rm AFR}=0.8$ or 1.25 in the baseline model gives genome-wide OLS values of 0.716 or 0.761. We have not tested ancestry-specific maps or other architectures. [Effect-model protocol](../experiments/multiancestry_alpha_kappa.py).

## 6. What changed in the GBMI asthma analysis?

The Global Biobank Meta-analysis Initiative (GBMI) reported liability-scale SNP heritability of 0.085 for asthma using UK Biobank European LD scores. We ask a narrower question, using the May 2021 all-biobank summary statistics and five ancestry-specific releases: what happens when only the predictor changes, on a common set of 953,596 regression SNPs? The estimated effective-sample composition was approximately 80% EUR and 14% EAS, with each remaining group contributing at most 3%. [GBMI consortium analysis](https://doi.org/10.1016/j.xgen.2022.100192) and [GBMI asthma study](https://doi.org/10.1016/j.xgen.2022.100212).

We joined the GRCh38 GWAS files to GRCh37 scores by rsID, excluded flagged SNPs, checked direct or swapped stratum alleles against the all-biobank file, and inferred effective $N_j$ from standard errors and allele frequency. Both fits used identical SNPs, weights, blocks and all-biobank $N_j$. The matched predictor used stratum-specific information for IVW and assumed equal heritabilities. Only EUR–EAS met the two marginal $h^2$ signal requirements for estimating $\rho$ ($0.755$, SE $0.046$). The other pairs could not be estimated, so we gave them one common value and varied it; 0.901 is the largest value that kept the full correlation matrix and every delete-block matrix positive semidefinite.

Table 5 applies that bracket to the same all-biobank statistics.

: **Table 5. Asthma estimates on the balanced observed scale.** The last column expresses each change from the EUR-reference fit in units of that fit's SE, the denominator fixed before analysis.

| Reference for all-biobank GWAS | Other pairs' $\rho$ | $\hat h^2$ (SE) | Shift / EUR SE |
|:--|--:|--:|--:|
| 1000G EUR | — | 0.1329 (0.0122) | — |
| Matched IVW | 0.600 | 0.1593 (0.0145) | 2.2 |
| Matched IVW | 0.800 | 0.1559 (0.0142) | 1.9 |
| Matched IVW | 0.901 | 0.1543 (0.0141) | 1.8 |

Table 5 answers two questions with different denominators. The paired difference at the central assumption, $+0.023$ (paired SE 0.0023, with each deletion refitting the EUR–EAS $\rho$ and holding the panels fixed), measures how precisely changing the score moves the estimate on these data. Our practical threshold, fixed before the analysis, was a shift of two EUR-fit SEs, and it was crossed only at the low end of the valid bracket. We do not use the smaller paired SE to declare the threshold passed, since that would change the question after seeing the answer.

The observed EUR/matched ratio, 0.852, is close to the plug-in 0.850, but that is expected when the two $N_j$-scaled predictors correlate 0.9965. A post hoc composition-weighted mean of matched stratum estimates was 0.154 (approximate SE 0.012, treating strata as independent), although those strata feed the same meta-analysis and use the same panels. Both comparisons show that the results are consistent; neither gives an independent value of asthma heritability.

At GBMI's prevalence of about 0.085, the conversion factor from the balanced scale is close to one. Reference density, effective-$N$ convention and variant selection still differ from the published analysis. We therefore cannot attribute the difference between 0.133 and the published 0.085 to ancestry composition. [Reanalysis code and file digests](../experiments/gbmi_asthma_casualty.py) and [case-control meta-analysis scaling](https://pmc.ncbi.nlm.nih.gov/articles/PMC10066905/).

### 6.1 Can the scores predict an unseen chromosome?

We returned to the same 953,596 asthma SNPs for an exploratory prediction test. This time all cross-ancestry correlations were fixed at 0.8, including EUR–EAS. For each score we fitted an intercept and slope on 21 autosomes, then predicted $z^2$ on the chromosome left out. Both fits used the same inverse-LD weights and predictors $N_j\ell_j/M$ or $N_jL_j/M$. As in Table 5, extreme $z^2$ were screened before the folds were formed, using each file's median effective $N$ among eligible SNPs. Figure 2 compares the estimates and prediction errors.

![Asthma heritability estimates rise with the matched score. Prediction error changes vary in sign across chromosomes and the pooled interval spans zero.](figures/asthma_prediction.png)

**Figure 2. Changing the heritability scale has little effect on held-out asthma prediction.** a, Genome-wide SNP heritability from the EUR score (rust) and the matched score (teal), on 953,596 SNPs with every cross-ancestry correlation fixed at 0.8; error bars, 95% chromosome-jackknife intervals. b, Percentage reduction in weighted squared prediction error relative to the EUR score, for each chromosome held out of the fit; teal values favour the matched score. The diamond pools the errors over all SNPs, with a 95% interval in which each chromosome deletion refits every remaining training fold. The dashed teal segment is the expected reduction if the matched score were exactly right (Supplementary Method S3). Both intervals use a $t_{21}$ critical value. [Chromosome counts, cross-products and held-out errors](asthma_score_shape.json); [plotted values](figures/asthma_prediction_source_data.csv).

The EUR and matched fits gave 0.1329 and 0.1547. The matched score had lower error on 13 of 22 chromosomes. The pooled reduction was 0.0007% (95% interval $-0.020\%$ to +0.022%). Only 0.734% of the matched predictor's weighted variation remained after rescaling EUR. The coefficient on that remainder was 0.082 (95% interval $-0.126$ to 0.290). This interval covers both zero and the marginal matched slope. The residual slope minus the marginal matched slope was $-0.073$ (95% interval $-0.283$ to 0.138).

**How much improvement could one expect?** If the measured matched score described the mean exactly, with slope $b=0.1547$, its expected squared-error advantage over the best affine EUR prediction would be $b^2\operatorname{Var}_w(u)$, where $u$ is the residual score in Equation (7). On these SNPs this amounts to 0.0082% of the observed EUR prediction error (the dashed segment in Figure 2b), inside the interval, so even a perfect matched score could not have shown a clear advantage here. This benchmark uses the fitted slope and conditions on the reference panel. Note that the folds share participants, phenotype definition, QC and reference panel; a separate cohort (Section 10.1) and an independent heritability estimate would answer different questions.

## 7. A matched mixed-model score and the reason to archive it

The original PLDSC idea starts one step earlier, with the association test itself. Let $X$ contain target-chromosome genotypes and $P_c$ be the residual precision operator: it removes fixed covariates and weights observations by a specified residual covariance $V_c$. The genomic relationship matrix (GRM) used for $V_c$ leaves chromosome $c$ out (LOCO). For genotype column $x_j$, define $q_j=x_j^TP_cx_j>0$ and the score statistic $z_j=x_j^TP_cy/\sqrt{q_j}$. If target effects have independent variances $\tau_k^2$ and the residual covariance is correctly specified, Equation (5) gives

$$
E[z_j^2\mid X,V_c]=1+\sum_k\tau_k^2
             \frac{(x_j^TP_c x_k)^2}{q_j}. \tag{5}
$$

This is the same tagging principle as ordinary LDSC, measured after the association test's adjustment. The leading 1 is the calibrated null contribution; each causal variant adds signal according to its adjusted overlap with the tested variant. The identity conditions on the true $V_c$. Estimating or misspecifying that covariance adds uncertainty or bias. [Supplementary Method S4](#s4-the-matched-mixed-model-identity) defines the operator and proves the identity.

With common $\tau_k^2$, the slope on the matched row sum estimates per-variant effect variance. A whitened correlation score such as WhiLD also rescales the causal genotypes to unit norm, changing this target when their $q_k$ differ. Table 6 tests the practical value of matching the operator. [Mangin et al.](https://pubmed.ncbi.nlm.nih.gov/21878986/) and [full model assumptions](../docs/METHOD.md).

: **Table 6. Simulations distinguish null calibration at association from the downstream windowed LDSC fit.**

| Experiment | Observation | Interpretation |
|:--------|:-------------|:------------|
| Null target chromosome, $N=400$, realized $F_{ST}=0.080$, relatives present | Mean $z^2$ was 2.25 for OLS, 1.08 with two LOCO PCs, and 1.00 for oracle $P_c$. The unstructured control gave 1.00, 0.98 and 1.00. | PCs removed most structure. A matched residual covariance also handled the remaining relatedness. |
| Covariance fitted by REML, 300 null replicates | Mean fitted-operator null statistic 1.010, SD 0.078. A separate 80-SNP toy gave 95.0% intercept and 94.3% slope interval coverage. | The coverage experiment used delete-one-SNP blocks with weak dependence. Genome-wide coverage and external GEMMA score-test parity are open. |
| Downstream local scores, $F_{ST}=0.15$ | Slope relative to the homogeneous baseline was 0.69 for ordinary LD, 1.00 with two PCs and 1.02 for the oracle. | The comparator already recovered the baseline slope. A separate sib-pair sweep gave little downstream effect. |

The first row uses a common ancestral frequency spectrum; an earlier simulator inflated even its homogeneous control, and with the correction the null excess for ordinary OLS was 1.25. The identity offers no protection against a wrong covariance: deliberate GRM undercoverage pushed the matched null statistic to 3.19 in one thinning experiment. [Experimental record](../experiments/RESULTS.md).

For full siblings, subtracting the family mean makes the expected pedigree covariance a scalar on the remaining contrasts. With consistently scaled uncertainty, the within-family fixed-effect fit and the pedigree-weighted fit both recovered the simulated target. These results are why we archived this line: for the intended application we found no advantage over PC-adjusted local scores, or over the standard full-sib comparator. [cov-LDSC](https://pubmed.ncbi.nlm.nih.gov/33987664/) and [within-family comparison](../experiments/within_family_killtest.py).

## 8. Structure, enrichment and relatives in the reference panel

**Where is the apparent structure?** One can recompute squared correlations after projecting out PCs or whitening by $P_c$, and subtract their row sums from ordinary LD scores. The difference depends on the operator and can be negative, and a GRM built from the test chromosome also whitens genuine local linkage, which a LOCO GRM avoids. In simulation, the difference for unrestricted LD correlated 0.99 with a top-ten-PC score, yet the PC truncation captured only about 37% of its magnitude.

In a rotating LOCO analysis of chromosomes 10, 21 and 22, the mixed 1000G panel lost 29.3% of its ordinary LD score within $\pm1$ cM and 90.0% with unrestricted distances; for EUR the differences were $-0.7$% and $-9.2$%. The exact spectral calculation uses the sample Gram matrix and takes $O(MN^2)$ work for the full score, avoiding an $M$ by $M$ LD matrix. [LOCO study](../experiments/realdata_genome_loco.py) and [decomposition identities](../docs/METHOD.md).

**Does a functional enrichment survive adjustment?** An environmental shift along a PC $u$ loads directly on $a_j=\operatorname{corr}(x_j,u)^2$, whereas increased effect variance at high-loading causal SNPs also reaches their LD neighbours. The annotation LD score $\sum_k r_{jk}^2 a_k$ contains a copy of $a_j$ itself, so entering the raw loading and its off-diagonal LD sum separately tests whether the neighbours carry additional signal. The price is power when true enrichment tracks ancestry.

In a simulation, a directional genetic shift along one PC and an environmental shift along the same PC gave identical mean $\chi^2$ (2.49) and identical loading coefficients (28.73). Table 7 examines alternatives with a signal in neighbouring SNPs and a separate source of noise from relatives in the LD panel.

: **Table 7. Simulations and panel measurements for three applications.**

| Application | Evidence | Inference |
|:-------|:----------------|:--------------|
| False functional enrichment | Small admixed simulation, $N=600$. The unadjusted annotation coefficient under pure confounding was 25.4. Adding the raw PC loading gave 0.0085, but retained only 12% of the original coefficient under true ancestry-correlated enrichment. | A disappearing enrichment is ambiguous. The independent-annotation control retained 102% of its coefficient. |
| Local adaptation and real annotations | For a moderate simulated gradient, power at an empirically calibrated threshold was 0.38 at $N=600$ and 0.75 at $N=1{,}200$. In 96 real chr22 annotations the largest absolute loading correlation was 0.12. | Test predicted allele age and ancestry-specific LD annotations with realistic LD and null phenotypes before proposing a correction. |
| Relatives in a panel | At $N=400$, moving from unrelated people to 25 groups of 16 full siblings raised the unlinked $r^2$ floor about 4.7-fold. On chr22, an imposed $\chi^2$ slope of 0.05 or 0.3 gave absolute intercept shifts of about 0.005 or 0.03. | The trace ratio of the projected relationship matrix predicts the floor. A near-constant score offset primarily moves the intercept; varying SNP density can also affect the slope. |

For a relationship matrix $A$ with covariate effects projected out to give $\tilde A$, the effective dimension is $(\operatorname{tr}\tilde A)^2/\operatorname{tr}(\tilde A^2)$. Its inverse approximates the null squared-correlation floor. The panel-relatedness experiment in Table 7 defined its corrected score as truth. In another test, adding the raw PC loading absorbed a simulated paired stratification shift but missed the prespecified genomic-control intercept target. [Annotation gate](../docs/D1_ANNOTATION_GATE.md), [effective sample size](../experiments/relatedness_effective_df.py) and [genomic-control study](../experiments/gc_vs_stratification.py).

## 9. When the right LD score still gives the wrong biological interpretation

**Assortative mating.** When mates resemble each other for a heritable phenotype, transmission creates signed associations between loci on different chromosomes. A local squared-LD score omits those pairs and their signs, and because assortment aligns LD with the mating trait, averaging effects independently of LD can also fail; [Supplementary Method S5](#s5-biological-interpretation-of-the-slope) gives the variance expression. To attribute a long-range covariance to assortment, one needs mate genotypes or a design that addresses geography and ancestry. [Yengo et al.](https://doi.org/10.1038/s41562-018-0476-3), [Border et al.](https://doi.org/10.1038/s41467-022-28294-9) and [directional-GPD variance estimation](https://doi.org/10.1038/s41588-025-02192-4).

**Parental genetic nurture.** A textbook LDSC line can occur even when offspring genotypes have no direct effect. Let $G_o,G_m,G_f$ denote offspring, maternal and paternal standardized genotypes. Suppose random mating, stable LD $\Sigma$ across generations, a shared allele scale and a phenotype caused by the parental environment. For parental effects $\gamma_m,\gamma_f$ and residual $\epsilon$ uncorrelated with offspring genotype,

$$
 Y=G_m^T\gamma_m+G_f^T\gamma_f+\epsilon,\qquad
 \operatorname{Cov}(G_o,Y)=\Sigma(\gamma_m+\gamma_f)/2. \tag{6}
$$

The marginal associations in Equation (6) coincide with a direct model whose coefficient is $(\gamma_m+\gamma_f)/2$. With isotropic coefficients on that scale and correctly calibrated residual noise, Equation (1) follows with intercept one. If both parents contribute equally and all phenotypic variance comes through nurture, offspring genotypes tag half the nurturing variance; with one contributing parent they tag a quarter. Supplementary Method S5 shows the covariance calculation and the two fractions. These are analytic thought experiments; we have no empirical estimate of either fraction. [LDSC with parental environmental effects](https://doi.org/10.1002/gepi.22161) and [nontransmitted parental alleles](https://doi.org/10.1126/science.aan6877).

A sibling contrast removes a parental environment shared by siblings if the centered residual is uncorrelated with genotype. Sibling effects, differential parenting and assortative mating introduce other pathways. In the joint assortment-and-nurture model, the relevant tagging operator is the covariance of offspring with parental genotypes, which offspring LD alone cannot supply. A credible application here would require trios or a parent–offspring reference, a prespecified direct or indirect target and a multigenerational comparator. This is a separate study from validating multi-ancestry LD scores. [Theory and assumptions, section 15](../docs/METHOD.md) and [within-sibship GWAS](https://doi.org/10.1038/s41588-022-01062-7).

## 10. When can the two scores be distinguished?

Residualize the matched predictor $x_L$ on an intercept and the EUR predictor $x_R$, using the analysis weights. Let $u$ denote what remains. The coefficient on $u$ asks whether SNPs for which the two scores disagree also differ in association strength.

$$
 u=x_L-\bar x_{L,w}-\kappa(x_R-\bar x_{R,w}),\qquad
 \theta_\perp=\frac{\operatorname{Cov}_w(u,z^2)}{\operatorname{Var}_w(u)}.
 \tag{7}
$$

If $E[z^2]=a+b x_R$, Equation (7) gives zero. If $E[z^2]=a+s x_L$, it gives $s$. These identities require true scores and positive residual variance. Exact collinearity leaves the coefficient unidentified. For the asthma analysis the predictors include $N_j/M$, putting the coefficient in heritability units.

**An experiment with two known answers.** We simulated 16,384 independent two-SNP blocks. Each block had a different pair of population LD correlations. A Gaussian summary-statistic model generated the two correlated $z$ statistics from their exact joint distribution. The null GWAS followed group E LD while the candidate score used both groups. The alternative GWAS followed the matched score with $\rho=0.8$ and $s=1$. At each composition we ran 1,000 replicates, drawing new GWAS statistics and independent reference panels each time. The 32-region jackknife grouped the two SNPs of each block together. Figure 3 compares the resulting test to its targets.

![False positive rates near five percent at all mixtures. Power rises from about 12 percent to 99 percent as the second group share increases.](figures/score_shape_power.png)

**Figure 3. Composition determines power in this fixed-sample simulation.** a, Two-sided rejection rate of $\theta_\perp=0$ when the GWAS follows group E's LD, so that $\theta_\perp=0$ is true. b, Rejection rate when the GWAS follows the matched score, so that $\theta_\perp=1$. Markers give the LD reference: population LD (ink diamonds), 6,000 people per group (slate circles) and 400 people per group (pale squares). Each cell has 1,000 replicates; error bars, 95% Wilson intervals. Dashed lines mark the nominal 5% false-positive rate and the 80% power target. The panel sizes share their GWAS draws. [All 18 cells](score_shape_simulation.json) and [simulation driver](../experiments/score_shape_sim.py); [plotted values](figures/score_shape_power_source_data.csv).

With exact LD, power was 11.8%, 57.8% and 99.0% as the second group increased from 10% to 25% to 50%. With 400 reference people per group it was 12.1%, 58.3% and 98.8%. Across all cells interval coverage was 95.2–96.1%, within the stated 92–98% target. Only the balanced mixture reached 80% power. The two-SNP blocks isolate this mechanism. Longer LD, ascertainment, unequal heritabilities and per-SNP variation in cohort contributions need their own calibration.

### 10.1 Designing an independent cohort test

**Which population would make the prediction informative?** Training and validation must use distinct people. One candidate is the All of Us All by All resource, which provides ancestry-specific and meta-analysed common-variant association results through its Controlled Tier. We would freeze the asthma phenotype, effect scale, SNP universe and GBMI-derived sharing assumptions, check cohort overlap, and then re-meta-analyse the matching validation strata with their recorded weights. The release must keep nonsignificant rows genome-wide; the resource documents a June 2026 correction for missing nonsignificant variants in some v8 tables. [All of Us data and revision record](https://support.researchallofus.org/hc/en-us/articles/27049847988884-Overview-of-the-All-by-All-tables-available-on-the-All-of-Us-Researcher-Workbench).

**Power before outcomes.** We would keep every eligible participant in the primary validation fit: Figure 3 held total $N$ fixed, and discarding participants to balance real groups would reduce $N$ as well. Before seeing outcomes, we would estimate residual score variance from reference genotypes and the planned sample sizes, then simulate the expected chromosome-block SE at the independently predicted $s$. For 80% power in a two-sided 5% normal test, the target is approximately $\operatorname{SE}(\hat\theta_\perp)\leq |s|/2.8$. The EUR, within-group-only and full cross-term predictors would be compared with the same weights, and replicate or independent panels would measure reference uncertainty. Long-range LD, missing strata, panel size, effect architecture and the actual IVW weights all need a stress test before the pilot's power can be trusted to transfer.

**Decision.** An interval around zero that excludes the training prediction would count against the added tagging pattern in that cohort; an interval containing both would leave the two models unresolved. Absolute calibration needs an independent estimate on the same SNP, phenotype and population scales, for example individual-level REML. Popcorn and S-LDXR estimate sharing, MAMA improves association estimation and cov-LDSC addresses covariate adjustment; our question is different, namely whether the matched score predicts which SNPs carry association signal beyond a rescaled EUR score. [Popcorn](https://doi.org/10.1016/j.ajhg.2016.05.001), [S-LDXR](https://pmc.ncbi.nlm.nih.gov/articles/PMC7889654/), [MAMA](https://github.com/JonJala/mama) and [cov-LDSC](https://pubmed.ncbi.nlm.nih.gov/33987664/).

A separate extension would estimate $h^2$ and $h^2\rho$ jointly from the within- and cross-group score components. On chr22 those components correlate 0.847, 0.813, 0.980 and 0.988 for EUR paired with AFR, EAS, SAS and AMR. A high correlation leaves little independent information for estimating $\rho$. Section 11 adds a statistic that supplies it. The analogous cross-trait and annotation questions would require independent tests of genetic covariance and functional enrichment.

## 11. What does Cochran's Q add?

Consider two independent strata E and F and a fixed-effect meta-analysis with weights $c_E^2+c_F^2=1$. The pooled statistic and the heterogeneity contrast are

$$
Z=c_Ez_E+c_Fz_F,\qquad D=c_Fz_E-c_Ez_F,\qquad Q=D^2. \tag{8}
$$

Equation (8) separates agreement from disagreement: $Z$ is large when the strata point together, while $D$ compares them. Reporting $Q=D^2$ retains the size of that disagreement and discards its direction.

Write $A=E[z_E^2]$, $B=E[z_F^2]$ and $C=E[z_Ez_F]$ for the two marginal moments and their cross moment. Under the model of Section 2, $A\simeq a_E+x_Eh_E^2$, $B\simeq a_F+x_Fh_F^2$ and $C\simeq a_{EF}+x_\times g$, where $x_a=N_a\ell^{aa}/M$, $x_\times=\sqrt{N_EN_F}\,\ell^{EF}/M$ and $g=\rho h_Eh_F$. The two released moments are

$$
\begin{aligned}
E[Z^2]&=c_E^2A+c_F^2B+2c_Ec_FC,\\
E[Q]&=c_F^2A+c_E^2B-2c_Ec_FC.
\end{aligned}\tag{9}
$$

The cross-ancestry covariance enters these equations with opposite signs. Jointly fitting them therefore helps separate shared signal from ancestry-specific signal. Three qualifications determine how much can be recovered. [Supplementary Method S6](#s6-what-cochrans-q-keeps-and-discards) gives the formal propositions and proofs.

**Information is still lost.** With equal weights, $Z^2-Q=2z_Ez_F$: the two released statistics recover exactly the cross-product used to estimate $g$ from the strata. Unequal weights mix that product with the difference between the marginal signals. The missing signed moment $E[ZD]$ then carries information about $g$ (Propositions 1 and 3). Near the null, a weight share of 0.85 implies at least a 1.40-fold increase in the SD of $\hat g$ even if both heritabilities were known. Estimating them can cost more. With unequal constant weights and proportional score components, the two mean equations cannot identify all three genetic parameters.

**Intercepts must follow the weights.** The stratum intercepts $a_E,a_F,a_{EF}$ describe LD-independent shifts, including cross-stratum noise from overlap or shared confounding. If IVW shares vary across SNPs, unequal stratum intercepts can produce a varying baseline in Equation (9). One constant per equation can then leak baseline differences into the covariance slope. Fitting the three stratum intercepts with their known weight columns addresses this problem (Proposition 2). With constant weights, the simpler two-constant form is equivalent. On the chr22 scores with asthma IVW weights and intercepts 1.076 and 0.983, the simpler fit to exact moments biased $g$ by $-9.4\%$; the three-intercept fit was exact ([tests](../tests/test_q_heterogeneity.py)).

**Heterogeneity need not mean different effects.** Even identical standardized effects can give different marginal associations because the same variant tags different neighbours in E and F. Different LD alone can therefore raise mean $Q$ above its null value of one. Supplementary Method S6 derives the corresponding squared difference between the two LD patterns.

**A known-truth experiment on 1000 Genomes LD.** We took the 234,000 SNPs on chromosomes 14–22 with MAF at least 0.05 in both the EUR and EAS panels and cut them into 936 blocks of 250. LD was the panel correlation within a block and zero between blocks, so every score was known. Standardized effects had $h^2=0.3$ in both groups, and exact Gaussian statistics were combined by inverse-variance weighting (IVW). Total $N$ was 46,475, which gives a mean pooled $\chi^2$ near 1.9. All fits used free intercepts, two-step weights and a 200-group jackknife. Three rules were written into the driver before the full run, and a fourth before the unequal-intercept arm below was first run. Table 8 gives the main cells.

: **Table 8. Recovering the genetic covariance from three inputs, 200 replicates per cell.** The SD is for $\hat g$ at $\rho=0.74$ ($g=0.222$). The remaining columns give how often a one-sided 5% jackknife test declared $\rho<1$. For $Z$ alone, 66–73 of the 200 replicates at 85% EUR had no valid correlation, and the rates use the remainder.

| EUR share | Input | SD of $\hat g$ | $\rho=0.74$ | $\rho=0.9$ | $\rho=1$ |
|:--|:--|--:|--:|--:|--:|
| 85% | Both strata | 0.021 | 93.0% | 35.0% | 5.0% |
| 85% | $Z$ and $Q$ | 0.037 | 90.0% | 33.5% | 4.5% |
| 85% | $Z$ only | 0.141 | 31.5% | 34.3% | 21.4% |
| 50% | Both strata | 0.017 | 100% | 67.0% | 4.5% |
| 50% | $Z$ and $Q$ | 0.017 | 100% | 66.0% | 4.0% |
| 50% | $Z$ only | 0.073 | 26.5% | 10.0% | 10.5% |

Both rules for this part passed. The mean $Z$-and-$Q$ estimate of $g$ was within 2% of truth in every exact-score cell, including sparse effects (2% of SNPs causal) and the EUR–AFR pair. At $\rho=1$ the test rejected in 4.5% and 4.0% of replicates, and the mean jackknife SE was 0.96 and 1.01 of the empirical SD. In a balanced study the compression cost nothing. At 85% EUR it raised the SD of $\hat g$ by a factor of 1.7 while leaving the power to detect $\rho<1$ nearly intact.

The three-intercept fit, rerun on every cell, was within 2% of truth in every exact-score cell. It costs precision: at $\rho=0.74$ its SD of $\hat g$ was 2.0 times that of the two strata at 85% EUR (1.7 for one constant per equation) and 0.99 times at 50%. In an arm with stratum intercepts 1.08 and 1.0 (85% EUR, $\rho=0.74$, $g=0.222$), the one-constant fit averaged 0.210 ($-5.5\%$) and the three-intercept fit 0.222 ($-0.2\%$); the fourth rule, the bound of the first applied to the three-intercept fit, passed.

Three descriptive arms complete the picture. With identical effects, mean $Q$ was 1.05 at 85% EUR and 1.09 at 50%, and a test of mean $Q$ above one rejected in 98% and 100% of replicates. With generating LD and reference scores from disjoint halves of each panel, about 250 people each, the mean estimate was 0.297 against 0.300 and 0.214 against 0.222. When the two groups shared per-allele effects of constant variance, the standardized-scale covariance was 0.293; the $Z$-and-$Q$ fit gave 0.267 and the two-strata fit 0.315.

**Cohorts as replicate measurements.** A cross-ancestry correlation is also a correlation across cohorts, health systems and case definitions. Suppose ancestry $a$ contributes $K$ independent datasets with effective-size fractions $f_c$. Each has heritability $h_a^2$ and any two share genetic covariance $\tau_a$. With $S_a=\sum_cf_c^2$, the ancestry's own meta-analysis and its Cochran statistic satisfy

$$
E[Z_a^2]\simeq 1+x_a\left[\tau_a+(h_a^2-\tau_a)S_a\right],\qquad
E[Q_a]\simeq K-1+x_a(h_a^2-\tau_a)(1-S_a). \tag{10}
$$

Equation (10) separates the effect shared by all datasets of an ancestry from the dataset-specific part, which a meta-analysis of many datasets averages down and $Q_a$ measures ([Supplementary Method S7](#s7-within-ancestry-heterogeneity)). The ratio $\tau_a/h_a^2$ is the genetic correlation between two datasets of one ancestry, and so tells us how much cohort differences could attenuate the cross-ancestry comparison. The usual estimate divides $g$ by the two meta-analyses' own heritabilities. The corrected one divides by $\sqrt{\tau_E\tau_F}$ and, if dataset-specific effects are exchangeable, estimates the correlation between the effects that the datasets of each ancestry share. Table 9 tests this with four EUR datasets (fractions 0.55, 0.25, 0.12 and 0.08) and two EAS datasets (0.7 and 0.3).

: **Table 9. Uncorrected and corrected cross-ancestry correlation, 100 replicates per cell.** Entries are medians, with the analytic expectation of the uncorrected value in parentheses. The last two columns give how often each estimate was declared below one.

| EUR share | Within-ancestry | Truth | Uncorrected | Corrected | Uncorrected $<1$ | Corrected $<1$ |
|:--|--:|--:|--:|--:|--:|--:|
| 50% | 0.8 | 1.00 | 0.887 (0.892) | 0.992 | 72% | 6% |
| 50% | 0.8 | 0.85 | 0.746 (0.759) | 0.848 | 99% | 74% |
| 85% | 0.8 | 1.00 | 0.896 (0.892) | 0.999 | 36% | 17% |
| 85% | 0.8 | 0.85 | 0.780 (0.759) | 0.892 | 73% | 26% |
| 85% | 0.6 | 1.00 | 0.759 (0.757) | 1.035 | 79% | 11% |
| 85% | 1.0 | 1.00 | 1.004 (1.000) | 0.994 | 6% | 10% |

The third rule passed: every corrected median was within 0.05 of truth and every uncorrected median within 0.03 of its expectation. The correction costs precision. At 50% EUR the robust SD rose from 0.05 to 0.065, and at 85% from about 0.10 to between 0.12 and 0.28. At 85% EUR the corrected test rejected a true correlation of one in 10–17% of replicates, above its nominal 5%. Two further cells probe the exchangeability assumption. When two of the four EUR datasets shared a definition, the corrected median was 0.944 against a truth of one. When dataset effects were proportional with heritabilities in ratio 1.4, 0.8, 0.6 and 1.0, it was 1.017. [Simulation driver and rules](../experiments/q_heterogeneity_sim.py) and [all cells](q_heterogeneity_simulation.json).

**Asthma.** The GBMI releases allow both analyses for EUR and EAS on 937,544 SNPs. For the first we rebuilt a two-ancestry meta-analysis from the strata, kept $Z$, $Q$ and the weights, and fitted Equation (9). For the second we recovered each ancestry's $Q_a$ from its released heterogeneity p-value. The dataset sizes follow exactly from the per-variant case and control counts and the direction strings: 14 EUR datasets with median $S=0.145$ and 5 EAS datasets with median $S=0.524$. No rule was stated before this analysis. A first pass used sample-size weights and suggested full agreement; the IVW fit was specified afterwards. Figure 4 and Table 10 give the estimates.

![Estimates of the genetic covariance from both strata, from Z and Q with one or three intercepts and from Z alone, for three simulated settings and for asthma under two weightings, followed by uncorrected and corrected correlations.](figures/heterogeneity.png)

**Figure 4. Cochran's $Q$ restores most of the information about cross-ancestry covariance, and its within-ancestry counterpart bounds what cohort differences can explain.** a, $\hat g$ relative to the truth in simulation ($\rho=0.74$, 200 replicates per row; the third row has stratum intercepts 1.08 and 1.0) and to the two-strata estimate for asthma, from both strata (ink diamonds), $Z$ and $Q$ with one intercept per equation (open teal circles) or three stratum intercepts (filled teal circles), and $Z$ alone (rust squares). b, Cross-ancestry correlation before (rust squares) and after (teal circles) the within-ancestry correction; simulation rows have within-ancestry correlation 0.8 and 100 replicates, and ticks mark the truth. Simulation points are means (a) or medians (b) with the SD (a) or robust SD (b) across replicates; asthma error bars are jackknife standard errors. [Asthma estimates](asthma_heterogeneity.json), [figure code](reference_figure.py) and [plotted values](figures/heterogeneity_source_data.csv).

: **Table 10. Asthma, EUR and EAS.** Section 6 gave a correlation of 0.755 on its own SNPs and weights.

| Quantity | Estimate (SE) |
|:--|--:|
| $g$ from both strata | 0.1250 (0.0106) |
| $g$ from $Z$ and $Q$, IVW meta | 0.0977 (0.0161) |
| $g$ from $Z$ and $Q$, IVW meta, three stratum intercepts | 0.1008 (0.0187) |
| $g$ from $Z$ and $Q$, sample-size-weighted meta | 0.1236 (0.0230) |
| $g$ from $Z$ only, IVW meta | 0.049 (0.057) |
| Shared fraction $\tau/h^2$ among EUR datasets | 0.910 (0.042) |
| Shared fraction $\tau/h^2$ among EAS datasets | 0.84 (0.20) |
| EUR–EAS correlation, uncorrected | 0.738 (0.043) |
| EUR–EAS correlation, both sides corrected | 0.793 (0.070) |

Adding $Q$ reduced the standard error of $g$ about 3.6-fold relative to $Z$ alone under either weighting. The sample-size-weighted fit reproduced the two-strata estimate, but the IVW fit was 0.027 lower (paired SE 0.012), a shortfall of 22%.

That fit had one free intercept per equation, and under IVW weights the share $c_E^2$ varies across SNPs, so unequal stratum intercepts leak into the slopes (Proposition 2). With the three stratum intercepts, the IVW estimate was 0.1008 (0.0187), still 0.024 below the two-strata estimate (paired SE 0.015), a shortfall of 19%. The fitted intercepts were 1.061, 0.998 and 0.018, and the refit moved $g$ by only +0.003 (paired SE 0.007). The leak therefore explains little of the shortfall; what remains is 1.6 standard errors from zero, and we have not established its cause. Under sample-size weights the three-intercept fit gave 0.1220 (0.0233). Mean $Q$ was 1.084, against 1.049 predicted by identical effects with different LD.

The European datasets disagree a little: $h^2-\tau=0.014$ (SE 0.007). But a 14-dataset meta-analysis averages most of that away, and correcting the European side moved the correlation from 0.738 to 0.744. The East Asian side has five datasets, one of which dominates, and its ceiling is unresolved. Idiosyncratic differences among European biobanks therefore do not explain the shortfall from one. A difference shared by all datasets of one ancestry remains possible, whether in biology, environment or case definition, and this design cannot remove it. [Asthma driver](../experiments/gbmi_asthma_heterogeneity.py).

**Limits.** The simulation's LD is known within blocks and absent between them, and every dataset reports every SNP. The correction assumes exchangeable dataset effects. The moment model does not calibrate $Q$ at single loci: at the 2,229 asthma SNPs with pooled $p<5\times10^{-8}$, mean $Q$ was 3.50 against a Gaussian conditional expectation of 1.25–1.34. Only one simulation arm had unequal stratum intercepts. In practice, we recommend the three-intercept fit for any pooled release with IVW weights. Before the method is used on real releases, it still needs a between-ancestry $Q$ separated from within-ancestry heterogeneity, and tests on other traits under a rule stated in advance.

## 12. Reproducing and using the report

**Software.** Sections 1–10 were run on the [0.1.1 source revision f47cf80](https://github.com/bvilhjal/PLDSC/tree/f47cf8031d527834d7c6243bed6a50c861cd51c2) with the drivers in Table 11, Python 3.14.6, NumPy 2.4.6 and allelign 0.3.1. Section 11 was run on 20 November 2026 on the [0.1.2 revision d49f156](https://github.com/bvilhjal/PLDSC/tree/d49f156), with allelign 0.3.2 and SciPy 1.18.0 for the asthma driver, and rerun on 23 November with the three-intercept fits. Figures 1–4 use the `plot` extra and can be rebuilt without downloading the GWAS files; the [figure code](reference_figure.py) draws them at their printed width and writes the plotted values beside each one.

: **Table 11. Reproduction routes and required inputs.**

| Result and driver | Inputs and settings |
|:--------------------|:--------------------------------------|
| [Ordinary $h^2$ and $r_g$ walkthrough](../examples/ordinary_ldsc.py) | Self-contained synthetic GWAS. Exercises alignment and both fits. |
| [Table 2 simulation](../experiments/multiancestry_meta_sim.py) | Seed 20260925. Run the default and `--n-ref 6000`. |
| [Identical-LD control](../experiments/reference_score_noise.py) | Seed 73, 30 panel replicates. |
| [Chr22 grid](../examples/reproduce_chr22_tables.py) and [Figure 1](reference_figure.py) | Distributed aggregate bundle. Runs without downloading genotypes. |
| [Genome-wide comparison](../experiments/multiancestry_genome_kappa.py) and [effect-model sensitivity](../experiments/multiancestry_alpha_kappa.py) | bigsnpr genotypes and SHAPEIT4 maps. Pass `--chroms` followed by 1 through 22 to the effect-model driver. The bridge adds VCF caches for chr10, 21 and 22. |
| [Table 5 and Figure 2 asthma analysis](../experiments/gbmi_asthma_casualty.py) | Six GBMI files and genome-wide scores rebuilt from genotypes and maps. Pass `--shape-out report/asthma_score_shape.json` to save the prediction results. |
| [Figure 3 power experiment](../experiments/score_shape_sim.py) | Synthetic Gaussian GWAS. Run with `--out report/score_shape_simulation.json`. Default seed 20261119, 1,000 replicates per cell. |
| [Tables 8–9 simulation](../experiments/q_heterogeneity_sim.py) | bigsnpr genotypes, chromosomes 14–22. Run with `--out report/q_heterogeneity_simulation.json`. Seed 20261120, about an hour. |
| [Table 10 asthma analysis](../experiments/gbmi_asthma_heterogeneity.py) and [Figure 4](reference_figure.py) | The EUR and EAS GBMI files and genome-wide scores. Run with `--out report/asthma_heterogeneity.json`. |

**Using the ordinary estimator.** Start with `pldsc h2` and `pldsc rg`, or the Python wrappers `ldsc_h2_sumstats` and `ldsc_rg_sumstats`, with signed effects, standard errors, effective $N$ and an LD reference that matches the GWAS in ancestry and build (the bundled `hm3-eur` is European and GRCh37). Allelign handles QC and allele alignment: by default it drops ambiguous variants, filters on available MAF and INFO, and applies $z^2\leq\max(80,0.001N)$ for each trait. The command line excludes GRCh37 long-range LD regions, refuses fits on fewer than 200,000 regression variants or with a declared build that differs from the reference's, and reads ldsc `munge_sumstats` files, whose $N$ is a total sample size. For published ldsc conventions, add `--ldsc-compat --m-snps 5961159`. Note that for disjoint case-control cohorts, the sum of cohort-specific effective sizes generally differs from $4/(1/N_{\rm case}+1/N_{\rm control})$ applied to pooled totals. [LDSC guide](../docs/LDSC.md), [notebook](../examples/ldsc_notebook.ipynb) and [reference provenance](../pldsc/data/hm3_eur.json).

**What we reran.** For this report we reran all five Table 2 arms at both panel sizes, the identical-LD control, the chr22 grid, the genome-wide protocol comparison, both effect-model analyses and the asthma reanalysis. The [reproduction record](reproduction.txt) contains their output and input digests. Sections 7–9 draw on the [historical experiments](../experiments/RESULTS.md) and [family derivations](../docs/METHOD.md). The [22 chromosome summaries](asthma_score_shape.json) allow the prediction errors and their paired jackknife to be recomputed. The [simulation results](score_shape_simulation.json) record coverage, power, slope variability and predictive-model selections. We ran the Section 11 simulation twice with identical results, and its asthma analysis on scores rebuilt that day; the 23 November rerun reproduced every earlier value. Independent-cohort validation and absolute calibration of asthma heritability remain open.

## Supplementary Methods

These methods give the mathematical and fitting details behind the main-text equations. Equations (1)–(10), Figures 1–4 and Tables 1–11 belong to the main text; supplementary equations have an S prefix.

### S1. Regression weights and uncertainty

**Weights and the jackknife.** PLDSC uses one-step iteratively reweighted regression with two weight updates by default. Let $d_j=\max(\ell_j,1)$, $\mu_{tj}$ be the fitted marginal mean floored at one, and $q_j$ the fitted cross mean. The marginal weight is $1/(2d_j\mu_{tj}^2)$. The cross weight is $1/[d_j\max(\mu_{1j}\mu_{2j}+q_j^2,10^{-6})]$. For $B$ contiguous blocks and delete-block estimates $\theta_{-b}$ with mean $\bar\theta_-$, Equation (S1) gives the reported uncertainty.

$$
\operatorname{SE}_{\rm JK}(\hat\theta)=
\sqrt{\frac{B-1}{B}\sum_{b=1}^{B}(\theta_{-b}-\bar\theta_-)^2}. \tag{S1}
$$

An invalid deletion makes its SE undefined. A fixed cross intercept in the bivariate fit leaves the two marginal intercepts free.

**The reference estimator.** An opt-in mode (`--ldsc-compat`) runs the estimator of the reference ldsc software instead: final weights held fixed in a 200-block jackknife, separate over-counting scores, no $\chi^2$ cap, a two-step fit for $h^2$ (intercept from variants with $\chi^2<30$) and one-step fits for $r_g$. ldsc applies its two-step default only to `--h2`; in `--rg` it never takes effect, so published $r_g$ estimates, and the heritabilities printed beside them, are one-step. On a committed fixture the mode agrees with ldsc's own regression code to rounding error. [Comparison with ldsc](../docs/LDSC.md#ldsc-equivalence).

### S2. Deriving the meta-analysis score

For each causal variant $k$, assume $\operatorname{Cov}(\beta_{ak},\beta_{bk})=\rho_{ab}h_ah_b/M$, with $h_a=\sqrt{h_a^2}$, and no covariance between effects at different variants. Independent strata have independent unit-variance sampling noise. Expanding the marginal association as a sum of tagged effects gives Equation (S2):

$$
\ell_j^{ab}=\sum_k r^a_{jk}r^b_{jk},\qquad
E[z_{aj}z_{bj}]\simeq {\bf 1}_{a=b}
+\frac{\sqrt{N_aN_b}}{M}\rho_{ab}h_a h_b\,\ell_j^{ab}. \tag{S2}
$$

For the normalized weights in Section 2, expand $E[(\sum_ac_{aj}z_{aj})^2]$ as the sum of $c_{aj}c_{bj}E[z_{aj}z_{bj}]$ over all ordered pairs. The noise terms sum to $\sum_ac_{aj}^2=1$. Substituting $h_ah_b=h^2\sqrt{\eta_a\eta_b}$ in the remaining terms gives Equation (3). With overlapping strata, replace the indicator in Equation (S2) by their sampling-noise covariance.

**Weighting schemes.** For sample-size weights, let $f_a=N_a/N_j$ and take $c_{aj}=\sqrt{f_a}$. For two groups and equal heritabilities, Equation (3) reduces to

$$
L_j=f_a^2\ell_j^{aa}+f_b^2\ell_j^{bb}
       +2f_af_b\rho_{ab}\ell_j^{ab}. \tag{S3}
$$

For IVW of per-allele effects under the simple standardized quantitative-trait model, $c_{aj}=\sqrt{f_a}\sigma_{aj}/\sqrt{\sum_bf_b\sigma_{bj}^2}$, where $\sigma_{aj}$ is the genotype SD. Actual availability, imputation and effective sizes can change these weights across SNPs.

**Score bounds.** For population scores, $|\ell_j^{ab}|\leq\sqrt{\ell_j^{aa}\ell_j^{bb}}$ by Cauchy–Schwarz. With $\eta=1$, nonnegative meta weights and a valid effect-correlation matrix, the two schemes therefore obey

$$
\begin{aligned}
L_j^{\rm size}
 &\leq\left(\sum_a f_a\sqrt{\ell_j^{aa}}\right)^2
 \leq\sum_a f_a\ell_j^{aa},\\
L_j^{\rm IVW}
 &\leq\frac{\left(\sum_a f_a\sigma_{aj}\sqrt{\ell_j^{aa}}\right)^2}
                  {\sum_a f_a\sigma_{aj}^2}
 \leq\sum_a f_a\ell_j^{aa}.
\end{aligned}\tag{S4}
$$

The last inequalities are further applications of Cauchy–Schwarz with $\sum_af_a=1$. They bound a score at a SNP, whereas a slope depends on covariance across SNPs. Equality with a pooled-individual score additionally requires exact within-group centering, the same genotypes and uncorrected LD; [MA10–MA12](../docs/MULTI_ANCESTRY.md) give that calculation.

### S3. Projection and predictive information

Let the correct mean be $1+sx_L$ and regress it on an intercept and $x_R$ using fixed weights $w$. The weighted normal equations give the slope in Equation (4) and the intercept in Equation (S5):

$$
b_R=s\frac{\operatorname{Cov}_w(x_R,x_L)}{\operatorname{Var}_w(x_R)}=s\kappa,
\qquad a_R=1+s(\bar x_{L,w}-\kappa\bar x_{R,w}). \tag{S5}
$$

Write $u=x_L-\bar x_{L,w}-\kappa(x_R-\bar x_{R,w})$. The normal equations make $u$ orthogonal to both the intercept and $x_R$. Its coefficient is zero under a mean affine in $x_R$ and $s$ under a mean $1+sx_L$, proving the interpretation of Equation (7). Under that second mean, the best affine $x_R$ prediction misses $su$. If the conditional noise has mean zero, its cross term with $u$ vanishes, so

$$
\operatorname{MSE}_w(\text{best affine }x_R)
-\operatorname{MSE}_w(1+sx_L)=s^2\operatorname{Var}_w(u). \tag{S6}
$$

Section 6.1 uses the measured predictors $N_jL_j/M$ and $N_j\ell_j/M$ and substitutes the fitted matched slope for $s$. That benchmark conditions on the measured reference scores; it is not a calibration result for population LD.

### S4. The matched mixed-model identity

Let $C$ contain the fixed covariates, $W=V_c^{-1}$, and $+$ denote the Moore–Penrose inverse. The residual precision, genotype norm and score statistic are

$$
P_c=W-WC(C^TWC)^+C^TW,\qquad q_j=x_j^TP_cx_j,\qquad
z_j=\frac{x_j^TP_c y}{\sqrt{q_j}}. \tag{S7}
$$

For fixed positive-definite $V_c$, $P_cC=0$ and $P_cV_cP_c=P_c$. Write $y=C\alpha+X\beta+\epsilon$, with mean-zero independent effects of variances $\tau_k^2$ and a mean-zero residual vector independent of the effects, of covariance $V_c$. Assume $q_j>0$. Then the conditional variance of $x_j^TP_cy$ is $\sum_k\tau_k^2(x_j^TP_cx_k)^2+x_j^TP_cV_cP_cx_j$. Dividing by $q_j$ proves Equation (5), since the last term becomes one. The sum must include all modeled effects for the identity to be exact; truncating it to an LD window is an additional approximation.

### S5. Biological interpretation of the slope

**Assortative mating.** Suppose mates sort on a phenotype $S$. In a primary-assortment model with linear conditional means and independent mate genotypes given their mating phenotypes, their cross-genotype covariance is proportional to $a a^T$, where $a_j=\operatorname{Cov}(G_j,S)$. Mendelian transmission can then induce signed associations between loci on different chromosomes. For effects $\beta$ on the trait under study, the corresponding contribution to its additive variance is

$$
V_{\rm cross}=2\sum_{j<k:\,{\rm chr}(j)\ne{\rm chr}(k)}
                      \beta_j\beta_k r_{jk}. \tag{S8}
$$

A local squared-LD score drops the cross-chromosome pairs and loses the signs that matter in Equation (S8). The direction and magnitude of the error for another trait depend on how that trait aligns with the mating trait.

**Parental covariance.** Under the random-mating and stable-LD assumptions of Section 9, offspring inherit half their alleles from each parent. On the shared standardized scale, $\operatorname{Cov}(G_o,G_m)=\operatorname{Cov}(G_o,G_f)=\Sigma/2$. Substituting the parental phenotype model gives Equation (6), with effective offspring coefficient $\beta_{\rm tag}=(\gamma_m+\gamma_f)/2$ despite a zero direct effect.

For equal parental effects $\gamma_m=\gamma_f=\gamma$ and no other phenotypic variance, the nurturing variance is $2\gamma^T\Sigma\gamma$, whereas the tagged variance is $\gamma^T\Sigma\gamma$, giving one half. With only one contributing parent the two quantities are $\gamma^T\Sigma\gamma$ and $\gamma^T\Sigma\gamma/4$, giving one quarter. The fractions concern the variance tagged by offspring genotypes under these thought-experiment assumptions.

### S6. What Cochran's Q keeps and discards

Equation (8) is a rotation of $(z_E,z_F)$, and $Q$ is Cochran's heterogeneity statistic. The stratum moments $A$, $B$ and $C$ of Section 11 follow from Equation (S2), with $a_{EF}=0$ without sample overlap or shared confounding, and the rotation gives

$$
\begin{aligned}
E[Z^2]&=c_E^2A+c_F^2B+2c_Ec_FC,\\
E[Q]&=c_F^2A+c_E^2B-2c_Ec_FC,\\
E[ZD]&=c_Ec_F(A-B)-(c_E^2-c_F^2)\,C.
\end{aligned}\tag{S9}
$$

The first two lines, also given in Equation (9), are what a release of $Z$, $Q$ and the weights can be regressed on. With unit intercepts they read $1+c_E^2x_Eh_E^2+c_F^2x_Fh_F^2+2c_Ec_Fx_\times g$ and $1+c_F^2x_Eh_E^2+c_E^2x_Fh_F^2-2c_Ec_Fx_\times g$. The third line is the moment the release discards. Write $k=c_E^2-c_F^2$ for the weight imbalance at a SNP, so $4c_E^2c_F^2=1-k^2$.

**Proposition 1 (what $Q$ discards).** At each SNP, $(E[Z^2],E[Q],E[ZD])$ is an invertible linear function of $(A,B,C)$, so the strata and the full rotated pair carry the same second moments. A release of $(Z,Q)$ keeps the first two as means of released statistics, but not the third. If $(z_E,z_F)$ is bivariate normal with mean zero, as under the random-effects model behind Equation (S2), the joint law of $(Z,Q)$ depends on $E[ZD]$ only through its square.

*Proof.* The matrix of Equation (S9) is the action of the rotation $R=\begin{pmatrix}c_E&c_F\\c_F&-c_E\end{pmatrix}$ on the covariance $\Sigma=\begin{pmatrix}A&C\\C&B\end{pmatrix}$, $R\Sigma R^\top=\begin{pmatrix}E[Z^2]&E[ZD]\\E[ZD]&E[D^2]\end{pmatrix}$, and $R^{-1}=R$, so the map is invertible. For the second statement, $(Z,D)$ is bivariate normal with mean zero and covariance $R\Sigma R^\top$, and $(Z,-D)$ is bivariate normal with the same variances and covariance $-E[ZD]$. Since $Q=D^2=(-D)^2$, the two covariances give the same law of $(Z,Q)$. $\square$

It is tempting to say that a release of $Z$, $Q$ and the weights loses only the sign of $D$. That is true of each SNP's realized values, but it understates the loss. $E[ZD]$ no longer appears as a mean; its square enters only higher moments, as in $E[Z^2Q]-E[Z^2]E[Q]=2E[ZD]^2$. And $E[ZD]$ depends on $g$ unless $c_E=c_F$.

**Proposition 2 (intercepts).** The intercept parts of the first two lines of Equation (S9) are $c_E^2a_E+c_F^2a_F+2c_Ec_Fa_{EF}$ and $c_F^2a_E+c_E^2a_F-2c_Ec_Fa_{EF}$. They are constant across SNPs for all intercept values if and only if $c_E$ is constant, as with sample-size weights and a common $N$ per stratum. Under IVW weights $c_E$ varies with allele frequency, and a fit with one free constant per equation is misspecified whenever $a_E\neq a_F$ or $a_{EF}\neq0$. The three columns $(c_E^2,c_F^2,2c_Ec_F)$ and $(c_F^2,c_E^2,-2c_Ec_F)$ remove the misspecification. With constant $c_E$ they span only two dimensions and the one-constant-per-equation form is equivalent.

*Proof.* Direct from Equation (S9); if $c_E$ is constant the three columns in the two equations are constant vectors, of rank two in the stacked design because $(c_E^2,c_F^2,2c_Ec_F)$ and $(c_F^2,c_E^2,-2c_Ec_F)$ span the same space as $(1,0)$ and $(0,1)$ applied to the two equations. $\square$

How much the misspecification matters depends on the LD and the weights. In the chr22 example of Section 11 (asthma IVW weights, stratum intercepts 1.076 and 0.983), the one-constant fit to the exact moments returns intercepts 1.060 and 0.997 and biases $g$ by $-9.4\%$, while the three-intercept fit is exact. The simulation arm with unequal intercepts gave $-5.5\%$ and $-0.2\%$ (Section 11).

**Proposition 3 (identification and efficiency).** Assume constant weights at a SNP and moments near the null, so that $Z$ and $D$ are approximately independent with unit variance and $\operatorname{Var}(Z^2)=\operatorname{Var}(D^2)=2$, $\operatorname{Var}(ZD)=1$, all three uncorrelated.
(a) If $h_E^2$ and $h_F^2$ are known, the information on $g$ from $(Z^2,Q)$ at a SNP is $(1-k^2)\,x_\times^2$, against $x_\times^2$ from the strata; the missing $k^2x_\times^2$ is the information in $ZD$.
(b) At balanced weights ($k=0$), $Z^2-Q=2z_Ez_F$ exactly, so the contrast is the strata's cross-product statistic and the covariance regression is the same.
(c) If $k\neq0$ is constant and the three scores are proportional ($x_F=\beta x_E$, $x_\times=\gamma x_E$), $g$ is not identified from $E[Z^2]$ and $E[Q]$, while the strata identify it from $E[z_Ez_F]$.

*Proof.* (a) The derivatives of $(E[Z^2],E[Q],E[ZD])$ in $g$ are $(2c_Ec_F,-2c_Ec_F,-k)\,x_\times$ by Equation (S9). With the stated covariance, the generalized-least-squares information from the first two is $(4c_E^2c_F^2+4c_E^2c_F^2)x_\times^2/2=(1-k^2)x_\times^2$ and from $ZD$ it is $k^2x_\times^2$. Their sum, $x_\times^2$, is the information from $z_Ez_F$, whose derivative is $x_\times$ and whose variance is 1, as it must be by Proposition 1. (b) $Z^2-D^2=k(z_E^2-z_F^2)+4c_Ec_Fz_Ez_F$, and $k=0$ gives $c_E=c_F=1/\sqrt2$. (c) With unit intercepts, $E[Z^2]+E[Q]-2=x_E(h_E^2+\beta h_F^2)$ and $E[Z^2]-E[Q]=x_E\left[k(h_E^2-\beta h_F^2)+4c_Ec_F\gamma g\right]$. Two functions of $x_E$ times constants determine only two linear combinations of $(h_E^2,h_F^2,g)$; for $k\neq0$, changing $g$ by $\delta$ and $(h_E^2,\beta h_F^2)$ by $\mp2c_Ec_F\gamma\delta/k$ leaves both unchanged. The strata regress $z_Ez_F$ on $x_\times=\gamma x_E$ and identify $g$. $\square$

So the contrast identifies $g$ without relying on differences among the three scores only at balanced weights. Away from balance $g$ is identified only through those differences (and, under IVW, through the variation of $c_E$ across SNPs, which Proposition 2 shows must not be confused with intercept differences). Part (a) bounds the loss from below: at a weight share of 0.85, $k=0.7$ and the SD of $\hat g$ is at least $1/\sqrt{1-0.49}=1.40$ times that from the strata. The simulated ratio in Table 8, 1.7, includes the further loss from estimating $h_E^2$ and $h_F^2$ from nearly proportional scores. *Conjecture:* the excess over the bound grows as the scores become more collinear, roughly in proportion to $k^2/(1-r^2)$ with $r$ the correlation between $c_E^2x_E-c_F^2x_F$ and $x_\times$; we have not derived it.

With sample-size weights and unit intercepts, the second line of Equation (S9) is
$$
E[Q]\simeq 1+\frac{\tilde N}{M}\left(h_E^2\ell^{EE}+h_F^2\ell^{FF}-2g\ell^{EF}\right). \tag{S10}
$$
where $\tilde N=N_EN_F/(N_E+N_F)$. With identical effects in both groups the bracket is $h^2\sum_k(r^E_{jk}-r^F_{jk})^2$. Different LD alone therefore gives $E[Q]>1$.

### S7. Within-ancestry heterogeneity

Let ancestry $a$ have $K$ independent datasets with size fractions $f_c$, $\sum_cf_c=1$, common heritability $h_a^2$ and pairwise genetic covariance $\tau_a$. Assume unit stratum intercepts, no cross-dataset sampling covariance, the same LD score and all datasets available at each SNP. Sample-size meta weights give genetic coefficient

$$
H_a=\sum_cf_c^2h_a^2+\sum_{c\ne d}f_cf_d\tau_a
   =\tau_a+(h_a^2-\tau_a)S_a,\qquad S_a=\sum_cf_c^2. \tag{S11}
$$

Since $E[Z_a^2]\simeq1+x_aH_a$, the first part of Equation (10) follows. Cochran's statistic is $Q_a=\sum_cz_c^2-Z_a^2$. The sum has expectation $K+x_ah_a^2$, so subtracting the meta moment gives the second part of Equation (10). The ancestry index $a$ is unrelated to the dataset index $c$.

Under exchangeable dataset-specific effects, the within-ancestry shared component has variance $\tau_a$ and the dataset-specific component has variance $h_a^2-\tau_a$. Thus $g/\sqrt{\tau_E\tau_F}$ targets correlation between the shared components if cross-ancestry covariance comes from those components. The ordinary denominator $\sqrt{H_EH_F}$ also includes dataset-specific variance left in each meta-analysis. A systematic difference shared by every dataset of one ancestry remains in the shared component and is not removed by this normalization. Table 9 reports both precision loss and inflated rejection rates in some cells; the decomposition alone does not establish calibrated inference.
