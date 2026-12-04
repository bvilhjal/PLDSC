# LD scores for multi-ancestry GWAS

Date: 2026-09-25. This is the derivation record behind
`pldsc/multiancestry.py`; the code cites its labels MA1–MA12, A1–A3 and its
table numbers, so these stay fixed. `tests/test_multiancestry.py` checks the
derivations as exact in-sample identities.

The [unified report](../report/methods.md) ([PDF](../report/methods.pdf)) holds
the results and their interpretation, and where it gives a number we point to
it. What stays here is what the report links to: derivations, the complete chr22
grid, corrections and panel provenance. Here ρ is a cross-ancestry
correlation for one trait, distinct from the report's cross-trait r_g.

## 1. Setting

There are ancestries a = 1, …, A. In ancestry a, variant j has genotype
variance σ²_aj and population LD correlations r^a_jk with every other variant
k. Every panel counts the same allele, so the sign of r^a_jk is comparable
across ancestries.

Assumptions.

- (A1) Infinitesimal effects, standardized within each ancestry. The effects
  β^a_k = σ_ak b^a_k, where b^a_k is the per-allele effect, have mean 0 and
  Cov(β^a_k, β^b_l) = δ_kl τ_ab, with τ_aa = h_a²/M and
  τ_ab = ρ_ab h_a h_b/M. Here ρ_ab is the standardized-scale trans-ancestry
  genetic-impact correlation in [Popcorn's terminology](https://doi.org/10.1016/j.ajhg.2016.05.001).
  [S-LDXR](https://pmc.ncbi.nlm.nih.gov/articles/PMC7889654/) models
  per-allele effects, which makes τ_ab depend on the SNP; the formulas below
  then carry τ_ab,j inside the sums. `cross_ancestry_ld_scores(effect_scales=...)`
  computes such scores (sensitivity in §7).
- (A2) Independent samples. Each ancestry has its own GWAS on N_a unrelated
  individuals, with no sample overlap between ancestries.
- (A3) Structure is controlled within each GWAS, and phenotypes have unit
  variance in each ancestry.

The cross-ancestry LD score is

  (MA1) ℓ^ab_j = Σ_k r^a_jk r^b_jk,

so ℓ^aa_j is the ordinary LD score, and the self term contributes 1 to every
ℓ^ab_j.

Lemma 1 (Bulik-Sullivan 2015 on the diagonal, Popcorn / S-LDXR off it).
Write z_aj = √N_a · r̂_a(g_j, y). Then

  E[z_aj z_bj] = δ_ab + √(N_a N_b) τ_ab ℓ^ab_j.

*Proof.* z_aj = √N_a (Σ_k r^a_jk β^a_k + ε_aj), with sampling errors of
variance 1/N_a, independent across ancestries by A2. Take the product and use
A1. ∎

## 2. Fixed-effect meta-analysis

A meta-analysis forms z_j = Σ_a c_aj z_aj with Σ_a c_aj² = 1. Two schemes
are common:

- Sample-size (Stouffer; METAL SAMPLESIZE): c_aj² = N_a/N_j, where
  N_j = Σ_a N_a over the ancestries that report j.
- Inverse-variance on the per-allele scale: β̂_aj = z_aj/(√N_a σ_aj) has
  variance 1/(N_a σ²_aj), so c_aj² = N_a σ²_aj / Σ_b N_b σ²_bj.

Theorem 1 (the meta-analysis LD score). Under A1–A3, with
η_a = h_a²/h² the heritability of ancestry a relative to a reference value h²,

  (MA2) E[χ²_j] = 1 + (N_j h²/M) · L_j,  L_j = Σ_a Σ_b ω_ab,j ρ_ab √(η_a η_b) ℓ^ab_j,

  (MA3) ω_ab,j = c_aj c_bj √(N_a N_b) / N_j.

Sample-size weights give ω_ab = f_a f_b, with f_a = N_a/N_j; inverse-variance
weights give ω_ab,j = f_a f_b σ_aj σ_bj / σ̄²_j, with σ̄²_j = Σ_c f_c σ²_cj.

*Proof.* Expand E[z_j²] = Σ_ab c_aj c_bj E[z_aj z_bj] and apply Lemma 1 and
Σ c² = 1. ∎ This is report Equation (3)
([Supplementary Method S2](../report/methods.md#s2-deriving-the-meta-analysis-score)).

Two bounds follow.

- (MA4) Σ_ab ω_ab,j equals 1 under sample-size weights and is at most 1
  under inverse-variance weights, by Cauchy–Schwarz: (Σ f σ)² ≤ Σ f σ².
- (MA5) For population LD, η = 1 and nonnegative z weights, both schemes give
  L_j ≤ Σ_a f_a ℓ^aa_j, through the intermediate bounds of report Equation
  S4. For example, two equal-sized groups with ρ = 1, within scores 9 and 1,
  cross score 1 and genotype SDs in ratio 3:1 (nine variants perfectly
  correlated in the first group and independent in the second) give an IVW
  score of 4.4. That is above the sample-size intermediate bound 4 but below
  the common upper bound 5.

## 3. What a single-ancestry score costs

LDSC regresses χ²_j on (N_j/N̄) ℓ^R_j for a reference score ℓ^R, e.g.
1000G EUR. By MA2 the (weighted) population regression gives

  (MA6) slope = (N̄ h²/M) κ, κ = Cov_w(x_L, x_R)/Var_w(x_R);
      intercept = 1 + (N̄ h²/M) · (Ē_w x_L − κ Ē_w x_R),

where x_L = (N_j/N̄) L_j and x_R = (N_j/N̄) ℓ^R_j. With the true score L
and the actual predictor ℓ^R, ĥ²/h² → κ. `single_reference_bias`
computes MA6; the report derives it as
[Equation (4) and S3](../report/methods.md#s3-projection-and-predictive-information).
Estimating L from finite panels gives the panel plug-in κ of §6 (caveat in
§7). Report
[Section 3](../report/methods.md#3-a-wrong-reference-and-a-known-truth-experiment)
gives the known-truth control
([`reference_score_noise.py`](../experiments/reference_score_noise.py)); its
EUR/meta slope ratio was 0.957.

## 4. Estimation from reference panels

The estimators are

  (MA7) ℓ̂^aa_j = Σ_{k∈W_j} [r̂²_ajk − (1 − r̂²_ajk)/ν_a],  ℓ̂^ab_j = Σ_{k∈W_j} r̂^a_jk r̂^b_jk  (a ≠ b),

with ν_a = n_a − 2 for unrelated panels, or `effective_pair_df` for related
ones (METHOD §10.1).

(MA8) The noise floor is asymmetric. For two independent Gaussian columns with
an intercept, E[r̂²] = 1/(n − 1) at zero population correlation, and MA7
removes this null floor. The cross terms multiply signed correlations from
*independent* panels, so E[r̂^a r̂^b] = E[r̂^a] E[r̂^b] and there is no
additive null floor. Subtracting a floor from the cross
terms, or forgetting it on the diagonal, misstates L by about ω·|W|/n: roughly
2 LD-score units per term for ~1000 window SNPs and n ≈ 500, which is material
at 1000G sizes.

(MA9) Within and cross parts. For a common ρ, split MA2 as L = D + ρ X, where
D uses ρ = I; `meta_ld_scores(..., rho=np.eye(A))` returns D and the
difference from `rho=ones` returns X. A two-regressor LDSC of the meta χ² on (D, X)
identifies h² and h²ρ when the design has full rank, but D and X are highly
correlated (Table 5).

## 5. Pooled (mega-) analysis

A pooled analysis regresses on all N = Σ N_a individuals with covariates C.
Let x̃_j be g_j residualized on C and scaled to unit mean square over the
pooled sample. Then, exactly given genotypes,

  (MA10) m^a_jk = (1/(N_a s_ak)) Σ_{i∈a} x̃_ij g_ik,

  (MA11) E[χ²_j | G] = (noise) + N (h²/M) L^pool_j,  L^pool_j = Σ_ab f_a f_b ρ_ab √(η_a η_b) Σ_k m^a_jk m^b_jk.

Proposition 2 (MA12: a pooled analysis ≡ an inverse-variance meta for
discrete groups). If the column space of C is exactly the span of the
ancestry-group indicators, then x̃_ij = (g_ij − ḡ_aj)/σ̃_j for i ∈ a, and
m^a_jk = s_aj r̂^a_jk/σ̃_j. Therefore L^pool_j is exactly the
inverse-variance L_j of MA2. This is the LD-score form of the known
equivalence between fixed-effect meta- and mega-analysis (Lin & Zeng 2010).
With additional covariates, equivalence needs matched adjustments in the
meta-analysis too.

A pooled analysis also differs from this meta through what the covariates
miss:

- group mean differences left unadjusted, which give Σ_{i∈a} x̃_ij ≠ 0. This
  is the structure channel PLDSC measured, 29% of the windowed score at
  ±1 cM in the 1000G FULL panel;
- admixed individuals, who do not fall into discrete groups.

For those cases, `pooled_ld_scores` evaluates MA11 on a composition-matched
pooled panel, without a finite-sample correction.

## 6. Results

Table 1. The Monte Carlo check
([multiancestry_meta_sim.py](../experiments/multiancestry_meta_sim.py)) is
report [Table 2](../report/methods.md#3-a-wrong-reference-and-a-known-truth-experiment),
including the failed 400-person default run. The report omits one column: the
slope on the ρ = 1 score divided by the slope on the estimated meta score,
against its prediction. It was 1.000 vs 1.000 in the three ρ = 1.0 arms,
0.890 vs 0.889 at ρ = 0.6 with sample-size weights and 0.905 vs 0.906 at
ρ = 0.6 with IVW. We traced that failure to
errors-in-variables from small panels on this toy's narrow LD-score spread
(SD 0.32 around a mean of 1.9). On one realization (`--baseline-check`),
single-ancestry ĥ²/h² was 0.85 / 0.97 / 1.02 at panel sizes
400 / 1,500 / 6,000, and 1.04 with in-sample LD. The ratio check (iii) matched
within 0.015 in that run, which we saw only afterwards.

Table 2. Mean LD scores on 1000G chr22 (every 10th biallelic SNP, ±1 cM,
9,654 regression SNPs with full-panel MAF ≥ 0.05). The diagonal is corrected
by MA7; off-diagonal entries are cross scores.

| | EUR | AFR | EAS | SAS | AMR |
|---|---|---|---|---|---|
| EUR | 9.76 | 5.08 | 6.68 | 7.92 | 8.65 |
| AFR | | 7.32 | 4.32 | 4.70 | 5.95 |
| EAS | | | 8.64 | 7.04 | 6.83 |
| SAS | | | | 8.72 | 7.66 |
| AMR | | | | | 12.33 |

AMR's large within score is its admixture LD. A 1-in-3 cache
scales every entry by about 3 (EUR 30.4) and leaves κ essentially unchanged
(Table 3).

Table 3. Panel plug-in κ for a meta regressed on the 1000G EUR score. These
are the corrected numbers (Table 4): N_j-scaled regressors, regression SNPs
with EUR MAF ≥ 0.05, and sample-size weights. Each cell gives OLS /
LDSC-style weights, 1-in-10 cache; bold cells are the rule cells.

| mix | ρ = 1.0 | ρ = 0.8 | ρ = 0.6 |
|---|---|---|---|
| EUR 0.90 + AFR | 0.908 / 0.906 | 0.890 / 0.889 | 0.872 / 0.873 |
| EUR 0.75 + AFR | 0.788 / 0.786 | **0.750 / 0.750** | 0.713 / 0.714 |
| EUR 0.50 + AFR | 0.643 / 0.644 | 0.592 / 0.595 | 0.541 / 0.546 |
| EUR 0.90 + EAS | 0.955 / 0.955 | 0.930 / 0.930 | 0.904 / 0.906 |
| EUR 0.75 + EAS | 0.896 / 0.898 | **0.841 / 0.845** | 0.787 / 0.792 |
| EUR 0.50 + EAS | 0.828 / 0.840 | 0.753 / 0.766 | 0.677 / 0.693 |
| EUR 0.90 + SAS | 0.971 / 0.970 | 0.940 / 0.940 | 0.910 / 0.910 |
| EUR 0.75 + SAS | 0.932 / 0.933 | **0.868 / 0.870** | 0.804 / 0.807 |
| EUR 0.50 + SAS | 0.879 / 0.889 | 0.794 / 0.805 | 0.709 / 0.720 |
| EUR 0.90 + AMR | 0.987 / 0.981 | 0.954 / 0.949 | 0.920 / 0.917 |
| EUR 0.75 + AMR | 0.977 / 0.963 | **0.907 / 0.896** | 0.838 / 0.829 |
| EUR 0.50 + AMR | 0.985 / 0.957 | 0.892 / 0.867 | 0.800 / 0.778 |

At the rule cells the 1-in-3 cache (32,446 regression SNPs) gives
AFR 0.743 / 0.748, EAS 0.830 / 0.845, SAS 0.870 / 0.870, AMR 0.909 / 0.898.
The corrected intercept shift is +0.00 to +0.03 of the LD-driven excess χ² at
EUR 0.75, and at most +0.08 at EUR 0.50 + AFR.

In Table 3, κ < 1 even at ρ = 1, so the slope changes even when
standardized effects are shared, and lower ρ adds a roughly linear loss. AFR
matters most because its LD is shortest; AMR least because its LD is EUR-like
plus admixture LD.

Table 4. The kill rule
([multiancestry_1000g_meta.py](../experiments/multiancestry_1000g_meta.py);
stated before running). The rule cell is EUR 0.75 of N plus one other
superpopulation X, ρ = 0.8, sample-size weights. KEEP if |κ − 1| ≥ 0.10 for
any X.

| computation | AFR | EAS | SAS | AMR | verdict |
|---|---|---|---|---|---|
| as pre-stated (constant N, full-panel regression set) | 0.716 | 0.811 | 0.821 | 0.850 | KEEP |
| corrected, OLS | 0.750 | 0.841 | 0.868 | 0.907 | KEEP |
| corrected, LDSC-style weights | 0.750 | 0.845 | 0.870 | 0.896 | KEEP |

A robustness check after the rule found the problem: under LDSC-style weights
the pre-stated computation gave an implausible κ ≈ 0.1–0.4. Our first
computation (MA6 itself was unaffected) ignored per-SNP N_j, although LDSC
scales each LD score by N_j, and it kept regression SNPs that are rare or
absent in EUR, whose EUR score of ~0 (no EUR LD-score file contains them)
let them dominate a weighted fit. The verdict is unchanged, but the pre-stated
computation overstated the slope loss and the intercept inflation (+0.08 to
+0.11; corrected +0.00 to +0.03).

Table 5. Is ρ identifiable from the meta alone? Correlation across SNPs of
the N_j-scaled within part D and cross part X (MA9), at EUR 0.75.

| X | AFR | EAS | SAS | AMR |
|---|---|---|---|---|
| corr(D, X), 1-in-10 | 0.847 | 0.813 | 0.980 | 0.988 |
| corr(D, X), 1-in-3 | 0.871 | 0.798 | 0.983 | 0.988 |

The design with an intercept keeps rank three on the 1-in-10 bundle, but the
unweighted variance-inflation factors are about 25 (SAS) and 44 (AMR), against
3–4 for AFR and EAS. Ancestry-specific statistics, valid correlation brackets
or Cochran's Q
([report Section 11](../report/methods.md#11-what-does-cochrans-q-add)) supply
the missing information instead.

Table 6. Genome-wide κ at the rule cell (EUR 0.75 + X, ρ = 0.8;
[multiancestry_genome_kappa.py](../experiments/multiancestry_genome_kappa.py),
2026-10-08). The data and genome-wide values (AFR 0.737 / 0.726) with their
jackknife SEs are in report
[Section 5 and Table 3](../report/methods.md#5-from-one-chromosome-to-22-autosomes);
below are the checks it omits, as OLS / LDSC-style unless marked.

| X | per chromosome (OLS) | MHC kept | IVW weights |
|---|---|---|---|
| AFR | 0.709–0.819 | 0.728 / 0.726 | 0.746 / 0.735 |
| EAS | 0.753–0.936 | 0.820 / 0.836 | 0.849 / 0.841 |
| SAS | 0.839–0.938 | 0.848 / 0.865 | 0.876 / 0.866 |
| AMR | 0.849–0.939 | 0.875 / 0.890 | 0.893 / 0.890 |

The step-1 gate passed and the thinned-VCF bridge missed its tolerance
(report Section 5), so the headline stays chr22's; genome-wide κ is within
0.025 of chr22 in every cell. Genome-wide corr(D, X) is 0.87 / 0.85 / 0.98 /
0.98, so Table 5's conclusion holds. The per-chromosome outliers (chr12 EAS
0.75, chr14 0.82–0.94) come from a few extreme-LD regions that dominate OLS;
on chr14, 0.1% of SNPs carry 10% of the EUR-score variance.

Table 7. The GBMI asthma casualty
([gbmi_asthma_casualty.py](../experiments/gbmi_asthma_casualty.py),
2026-10-08; rules stated before the files were read). The estimates, ρ
bracket, paired shift and 1.9 SE gate result are in report
[Table 5 and Section 6](../report/methods.md#6-what-changed-in-the-gbmi-asthma-analysis);
by STRATEGY §7, asthma alone therefore makes a practice note. The report
omits four details:

- The AFR, SAS and AMR strata are too small to estimate ρ (h² z = 2.1 / 3.4 /
  0.4), so their pairs are bracketed; their point estimates (EUR–AFR 0.73,
  EUR–SAS 0.83) lie inside it.
- The paired SE refits ρ on each genomic deletion; the earlier fixed-ρ SE
  was 0.0021. Both condition on the LD panels and the pair-selection rule.
- The historical 1.0 upper bracket combined with ρ̂ EUR–EAS is indefinite, so
  we replaced it with the largest value valid for the full and delete-block
  fits (0.901).
- Panel provenance. The original analysis used legacy score caches whose
  keys omitted the maps and scoring source. The November review reproduced the
  table with scores rebuilt from the genotype files, maps and source, on the
  six checksum-matched GBMI files.

## 7. Scope and caveats

- Variant sets. Tables 2–5 use a random 1-in-10 thinning of the phase-3 chr22
  VCF, which differs from HapMap3 (the 1-in-3 density check moves κ by
  ≤ 0.015); Table 6 uses bigsnpr's set. 1000G superpopulations stand in for
  ancestries (n = 347–661): AMR is admixed and SAS is heterogeneous.
- Single map. One population-averaged genetic map (SHAPEIT4 GRCh37) is used
  for every ancestry. The phase-3 chr22 file is the S3 mirror's `v5a` release.
- Effect model. The alternative to A1 (2026-11-17,
  [multiancestry_alpha_kappa.py](../experiments/multiancestry_alpha_kappa.py))
  shares per-allele effects across ancestries, with variance ∝ [p̄(1 − p̄)]^α
  for the pooled frequency p̄;
  report [Table 4](../report/methods.md#5-from-one-chromosome-to-22-autosomes)
  gives the rule-cell AFR penalty π = κ_meta/κ_EUR. Genome-wide, α = −0.38 is
  within the pre-stated 0.03 of A1 (rule R2), which closes the caveat; chr22
  alone missed by 0.009 (rule R1). Every shift, in every ancestry, is
  negative, so A1 is conservative. In these models ρ is a per-allele
  correlation, so a ρ estimated by LDSC on the standardized scale must not be
  plugged in.
- Weights. The LDSC-style weights are a simplified scheme (overcounting ×
  heteroscedasticity at mean χ² 1.5); ldsc itself uses a two-step fit.
- Panel plug-in κ. Every κ in §6 substitutes a finite-panel estimate for L.
  Correlated errors in the two scores can mask attenuation, so the plug-in
  need not equal the slope ratio (§3). We therefore read the κ tables
  as sensitivities of the slope to the reference; calibrating absolute
  bias would need the true score.

## 8. Relationship to earlier work

- Direct prior art. Xue & Zhao (2025, Annals of Statistics,
  [10.1214/25-AOS2523](https://doi.org/10.1214/25-AOS2523)) give theory for
  LDSC with finite and cross-ancestry references and show in simulation that
  pooled LD scores and meta-analysed statistics bias h² (report Section 2).
  They are prior art for the phenomenon, though not for MA2 or κ.
- An empirical warning. A 2026 bioRxiv preprint (doi
  10.64898/2026.07.05.736573, PMID 42465239) reports LDSC underestimating h²
  on meta-analysed statistics (AD 0.265 → 0.160 with imputed variants) but, on
  the available record, neither MA2 nor a panel-only κ.
- Established components. Popcorn and S-LDXR use cross-population moments
  (§1), Proposition 2 is Lin & Zeng 2010 in LD-score form, and MAMA (Turley et
  al. 2021) uses cross-ancestry LD scores.
  [Momin et al.](https://www.nature.com/articles/s41467-023-36281-x) estimate
  cross-ancestry genetic correlation from individual-level data, and
  [Luo et al.](https://pubmed.ncbi.nlm.nih.gov/33987664/) adjust LD scores for
  covariates in admixed samples.
- PLDSC's application. MA2, MA5 and MA6 follow from standard algebra, so the
  contribution is empirical: the measured sensitivities and whether they
  predict new data
  (report [Section 6.1](../report/methods.md#61-can-the-scores-predict-an-unseen-chromosome)
  and [Section 10](../report/methods.md#10-when-can-the-two-scores-be-distinguished)).
