# Experiment results

These detailed protocols, recorded outcomes and corrections are the research
record. Use the [experiment index](README.md) to find scripts and data.
The [unified report](../report/methods.md) synthesizes the evidence and
qualifies the early interpretations in light of the later experiments.
Timings are historical; commands naming a `pldsc` conda environment
can be run with an installed Python 3.11+ environment instead.

The original index is preserved in the [pre-cleanup revision](https://github.com/bvilhjal/PLDSC/blob/bb3543d9a3ae7a64c968e6b409f589e36660857b/experiments/README.md).

## `m_spike_kill_or_continue.py` — the M-spike (kill-or-continue gate)

Throwaway dense oracle that decides whether the mixed-model-matched LD score is
worth building, before any packaging. Builds the dense generalized residual
precision `P_c` (Eq 1) on one tiny structured cohort and runs three readouts.
Run in the project env:

```
conda run -n pldsc python experiments/m_spike_kill_or_continue.py
```

(RNG bit generator PCG64, seed 20260717; corrected run 2026-10-10 in
`ldpred3-accelerate`: Python 3.14.6, NumPy 2.4.6.)

### Verdict: CONTINUE

> **Corrected 2026-10-10.** The first version drew each population from its own
> ancestral spectrum, so the realized Hudson F_ST was 0.26 at nominal 0.08, and
> 0.21 in the "homogeneous" control. Readout B's MCSE used Var(z) where it
> needed Var(z^2). The numbers below come from the corrected script, which
> prints the realized F_ST. The verdict stands, but the ordinary-LDSC effect is
> about 9x smaller than first recorded (null excess +1.25, not +11.3). The
> original control also failed the gate's own "all three ~1" condition
> (ordinary OLS 9.07), and that went unnoticed.

Two scenarios: two populations at F_ST 0.08 plus offspring of in-sample
founders, and a single-population control. N=400, 240 SNPs on 3 chromosomes,
6000 Monte-Carlo replicates.

**Readout B — Eq (3) is numerically correct.** The Monte-Carlo `E[z_j^2]` matches
the Eq (3) moment. Per-SNP standardized residuals have RMS 0.99 sigma (max 3.0)
in the structured scenario and 1.17 (max 3.3) in the control. Nine seeds give
RMS 0.90–1.17. The old RMS of ~1.55 came from the MCSE formula, not from
correlated draws. Window truncation (1.5 cM) drops ~12% of the full sum
(median). Separately, the slope-estimand check (the *Readout A2* "correct
regressor" row) regresses the calibrated oracle `z^2` on the full-chromosome
`L_j^(P_c)`. It recovers `(intercept, slope) = (1.010, 5.741e-4)` against the
true `tau^2 = 5.859e-4` (control: 0.989 / 5.206e-4 vs 5.178e-4).

**Readout A1 — the calibration/confounding use-case, under a null target
chromosome (`tau^2 = 0`).** Mean `z^2` is the LDSC-intercept-style confounding:

| association model | structured (F_ST 0.080) | single population |
|---|---|---|
| ordinary OLS | **2.25** | 1.00 |
| covariate-adjusted OLS (intercept + 2 LOCO PCs) | 1.08 | 0.98 |
| mixed-model `P_c` (PLDSC) | **1.00** | **1.00** |

The mixed-model score is exactly calibrated in both. Ordinary OLS inflates only
under structure (1.96–2.80 over eight more seeds). Separate `run_scenario`
calls split the two sources over 8 seeds. Two populations without offspring
give ordinary 2.18 but cov-adjusted 0.97. One population with offspring gives
ordinary 1.13 and cov-adjusted 1.10. So the ordinary-OLS excess is structure,
which 2 PCs remove, and the cov-adjusted +0.08 is the in-sample relatives,
which the LMM removes.

**Readout A2 — LD-score choice matters under structure.** The *same* calibrated
oracle `z^2` is regressed on each LD score. `L^(P_c)` gives intercept 1.01
(R^2 = 0.79), while `L_ordinary` (a=1.35, R^2=0.09) and `L_cov-LDSC` (a=1.12,
R^2=0.33) bias the fit. In the control all three give a≈1 (0.99, 1.03, 1.03).

**Long-range LD.** `P_c` shrinks mean chr0-chr2 `r^2` from 0.0086 (raw) to
0.0014 (structured). The control's raw value is 0.0025 = 1/N.

### Honest caveats / what this does NOT yet show

- With two *discrete* populations, 2 fixed PCs remove the structure
  (cov-adjusted 0.97 without relatives). What they leave (+0.08) is
  relatedness, an intercept-type effect. M3 picks this up, and the later
  use-case test found that it does not reach the windowed LD-score regression.
- Everything here uses an **oracle** `V_c`. Fitted-`V_c` plug-in error (M4) is
  untested.
- This is a throwaway spike, not the `pldsc/_lmm.py` oracle (M2) or its unit
  tests.

## `m3_relatedness_admixture.py` — does PLDSC beat cov-LDSC?

The M-spike showed PLDSC beats *ordinary* LDSC and that discrete-population
cov-LDSC is already ~calibrated. This experiment tests the actual novelty claim:
does PLDSC beat **cov-LDSC**? cov-LDSC corrects structure with a few fixed PCs,
which handles a low-rank admixture axis but not high-rank cryptic relatedness
(each family is its own block). PLDSC uses the full GRM `V_c`.

Headline metric: **mean null chi^2** = `mean_j (x_j^T P V_c P x_j)/(x_j^T P x_j)`,
the LDSC-intercept-style confounding under a null target chromosome. It is
**exactly 1** for the oracle `P_c` (property P2, `docs/METHOD.md`) and inflated
for OLS operators. Computed analytically (no Monte Carlo); one MC pass
cross-checks Eq (3). N=400, `sigma_g^2=0.7`, `sigma_e^2=0.3`, PCG64 seed
20260718.

Mean null chi^2 (want 1.000); the script sweeps 2/5/10/20/50 PCs, table shows a
representative subset:

| operator | A. relatedness | B. admixture | C. both (biobank-like) |
|---|---|---|---|
| ordinary (0 PC) | 1.55 | 1.64 | 2.35 |
| cov-LDSC (2 PC) | 1.48 | **0.97** | 1.47 |
| cov-LDSC (10 PC) | 1.26 | 0.88 | 1.25 |
| cov-LDSC (20 PC) | 1.06 | 0.78 | 1.04 |
| cov-LDSC (50 PC) | 0.66 | 0.60 | 0.65 |
| **PLDSC (full GRM)** | **1.000** | **1.000** | **1.000** |

### Verdict: PLDSC's advantage over cov-LDSC is real and specific to relatedness

- **PLDSC is exactly calibrated (1.000) in all three, with no tuning** — the P2
  identity guarantees it.
- **Admixture (B):** cov-LDSC with the *right* small number of PCs (2) is also
  ~calibrated (0.97) — an honest tie, consistent with Luo et al. 2021. PCs
  handle a low-rank admixture axis.
- **Relatedness (A) and the biobank case (C):** cov-LDSC stays inflated for any
  feasible PC count (1.48 at 2 PC, still 1.04–1.06 at 20 PC) because family
  structure is high-rank — you cannot absorb it into a few fixed covariates.
- **cov-LDSC needs tuning and has no safe setting:** too few PCs → inflation,
  too many → deflation (0.60–0.66 at 50 PC, from over-projecting variance out).
  The sweet spot is scenario-dependent (≈2 PC for admixture, ≈20 PC for
  relatedness) and fragile. PLDSC removes the tuning problem entirely.
- Eq (3) MC cross-check (scenario A, 15000 reps): regressing `E[z^2]` on the
  full `L^(P_c)` gives (intercept, slope) = (1.021, within ~4% of `tau^2`),
  converging to the exact `(1, tau^2)` as replicates grow.

This is the result that justifies the mixed-model-matched score over cov-LDSC:
the win is **relatedness**, exactly the regime mixed models exist for. Still
oracle `V_c` only; fitted-`V_c` (M4) is tested below.

## `m4_fitted_vc.py` — does calibration survive a FITTED `V_c`?

M-spike and M3 used an oracle `V_c`. Real use estimates the variance
components, so this experiment quantifies the plug-in error on an
admixture+relatedness cohort (N=400, true `sigma_g^2=0.7`, `sigma_e^2=0.3`,
`h^2=0.70`). It uses the tested `pldsc._lmm` oracle and `pldsc.simulate`
generators; the REML fit is local to the experiment (the package ships no
REML — it stands in for the fitted null components M4 would import from GEMMA).
`P_c` depends on `V_c` through its scale and its `h^2` ratio, and REML fits both.

**M4a — deliberate misspecification sweep** (true `V_c` fixed, vary assumed `h^2`):

| assumed h^2 | mean null chi^2 |
|---|---|
| 0.00 (= cov-LDSC) | 2.341 |
| 0.50 | 0.727 |
| 0.60 | 0.813 |
| **0.70 (truth)** | **1.000** |
| 0.80 | 1.427 |
| 0.90 | 2.824 |

The intercept passes exactly through 1 at the true `h^2` and is a steep,
monotone function of it: a ±0.1 error in `h^2` moves the intercept ~20–40%.
This is the calibration-diagnostic curve (`docs/METHOD.md` M9) — and it says the
intercept genuinely depends on an accurate `V_c`.

**M4b — REML-fitted plug-in error** (300 null replicates, fit `V_c` from each):

- REML recovery is unbiased: `sigma_g^2 = 0.700 ± 0.105`, `h^2 = 0.697 ± 0.040`.
- **Fitted-`P_c` intercept: mean 1.010, sd 0.078, [5%,95%] = [0.89, 1.15]** — versus
  the oracle 1.000 and cov-LDSC 2.341.

### Verdict: calibration survives fitting, with a caveat to carry into M5

With REML-fitted components the intercept is nearly unbiased (1.01) and far
better than cov-LDSC (2.34), so the M3 advantage is not an oracle artifact.
**But** the intercept inherits the sampling uncertainty of `V_hat_c` (sd 0.078
here at N=400, driven by the ±0.04 `h^2` error through the steep M4a curve).
Consequences to act on:

- The intercept's standard error must **propagate variance-component
  uncertainty**, not just the LD-score regression residual — a concrete
  requirement for the M5 inference/resampling design.
- Plug-in error shrinks as REML precision improves with N, so the biobank regime
  is more favorable than this N=400 probe.
- Fitted-`V_c` parity against GEMMA's actual null components (rather than this
  local REML) remains the full M4 deliverable.

## `m5_inference.py` — LD-score regression inference and the fitted-`V_c` caveat

Uses the `pldsc.regression` OLS path with `n_blocks=M`, hence a
delete-one-SNP jackknife, and the `pldsc._lmm` oracle. Two arms per replicate on
an admixture+relatedness
cohort (N=400, 80 target SNPs, R=300): an oracle-`V_c` arm and a REML-fitted-`V_c`
arm. Coverage of the intercept (truth 1) and slope (truth `tau^2`):

| arm / SE | intercept coverage | slope coverage |
|---|---|---|
| oracle `V_c`, jackknife | 94.3% | 95.3% |
| fitted `V_c`, jackknife only | 95.0% | 94.3% |
| fitted `V_c`, jackknife + `V_hat_c` term | 95.0% | — |

### Verdict: the toy fixed-operator experiment covers; genomic inference remains open

- The delete-one-SNP jackknife gives nominal coverage in this weak-dependence
  toy. That does **not** validate chromosome/position-aware genomic blocks,
  correlated SNPs, recomputed two-step weights, or cross-chromosome pooling.
- **The nuance M4 had hidden:** M4's stable "mean inflation" and M5's
  extrapolated "regression intercept" are different estimators. At only M=80
  target SNPs the regression intercept is noise-dominated (SE ≈ 1.63), so the
  `V̂_c` term (0.145) is negligible and coverage is fine with or without it.
- **But `V̂_c` uncertainty is a *shared systematic*** — one fitted `V_c` shifts
  every SNP's statistic together — so it does **not** shrink with the number of
  SNPs, whereas the regression SE does (~`1/sqrt(M)`). The decomposition
  (regression SE 1.63 at M=80 vs `V̂_c` SE 0.145) puts the crossover at
  **~10,000 SNPs**: beyond that the extrapolation predicts the jackknife-only
  intercept SE may under-cover, so
  a genome-scale M5 must propagate variance-component uncertainty into the
  intercept SE. The slope, far less sensitive to `V_c`, stays calibrated
  throughout.

The fitted-`V_c` concern is real, but the displayed crossover is illustrative:
the derivative and variance are estimated across Monte Carlo replicates, other
variance-component directions and same-phenotype cross-covariance are omitted,
and adding one term in quadrature is not a deployable correction. An outer
refit/bootstrap or joint sandwich is the M0 requirement.

## `map_ldsc_miscalibration.py` — when is LDSC miscalibrated on LMM sumstats?

Investigates the paper angle *"LDSC is miscalibrated for mixed-model GWAS
summary statistics — here's the corrected LD score, and a map of when it
matters."* An LMM GWAS produces the exact moment `E[z_j^2] = 1 + tau^2 L_j^(P_c)`;
a practitioner regresses `chi^2` on a conventional LD score (ordinary /
cov-LDSC, in-sample / external). We regress the *analytic* moment (no MC) on each
candidate LD score, holding N=400 and true `tau^2` fixed, averaging over 6
genotype realizations (single realizations are too noisy — an early run showed a
spurious relatedness "effect" that averaged away). Two readouts: intercept
(target 1) and h² drift = slope(regime)/slope(clean) (target 1).

**Structure sweep (unrelated, vary fst): a clean, strong effect.**

| fst | ordinary in-sample | cov-LDSC 2PC | PLDSC oracle |
|---|---|---|---|
| 0.05 | drift 1.08, int 1.05 | 1.08 / 1.05 | 1.01 / 1.06 |
| 0.10 | drift 0.88, int 1.09 | 1.01 / 1.06 | 0.97 / 1.07 |
| 0.15 | **drift 0.69**, int **1.13** | **1.00** / 1.06 | **1.02** / 1.05 |

**Relatedness sweep (homogeneous, vary sib-pairs at fixed N): no effect.** Even
with 180/200 sib-pairs, h² drift and intercepts stay ~1.0 for *every* method,
ordinary LDSC included.

### Verdict: the angle does NOT differentiate PLDSC

1. **The miscalibration is a structure effect, not a relatedness effect.**
   Ordinary LDSC underestimates h² by ~30% and inflates the intercept as `fst`
   grows; relatedness — already handled by the LMM in the GWAS — does not
   propagate into the *local* (windowed) LD-score regression (Wall 1, confirmed).
   So PLDSC's one edge over cov-LDSC (relatedness) is invisible here; it lives in
   the association step, not the LD-reference step.
2. **cov-LDSC already fixes the structure effect** (Luo 2021, by design). PLDSC
   matches it but adds nothing in the LDSC-application setting.
3. The structure result largely **reproduces Luo 2021** (standard LDSC
   underestimates h² in structured samples; cov-LDSC corrects it), plus a *null*
   result on relatedness — thin for a standalone paper and not a new-method one.

Conclusion: this paper angle reduces to "use cov-LDSC," which exists. PLDSC's
genuine niche is the **association / within-family step** (see the M3 relatedness
result and the applications analysis), not LDSC application. A useful negative
result that redirects effort away from a paper whose "corrected LD score" is
already the standard tool.

## `sldsc_pc_annotation.py` — PC loadings as S-LDSC annotations

Tests using the squared PC loading (the 2017 "PC score", LOCO) as an annotation
in stratified LDSC. Rationale: structure inflates `chi^2` by `~ b^2 gamma_{j,1}^2`
(Bhatia et al.), which is *linear in the squared loading* — so a squared-loading
annotation is the natural chi^2-scale sponge for structure confounding. Two-
population cohort (N=500, fst=0.12), a functional annotation that is enriched for
heritability, ordinary (OLS) GWAS, WLS S-LDSC, 40 paired replicates. Compares
standard S-LDSC (base+func) vs +PC-loading, with the functional annotation either
correlated with or independent of ancestry.

**Functional annotation correlated with ancestry:** standard S-LDSC inflates the
functional coefficient up to **×3.5** at b=1 (structure misread as enrichment);
adding the PC-loading annotation removes the inflation entirely (stable ×1.0),
absorbing it into the PC coefficient. **But** at b=0 the PC annotation already
cuts the functional coefficient to **0.51×** — it is collinear with the
ancestry-correlated functional annotation and cannibalizes genuine enrichment.

**Functional annotation independent of ancestry (control):** standard S-LDSC is
*not* inflated (structure hurts power, deflating it) and the PC annotation costs
nothing (B/A at b=0 = 1.03).

### Verdict: a conservative structure de-confounder for enrichment

The PC-loading annotation cleanly removes structure-driven *false* enrichment for
ancestry-correlated categories, but **cannot separate genuine ancestry-correlated
enrichment from confounding** (they are collinear), so it attenuates real
enrichment too. Best used as a **sensitivity analysis**: enrichment that survives
adding a PC-loading annotation is robust to structure; enrichment that vanishes is
either confounded or genuinely ancestry-correlated (indistinguishable here). As a
primary estimator it is biased toward the null for ancestry-correlated categories.

Why it matters: this is an *enrichment / robustness* application, not h²/intercept
— so it sidesteps the "reduces to cov-LDSC/REML" problem that sank the other
angles, and it gives the 2017 "PC score" a concrete home. Caveats: overlaps
Bhatia et al. (signed PC-loading regression on beta-hat; this is the squared,
chi^2-scale, S-LDSC-native analog) so **prior art must be checked** before
claiming novelty; and the S-LDSC here is crude (small M, negative intercepts show
the fit needs proper constrained/weighted S-LDSC over many SNPs), so numbers are
directional.

## `detect_pc_inflation.py` — mapping GWAS structure inflation to specific PCs

Regresses the GWAS per-SNP statistic on per-SNP LOCO PC loadings, one coefficient
per PC, to get an inflation *spectrum* (which PCs, not just an aggregate lambda_GC
/ LDSC intercept). Signed (beta-hat on loadings) and chi^2-scale (squared
loadings) versions; per-PC z from a block jackknife; 4-population cohort.

- **S1 (confound along PC1 & PC3):** cleanly mapped — signed |z| 96/96 at PC1/PC3,
  others ~0-2; chi^2 8.5/8.2. Detection works with PC resolution and specificity.
- **S2 (genuine signal aligned with PC2, no confound):** falsely flags PC2
  (|z|=56) — the **identifiability limit**: ancestry-aligned true signal is
  indistinguishable from confounding.
- **S3 (null):** chi^2 version flat (|z|<=1.6); signed version shows residual
  |z|~4 at structure PCs (structured genotypes project polygenic signal onto
  structure axes -> naive jackknife SE is anti-conservative). Signal/null ~24x,
  but a proper permutation/theoretical null is needed for calibration.

### Verdict: works, but largely Bhatia + incremental

A PC-resolved structure-QC diagnostic, more informative than an aggregate
inflation number. But the signed version is essentially Bhatia et al. 2016; the
value-adds are the chi^2-scale magnitude spectrum (cleaner null), the PC
resolution as a QC output, and the summary-statistics-only framing. Same
identifiability wall (flag, not proof) and calibration caveat as the S-LDSC
annotation. Natural companion to `sldsc_pc_annotation.py`: together a coherent
(if modest) "PC-loading structure diagnostics for GWAS/LDSC" methods note —
detect which PCs inflate a GWAS, and test whether an enrichment is
structure-robust — building on Bhatia and the 2017 PC score.

## `ld_decomposition.py` — the local/non-local decomposition (framework linchpin)

Tests the central identity of the "local vs non-local LD" framing:
`ell_j (ordinary LD score) = ell_j^local + ell_j^struct`, with
`ell_j^local = sum_k (r_jk^(P_c))^2` (structure-whitened linkage) and the claim
that the non-local part equals the 2017 PC score,
`ell_j^struct ~ s_j = sum_p (lambda_p/lambda_t) corr(g_j, PC_p)^2`. Multi-
population cohort, windowed and genome-wide, 10 replicates.

| scope | corr(ell_struct, PC score) | struct/total | ell_ord = ell_local + ell_struct |
|---|---|---|---|
| windowed | 0.70 | 0.05 | 1.41 = 1.34 + 0.07 |
| genome-wide | **0.988** | 0.50 | 4.20 = 2.12 + 2.08 |

### Historical interpretation and subsequent qualification

Across all loci in this simulation, the operator-dependent remainder
correlates **0.99** with the PC score. The top-ten-PC truncation captures
about 37% of the remainder's magnitude. The split is additive by definition
and does not assign a biological origin to the remainder. In this simulation
the remainder was 50% of the unrestricted score and 5% of the windowed
score. The LOCO real-panel studies below give different values. See
[METHOD §14](../docs/METHOD.md) for the spectral identity.

## `misspecified_background.py` — the one non-circular robustness test

Every other experiment generates data under exactly the assumed model. This one
deliberately violates `epsilon ~ (0, V_c)` (METHOD.md §6's flagged axis): the
off-chromosome background is *sparse* or *directional*, so the true covariance
differs from the `V_c` used to build `P_c`. Exact null-target-chromosome intercept
= `mean_j null_inflation(P_c, X, V_true)`; 6 realizations; control must return
1.000 (the P2 identity).

| off-chromosome background | mean null intercept |
|---|---|
| infinitesimal (control) | 1.000 |
| sparse — 10% of SNPs causal | 0.996 |
| sparse — 2% | 0.996 |
| sparse — 0.5% | 0.993 |
| directional — top-axis extra variance α=0.5 | 1.001 |
| directional — α=1 | 1.002 |
| directional — α=2 | 1.004 |

### Verdict: robust, with honest scope

The oracle intercept is **remarkably robust** to off-chromosome architecture
misspecification — even a 0.5%-sparse or doubled-directional background moves it
<1%. Mechanism: both misspecifications live mostly in the low-rank structure
subspace `P_c` already whitens (structure is robustly estimated from any SNP
subset; extra variance along the top structure axis is suppressed by `V_c^{-1}`).
This is the **first non-circular experiment** — it violates the model assumption
rather than assuming it — and the answer is reassuring within its scope. Scope
limits (stated, not hidden): it tests the null *intercept* only; calibration IS
sensitive to variance-component/scale misspecification (M4a); and it does **not**
test a background structure axis *absent* from the GRM used to build `V_c` (a
misspecification orthogonal to the whitened subspace), which is the harder,
still-untested case.


## `within_family_killtest.py` — the within-family kill-test (fair version)

The one candidate niche after the summary-statistics angle collapsed was
within-family / sib-GWAS, where relatedness is exactly known by pedigree so `P_c`
is exact with no fitted-`V_c` fragility. Claim under test: the within-family
genetic covariance that survives family-mean-centering (`M_B = I − B(BᵀB)⁻¹Bᵀ`)
biases the standard sib-GWAS LD-score regression, and `P_c` removes it. The design
was hardened by a 3-lens adversarial review *before* coding (all three lenses
returned *fundamentally-flawed* on the first draft, which used the circular
P2-identity metric and a strawman baseline — see the note in the script).

- **Part 1 (the crux).** For full sibs `R = 0.5(I + B)` and `M_B B = 0`, so
  `M_B R M_B = 0.5·M_B` **exactly** — measured `c_hat ≈ 0.47–0.55`. The surviving
  covariance is a homoscedastic *scale*, not LD-correlated confounding; a real
  sib-GWAS's cluster-robust / effective-N SE (Howe et al. 2022) divides it out and
  the null χ² is 1 with no modelling of `V`.
- **Part 2 (MC).** Given each estimator a consistent (cluster-robust-equivalent)
  SE, within-sib FE, pedigree-`P_c`, and oracle-`P_c` **all** recover intercept ~1
  and slope ~τ² — equivalent. Pedigree-`P_c` is the most off under admixture.
- **Part 3 (Wall-1).** `corr(FE surviving-leverage, windowed L) ≈ 0` — the
  structured remainder is off-target/cross-chromosome, orthogonal to the windowed
  LD score, so it cannot bias the slope either.

### Verdict: KILLED for standard full-sib designs

The standard sib-GWAS pipeline is already calibrated; PLDSC's exact `P_c`
reproduces it, it does not beat it, and pedigree-only `P_c` is *more* fragile
under admixture (it forfeits the "no fitted-`V_c`" premise if it uses the realized
GRM instead). The only unruled-out regime is **heterogeneous pedigrees** (mixed
full/half sibs, cousins) where `M_B K M_B` is not proportional to `M_B`, evaluated
on a **genome-wide** (not windowed) intercept — but that estimand is already owned
by Sib-Regression (Visscher 2006) and RDR (Young 2018), and testing it honestly
needs a per-meiosis-recombination simulator this repo lacks. This closes candidate
option (a) of DEVELOPMENT_PLAN §1.1.


## `identifiability_aliasing.py` — the structure-aliasing limit, illustrated

Backs the METHOD §14 "structure aliasing" remark (adversarially verified). Marginal
uncorrected `z_j = x_jᵀy/√N` under three phenotype models that all load variance on
the same top structure axis `u₁`; regress `z_j²` on `[1, corr(x_j,u₁)²,
corr(x_j,u₁)²·(ℓ_j^local − mean)]` (centered local factor to orthogonalize).

| model | mean χ² | b[corr²] | t[corr²×local] |
|---|---|---|---|
| (A) environmental axis shift | 2.49 | 28.73 | 5.29 |
| (B) directional genetic (rank-1) | 2.49 | 28.73 | 5.29 |
| (C) heteroscedastic-along-axis | 2.50 | 20.26 | 8.48 |

### Verdict: aliasing is exact for the directional component, not the LD-borne one

(A) and (B) are **identical to 2 dp** — a genuine *genetic* effect producing a
phenotype along the ancestry axis is indistinguishable from an *environmental* shift
along it (the shared nonzero interaction is a finite-sample orthogonalization
residual, identical in both, so not a distinguishing feature). (C) heteroscedastic
genetic signal loads less on pure `corr²` and leaves a larger `corr²×ℓ^local`
interaction — it rides on local LD, so that part *is* identifiable via the local
channel. This is the exact scope of the limit: the rank-1 directional component is
aliased (every structure-only correction co-attenuates it); the LD-borne component
is not.



## `local_adaptation_channel.py` — kill-test for the one surviving direction

The aliasing limit (METHOD §14) leaves one identifiable channel for ancestry-aligned
signal: a *heteroscedastic-along-axis* architecture (per-SNP h² elevated for
high-loading SNPs — what polygenic local adaptation along an ancestry cline should
look like) leaves a `corr²×ℓ^local` interaction an environmental axis shift lacks.
This kill-test asks whether that channel has **power** at wild-population-study
scale (N = 600/1200, discrete populations, in-sample PCs and LD scores — no
reference panel). Three amplitude-matched arms per realization: ENV (rank-1
environmental shift; the null), DIR (rank-1 directional genetic; the aliased
control), HET (the local-adaptation architecture; the alternative). Thresholds are
empirically calibrated on the ENV arm (95th percentile, one-sided). Pre-registered
verdict rule (fixed before running): PASS = power ≥ 80% at N=600, χ²=2.5, κ=1;
KILL = power < 50% at χ²=4.0, κ=2; else MARGINAL. PCG64 seed 20260719, 16–24
genotype realizations per setting, 2000 phenotype replicates per arm.

| setting | med t ENV | med t DIR | med t HET | thr95 | power |
|---|---|---|---|---|---|
| N600 χ²=2.5 κ=0.5 | 3.77 | 3.77 | 4.06 | 6.71 | 0.17 |
| N600 χ²=2.5 κ=1 | 3.77 | 3.77 | 6.18 | 6.71 | 0.38 |
| N600 χ²=2.5 κ=2 | 3.77 | 3.77 | 15.11 | 6.71 | **1.00** |
| N600 χ²=1.5 κ=1 | 4.03 | 4.03 | 5.93 | 6.53 | 0.33 |
| N600 χ²=4.0 κ=1 | 3.46 | 3.46 | 6.18 | 6.65 | 0.38 |
| N1200 χ²=2.5 κ=1 | 3.94 | 3.94 | 6.97 | 6.59 | 0.75 |
| N600 χ²=4.0 κ=2 | 3.46 | 3.46 | 15.57 | 6.65 | 1.00 |

### Verdict: MARGINAL (by the pre-registered rule) — and a null-calibration warning

- **The channel has power only for strong architectures or larger samples**: power
  1.00 at κ=2, 0.75 at N=1200, but only 0.38 at the moderate setting (N=600, κ=1).
  Doubling N clearly helps (0.38 → 0.75); the trend says the channel is real but
  weak at realistic wild-study sizes and gradient strengths.
- **The naive interaction test is badly anti-conservative**: the ENV null itself
  has median t ≈ 3.8 and exceeds t>2 in 88–100% of realizations — centering
  `ℓ^local` does not remove the collinearity-driven leakage of the large `corr²`
  term into the interaction coefficient. Any real test on this channel needs a
  calibrated null (permutation / parametric bootstrap), which will cost further
  power. (This mirrors the signed-version anti-conservatism in
  `detect_pc_inflation.py`.)
- **DIR sits exactly on ENV in every setting** (identical medians) — the aliasing
  limit holds at the decision level, not just in the moment.
- Consequence: a within-sample local-adaptation test on this channel is **not
  validated** for moderate architectures at N≲1000. It is not dead (strong
  gradients, or N≥1200 with a calibrated null), but it cannot be the next
  milestone without a better-powered statistic or a calibrated-null design.


## `misspecified_orthogonal.py` — axes absent from the GRM (the untested case)

`misspecified_background.py` found the oracle intercept robust (<1%) to sparse and
directional off-chromosome backgrounds — but both live in the structure subspace
`P_c` already whitens. This tests the harder, previously untested case: true-
covariance structure **absent from the GRM** used to build `V_c`. Exact (no MC),
6 realizations, PCG64 seed 20260719.

| arm | setting | mean null intercept |
|---|---|---|
| (a) batch axis orthogonal to ancestry (shared microenvironment; projection onto top-10 GRM eigenvectors = 0.016) | v/σ_e² = 0.25 → 2.0 | 1.000 → 1.003 |
| (b) GRM from every 10th off-chr SNP (LD-thinning practice); truth uses full GRM | — | **3.185** |
| (c) family-shared environment + FULL GRM (100 sibships ×4) | v/σ_e² = 0.25 → 2.0 | 1.091 → 1.731 |
| (c) family-shared environment + PRUNED GRM | v/σ_e² = 0.25 → 2.0 | **4.383 → 7.687** |
| (c) oracle (`P_c` from `V_true`) | all | 1.000 ✓ |

### Verdict: fragility lives in GRM coverage, not in orthogonal axes

- **(a) An axis orthogonal to the genotype structure axes does nothing**, even at
  v = 2σ_e²: `P_c` does not down-weight it, but genotypes have no loading on it, so
  `x_j^T P_c u ≈ 0`. Confirms the precise mechanism of the robustness found in
  `misspecified_background.py`: inflation requires the missed axis to be correlated
  with *genotype* structure.
- **(b) A thin GRM is the realistic failure mode.** Building `V_c` from every 10th
  SNP — standard LD-thinning practice — triples the null intercept (3.19), because
  the unmodeled SNPs carry real covariance the assumed `V_c` cannot see. The
  intercept's oracle calibration depends on the GRM *spanning* the true covariance,
  not just on getting two variance-component scalars right.
- **(c) Family-shared environment** is partly whitened when the full GRM captures
  the sibship axes (1.09–1.73 with a full GRM) but severe under a pruned GRM
  (4.4–7.7). Together with (b): the intercept is only as good as the GRM's coverage
  of the sample's actual covariance structure.
- Practical upshot for METHOD §6: the "structure axis absent from the GRM" case is
  now tested. It is benign when genuinely orthogonal to genotypes, and damaging
  exactly when the GRM under-covers the genetic/family covariance — i.e. it folds
  into the known fitted-`V_c` sensitivity (M4a) rather than adding a new axis of
  concern, but it prices in GRM density as a first-order requirement.

## `realdata_1000g_structure.py` — the structure fraction of LD on real data

REAL_DATA_SURVEY question 1, smallest version: chr22 of 1000 Genomes phase 3
(20130502; biallelic SNPs, full-panel MAF ≥ 0.05, 1-in-25 thinning, ~3.6–3.9k
cohort-common SNPs at ~13 kb spacing; `.scratch_1000g/`, not committed). Ordinary
vs `P_c`-whitened LD scores (in-chromosome GRM — NOT LOCO, chr22 is the whole
dataset; window = ±50 SNP index, no genetic map). `ell_struct = ell_ord −
ell_local` by construction; the empirical content is its correlation with the
top-10 PC score.

| cohort | N | λ1 | struct share, genome-wide | struct share, windowed | corr(ℓ^struct, PC score) full / windowed |
|---|---|---|---|---|---|
| EUR | 503 | 5.3 | 28% | 19% | 0.75 / 0.80 |
| AFR | 661 | 13.0 | 35% | 20% | 0.93 / 0.49 |
| FULL panel | 2504 | 283.1 | **96%** | **62%** | **1.00** / 0.79 |

> **Correction (2026-07-19, see `realdata_1000g_benchmarks.py` B2 below):** these
> shares used an **in-chromosome GRM**, which removes local LD along with
> structure and thereby overstates the structure share. The LOCO-clean numbers
> are: genome-wide ~0–5% (EUR) / ~90% (FULL); windowed ~0% (EUR) / ~17% (FULL)
> at ±250 kb, ~29% (FULL) at the ±1 cM window LDSC actually uses.
> The corr(ℓ^struct, PC score) findings are unaffected.

### Verdict: the framework is real; the sim's quantitative "~5% windowed" is not

- **The qualitative story reproduces on real data**: the LD score decomposes, the
  non-local remainder tracks the leading-PC score (corr 0.93–1.00 genome-wide),
  and the structure fraction grows steeply with actual structure strength — 28% →
  35% → **96%** of the genome-wide score from EUR to the multi-ancestry panel,
  tracking λ1 (5.3 → 13 → 283). In a real multi-ancestry sample the genome-wide
  LD score is almost entirely structure, and whitening removes 96% of it.
- **But the windowed share is NOT ~5% on real data at this density**: 19–20% in
  single-ancestry cohorts and 62% in the full panel. The sim's 5% came from dense
  simulated SNPs with strong local LD; here thinning leaves ~13 kb spacing where
  pairwise local LD is weak, so structure dominates even within a ±50-SNP window.
  The honest statement: the windowed structure share is **density- and
  structure-dependent**, and in real multi-ancestry panels it is large. (This
  cuts both ways for the project: it strengthens "structure matters in windows
  too" for real panels, while the sim's "windows are safe" comfort is gone —
  consistent with cov-LDSC mattering most in exactly such panels.)
- Caveats: one chromosome; in-chromosome GRM (not LOCO); SNP-index window; the
  `P_c` metric assumes h²=0.5; GT parsing treats any non-0/1 genotype as
  homozygous reference (phase-3 calls are essentially complete, so immaterial).
- Next steps if pursued: all chromosomes with a LOCO GRM and a recombination map
  (cM window), denser common-SNP sets (less thinning), and the EUR→admixed→
  multi-ancestry gradient at matched density. Compute is linear in chromosomes.

## `realdata_1000g_benchmarks.py` — thorough decomposition benchmarks (B1–B6)

Follow-up to the chr22 pilot, closing its caveats: chr22 (1-in-10 thin) + chr21/10
(1-in-25, GRM fodder), cached parses; **normalized correlations throughout**
(the cov-LDSC convention — an early version of this script used unnormalized
cross-products, which inflated the whitened scores; fixed and re-run). Windows
are physical (kb). All numbers below are on real 1000G phase-3 data.

**B1 — density × window (in-chromosome operator).** Windowed structure share is
robust to SNP density (EUR: 26% dense vs 27% sparse at ±250 kb; FULL: 63% vs 52%)
— the pilot's windowed numbers were not a thinning artifact.

**B2 — LOCO vs in-chromosome GRM: the operator matters more than the data.**
The pilot whitened with an in-chromosome GRM; this benchmark adds a proper LOCO
GRM (chr21+10). Genome-wide / ±250 kb structure shares:

| cohort | in-chrom full / win | LOCO full / win |
|---|---|---|
| EUR | 33% / 26% | **−4% / −0%** |
| FULL | 96% / 63% | **90% / 17%** |

The in-chromosome operator removes **structure plus local LD** (its middle
eigenspace spans the target chromosome's own haplotype background — for EUR it
whitens the genome-wide score down to the M/N noise floor), so the pilot's
shares overstated structure, especially in windows. The LOCO operator cannot
touch local LD, so it isolates structure — but slightly *inflates* residual
scores (up-weighting of sub-1 eigenvalues + the q-renormalization of METHOD §5),
visible as the small negative EUR shares. The two operators bracket the truth:
**the honest structure share of the genome-wide LD score is ~90% in a
multi-ancestry panel and only ~0–5% in single-ancestry cohorts; in ±250 kb
windows it is ~17% (FULL) vs ~0% (EUR), and ~29% (FULL) at the ±1 cM window
LDSC actually uses (`realdata_genome_loco.py`).** The sim's "5% in windows" was the
right order for single-ancestry cohorts, wrong for multi-ancestry panels — and
the pilot's "19–62% in windows" overstated both.

**B3 — PC-projection vs P_c (FULL): cov-LDSC needs very few PCs on real data.**
Exact spectral capture of the genome-wide score: **top-1 eigenvector 79%,
top-2 92%, top-10 95%** (50% in top-1, 90% in top-2). Hard-projecting top-2 PCs
leaves only 8% of what P_c removes (top-10: 5%; top-50: 5% genome-wide but 41%
in windows — GLS down-weights the mid-spectrum that hard projection leaves
behind). Real-data support for the project's central negative result: on real
multi-ancestry genotypes the GLS operator ≈ cov-LDSC with a handful of PCs.

**B4 — metric sensitivity.** Structure share vs the assumed h² in P_c: EUR
15%/33%/25% (full) at h²=0.1/0.5/0.9 — NOT insensitive (the pilot's claim was
wrong for mild-structure cohorts); FULL is stable (93–96%).

**B5 — MAF gradient (in-chrom convention; relative gradient robust).** Structure
share rises with MAF: EUR 22% → 27% → 30% across [0.01–0.05, 0.05–0.2, 0.2–0.5];
FULL 88% → 90%. Common SNPs carry proportionally more structure signal (they are
older and more ancestry-informative).

**B6 — ancestry gradient (matched SNP set; in-chrom convention).**

| cohort | N | λ1 | struct% full | struct% ±250kb | corr(ℓ^struct, PC10) |
|---|---|---|---|---|---|
| EUR | 503 | 5.3 | 33% | 26% | 0.885 |
| AMR (CLM/MXL/PUR) | 262 | 8.4 | 34% | 19% | 0.976 |
| AFR | 661 | 13.2 | 38% | 27% | 0.959 |
| FULL | 2504 | 283.0 | 96% | 63% | 0.994 |

The gradient tracks λ1 as expected; the corr(ℓ^struct, PC score) ≈ 0.9–1.0
finding of the pilot is robust on real data.

**Caveats.** Three chromosomes, thinned SNP sets; in-chromosome vs LOCO bracket
the truth (B2) — future whole-genome runs should use LOCO throughout; MAF
gradient (B5) is in-chrom convention; windows are physical (no recombination map
yet); the P_c metric is intercept-only.

## `relatedness_effective_df.py` — the residual-df correction under relatedness

Post-archive (2026-07-23). Section 13 says relatedness "does not propagate into
the local, windowed LD-score regression." True of the *slope* — but there is one
channel it does reach, and the implementation had it wrong. The Eq. (7)
adjustment `r² − (1−r²)/(ν−1)` subtracts the noise floor two *unlinked* variants
generate by chance, and that floor is `1/(N−1)` only for independent rows. With
relationship matrix `A` and LD covariates `C`, it is `tr(Ã²)/tr(Ã)² = 1/N_eff`
for `Ã = P_C A P_C` (METHOD §10.1, Eq. M22).

Real Mendelian transmission (founder haplotypes, one transmitted per parent per
SNP), unlinked SNPs by construction, N=400 throughout, 8 replicates, PCG64 seed
20260723. Predictions come from the shipped `pldsc.effective_pair_df`, so this
validates the released code path.

| design | N_eff | observed floor | naive 1/(ν−1) | tr-ratio | obs/naive | obs/tr |
|---|---|---|---|---|---|---|
| unrelated (control) | 399.0 | 0.002504 | 0.002513 | 0.002506 | 1.00 | **1.00** |
| 100 fam × 4 sibs | 227.8 | 0.004384 | 0.002513 | 0.004391 | 1.74 | **1.00** |
| 50 fam × 8 sibs | 144.9 | 0.006812 | 0.002513 | 0.006903 | 2.71 | **0.99** |
| 25 fam × 16 sibs | 83.9 | 0.011752 | 0.002513 | 0.011925 | 4.68 | **0.99** |

### Verdict: correct, and an intercept effect — not a heritability result

- **(M22) is accurate to ≤1%** across designs spanning a **4.7× inflation** of
  the noise floor, while `ν−1` is wrong by that same 4.7×. The unrelated control
  reproduces `1/(N−1)`.
- Accumulated over a window of `S` variants the omitted floor reaches **≈19
  LD-score units** at S=2000 in the 16-sib design — large against a real local
  score.
- **But it is near-uniform across variants at fixed S**, so to first order it
  shifts every `ℓ_j` by a constant: it moves the LDSC **intercept**, not the
  slope. h² is protected; an intercept read as a confounding barometer on a
  related in-sample panel is not. Residual non-uniformity enters only through
  variation in variant density per window.
- **Does not revive the relatedness case for `P_c`** (§13). This channel is an
  intercept effect whose standard remedy is to compute LD from unrelated
  individuals (which sets `N_eff = N−1` and makes the correction moot); the
  biases `P_c` was built for are slope effects. (M22) matters only when dropping
  relatives is not an option — family or founder cohorts with in-sample LD.

Exposed as `pldsc.effective_pair_df(A, covariates)` and
`local_ld_scores(..., pair_df=...)`; 9 unit tests in `tests/test_ld.py`.

## `realdata_genome_loco.py` — genome-wide LOCO run (the #2 engine, end to end)

Post-archive (2026-07-23). Scales the B2/B6 benchmarks from three thinned
chromosomes to a genuine leave-one-chromosome-out sweep, on the tested
`pldsc.genome` engine, with genetic-distance (cM) windows and the exact
`O(M N²)` spectral genome-wide score (METHOD §14 Eq. D2 — no `M × M` matrix, so
it scales to millions of SNPs). This is the shared infrastructure for
`docs/WHEN_STRUCTURE_MATTERS.md` (#6) and the per-axis study (#4).

Engine validation (against the brute-force benchmark, real chr22): the spectral
full score matches to **3e-13**, the cM windowed score matches the physical
benchmark exactly, and the LOCO shares reproduce **B2** (EUR −0.2%/−4.4%, FULL
17.3%/89.6% vs the published −0%/−4% and 17%/90%). 21 unit tests in
`tests/test_genome.py`.

Rotating-LOCO demonstration on the cached three chromosomes (target 22 ← 21+10
fodder, 21 ← 22+10, 10 ← 22+21), 1.0 cM windows, `P_c` at h²=0.5, SNP-weighted
genome-wide aggregate:

| cohort | M | struct% (1 cM window) | struct% (genome-wide) |
|---|---|---|---|
| EUR | 25 308 | −0.7% | −9.2% |
| AMR | 27 395 | 1.2% | −0.2% |
| AFR | 26 362 | 1.5% | −2.0% |
| FULL | 27 600 | **29.3%** | **90.0%** |

### Verdict: the machinery scales; the genome-wide headline needs all 22 autosomes

- The multi-ancestry genome-wide share is **90.0%**, matching B2/B6; the
  windowed cM share (**29%** at 1 cM) is higher than the 250 kb physical share
  (17%) because a 1 cM window is wider than 250 kb on average — the window unit
  matters, and cM is the recombination-aware choice.
- Single-ancestry shares are ~0% windowed and slightly **negative** genome-wide
  — the documented B2 LOCO over-whitening / q-renormalization inflation for
  low-structure cohorts, faithfully reproduced.
- **Three chromosomes is a demonstration, not the headline.** The genome-wide
  run needs all 22 autosomes: `python scripts/fetch_1000g.py --chrom 1 ... 22
  --maps all --panel --build-cache 1 ... 22` fetches the manifest (~15 GB
  phase-3 VCFs, S3 mirror, sha256-verified; the maps are fetched and converted,
  and the panel, by the same script — a fresh clone has none of them, whatever
  older notes here say). Gated on that download — a large resource commitment,
  so it is deliberately not run automatically.

## `raw_loading_control.py` — the raw ancestry loading as an S-LDSC control

Post-archive (2026-07-25), written for [docs/PROJECT_DIRECTIONS.md](../docs/PROJECT_DIRECTIONS.md)
§D1. Follows up `identifiability_aliasing.py`, `local_adaptation_channel.py` and
`sldsc_pc_annotation.py`.

The mechanism tested: environmental confounding along an axis enters `E[z_j^2]`
through the SNP's **own** loading `a_j = corr(x_j,u_1)^2` and is not propagated by
LD; an ancestry-differentiated genetic architecture enters through the **LD-smeared**
score `ell_j(a) = sum_{k in W_j} r_jk^2 a_k`. They are separable regressors — but
only after the self term is dropped, because `r_jj^2 = 1` puts a copy of `a_j`
inside `ell_j(a)`. S-LDSC's annotation LD scores include that self term.
Admixed cohort (fst=0.15, rho=0.9), 5 chromosomes x 400 variants, 1.0 cM windows,
PCG64 seed 20260725.

**Part 1 — collinearity and null calibration** (4 realizations x 60 phenotype
reps; ENV/DIR/HET arms as in `local_adaptation_channel.py`):

| quantity | value |
|---|---|
| `corr(a, ell(a))` without the self term | +0.10 to +0.14 |
| `corr(a, ell(a))` with the self term (S-LDSC convention) | **+0.82** |
| median `t` under a purely environmental axis shift — S-LDSC-convention statistic | **+7.6 to +13.4** |
| median `t`, same data — raw/smeared split | **−0.31 to −0.08** |
| median `t`, same data — naive interaction test | +0.65 → +1.34 (worsens with `N`) |

**Part 2 — the practical case** (3 realizations x 40 reps, `N=600`). `tau` on the
functional annotation's LD score under CONF (no true enrichment, environmental
axis shift) vs ENRICH (true 4x enrichment, no confounding):

| design | correlated: `tau` CONF (want 0) | correlated: `tau` ENRICH | control: ENRICH retained |
|---|---|---|---|
| A standard S-LDSC | **2.54e+01** | 2.77e+00 (1.00x) | 1.00x |
| B + smeared PC annotation | −2.61e+00 (−0.10x) | 1.15e−01 (0.04x) | 0.97x |
| C + **raw** loading | **8.5e−03 (0.00x)** | 3.23e−01 (0.12x) | **1.02x** |
| D + both | 5.4e−02 (0.00x) | 3.88e−01 (0.14x) | 1.01x |

### Verdict: the split fixes the null and the false enrichment, not the power

- **Standard S-LDSC on an ancestry-correlated annotation gives a `tau` ~9x larger
  under pure environmental confounding (25.4) than under a genuine 4x enrichment
  (2.77)** — the same failure `sldsc_pc_annotation.py` found at x3.5, worse at a
  stronger gradient.
- **The raw loading dominates the smeared PC annotation on both axes**: it removes
  the false enrichment completely (0.00x, where B over-corrects to −0.10x) and is
  essentially free on an ancestry-independent annotation (1.02x retained).
- **Neither fix rescues genuine ancestry-correlated enrichment** (0.12x / 0.04x) —
  the §14 identifiability limit, unchanged. Frame as a sensitivity analysis with a
  well-calibrated null, not as an unbiased estimator.
- **The anti-conservatism flagged in `local_adaptation_channel.py` is the self-term
  collinearity, not the channel.** Dropping the self term centres the null at zero,
  so that channel does not need an empirically calibrated threshold after all.
- **Honest negative:** the split does not improve *power* on the heteroscedastic
  channel (0.06–0.19 at a calibrated threshold, no better than the naive test).
  Whether it has power at `M ~ 1e6` (where `t` scales roughly as `sqrt(M)`) is
  untested, and is the open question.
- Caveats: `M ~ 2000`, `N = 600`, unweighted OLS S-LDSC, no jackknife SEs, one
  structure axis, simulated AR1 LD. Numbers are directional; the `rel-A` ratio is
  meaningless where the baseline is ~0 (the control CONF row).

## `relatedness_d2_killtest.py` — D2 gate: effective pair df vs naive on real panels

PROJECT_DIRECTIONS §4/§6 step 1. Compares the effective pair df
`tr(Ã)²/tr(Ã²)` (split-half cross-product estimate; a finite-SNP GRM inflates
`tr(Ã²)` by ~N²/M) against the naive `ν−1` on 1000G phase-3 chr21+chr22
(EUR/AFR/AMR/FULL), PC-adjusted (intercept + 10 GRM PCs), plus simulated
full-sib positive controls.

| panel (PC-adjusted N_eff/naive ratio) | ratio |
|---|---|
| EUR | 0.80 |
| AFR | 0.86 |
| AMR | 0.88 |
| FULL | **0.55** |

- The naive `ν−1` under-subtraction is real on **every** standard panel, but
  the window-accumulated excess (0.5–1.1 LD-score units at S=2000) sits 5–50×
  below the sib-panel regimes of METHOD §10.1 (5–24 units).
- Intercept-only GRMs conflate ancestry sharing with relatedness (FULL ratio
  0.033 → 0.55 after PC adjustment).
- Note: the script's "naive" for the PC rows is `n − n_pcs − 1`; the package
  default (`residual_df − 1`, design `[1, PCs]`) is one smaller — an O(1/N)
  difference, negligible at these N, but the recorded ratios inherit it.
- **Verdict:** intermediate — propagation to an actual LDSC intercept is the
  deciding measurement (next entry).

## `d2_intercept_propagation.py` — D2 gate: does the under-subtraction move the intercept?

Monte-Carlo LDSC regressions on 1000G chr22 (EUR and FULL, PC-residualized
scores) with known chi² slope, comparing the naive `ν−1` denominator against
the N_eff-corrected scores. (chr22 loads the default t10 cache here, not the
kill-test's t25.)

| chi² slope | intercept shift (naive vs corrected) | scale |
|---|---|---|
| 0.05 | ~0.005 | N=100k |
| 0.3 | **~0.03** | biobank |

- Shifts match the analytic `slope × mean(bias)` prediction.
- The "corrected scores recover 1.00" half is by construction (the simulation
  defines the corrected score as truth); the naive-vs-corrected delta is the
  evidence.
- **Verdict (per the script's own pre-stated rule, |shift| well under ~0.01
  kills / at-or-above keeps alive):** kills at typical slope (0.005), keeps
  the barometer caveat alive at biobank-scale slope (0.03 ≈ 3× a typical
  intercept SE, with FULL the standard multi-ancestry panel). The 2026-08-11
  "does not move materially / CLOSED" framing overstated the slope-0.3 arm;
  see PROJECT_DIRECTIONS §8 for the corrected two-regime verdict.

## `d1_annotation_loading_gate.py` — D1(a) gate: annotation × PC-loading correlations on real annotations

PROJECT_DIRECTIONS §6 step 2. Correlates the real baseline-LD v2.2 chr22
annotation set (96 annotations, 8,781/9,654 SNPs position-matched) against
FULL-panel PC loadings (chr21 GRM → chr22 loadings; LOCO-clean).
max |corr| = **0.12** (median 0.025), carried by the ancestry-informative
annotations (LLD_AFR, predicted allele age; MAF bins 0.06–0.07); mainstream
functional annotations ≤ 0.055; 10/2/0 annotations above 0.1/0.15/0.2.

- **Verdict:** D1 survives narrowed to ancestry-informative annotations in
  multi-ancestry S-LDSC; the deciding at-scale kill-test (b) is still pending.
  The 0.10–0.14 mechanism window from `raw_loading_control.py` is a different
  quantity (loading vs its own smeared score) — the bridge is an analogy, not
  a measurement; see D1_ANNOTATION_GATE.md "Caveats".
- Caveats: chr22 only, chr21-only GRM (~4k SNPs; correlations are lower
  bounds), 91% position match with the uncharacterized 9% unmatched.

## `gc_vs_stratification.py` — strategy probe: does a raw-loading regressor separate GC from stratification?

Strategy review (2026-09-24, §3.1 of that day's [docs/STRATEGY.md](../docs/STRATEGY.md), now in git history). The
sibling ppb rescales z by the LDSC intercept, and its docs say the intercept
cannot separate genomic-control (GC) deflation from stratification. Question:
does adding the raw loading, `χ² ~ 1 + ℓ + a`, fix that? Toy: admixed, N=1200,
M≈2000, 1 cM windows, h²=0.5, no PC adjustment, oracle in-sample loading,
λ_GC=1.2, stratification tuned to add 0.2 to mean χ² (both illustrative).
Pre-stated rule: PASS if the GC+STRAT three-term intercept is within 0.02 of
1/λ = 0.833 and the two-term intercept misses by more than 0.05.

| quantity | default (4×100) | diagnostic (12×500) |
|---|---|---|
| GC+STRAT three-term intercept − 1/λ | −0.044 (se 0.023) | −0.036 (se 0.007) |
| paired stratification shift, two-term intercept | +0.266 (0.070) | +0.515 (0.021) |
| paired stratification shift, three-term intercept | −0.002 (0.011) | −0.008 (0.003) |
| structure-free cohort, plain two-term intercept (`--homogeneous-check`) | — | 0.956 (0.013) |

- **Verdict: FAIL by the pre-stated rule**, at both precisions. The
  diagnostic rerun was run after the failure and does not replace the verdict.
- **The mechanism holds.** In paired comparisons, stratification moves the
  three-term intercept by < 0.01 against +0.27 to +0.52 for the two-term
  intercept.
- **The −4% miss is this toy's baseline LDSC bias.** Plain LDSC in a cohort
  with no structure gives 0.956. The AR1 LD here extends well past the
  window. The rule was badly posed: its reference should have been the
  structure-free intercept, at ≥ 3 MC SE.
- **Consequence.** The ppb use is not recommended on this evidence. To come
  back in, it needs a re-stated rule or a real-data check: GC-corrected
  against non-GC sumstats of one trait, with external 1000G loadings.

## `multiancestry_meta_sim.py` — Monte Carlo check of the meta-analysis LD score (MA2, MA6)

Multi-ancestry direction ([docs/MULTI_ANCESTRY.md](../docs/MULTI_ANCESTRY.md)).
Setup: two simulated ancestries sharing Balding–Nichols frequencies (fst 0.1)
with different LD lengths; GWAS N = 3000 + 1500, h² = 0.5, M = 2000; reference
panels are independent of the GWAS samples. LDSC is OLS, and
ĥ²/h² = slope·M/N/h².

- **Default run (400-person panels): FAIL**, pre-stated rules (i) and (ii).
  Even the single-ancestry arm returned 0.80. The cause is errors-in-variables
  from small panels on this toy's narrow LD-score spread (SD 0.32 around a
  mean of 1.9). `--baseline-check` shows 0.852 / 0.971 / 1.017 at panel sizes
  400 / 1500 / 6000, and 1.038 in-sample.
- **Post-failure rerun `--n-ref 6000`,** with rules written before it ran:
  PASS.
  - The correct meta score recovers h² within 5%: 0.962–1.047, MC SE
    0.02–0.03.
  - Slope ratios match the panel-predicted κ within 0.004:
    - E-only: 0.608 vs 0.610, 0.547 vs 0.548, 0.738 vs 0.742, 0.679 vs 0.681;
    - the ρ = 1 score when true ρ = 0.6: 0.890 vs 0.889, 0.905 vs 0.906.

## `multiancestry_1000g_meta.py` — what a EUR LD score costs a multi-ancestry meta (1000G chr22)

The first real-data step. Data: 1000G phase 3 chr22 from the S3 mirror (v5a),
SHAPEIT4 GRCh37 map, ±1 cM windows, superpopulation panels (n = 347–661).
From these the script computes:

- within- and cross-ancestry LD scores;
- the meta score MA2;
- a panel plug-in κ for a meta regressed on the EUR score; panel score noise
  prevents interpreting it as calibrated absolute ĥ²/h².

No GWAS is needed.

- **Kill rule (pre-stated): KEEP.** The rule cell is EUR 0.75 + one other
  superpopulation, ρ = 0.8, sample-size weights. As pre-stated, κ = 0.716
  AFR / 0.811 EAS / 0.821 SAS / 0.850 AMR.
- **Corrected computation, after a robustness check (Table D): still KEEP.**
  The correction scales regressors by per-SNP N_j, as LDSC does, and restricts
  regression SNPs to EUR MAF ≥ 0.05. κ = 0.750 / 0.841 / 0.868 / 0.907 (OLS)
  and 0.750 / 0.845 / 0.870 / 0.896 (LDSC-style weights). The as-stated
  computation overstated both the slope loss and the intercept inflation.
- **Robust to density:** the 1-in-3 cache (`--thin 3`) moves κ by ≤ 0.015.
- **LD mismatch dominates:** κ < 1 even at ρ = 1 (EUR 0.75 + AFR: 0.788).
- **Potentially weak precision:** corr(within, cross) is 0.80–0.99 across
  SNPs. The SAS and AMR designs remain full rank.
- **Caveats:** one chromosome; superpopulations as ancestry proxies; a single
  genetic map; the effect-scale assumption A1. See MULTI_ANCESTRY §7.

## `multiancestry_genome_kappa.py` — genome-wide κ (STRATEGY step 1)

This script runs the same computation on all 22 autosomes, using bigsnpr's
`1000G_phase3_common_norel`: 2,490 samples and 1.66M variants. Get it with
`bigsnpr::download_1000G` and put or symlink it in `.scratch_1000g/`; the
docstring records its sha256. The tested engine runs on segments that contain
every ±1 cM window in full. Peak memory stays under 1 GB, scores are cached
per chromosome, and the run takes 5 minutes.

- **G1 (step-1 gate): PASS.** Rule-cell AFR κ is 0.737 (OLS) / 0.726
  (weighted). EAS, SAS and AMR are 0.846 / 0.877 / 0.896 (OLS). Every cell
  is within 0.025 of chr22.
- **G2 (bridge to the thinned-VCF protocol): FAILED its tolerance.** On
  chr10/21/22 the two variant sets differ by up to 0.039, against a
  tolerance of 0.03. The genome-wide table is therefore specific to its
  variant set, and the headline stays chr22's until the thinned-VCF run.
- Descriptive results: the per-chromosome profile, sensitivity rows (MHC,
  HapMap3-only, IVW, η) and corr(D, X). See MULTI_ANCESTRY Table 6.

## `multiancestry_alpha_kappa.py` — does κ depend on effect model A1? (chr22)

The alternative to A1 shares per-allele effects across ancestries, with
variance ∝ [p̄(1 − p̄)]^α, where p̄ is the pooled 1000G frequency and
α ∈ {−1, −0.38}. The analyst still regresses on the ordinary EUR score. The
gated quantity is π = κ_meta/κ_EUR, which removes the single-ancestry α bias.
Rules R0 and R1 were committed in a65fff3 before the first run. Data and
filters are those of the genome-wide script, chr22 only; the run takes 10 s.

- **R0 (implementation): PASS.** The A1 scores equal the cached `kappa_gw`
  chr22 scores exactly.
- **R1: A1-CONDITIONAL.** Rule-cell AFR π, OLS / weighted:
  - A1: 0.732 / 0.732
  - α = −1: 0.693 / 0.700
  - α = −0.38: 0.699 / 0.709
  
  The largest difference is 0.039, against a tolerance of 0.03. All
  differences are negative: under these models the multi-ancestry penalty
  is larger.
- Descriptive results:
  - EAS moves most among the others: 0.817 → 0.765 / 0.784 (OLS) at
    α = −1 / −0.38.
  - Under either fit, SAS moves by ≤ 0.027 and AMR by ≤ 0.017.
  - The implied η (h²_X/h²_EUR) at α = −1 is AFR 1.06 and EAS 0.74; at
    α = −0.38 it is 1.01 and 0.86.
  - κ_EUR is 1.11 at α = −1 and 1.35 at α = −0.38. This mostly reflects the
    M convention (all reference variants with pooled MAF ≥ 0.01) and does
    not enter π.
- **Genome-wide (rule R2, committed in 7d2b178 before the run; 581 s).**
  - Precondition PASS: A1 reproduces Table 6, 0.737 / 0.726.
  - **R2: caveat closed.** α = −0.38 gives 0.716 / 0.711, differences
    −0.020 / −0.015.
  - α = −1 (descriptive) gives 0.707 / 0.703, differences −0.030 / −0.023.
  - Every ancestry shifts downward. EAS goes from 0.846 to 0.828 (OLS) at
    α = −0.38. The chr22 miss was chromosome-specific; A1 is conservative.

## `gbmi_asthma_casualty.py` — the GBMI asthma casualty (STRATEGY step 3)

The script estimates ρ from GBMI release 052021's asthma ancestry metas,
using LDSC cross-ancestry moments on Table 6's scores. It then regresses
the all-biobank meta on the EUR score and on the meta score. Data:
`.scratch_gbmi/asthma/`, six files totalling 4.1 GB, with their sha256
recorded in the script. It reuses the `multiancestry_genome_kappa.py` cache.
The original run took about 2 minutes (`python -I`); the current reader has
not been timed on the full files. It streams the reference rsIDs to a
temporary file and uses allelign to parse, QC and orient the selected GWAS
rows. The original protocol's GBMI flag filters, SE-implied N, rsID-only join
across builds, and direct-or-swapped allele rule remain in force.

- **ρ:** only EUR–EAS can be estimated, at 0.755 (SE 0.046). AFR, SAS and
  AMR are too small (h² z < 4), so those pairs are bracketed.
- **C1 (step-3 gate): not met robustly.** h² goes from 0.133 to 0.156,
  which is 1.9 EUR-fit SEs at the central bracket and 1.8–2.2 across the
  valid range (0.6–0.901). The earlier 1.6 endpoint used an indefinite
  matrix. The shift's paired SE is 0.0023 with EUR–EAS ρ refitted on each
  deletion. The November review reproduced these results with rebuilt scores.
- **C2:** the observed ratio 0.852 matches the predicted κ 0.850, but the
  check is nearly mechanical because the regressors correlate 0.9965.
- **Post hoc:** per-stratum h² values, each on a matched score, average
  0.154. That agrees with the meta-score estimate.

## `q_heterogeneity_sim.py` — Cochran's Q as a second GWAS summary

A two-ancestry meta-analysis reports Z = c_E z_E + c_F z_F. The contrast
D = c_F z_E − c_E z_F is the other half of the same rotation, and Cochran's
Q = D². Part 1 asks whether Z, Q and the weights recover the cross-ancestry
covariance g. Part 2 treats the datasets of one ancestry as replicate
measurements: their own Q estimates how much signal they share (τ/h²), and
dividing g by √(τ_E τ_F) corrects a cross-ancestry correlation for
differences between cohorts.

Data: bigsnpr 1000 Genomes genotypes, chromosomes 14–22, 234,000 SNPs with
MAF ≥ 0.05 in both groups, in 936 blocks of 250. LD is the panel correlation
within a block and zero between blocks, so scores are exact. h² = 0.3,
total N 46,475, inverse-variance weights, 200-group jackknife, seed
20261120; about 15 minutes, and about an hour since the three-intercept fits
were added on 2026-11-23. The rules were written into the driver before
the full run on 2026-11-20 but were not committed separately first. A second
full run reproduced every number.

- **R1 (bias): PASS.** The mean Z+Q estimate of g is within 2% of truth in
  all ten exact-score cells: EUR–EAS at 85% and 50% EUR with ρ = 1, 0.9 and
  0.74, sparse effects, and EUR–AFR.
- **R2 (calibration): PASS.** At ρ = 1 the one-sided 5% test of ρ < 1
  rejects in 4.5% (85% EUR) and 4.0% (50%) of 200 replicates. Mean jackknife
  SE over empirical SD is 0.96 and 1.01.
- **R3 (ceiling): PASS.** With exchangeable datasets the corrected medians
  are within 0.042 of truth and the uncorrected medians within 0.021 of
  their analytic expectation.
- **R4 (intercepts, added and run 2026-11-23): PASS.** With stratum
  intercepts 1.08 and 1.0 (85% EUR, ρ = 0.74, g = 0.222) the three-intercept
  fit averages 0.2216 (−0.2%; MCSE 0.0032, bound 0.0111). The one-constant
  fit averages 0.2098 (−5.5%) and both strata 0.2203 (−0.8%).
- **Three-intercept fit in every cell (2026-11-23 rerun).** Every value
  recorded on 2026-11-20 was reproduced. The three-intercept mean is within
  1.6% of truth in every exact-score cell; at ρ = 0.74 its SD of ĝ is 1.99
  times that of both strata at 85% EUR (one constant per equation: 1.74) and
  0.99 times at 50%.
- Descriptive results:
  - SD of ĝ at ρ = 0.74, both strata / Z+Q / Z² only: 0.021 / 0.037 / 0.141
    at 85% EUR and 0.017 / 0.017 / 0.073 at 50%.
  - Power to detect ρ = 0.74 at 85% EUR: 93% from both strata, 90% from Z+Q.
  - With identical effects mean Q is 1.05–1.09, and a test of mean Q above
    one rejects in 98–100% of replicates.
  - Reference scores from a disjoint half panel: ĝ 0.297 against 0.300 and
    0.214 against 0.222.
  - Shared per-allele effects of constant variance: ĝ is 0.267 from Z+Q and
    0.315 from both strata, against 0.293.
  - With a within-ancestry correlation of 0.8 and a true ancestry
    correlation of one, the uncorrected median is 0.89 and is declared below
    one in 72% of replicates at 50% EUR; the corrected median is 0.99 (6%).
  - At 85% EUR the corrected test rejects a true correlation of one in
    10–17% of replicates.
  - Two EUR datasets sharing a definition: corrected 0.944 against one.
    Proportional effects with heritabilities in ratio 1.4, 0.8, 0.6 and
    1.0: corrected 1.017. These two scale cells were added after the first
    full run.

## `gbmi_asthma_heterogeneity.py` — the same two questions on asthma (exploratory)

EUR and EAS releases of GBMI asthma on 937,544 SNPs, with the inputs,
filters and effective N of `gbmi_asthma_casualty.py`. No rule was stated in
advance. A first pass used sample-size weights and a score cache without its
provenance check; the driver then fixed the analysis and ran on scores
rebuilt the same day (92 s).

- **Covariance from Z and Q.** Both strata give g = 0.1250 (SE 0.0106). A
  rebuilt inverse-variance meta gives 0.0977 (0.0161) from Z and Q, which is
  0.027 lower (paired SE 0.012). A sample-size-weighted meta gives 0.1236
  (0.0230). Z² alone gives 0.049 (0.057).
- **Three-intercept refit (2026-11-23, 124 s).** The fit above had one
  intercept per equation, and under inverse-variance weights unequal stratum
  intercepts leak into g (`experiments/q_model.py`; on the chr22 example LD
  with intercepts 1.076 and 0.983 the leak is -9.4% of g in expectation).
  With the three stratum intercepts fitted, the inverse-variance meta gives
  0.1008 (0.0187), 0.024 below both strata (paired SE 0.015), with
  intercepts 1.061, 0.998 and 0.018; the refit moved g by +0.003 (paired SE
  0.007). The sample-size-weighted meta gives 0.1220 (0.0233). The leak
  explains little of the shortfall, which is now 19% at 1.6 SE; its cause is
  not established. Every value recorded on 2026-11-20 was reproduced.
- **Mean Q** is 1.084, against 1.049 expected with identical effects and
  1.102 from the two-strata estimates. At 2,229 pooled genome-wide
  significant SNPs it is 3.50 against a Gaussian expectation of 1.25–1.34.
- **Ceilings.** Dataset sizes solve exactly from the per-variant counts and
  direction strings. EUR, 14 datasets: τ/h² = 0.910 (0.042). EAS, 5 datasets
  with one dominant: 0.84 (0.20).
- **Correlation.** 0.738 (0.043) uncorrected, 0.744 (0.044) with the EUR
  ceiling and 0.793 (0.070) with both. Differences among European datasets
  do not explain the shortfall from one.
