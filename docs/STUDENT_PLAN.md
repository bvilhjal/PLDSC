# PLDSC as a student project — the milestone ladder

Started 2026-09-25, updated 2026-12-19. Each milestone has a deliverable
that can be assessed even if the result is negative. The full project fits
an **MSc thesis (14–17 weeks / 30 ECTS)**. A **10-week PhD rotation** can
stop at M2.

## The ladder

Table 1. Milestones, deliverables and decision rules.

| M | weeks | task | deliverable | gate | if the gate fails |
|---|---|---|---|---|---|
| **M0** | 1 | Follow `CONTRIBUTING.md`, run the tests and read STRATEGY and report Chapters 1–6 and Appendix B. Run `python experiments/multiancestry_meta_sim.py` with and without `--n-ref 6000`, then `python examples/reproduce_chr22_tables.py`. | A one-page reproduction note and a figure from the bundle (`pldsc.plotting.kappa_heatmap`). | The simulations reproduce Tables 2 and B.1, including the default run's calibration failure. The bundle reproduces Tables B.3–B.5 and the chr22 columns of Table 3 to printed precision. | Investigate any discrepancy with the supervisor before proceeding. |
| **M1** | 2–4 | **Genome-wide κ** (STRATEGY step 1). Compare the bigsnpr results (Table B.6) with thinned VCFs. Recorded caches cover chr10, 21 and 22. `scripts/fetch_1000g.py --build-cache` accepts other fetched autosomes. Speed up its pure-Python parser, report progress and support resuming. | A κ table, a per-chromosome profile (`kappa_profile`) and a sensitivity section using the existing η and α analyses (report §5, Table 4). | At 75% EUR and ρ = 0.8 the AFR κ stays ≤ 0.90. | Narrow the claim to the panels that support it. |
| **M2** | 3–4 | **Prior-art sweep** (step 2): generalize `workflows/scripts/pldsc-prior-art-sweep.js` from the four archived claims to MA2/MA6/MA8/κ; position against PMID 42465239, Momin 2023, cov-LDSC; verify STRATEGY §5's snippet-level citations | a prior-art section (report Section B.8) with per-claim occupied / partial / unoccupied verdicts | are MA2/κ unoccupied? | if occupied: the paper becomes the measurement + the casualty, which is M3 anyway |
| **M3** | 4–8 | **The casualty** (step 3, upgraded): estimate available ρ values from GBMI's ancestry-stratified sumstats (first verify per-trait availability), then compare h² on the EUR and meta scores with valid brackets for unavailable pairs | the before/after forest plot (`forest_plot`) over GBMI traits + the panel plug-in κ | h² moves by more than 2 SE | publish as a practice note with the κ table — explicitly STRATEGY §7's fallback |
| **M4** | 9–11 | **Build a command** for panel plug-in κ using the existing Python function `pldsc.single_reference_bias`. Document the finite-panel limitation and consider SMARTpred integration (step 6). | A new `pldsc kappa` command with tests and documentation. | Does a sibling package adopt it? | The tool stands alone. |
| **M5** | 11–15 | **Choose one:** Part 2's S-LDSC false-enrichment kill-test (rule already written in report Section D.21; `raw_loading_control.py` is compute-heavy, budget it), *or* r_g for two meta-analyses (step 4), *or* the local-adaptation power question at real M | a second, independent result | as pre-written | a negative result with a pre-stated rule is a **pass** in this repo's culture |
| **M6** | 15–17 | Write-up: the note (fold the two-regime intercept numbers of report Section E.2 in as Part 3) or a thesis chapter | draft | — | — |

**Sizing.** MSc thesis: M0–M4 plus one M5 option — a complete arc
(theory done, measurement, external validation on open data, a shipped
tool). Rotation / summer: M0–M2 (reproduce, genome-wide κ, novelty
verdict — ends with a figure, a table, and a written assessment).
Undergraduate final-year: weaker fit — the theory load in report
Sections B.1–B.5 is real (fixed-effect meta weights, Cauchy–Schwarz bounds,
errors-in-variables) and needs a supervisor walk-through of MA2/MA6.

**An MSc pass** requires a reproduced genome-wide κ table, a prior-art
verdict, one figure set and the proposed M4 command.
**What a distinction looks like:** the GBMI casualty moving a published
h² by > 2 SE with an estimated ρ, adopted by a sibling package.

## Do-not-do list (protect yourself from this repo's own history)

1. **No new estimators or constructions** — STRATEGY §6 stops them; four
   prior sweeps closed every construction claim this project made. This
   includes the local-ancestry LD score.
2. **Do not revive `P_c`** as a contribution, and do not re-open the
   within-family/sib angle (`within_family_killtest.py` closed it).
3. **Do not re-litigate the archived theory note** (report
   Appendices C and E). It is a record.
4. **Distinguish the historical estimator verdicts from current research**
   when reading the experiment record (report Appendix D).

Read Sections E.4 and D.23 for examples of decisions based on rules
specified before a run.

## If you want a side question, the best-scoped unclaimed ones

- **The local-adaptation power question at real M.**
  `local_adaptation_channel.py` fails its pre-stated power rule: single-phenotype
  power is 0.077 for a moderate gradient at N = 600, κ = 1, and 0.199 at the
  strongest setting; whether it has power at M ~ 10⁶
  "is untested, and is the open question". Compute-bound, no new theory.
- **Per-PC inflation in published summary statistics.** Adapt
  `detect_pc_inflation.py` to LD Hub or GWAS Catalog data
  ([question 2 in the retired survey](https://github.com/bvilhjal/PLDSC/blob/90b9eed/docs/REAL_DATA_SURVEY.md#L44-L48)).
  Check null calibration first (Section D.7). Genuine effects aligned
  with ancestry can also produce peaks.
- **An audit of shipped LD references for the noise-floor denominator.**
  STRATEGY §5 records two concrete targets: Pan-UKB's LD code using raw n
  in its r² correction, and the 602 trios inside the NYGC 3,202-sample
  1000G set. Small, sharp, and lands on tools thousands of people use.
