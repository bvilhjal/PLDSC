#!/usr/bin/env python3
"""Which LD score matches a GWAS? A methods seminar built from the PLDSC report.

    python report/talk/build_deck.py --pdf --previews

Every number on a slide is read from the report's evidence: ``report/reproduction.txt``
(the simulation and genome-wide runs), ``report/asthma_score_shape.json`` and
``report/asthma_heterogeneity.json`` (GBMI asthma), and the distributed chromosome 22
bundle ``examples/mini/chr22_ldscores.npz`` (the worked example, computed here).
Six slides place the report's own figures (``report/figures/*.pdf``, one panel
each, unchanged); three figures are drawn here at the size they are shown, from the
same evidence (Figure 3 among them, because its panel b alone has no row labels).

Colour carries one meaning throughout, as in the report: jade is the matched score
and the analyses that keep its information, burnt orange the European reference and
the analyses that lose it, violet the other ancestry group, slate the panels and the
comparators, and blue the Cochran's Q part of the talk.

The notes give the running time and the evidence for each comparison.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from deckkit import Deck, MARKS  # noqa: E402

REPO = HERE.parents[1]
REPORT = REPO / "report"
FIGS = REPORT / "figures"

STEM = "PLDSC_talk"
BLUE, ORANGE, JADE, VIOLET, SLATE = MARKS          # Q, EUR reference, matched score, other group, panels
HB, HO, HJ, HV, HS = ("#" + c for c in MARKS)
PALE = "#9AA9B3"                                    # the small (400-person) panels, as in report Figure 3
CITES = ("Bulik-Sullivan et al. 2015; Brown et al. 2016; Shi et al. 2021; Luo et al. 2021; "
         "Zhou et al. 2022")


def load(path):
    return json.loads(Path(path).read_text())


def pct(x, digits=0):
    return f"{100 * x:.{digits}f}%"


# ------------------------------------------------------------------ evidence
def table2_runs():
    """Mean h2-hat/h2 (MC se) and the EUR-only/matched ratio against its plug-in kappa, per panel size."""
    text = (REPORT / "reproduction.txt").read_text()
    out = {}
    for n_ref in ("400", "6,000"):
        block = text.split(f"Simulated GWAS with {n_ref} reference individuals per group", 1)[1]
        rows = []
        for line in block.splitlines():
            m = re.match(r"\s+([\d.]+)\s+([\d.]+)\s+(sample_size|ivw)\s+\|\s+([\d.]+) \(([\d.]+)\)\s+\|"
                         r"\s+[\d.]+ \([\d.]+\)\s+([\d.]+)\s+([\d.]+)", line)
            if m:
                rows.append(dict(share=float(m[1]), rho=float(m[2]), weights=m[3], meta=float(m[4]),
                                 se=float(m[5]), ratio=float(m[6]), kappa=float(m[7])))
            if len(rows) == 5:
                break
        out[n_ref] = rows
    return out


def genome_kappa():
    """Table GW3: the rule cell (75% EUR + X, rho = 0.8), OLS kappa and its 200-block jackknife SE."""
    text = (REPORT / "reproduction.txt").read_text()
    return {m[1]: (float(m[2]), float(m[3]))
            for m in re.finditer(r"(AFR|EAS|SAS|AMR): OLS ([\d.]+) \(SE ([\d.]+)\)", text)}


def worked_example():
    """Two chromosome 22 SNPs, 75% EUR and 25% AFR, sample-size weights, rho = 0.8 (report Equation S3)."""
    with np.load(REPO / "examples/mini/chr22_ldscores.npz") as data:
        names = list(data["ancestries"])
        e, a = names.index("EUR"), names.index("AFR")
        scores = data["scores"]
        avail = data["available"] & (data["maf"] >= float(data["maf_gwas"]))
        panel_n = dict(zip(names, (int(v) for v in data["panel_n"])))
        n_snps = int(scores.shape[-1])
    fe, fa, rho = 0.75, 0.25, 0.8
    snps = []
    for j in (718, 1952):
        assert avail[e, j] and avail[a, j]
        ee, aa, ea = scores[e, e, j], scores[a, a, j], scores[e, a, j]
        L = fe * fe * ee + fa * fa * aa + 2 * fe * fa * rho * ea
        snps.append(dict(eur=ee, afr=aa, cross=ea, L=L))
    return snps, panel_n, n_snps


# ------------------------------------------------------------------ figures drawn at slide size
def fig_example(d, w, h, snps):
    """The worked example: each SNP's three LD scores and the matched score, as bars from zero."""
    fig, axes = d.new_figure(w, h, 1, 2, sharex=True)
    labels = ["EUR LD score", "AFR LD score", "Shared EUR–AFR", "Matched score L"]
    colours = [HO, HV, HS, HJ]
    for ax, name, snp in zip(axes, ("SNP A", "SNP B"), snps):
        vals = [snp["eur"], snp["afr"], snp["cross"], snp["L"]]
        y = np.arange(4)[::-1]
        ax.barh(y, vals, color=colours, height=0.64)
        for yy, v, c in zip(y, vals, colours):
            ax.text(v + 0.35, yy, f"{v:.1f}", va="center", fontsize=16, color=c, fontweight="bold")
        ax.set_yticks(y, labels if ax is axes[0] else [""] * 4)
        ax.tick_params(axis="y", length=0)
        ax.set_title(f"{name}: L = {snp['L'] / snp['eur']:.2f} × EUR score", loc="left", fontsize=17,
                     fontweight="bold", color=HJ)
        ax.set_xlim(0, 22)
        ax.set_xticks([0, 5, 10, 15, 20])
        ax.grid(False)
        ax.spines["left"].set_visible(False)
        ax.set_xlabel("LD score at this SNP")
    return d.save_figure(fig, "worked_example.png")


def fig_known_truth(d, w, h, runs):
    """Report Table 2 as a picture: matched fits recover h2 with large panels; the ratio follows kappa."""
    fig, (a, b) = d.new_figure(w, h, 1, 2, gridspec_kw={"width_ratios": [1.35, 1.0]})
    arms = ["E only", "2 E : 1 F, ρ 1", "2 E : 1 F, ρ 0.6", "2 E : 1 F, ρ 1, IVW", "2 E : 1 F, ρ 0.6, IVW"]
    y = np.arange(5)[::-1]
    for n_ref, colour, marker, dy in (("400", PALE, "s", 0.14), ("6,000", HS, "o", -0.14)):
        rows = runs[n_ref]
        m = np.array([r["meta"] for r in rows])
        se = np.array([r["se"] for r in rows])
        a.errorbar(m, y + dy, xerr=1.96 * se, fmt=marker, color=colour, ms=9, lw=2.2, capsize=0)
        k = np.array([r["kappa"] for r in rows])
        ratio = np.array([r["ratio"] for r in rows])
        b.plot(k[1:], ratio[1:], marker, color=colour, ms=10)
    a.axvline(1.0, color="#6E6E73", lw=1.5, ls=(0, (4, 3)), zorder=0)
    a.text(1.005, 4.62, "truth", color="#6E6E73", fontsize=14, va="center")
    m400, m6k = runs["400"][0], runs["6,000"][0]
    a.text(m400["meta"] + 1.96 * m400["se"] + 0.01, 4.14, "400 people", color="#6B7A86", fontsize=15,
           va="center", fontweight="bold")
    a.text(m6k["meta"] + 1.96 * m6k["se"] + 0.01, 3.86, "6,000", color=HS, fontsize=15, va="center",
           fontweight="bold")
    a.set_yticks(y, arms)
    a.tick_params(axis="y", length=0)
    a.set_xlim(0.72, 1.20)
    a.set_ylim(-0.5, 4.9)
    a.set_xlabel("Matched fit: estimated ÷ true h²")
    a.grid(False)
    a.spines["left"].set_visible(False)
    grid = np.array([0.5, 0.78])
    b.plot(grid, grid, color="#6E6E73", lw=1.5, ls=(0, (4, 3)), zorder=0)
    b.text(0.715, 0.755, "equal", color="#6E6E73", fontsize=14, ha="right")
    b.set(xlim=(0.5, 0.78), ylim=(0.5, 0.78), xticks=[0.5, 0.6, 0.7], yticks=[0.5, 0.6, 0.7])
    b.set_xlabel("Plug-in κ from the panels")
    b.set_ylabel("EUR-only ÷ matched slope")
    b.grid(False)
    return d.save_figure(fig, "known_truth.png")


def wilson(hits, total, z=1.9599639845):
    p, div = hits / total, 1 + z * z / total
    centre, half = (p + z * z / (2 * total)) / div, z * np.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / div
    return 100 * (centre - half), 100 * (centre + half)


def fig_power(d, w, h):
    """Report Figure 3 at slide size: the residual test's false positives and power by mixture and panel."""
    data = load(REPORT / "score_shape_simulation.json")
    n = data["replicates"]
    fig, axes = d.new_figure(w, h, 1, 2, sharey=True, gridspec_kw={"width_ratios": [1.0, 1.9]})
    styles = [(None, "Population LD", "#1E3641", "D", 0.24), (6000, "6,000 people", HS, "o", 0.0),
              (400, "400 people", PALE, "s", -0.24)]
    for ax, model, head, target, lim in zip(axes, ("EUR", "matched"),
                                            ("GWAS follows EUR LD", "GWAS follows the matched score"),
                                            (5, 80), ((0, 10), (0, 104))):
        ax.axvline(target, color="#6E6E73", lw=1.5, ls=(0, (4, 3)), zorder=0)
        for panel_n, label, colour, marker, dy in styles:
            cells = sorted((r for r in data["cells"] if r["panel_n"] == panel_n and r["generating_model"] == model),
                           key=lambda r: r["other_share"])
            hits = np.array([r["rejected_zero"] for r in cells])
            pr = 100 * hits / n
            lo, hi = wilson(hits, n)
            y = np.array([2, 1, 0]) + dy
            ax.errorbar(pr, y, xerr=[pr - lo, hi - pr], fmt="none", color=colour, lw=1.6, capsize=3)
            ax.scatter(pr, y, marker=marker, s=[65, 65, 6 if model == "matched" else 65],
                       linewidths=0, color=colour, zorder=3)
            if model == "matched":
                ax.text(77, dy, f"{pr[-1]:.1f}% ({lo[-1]:.1f}–{hi[-1]:.1f})", ha="right",
                        color="#465662", fontsize=14, va="center")
                ax.text(hi[0] + 2.5, 2 + dy, label, color=colour if colour != PALE else "#6B7A86", fontsize=15,
                        va="center", fontweight="bold")
        ax.set_title(head, loc="left", fontsize=16)
        ax.set_xlim(*lim)
        ax.grid(False)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks([2, 1, 0], ["90 : 10", "75 : 25", "50 : 50"])
    axes[0].set_ylim(-0.55, 2.55)
    axes[0].set_xticks([0, 5, 10])
    axes[0].set_xlabel("False positives (%)")
    axes[0].text(5.3, -0.45, "5%", color="#6E6E73", fontsize=14)
    axes[1].set_xticks([0, 20, 40, 60, 80, 100])
    axes[1].set_xlabel("Power (%)")
    axes[1].text(81, -0.45, "80% target", color="#6E6E73", fontsize=14)
    return d.save_figure(fig, "power.png")


# ------------------------------------------------------------------ the deck
def build(outdir, look):
    d = Deck(STEM, outdir, look=look,
             title="Which LD score matches a GWAS? PLDSC in detail",
             label="PLDSC",
             presenters="Bjarni J. Vilhjálmsson",
             affiliation="National Centre for Register-based Research, Aarhus University")

    runs = table2_runs()
    kappa = genome_kappa()
    snps, panel_n, n_bundle = worked_example()
    shape = load(REPORT / "asthma_score_shape.json")
    het = load(REPORT / "asthma_heterogeneity.json")
    h2_eur, h2_meta = shape["summary"]["eur_h2"]["estimate"], shape["summary"]["matched_h2"]["estimate"]
    gain = shape["summary"]["gain_percent"]
    ivw3 = het["meta_inverse_variance"]["Z_and_Q_three_intercepts"]
    g_strata = ivw3["g"]["estimate"] - ivw3["g_minus_strata"]["estimate"]
    short = -ivw3["g_minus_strata"]["estimate"] / g_strata
    short_z = -ivw3["g_minus_strata"]["estimate"] / ivw3["g_minus_strata"]["se"]
    corr = het["correlation"]
    eur_within = het["within"]["EUR"]
    lo_k, hi_k = min(v[0] for v in kappa.values()), max(v[0] for v in kappa.values())

    d.cover("Which LD score matches a GWAS?",
            subtitle="Multi-ancestry meta-analysis, the LD reference and SNP heritability",
            notes="Say the question once, plainly: LD score regression needs an LD reference, and a "
                  "multi-ancestry meta-analysis has no single population to take it from. This talk asks how "
                  "much that choice moves SNP heritability, and whether the data can tell us which choice is "
                  "right. 0.30")

    # ------------------------------------------------------------------ why
    d.section("Why")
    s = d.content("Stopped on day three, then a better question", beat="story",
                  sub="Archived 19 July; the meta-analysis question came on 24 September",
                  source="git log of bvilhjal/PLDSC from 17 July 2026; report Chapter 7",
                  key_points=["The timeline is the commit record.",
                              "The first comparison gave no advantage over PC adjustment."],
                  notes="PLDSC began on 17 July as covariate-adjusted LD scores, matching the LD "
                        "score to the mixed-model association test. On 19 July we archived it, because a "
                        "within-family kill test, run with the variances known, showed no advantage over PC-adjusted local scores. A strategy "
                        "review on 24 September asked what the code was good for, and the answer was "
                        "multi-ancestry meta-analysis. Genome-wide kappa and the GBMI asthma reanalysis came on "
                        "8 October, Cochran's Q on 20 November. Dry line, said without a smile: the project was "
                        "archived on 19 July at an honest endpoint; this talk is about what happened after the "
                        "endpoint. 1.30")
    top, bot = d.body_box(sub=True)
    y = d.timeline(s, d.mx, top + 0.1, d.cw, [
        ("17 Jul", "Covariate-adjusted LD scores"),
        ("19 Jul", "Archived: no gain over PCs"),
        ("24 Sep", "{b|Which reference for a meta-analysis?}"),
        ("8 Oct", "Genome-wide κ; GBMI asthma"),
        ("20 Nov", "What Cochran's Q adds"),
    ], highlight=2, size=18)
    d.text(s, d.mx, max(y + 0.35, bot - 1.2), d.cw, 0.9,
           "Archived on 19 July, at an honest endpoint.\n"
           "This talk is about what happened after the endpoint.", size=20, color=d.look["gray"], align="c")

    s = d.content("Meta-analyses mix ancestries; LD scores do not", beat="background",
                  link="So what was the better question? It starts from a choice every consortium makes.",
                  sub="Who showed what, and the LD each method assumes",
                  source=CITES + "; Xue & Zhao 2025 (report references)",
                  key_points=["LDSC: one population's LD.", "GBMI fitted a multi-ancestry meta with EUR scores.",
                              "Xue & Zhao: pooled LD scores bias LDSC in simulation."],
                  notes="LDSC in 2015 reads heritability from one population's LD scores. Popcorn in 2016 and "
                        "S-LDXR in 2021 estimate the cross-ancestry correlation, but they need a GWAS per "
                        "ancestry. cov-LDSC handles an admixed cohort with in-sample LD. Meanwhile the big "
                        "consortia meta-analyse across ancestries: GBMI reported asthma heritability from its "
                        "multi-ancestry meta-analysis using UK Biobank European LD scores. Xue and Zhao showed "
                        "in 2025, in simulation, that pooled LD scores bias LDSC. Credit where due: the "
                        "phenomenon is in print. Our increment is the score that matches a given "
                        "meta-analysis, and how large the change is on real panels and a real trait. 3.00")
    top, bot = d.body_box(sub=True)
    d.timeline(s, d.mx, top, d.cw, [
        ("2015", "**LDSC:** h² from one population's LD scores"),
        ("2016", "**Popcorn:** cross-ancestry ρ from a GWAS per ancestry"),
        ("2021", "**S-LDXR, cov-LDSC:** per-allele ρ; admixed cohorts"),
        ("2022", "**GBMI:** a multi-ancestry asthma meta, with EUR LD scores"),
        ("2025", "**Xue & Zhao:** pooled LD scores bias LDSC"),
    ], highlight=(3, 4), h=bot - top, size=17)

    s = d.content("LDSC reads h² from the slope on LD score", beat="background",
                  link="Because every one of these methods starts from the same regression, here it is.",
                  source="Bulik-Sullivan et al., Nat Genet 2015; report Chapter 1, Equation 1",
                  band="So the slope is h² only if ℓ is the LD of the people in the GWAS.",
                  key_points=["SNPs that tag more neighbours carry more signal.",
                              "The intercept absorbs what does not scale with LD."],
                  notes="The expected chi-square at SNP j is an intercept plus N times the LD score over M, times "
                        "heritability. The LD score counts how much the SNP tags its neighbours: the sum of "
                        "squared correlations. A SNP that tags more causal variants shows more association, and "
                        "the slope of that relationship is SNP heritability. The LD score has to be the tagging "
                        "in the GWAS sample. With one population we take it from a panel of that population. "
                        "With a meta-analysis across ancestries, whose LD is it? 4.15")
    top, bot = d.body_box(band=True)
    d.equation(s, d.mx, top + 0.15, d.cw, 1.3,
               r"E[z_j^2\mid \ell_j]\simeq a+\frac{N_j\,\ell_j}{M}\,h^2,\qquad \ell_j=\sum_{k} r_{jk}^2", size=30)
    d.symbols(s, d.mx + 1.0, top + 1.95, d.cw - 2.0, [
        (r"z_j,\ N_j", "association statistic of SNP j, and its sample size"),
        (r"\ell_j", "LD score: how much SNP j tags its neighbours k"),
        (r"a,\ M", "intercept; number of SNPs summed into the scores"),
    ], size=18, sym_w=1.5)

    s = d.content("Which LD score matches a meta-analysis?", beat="question",
                  link="But a meta-analysis has no single population, so the regression needs a choice.",
                  sub="Our rule, stated before looking: 75% EUR should move the slope by 10% or more",
                  source=CITES + " (report references)",
                  key_points=["Credit first: each green cell is what the method was built for.",
                              "Our row is the question."],
                  notes="Read across each row. LDSC with one European panel works from the pooled file, but it "
                        "assumes that panel's LD. cov-LDSC matches LD to one admixed cohort, from in-sample "
                        "genotypes. Popcorn and S-LDXR estimate the cross-ancestry correlation, but need a GWAS "
                        "per ancestry. We wanted a score for the pooled GWAS. We set a threshold of a "
                        "10% change in slope against a European reference at 75% European ancestry. 5.30")
    top, bot = d.body_box(sub=True)
    d.gap_matrix(s, d.mx, top + 0.1, d.cw,
                 ["Uses only the pooled meta-analysis", "LD matched to its ancestry mix", "Estimates cross-ancestry ρ"], [
                     ("LDSC, one EUR panel", [("yes", "one file"), ("no", "one panel's LD"), "no"], ORANGE),
                     ("cov-LDSC", [("no", "in-sample genotypes"), ("part", "one admixed cohort"), "no"], SLATE),
                     ("Popcorn, S-LDXR", [("no", "a GWAS per ancestry"), (None, "each GWAS its own"), "yes"], SLATE),
                     ("This talk", [(None, "?"), (None, "?"), (None, "?")], JADE),
                 ], highlight=3, label_w=3.0, row_h=0.82, head_h=0.85, size=19)

    # ------------------------------------------------------------------ method
    d.section("The matched score", color="jade")
    s = d.content("Weight each group's LD as the meta weights z", beat="method",
                  link="So we build the score the meta-analysis actually has, from what it already reports.",
                  sub="The method at a glance",
                  addresses="One European panel assumes the meta-analysis has European LD",
                  source="Report Chapters 2 and 3; pldsc.meta_weights, pldsc.meta_ld_scores, "
                         "pldsc.single_reference_bias",
                  key_points=["Composition per SNP: who contributes, with what weight.",
                              "The panels give within- and cross-group tagging.",
                              "Two comparisons with EUR: a slope ratio and a test."],
                  notes="Left to right. The meta-analysis tells us each group's effective sample size at each SNP "
                        "and how it weighted them: sample size or inverse variance. Reference panels give the "
                        "LD score within each group and the cross-group score, the tagging two groups share. "
                        "The matched score weights those exactly as the meta-analysis weighted the z scores. "
                        "Then two comparisons with the European score: kappa, how much the slope changes, and "
                        "theta-perp, whether the data can tell the two apart. 7.00")
    top, bot = d.body_box(sub=True)
    d.overview(s, d.mx, top + 0.1, d.cw, bot - top - 0.2, [
        ("Composition", "each group's N per SNP and its meta weight", "violet", "users"),
        ("Panels", "within- and cross-group LD scores", "slate", "database"),
        ("Matched score", "tagging weighted as the meta weights z", "jade", "layers"),
        ("Against EUR", "κ, the slope ratio, and a test on the residual", "orange", "scale"),
    ], size=20)

    ratio = [snp["L"] / snp["eur"] for snp in snps]
    s = d.content("Same EUR score, different matched score", beat="method", evidence="real data",
                  link="Which means two SNPs that look alike to the European panel can differ for the meta-analysis.",
                  sub="Two chromosome 22 SNPs; 75% EUR and 25% AFR, sample-size weights, ρ = 0.8",
                  source=f"examples/mini/chr22_ldscores.npz: 1000 Genomes phase 3, chr22, ±1 cM, {n_bundle:,} SNPs; "
                         "computed here with report Equation S3",
                  key_points=[f"A: both groups tag the same neighbours; L is {ratio[0]:.2f} of the EUR score.",
                              f"B: few AFR neighbours; L is {ratio[1]:.2f} of it."],
                  notes=f"Two real SNPs from the chromosome 22 bundle, both with a European LD score near 18.5. "
                        f"SNP A tags as much in the African panel and shares most of that tagging, so the "
                        f"matched score is {snps[0]['L']:.1f}: 0.5625 times {snps[0]['eur']:.1f} plus 0.0625 "
                        f"times {snps[0]['afr']:.1f} plus 0.3 times {snps[0]['cross']:.1f}. SNP B tags few "
                        f"neighbours in the African panel, so its matched score drops to {snps[1]['L']:.1f}. "
                        "Because the ratio varies from SNP to SNP, regressing on the European score changes the "
                        "slope, not just the intercept. 8.30")
    top, bot = d.body_box(sub=True)
    fh = bot - top - 0.05
    d.fig_wide(s, fig_example(d, d.cw, fh, snps), fig_h=fh, y=top,
               alt="Bars of EUR, AFR, shared and matched LD scores for two chromosome 22 SNPs")

    s = d.content("Two groups: own tagging plus shared tagging", beat="method",
                  link="So here is the arithmetic we just did, written once.",
                  addresses="Averaging the two LD scores misses the shared term and gives the wrong weights",
                  source="Report Chapter 2, Equation 3, and Supplementary Method S2, Equation S3 (two groups, "
                         "sample-size weights, equal heritabilities)",
                  band="In words: each group tags through its own LD and through what it shares.",
                  key_points=["f is each group's share of the sample.", "ρ enters only the shared term."],
                  notes="With sample-size weights and equal heritabilities the matched score is the first group's "
                        "share squared times its LD score, plus the second group's share squared times its own, "
                        "plus twice the product of shares times rho times the cross score. Simply averaging the "
                        "two LD scores gets both the weights and the shared term wrong. The general form, "
                        "Equation 3 in the report, has any number of groups, inverse-variance weights that change "
                        "from SNP to SNP and relative heritabilities. 10.00")
    top, bot = d.body_box(band=True)
    d.equation(s, d.mx, top + 0.15, d.cw, 1.2,
               r"L_j=f_a^2\,\ell_j^{aa}+f_b^2\,\ell_j^{bb}+2f_af_b\,\rho_{ab}\,\ell_j^{ab},"
               r"\qquad \ell_j^{ab}=\sum_k r^a_{jk}r^b_{jk}", size=30)
    d.symbols(s, d.mx + 1.0, top + 1.85, d.cw - 2.0, [
        (r"f_a", "group a's share of the sample at SNP j"),
        (r"\ell_j^{ab}", "tagging shared by groups a and b, with signs"),
        (r"\rho_{ab}", "correlation of standardized effects between a and b"),
    ], size=18, sym_w=1.5)

    s = d.content("A wrong reference rescales the slope by κ", beat="method",
                  link="Because the ratio varies across SNPs, a European reference does not just add noise; it changes the scale.",
                  source="Report Chapter 3, Equation 4, and Supplementary Method S3",
                  band="In words: κ is the slope of the matched score on the EUR score.",
                  key_points=["Below 1: the EUR fit understates h².", "The intercept absorbs the mean difference."],
                  notes="Write x_L for the matched predictor and x_R for the one we used, both scaled by sample "
                        "size. If the truth is one plus s times x_L, the fitted slope on x_R is s times kappa, "
                        "where kappa is the weighted covariance of the two over the variance of x_R. So kappa is "
                        "just the regression slope of the matched score on the European score. A kappa of 0.75 "
                        "means the European-reference heritability is 0.75 of the matched one. 11.15")
    top, bot = d.body_box(band=True)
    d.equation(s, d.mx, top + 0.15, d.cw, 1.3,
               r"\kappa=\frac{\mathrm{Cov}_w(x_R,x_L)}{\mathrm{Var}_w(x_R)},\qquad b_R=s\,\kappa", size=30)
    d.symbols(s, d.mx + 1.0, top + 2.0, d.cw - 2.0, [
        (r"x_L,\ x_R", "matched and EUR predictors: each score times N / mean N"),
        (r"s", "N̄ h² / M, the slope on the right predictor"),
        (r"w", "the regression weights"),
    ], size=18, sym_w=1.5)

    s = d.content("Only the residual u can tell the scores apart", beat="method",
                  link="But a change of scale is not evidence. Which score fits the data better is a separate question.",
                  addresses="A good LDSC fit cannot show that its reference was right",
                  source="Report Chapter 10, Equation 7",
                  band="In words: zero if the GWAS follows EUR LD; s if it follows L.",
                  key_points=["u: what is left of L after rescaling the EUR score.",
                              "Its coefficient is the test."],
                  notes="Residualize the matched predictor on an intercept and the European predictor. What is "
                        "left, u, is where the two scores disagree. Regress z-squared on u: if the GWAS follows "
                        "European LD the coefficient is zero; if it follows the matched score it is s. This "
                        "is the only part of the data that can referee the choice, and the next section shows "
                        "how little of it there is. 12.30")
    top, bot = d.body_box(band=True)
    d.equation(s, d.mx, top + 0.15, d.cw, 1.3,
               r"u=x_L-\bar x_{L,w}-\kappa\,(x_R-\bar x_{R,w}),\qquad "
               r"\theta_\perp=\frac{\mathrm{Cov}_w(u,z^2)}{\mathrm{Var}_w(u)}", size=28)
    d.symbols(s, d.mx + 1.0, top + 2.0, d.cw - 2.0, [
        (r"u", "the matched score's variation beyond the rescaled EUR score"),
        (r"\theta_\perp", "does association follow u?"),
    ], size=18, sym_w=1.5)

    s = d.content("Five reference panels, one meta-analysed trait", beat="data",
                  link="So what do we measure this on? Real reference panels and a real consortium release.",
                  source="1000 Genomes phase 3; bigsnpr 1000G set; GBMI May 2021 release (Zhou et al. 2022); "
                         "report Chapters 4–6",
                  key_points=["Panels of about 500 people each.", "Asthma: about 80% EUR, 14% EAS."],
                  notes=f"Three inputs. The 1000 Genomes superpopulation panels, five groups of 347 to 661 people, "
                        f"give the chromosome 22 mini fixture: {n_bundle:,} SNPs. Figure 1 uses the 7,837 of those "
                        "that are common in EUR. The bigsnpr set of 2,490 people gives 1.19 million "
                        "EUR-common SNPs on the 22 autosomes. And GBMI asthma: the all-biobank meta-analysis plus "
                        "five ancestry releases, joined on 953,596 SNPs, about 80% European and 14% East Asian "
                        "by effective sample size. 13.30")
    top, bot = d.body_box()
    groups = ", ".join(f"{k} {v}" for k, v in panel_n.items())
    ins = [(f"**1000 Genomes**\n{groups}", "users"),
           ("**bigsnpr 1000G**\n2,490 people, 22 autosomes", "database"),
           ("**GBMI asthma**\nall-biobank meta + 5 ancestry files", "heart-pulse")]
    uses = [(f"**{n_bundle:,} chr22 SNPs**\nmini fixture", "jade-tint"),
            ("**1,190,723 SNPs**\nκ on 22 autosomes", "jade-tint"),
            (f"**{shape['n_snps']:,} SNPs** for h² and prediction\n{het['n_snps']:,} SNPs for Q", "jade-tint")]
    bh, gap_y = 1.2, 0.42
    y0 = top + (bot - top - 3 * bh - 2 * gap_y) / 2
    lw, rw = 5.0, 5.4
    for i, ((txt, icon), (utxt, tone)) in enumerate(zip(ins, uses)):
        yy = y0 + i * (bh + gap_y)
        d.box(s, d.mx, yy, lw, bh, txt, tone="slate-tint", size=18, small_rest=True, icon=icon, align="l")
        d.arrow(s, d.mx + lw + 0.1, yy + bh / 2, d.mx + d.cw - rw - 0.1, yy + bh / 2, color=SLATE, width=2.5)
        d.box(s, d.mx + d.cw - rw, yy, rw, bh, utxt, tone=tone, size=18, small_rest=True)

    # ------------------------------------------------------------------ known truth
    d.section("Known truth", color="sand")
    r6 = runs["6,000"]
    agree = max(abs(r["ratio"] - r["kappa"]) for rows_ in runs.values() for r in rows_)
    s = d.content("Big panels recover h²; the EUR slope is κ times it", beat="result", evidence="simulation",
                  link="So does the slope recover a heritability we know? First, where we set the truth.",
                  sub="2,000 SNPs, 3,000 E and up to 1,500 F, h² = 0.5, 3 panels × 100 draws per arm",
                  source="report/reproduction.txt (experiments/multiancestry_meta_sim.py, seed 20260925); "
                         "report Table 2; bars are ±1.96 Monte Carlo SE",
                  key_points=["6,000-person panels: within 5% of truth.",
                              "400-person panels: 0.80–0.87 of truth, even E only.",
                              "The EUR-only slope ratio sits on the plug-in κ."],
                  notes="Left: the matched fit, estimated over true heritability, for five arms. With 6,000 "
                        "people per reference panel every arm recovers the truth within its 5% tolerance; with "
                        "400 people, about the size of a 1000 Genomes superpopulation, every arm is attenuated, "
                        "even the single-population control. That failed our first rule, and we reran with "
                        f"large panels. Right: the European-only slope divided by the matched slope, against "
                        f"the plug-in kappa from the panels. They agree to within {agree:.3f} at either panel size; "
                        f"at 6,000, for example, {r6[1]['ratio']:.3f} against {r6[1]['kappa']:.3f}. 15.00")
    top, bot = d.body_box(sub=True)
    fh = bot - top - 0.05
    d.fig_wide(s, fig_known_truth(d, d.cw, fh, runs), fig_h=fh, y=top,
               alt="Matched h2 recovery by arm and panel size; slope ratio against plug-in kappa")

    # ------------------------------------------------------------------ real panels
    d.section("Real panels", color="teal")
    s = d.content("At 25% AFR, the EUR score gives 0.75 of h²", beat="result", evidence="real data",
                  link="So on real 1000 Genomes LD, how far apart are the two scores?",
                  sub="Each point a chromosome 22 SNP; the fitted slope is κ",
                  source="Report Figure 1a; examples/mini/chr22_ldscores.npz; ρ = 0.8, sample-size weights",
                  key_points=["Points sit below the equal line.", "Slope 0.750: a quarter of h² goes missing."],
                  notes="Each point is one of 7,837 chromosome 22 SNPs. Horizontal: the European score, vertical: "
                        "the matched score for 75% European and 25% African participants, both scaled by sample "
                        "size. The rust line, slope 0.750, is kappa: a European-reference fit reports three "
                        "quarters of the matched heritability. Our pre-stated rule asked for a change of 10%; "
                        "this is 25%. 16.30")
    top, bot = d.body_box(sub=True)
    d.report_figure(s, FIGS / "reference_composition.pdf", d.mx, top, d.cw, bot - top - 0.05,
                    crop=(0, 0, 0.475, 0), label_pt=6, alt="Matched against EUR LD score for 7,837 chr22 SNPs")

    s = d.content("Yet only 2% of the matched score is new", beat="result", evidence="real data",
                  link="But a slope of 0.75 says nothing about whether the data can tell the scores apart.",
                  sub="Variation in the matched score left after rescaling the EUR score, by mix",
                  source="Report Figure 1b; examples/mini/chr22_ldscores.npz; 100 × (1 − squared correlation of the two predictors)",
                  key_points=["25% AFR: 1.98% new.", "Only 50% AFR reaches 8.5%."],
                  notes="This is the room the residual test has to work in. At 25% African participants, 1.98% "
                        "of the matched score's variation is not a rescaled European score; at 50%, 8.5%. For "
                        "East Asian, South Asian and admixed American mixes it is smaller still. A large change "
                        "of scale and a high correlation are compatible, because correlation ignores scale. "
                        "18.00")
    top, bot = d.body_box(sub=True)
    d.report_figure(s, FIGS / "reference_composition.pdf", d.mx, top, d.cw, bot - top - 0.05,
                    crop=(0.528, 0, 0, 0), label_pt=6, alt="Residual score variation for twelve compositions")

    rows = [(f"75% EUR + 25% {g}", kappa[g][0], kappa[g][0] - 1.96 * kappa[g][1], kappa[g][0] + 1.96 * kappa[g][1],
             VIOLET) for g in ("AFR", "EAS", "SAS", "AMR")]
    s = d.content(f"Genome-wide, the EUR score gives {lo_k:.2f}–{hi_k:.2f} of h²", beat="result",
                  evidence="real data",
                  link="So does chromosome 22 speak for the genome? We repeated it on all 22 autosomes.",
                  sub="κ for 75% EUR plus one other group, 1,190,723 SNPs, ρ = 0.8",
                  source="report/reproduction.txt Table GW3; report Table 3; 95% intervals from a 200-block "
                         "jackknife, given the panel",
                  key_points=["AFR loses most, AMR least.", "Frequency-dependent effects lower κ slightly (backup)."],
                  notes="The same rule cell on 1.19 million SNPs from the bigsnpr panel. A European reference "
                        f"gives {kappa['AFR'][0]:.3f} of the matched heritability with 25% African participants, "
                        f"{kappa['AMR'][0]:.3f} with 25% admixed American. The intervals describe variation "
                        "along the genome, given the panel; they do not include panel noise. The bridge between "
                        "the chromosome 22 and genome-wide protocols missed its tolerance (0.039 against 0.03), "
                        "so each describes its own variant set. 19.30")
    top, bot = d.body_box(sub=True)
    d.forest(s, d.mx, top + 0.75, d.cw, rows, ref=1.0, ref_label="EUR only: κ = 1", xlim=(0.65, 1.02),
             ticks=[0.7, 0.8, 0.9, 1.0], fmt="{:.3f}", label_w=3.3, value_w=2.9, row_h=0.72, size=19,
             axis_label="κ: EUR-reference h² ÷ matched h²")

    # ------------------------------------------------------------------ asthma
    d.section("GBMI asthma", color="teal")
    s = d.content(f"Asthma h²: {h2_eur:.3f} with EUR, {h2_meta:.3f} matched", beat="result", evidence="real data",
                  link="Which means a real trait should move by about this much. Asthma, from GBMI.",
                  sub="953,596 SNPs; every cross-ancestry correlation 0.8; balanced observed scale",
                  source="report/asthma_score_shape.json (gbmi_asthma_casualty.py); report Figure 2a; "
                         "95% chromosome-jackknife intervals",
                  key_points=["Same SNPs, weights, blocks and N; only the predictor changes.",
                              "Ratio 0.86, as κ predicts."],
                  notes="Only the predictor changes: same 953,596 SNPs, weights, blocks and effective N. The "
                        f"European-reference estimate is {h2_eur:.3f}, the matched one {h2_meta:.3f}. Under the "
                        "bracket of assumptions for the pairs with weak marginal signals, the matched estimate runs from "
                        "0.154 to 0.159 (backup). We cannot attribute the difference from GBMI's LDSC estimate "
                        "0.0867 (Zhou et al. 2022, Table S9; DOI 10.1016/j.xgen.2022.100192) to ancestry: "
                        "we cannot verify the LD subset or effective-N convention. 21.00")
    top, bot = d.body_box(sub=True)
    d.report_figure(s, FIGS / "asthma_prediction.pdf", d.mx, top, d.cw, bot - top - 0.05,
                    crop=(0, 0, 0.585, 0), label_pt=6, alt="Asthma heritability from EUR and matched scores")

    s = d.content("The held-out comparison was inconclusive", beat="result", evidence="real data",
                  link="But a different estimate is not a better one. Does the matched score predict better?",
                  sub=f"Fit on 21 chromosomes, predict z² on the 22nd: pooled gain {gain['estimate']:.4f}%",
                  source="report/asthma_score_shape.json; report Figure 2b, Section 6.1; t21 95% intervals; "
                         "dashed: fitted mean vs best affine EUR prediction",
                  key_points=["13 of 22 chromosomes favour the matched score.",
                              "The interval includes zero and the 0.0082% benchmark."],
                  notes="Each chromosome held out in turn. The matched score predicted better on 13 of 22. "
                        "Nine preferred the European score, with equal conviction. Pooled, the gain was "
                        "0.0007%, with an interval from minus 0.020 to plus 0.022%. The dashed segment marks the advantage over "
                        "the best affine European prediction under the fitted mean. The interval includes that "
                        "0.0082% benchmark and zero. 22.30")
    top, bot = d.body_box(sub=True)
    d.report_figure(s, FIGS / "asthma_prediction.pdf", d.mx, top, d.cw, bot - top - 0.05,
                    crop=(0.42, 0, 0, 0), label_pt=6, alt="Prediction error change per held-out chromosome")

    d.section("Known truth", color="sand")
    s = d.content("Power rose from 12% to 99% as the mix changed", beat="result", evidence="simulation",
                  link="So how unbalanced is too unbalanced? We simulated a GWAS where we know which score is right.",
                  sub="Two-sided test of zero residual slope, fixed total sample size, 1,000 replicates per cell",
                  source="report/score_shape_simulation.json (score_shape_sim.py, seed 20261119); report Figure 3, "
                         "redrawn at slide size; 95% Wilson intervals",
                  key_points=["90:10, 12%; 75:25, 58%; 50:50, 99%.", "Panel size barely matters here."],
                  notes="16,384 two-SNP blocks with known LD in two groups. When the GWAS follows the matched "
                        "score, the residual test finds it 12% of the time at 90:10, 58% at 75:25 and 99% at "
                        "50:50. False positives stay near 5% in every cell (report Figure 3a). Only the balanced "
                        "mixture reaches 80% power, and the reference panel size barely matters here. Asthma is "
                        "about 80% European. 24.00")
    top, bot = d.body_box(sub=True)
    fh = bot - top - 0.05
    d.fig_wide(s, fig_power(d, d.cw, fh), fig_h=fh, y=top,
               alt="False positives and power of the residual test by mixture and panel size")

    # ------------------------------------------------------------------ Q
    d.section("Cochran's Q", color="blue")
    s = d.content("Z and Q carry the covariance with opposite signs", beat="method",
                  link="Because the pooled statistic cannot tell shared from ancestry-specific signal, we looked at "
                       "what else a meta-analysis releases.",
                  addresses="A pooled meta-analysis alone cannot separate shared from ancestry-specific signal",
                  source="Report Chapter 11, Equations 8 and 9; Supplementary Method S6",
                  band="In words: Q is the disagreement Z discards; together they recover C.",
                  key_points=["Every fixed-effect meta-analysis reports Q.", "The three-intercept fit follows IVW weights."],
                  notes="Two strata E and F, weights c_E and c_F. Z is the pooled statistic; Q is Cochran's "
                        "heterogeneity, the square of the weighted difference. The cross moment C, which carries "
                        "the genetic covariance g, enters E[Z²] with a plus sign and E[Q] with a minus sign. Fit "
                        "both equations and the covariance separates from the two heritabilities. Under "
                        "inverse-variance weights the stratum intercepts must follow the weights too, hence three "
                        "intercepts. Q is not free: with unequal weights its signed partner is discarded. For one "
                        "SNP, or independent SNPs with common LD, Proposition 3 gives 1.40 times the strata SD "
                        "of g at a weight share of 0.85. When LD differs, the ratio is larger for our diagonally "
                        "weighted fits (backup). 26.00")
    top, bot = d.body_box(band=True)
    d.equation(s, d.mx, top + 0.15, d.cw, 1.3,
               r"E[Z^2]=c_E^2A+c_F^2B+2c_Ec_F\,C,\qquad E[Q]=c_F^2A+c_E^2B-2c_Ec_F\,C", size=28)
    d.symbols(s, d.mx + 1.0, top + 1.95, d.cw - 2.0, [
        (r"Z,\ Q", "pooled statistic; Cochran's heterogeneity"),
        (r"A,\ B", "each stratum's expected z²"),
        (r"C", "their cross moment, which carries the genetic covariance g"),
    ], size=18, sym_w=1.5)

    s = d.content("Z + Q under IVW falls short in asthma", beat="result", evidence="simulation, real data",
                  link="So does a pooled release with Q recover what the strata know?",
                  sub=f"Equal intercepts, exact LD: within 2%. Asthma IVW: {pct(short)} below both strata "
                      f"({short_z:.1f} SE)",
                  source="report/q_heterogeneity_simulation.json and asthma_heterogeneity.json; report Figure 4a; "
                         "bars: SD (simulation), SE (asthma)",
                  key_points=["One intercept per equation gives a 3.6-fold SE reduction against Z alone.",
                              "Three intercepts fix the leak; the shortfall stays."],
                  notes="In the first two rows Z and Q recover the simulated covariance "
                        "with one or three intercepts, while Z alone, in rust, scatters widely. The third row has "
                        "unequal stratum intercepts: one intercept per equation is 5.5% low, three intercepts "
                        "0.2%. Asthma: under sample-size weights Z and Q match both strata. Under the "
                        f"inverse-variance weights consortia use, they fall {pct(short)} short, {short_z:.1f} SE, "
                        "even with three intercepts. We do not know why. We checked the obvious suspect, the "
                        "intercept leak, and it moved g by 0.003. 27.45")
    top, bot = d.body_box(sub=True)
    d.report_figure(s, FIGS / "heterogeneity.pdf", d.mx, top, d.cw, bot - top - 0.05,
                    crop=(0, 0, 0.42, 0), label_pt=6, alt="Genetic covariance relative to truth by input")

    s = d.content("The EUR adjustment barely moves the ratio", beat="result", evidence="simulation, real data",
                  link="How much could differences among the European cohorts affect the asthma correlation?",
                  sub=f"IVW shares equal effective-size shares: pairwise correlation "
                      f"{eur_within['ceiling']['estimate']:.2f}; ρ {corr['naive']['estimate']:.3f} to "
                      f"{corr['corrected_EUR_ceiling']['estimate']:.3f}",
                  source="Figure 4b and Table 10. Ticks mark each simulation target. Adjusting both denominators gives a normalized covariance.",
                  key_points=["Assumes IVW shares equal effective-size shares.",
                              "0.91 is a pairwise genetic correlation among EUR datasets.",
                              "Adjusting both sides gives a normalized covariance, not a shared-effect correlation."],
                  notes=f"The 14 European asthma datasets have a pairwise genetic correlation of "
                        f"{eur_within['ceiling']['estimate']:.2f} (SE {eur_within['ceiling']['se']:.2f}), assuming "
                        "each dataset's IVW weight share equals its effective-size share. The released counts "
                        "cannot verify this at each SNP. Under that assumption, replacing the EUR heritability "
                        f"by τ_E moves the ratio from {corr['naive']['estimate']:.3f} to "
                        f"{corr['corrected_EUR_ceiling']['estimate']:.3f}. Replacing both sides gives a normalized "
                        f"covariance of {corr['corrected_both_ceilings']['estimate']:.3f} "
                        f"(SE {corr['corrected_both_ceilings']['se']:.3f}), not a correlation of latent shared "
                        "effects. One of the five East Asian datasets dominates. A difference common to all "
                        "cohorts of one ancestry survives the normalization. 29.15")
    top, bot = d.body_box(sub=True)
    d.report_figure(s, FIGS / "heterogeneity.pdf", d.mx, top, d.cw, bot - top - 0.05,
                    crop=(0.578, 0, 0, 0), label_pt=6, alt="Marginal ratio and normalized covariance with separate targets")

    # ------------------------------------------------------------------ so what
    d.section("So what")
    s = d.content("Four limits, each from our own evidence", beat="limits",
                  link="But a list of results is not the talk. Here is where it stops.",
                  band="κ sets the scale of h²; it does not say which score is right.", band_tone="red",
                  source="Report Chapters 3, 10 and 11 and Section 6.1; numbers from the slides before",
                  key_points=["Each limit has its evidence.", "Independent cohort test designed, not run."],
                  notes="Four limits, each from our own data. In our simulation, 400-person panels attenuated absolute "
                        "heritability to 0.80 to 0.87 of truth in every arm. The asthma interval includes zero "
                        "and the fitted benchmark of 0.0082%. The Z and Q fit under IVW weights is "
                        "19% short on asthma, and we have not found why. And this is one trait, with no "
                        "independent cohort; the report designs that test with All of Us, but it has not been "
                        "run. 30.30")
    top, bot = d.body_box(band=True)
    d.bullets(s, d.mx + 0.5, top + 0.1, d.cw - 0.5, bot - top - 0.3, anchor="m", items=[
        "400-person panels: h² 0.80–0.87 of truth (simulation)",
        "The asthma prediction interval includes zero",
        f"Asthma Z + Q under IVW: {pct(short)} short, cause unknown",
        "One trait; no independent cohort yet",
    ], size=24)

    s = d.content("Report the LD reference with every h²", beat="meaning",
                  link="Which means the reference is an assumption, and an assumption belongs next to the estimate.",
                  source="Report summary and Chapter 11 recommendations; asthma values from "
                         "report/asthma_score_shape.json and asthma_heterogeneity.json",
                  key_points=["State the reference and the mix.", "Use Q when the strata are not released."],
                  notes="Two recommendations. First, the LD reference for a mixed-ancestry meta-analysis is an "
                        "assumption that sets the scale of the reported heritability: report it with the "
                        "estimate, and the composition with it. Second, a pooled release with Q and the weights "
                        "retains about half the cross-ancestry information at 85:15 near the Gaussian null. "
                        "For two strata with known IVW shares, check identification before fitting three intercepts. 31.30")
    top, bot = d.body_box()
    pw, gap, ph = (d.cw - 0.5) / 2, 0.5, 2.7
    for k, (head, tone, icon, body) in enumerate((
            ("State the reference", "jade", "file-text",
             f"Asthma h²: {h2_eur:.3f} with EUR LD,\n{h2_meta:.3f} with the matched score"),
            ("Release Q with Z", "blue", "git-merge",
             "Give weights and Q between strata.\nCheck the fit has full rank."))):
        x0 = d.mx + k * (pw + gap)
        py = top + (bot - top - ph) / 2
        y1 = d.panel(s, x0, py, pw, ph, title=head, tone=tone, icon=icon, size=22)
        d.text(s, x0 + 0.3, y1, pw - 0.6, py + ph - y1 - 0.15, body, size=22, name="Panel text", align="c",
               anchor="m")

    s = d.content("Match the score to the mix, and say which", beat="takehome",
                  link="So, back to the matrix we started from, with our row filled in.",
                  band="The LD reference sets the scale of h²; match it, and report it.",
                  source=CITES + "; this talk",
                  key_points=["Our row, from our evidence."],
                  notes="The matrix from the question slide, with our row now filled from the results. The "
                        "matched score needs the pooled file plus each group's N and an assumed rho; it matches "
                        "any mix; with Q it estimates the cross-ancestry covariance, but falls 19% short on "
                        "asthma under IVW weights. Say the band line and stop. 32.30")
    top, bot = d.body_box(band=True)
    d.gap_matrix(s, d.mx, top + 0.05, d.cw,
                 ["Uses only the pooled meta-analysis", "LD matched to its ancestry mix", "Estimates cross-ancestry ρ"], [
                     ("LDSC, one EUR panel", [("yes", "one file"), ("no", "one panel's LD"), "no"], ORANGE),
                     ("cov-LDSC", [("no", "in-sample genotypes"), ("part", "one admixed cohort"), "no"], SLATE),
                     ("Popcorn, S-LDXR", [("no", "a GWAS per ancestry"), (None, "each GWAS its own"), "yes"], SLATE),
                     ("Matched score", [("part", "plus each group's N and ρ"), ("yes", "Equation 3, any mix"),
                                        ("part", f"with Q; {pct(short)} short on asthma")], JADE),
                 ], highlight=3, label_w=3.0, row_h=0.78, head_h=0.85, size=19)

    d.closing("Thank you", lines=["Code and report: github.com/bvilhjal/PLDSC · report/pldsc-report.pdf",
                                  "Builds on allelign; LD panels from 1000 Genomes; asthma from GBMI"],
              notes="Thanks to the 1000 Genomes and GBMI participants and investigators who made these analyses possible.")

    # ------------------------------------------------------------------ backup
    d.section("Backup")
    s = d.content("Backup: frequency-dependent effects lower κ",
                  sub="Meta-analysis κ ÷ EUR-only κ under each model, 75% EUR and 25% AFR; OLS / weighted",
                  source="Report Table 4 (experiments/multiancestry_alpha_kappa.py); Schoech et al., "
                         "Nat Commun 2019 for α = −0.38",
                  notes="For 'does the effect model matter': per-allele effect variance proportional to "
                        "[p(1−p)]^α lowers the ratio slightly, so the constant-variance model if anything "
                        "understates the mismatch. Relative heritability matters about as much: η_AFR of 0.8 or "
                        "1.25 gives 0.716 or 0.761 genome-wide.")
    top, bot = d.body_box(sub=True)
    d.table(s, d.mx + 1.0, top + 0.3, d.cw - 2.0, [
        ["Effect model", "Chr22", "All autosomes"],
        ["Constant standardized-effect variance", "0.732 / 0.732", "0.737 / 0.726"],
        ["Per-allele variance, α = −1", "0.693 / 0.700", "0.707 / 0.703"],
        ["Per-allele variance, α = −0.38", "0.699 / 0.709", "0.716 / 0.711"],
    ], col_w=[5.3, 2.25, 2.28], size=18, row_h=0.62, align={1: "r", 2: "r"})

    s = d.content("Backup: the asthma ρ bracket",
                  sub="Other pairs' ρ varied to the largest value that keeps every matrix valid",
                  evidence="real data",
                  source="report/reproduction.txt (gbmi_asthma_casualty.py); report Table 5; shift in units of the "
                         "EUR fit's SE, fixed before analysis",
                  notes="For 'how sensitive is the asthma number': EUR–EAS was estimated at 0.755 (SE 0.046); the "
                        "other pairs share one value, varied from 0.6 to 0.901. The two-SE threshold, fixed "
                        "before the analysis, was crossed only at the low end. The paired SE of the difference, "
                        "0.0023, is much smaller, but using it would change the question after the answer.")
    top, bot = d.body_box(sub=True)
    d.table(s, d.mx + 1.0, top + 0.3, d.cw - 2.0, [
        ["Reference", "Other pairs' ρ", "h² (SE)", "Shift / EUR SE"],
        ["1000G EUR", "—", "0.1329 (0.0122)", "—"],
        ["Matched IVW", "0.600", "0.1593 (0.0145)", "2.2"],
        ["Matched IVW", "0.800", "0.1559 (0.0142)", "1.9"],
        ["Matched IVW", "0.901", "0.1543 (0.0141)", "1.8"],
    ], col_w=[2.8, 2.3, 2.6, 2.13], size=18, row_h=0.62, align={1: "r", 2: "r", 3: "r"})

    s = d.content("Backup: what Q discards",
                  sub="Proposition 3: one SNP, or independent SNPs with common LD",
                  source="Report Supplementary Method S6, Propositions 1 and 3",
                  notes="For 'is Q lossless': at balanced weights Z² − Q is exactly twice the cross-product the "
                        "strata use. With unequal weights the signed moment E[ZD] carries information on g and "
                        "the release keeps only its square. For one SNP, or independent SNPs with common LD and "
                        "known moments, the near-null information from Z and Q is (1 − k²) of the strata's. "
                        "At 85:15, k = 0.7, so that SD of g is 1.40 times the strata SD. When LD differs, the "
                        "ratio is larger for our diagonally weighted fits. Lowering it requires generalized least "
                        "squares with the full LD covariance. The simulation, with differing LD and both "
                        "heritabilities estimated, gave 1.7.")
    top, bot = d.body_box()
    d.equation(s, d.mx, top + 0.2, d.cw, 1.2,
               r"Z^2-Q=2z_Ez_F\ \ \text{if}\ c_E=c_F,\qquad "
               r"\frac{\mathcal I_{Z,Q}(g)}{\mathcal I_{\rm strata}(g)}=1-k^2,\quad k=c_E^2-c_F^2", size=26)
    d.symbols(s, d.mx + 1.5, top + 2.0, d.cw - 3.0, [
        (r"k", "weight imbalance; 0.7 at 85:15"),
        (r"\mathcal I(g)", "information on g per SNP near the null, heritabilities known"),
    ], size=18, sym_w=1.4)

    s = d.content("Within one ancestry under sample-size weights",
                  source="Report Chapter 11, Equation 10, and Supplementary Method S7",
                  notes="These equations are the sample-size-weight case: squared normalized Z weights equal the "
                        "effective-size fractions. With equal sizes and identical effects, squared weights of "
                        "0.7 and 0.3 give an apparent pairwise correlation of 0.9165 instead of one. The asthma "
                        "adjustment that replaces both heritabilities by τ is a normalized covariance. It equals "
                        "a shared-effect correlation only when cohort deviations are uncorrelated with each "
                        "other and with the shared effects (Method S7).")
    top, bot = d.body_box()
    d.equation(s, d.mx, top + 0.2, d.cw, 1.3,
               r"E[Z_a^2]\simeq 1+x_a\left[\tau_a+(h_a^2-\tau_a)S_a\right],\qquad "
               r"E[Q_a]\simeq K-1+x_a(h_a^2-\tau_a)(1-S_a)", size=23)
    d.symbols(s, d.mx + 1.5, top + 2.1, d.cw - 3.0, [
        (r"\tau_a", "genetic covariance shared by any two datasets"),
        (r"S_a", "sum of squared fractions per SNP, median 0.145 in EUR"),
    ], size=18, sym_w=1.4)

    s = d.content("Backup: the original idea, and why we archived it",
                  sub="Matching the LD score to the mixed-model test; simulated downstream slopes",
                  evidence="simulation",
                  source="Report Chapter 7, Equation 5 and Table 6; report Sections D.1, D.10 and E.1; "
                         "git log (archived 19 July 2026)",
                  notes="For 'what was PLDSC first': the LD score measured after the association test's own "
                        "adjustment, P_c. The identity holds, but in the PC sweep two PCs already recovered the homogeneous "
                        "slope (1.00 against the oracle's 1.02). A separate family study, with the variances known, gave no "
                        "advantage. So we stopped on 19 July.")
    top, bot = d.body_box(sub=True)
    d.equation(s, d.mx, top + 0.35, d.cw, 1.0,
               r"E[z_j^2\mid X,V_c]=1+\sum_k\tau_k^2\,\frac{(x_j^\top P_c\,x_k)^2}{q_j}", size=26)
    d.table(s, d.mx + 1.5, top + 1.95, d.cw - 3.0, [
        ["Local LD score, Fst = 0.15", "Slope ÷ baseline"],
        ["Ordinary LD", "0.69"],
        ["Two PCs", "1.00"],
        ["Oracle Pc", "1.02"],
    ], col_w=[5.0, 3.83], size=18, row_h=0.58, align={1: "r"})

    s = d.content("Backup: reproduce every number",
                  source="report/README.md and report Chapter 12; report/reproduction.txt holds outputs and input digests",
                  allow_text=True,
                  notes="Exempt from the picture rule: this slide is a list of commands. Every figure in this deck "
                        "is a report figure or is drawn by report/talk/build_deck.py from the same evidence files.")
    top, bot = d.body_box()
    d.bullets(s, d.mx, top + 0.1, d.cw, bot - top - 0.2, [
        "`pldsc h2` and `pldsc rg`, or `ldsc_h2_sumstats` / `ldsc_rg_sumstats`",
        "`python report/reference_figure.py` → `report/figures/*.pdf`",
        "`python experiments/gbmi_asthma_casualty.py --shape-out /tmp/asthma_score_shape.json`",
        "`python report/talk/build_deck.py --pdf --previews` → this deck",
    ], size=18)
    return d


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--outdir", default=None, help="default: the folder this file lives in")
    ap.add_argument("--look", default="talk", choices=["talk", "au"])
    ap.add_argument("--pdf", action="store_true")
    ap.add_argument("--previews", action="store_true")
    ap.add_argument("--draft", action="store_true", help="save despite layout problems")
    a = ap.parse_args(argv)
    d = build(a.outdir or HERE, a.look)
    res = d.save(pdf=a.pdf, strict=not a.draft)
    print(f"{res['pptx']}  {res['slides']} slides  changed={res['pptx_changed']}")
    if "notes" in res:
        print(res["notes"])
    if "pdf" in res:
        print(res["pdf"])
    if a.previews:
        pages = d.render_pages(res.get("pdf"))
        print(f"{len(pages)} preview pages in {pages[0].parent}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
