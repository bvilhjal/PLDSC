"""Draw the report figures from the distributed chr22 scores and aggregate results.

Run from the repository root with the ``plot`` extra installed:

    python report/reference_figure.py

The figures are drawn at their printed size: 183 mm wide, lettering of 5-7 pt in one
sans-serif face, 8 pt bold panel letters and strokes of 0.25-1 pt.  ``figures/<name>.pdf``
is the vector master that the LaTeX build includes unscaled; ``figures/<name>.png``
(300 dpi) serves the Markdown edition, and ``figures/<name>_source_data.csv`` holds every
plotted number.  On the same plotting stack, unchanged inputs rewrite identical files.

Colour carries one meaning in every figure: teal is the matched score and the analyses
that keep its information (Z and Q, the normalized covariance), rust is the European
reference and the analyses that lose information (Z alone, the uncorrected correlation),
ink is the standard they are compared with (both strata, population LD, the truth), and
shades of slate are panel sizes.
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from pldsc import meta_ld_scores, meta_weights, single_reference_bias  # noqa: E402


HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
INK, TEAL, RUST, GREY, GRID = "#1E3641", "#006B5F", "#C0582B", "#596C77", "#DCE4E6"
SLATE, PALE = "#5B7083", "#9AA9B3"
GROUPS = ("AFR", "EAS", "SAS", "AMR")
WIDTH = 183 / 25.4                 # printed width in inches (two journal columns)
LABEL, SMALL, LETTER = 7.0, 6.0, 8.0
T21 = 2.0796138447                 # two-sided 95% t quantile with 21 df


def _sans():
    for family in ("Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"):
        try:
            font_manager.findfont(font_manager.FontProperties(family=family), fallback_to_default=False)
            return family
        except ValueError:
            continue
    return "DejaVu Sans"


SANS = _sans()
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": [SANS],
    "mathtext.fontset": "custom", "mathtext.rm": SANS, "mathtext.it": f"{SANS}:italic",
    "mathtext.bf": f"{SANS}:bold", "mathtext.sf": SANS,
    "font.size": LABEL, "axes.labelsize": LABEL, "axes.titlesize": LABEL,
    "xtick.labelsize": SMALL, "ytick.labelsize": SMALL, "legend.fontsize": SMALL,
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": GREY, "axes.linewidth": 0.5,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "lines.linewidth": 0.9, "lines.markersize": 3.2, "patch.linewidth": 0.5,
    "grid.color": GRID, "grid.linewidth": 0.4,
    "axes.unicode_minus": True, "legend.frameon": False, "pdf.fonttype": 42,
})
BAR = dict(elinewidth=0.75, capsize=1.6, capthick=0.75, lw=0.75)


def row_figure(height_mm, width_ratios, wspace=0.08):
    """One row of panels on a 183 mm page, with room above for the panel letters."""
    height = height_mm / 25.4
    fig, axes = plt.subplots(1, len(width_ratios), figsize=(WIDTH, height),
                             gridspec_kw={"width_ratios": width_ratios}, layout="constrained")
    fig.get_layout_engine().set(rect=(0.0, 0.0, 1.0, 1.0 - 13 / 72 / height), wspace=wspace,
                                w_pad=2 / 72, h_pad=2 / 72)
    return fig, axes


def panel(ax, letter, heading):
    """Register a panel letter and its short heading; save() places them."""
    ax.panel_label = (letter, heading)


def label_panels(fig):
    """Bold 8 pt letters at each panel's left edge, on one baseline across the row."""
    labelled = [ax for ax in fig.axes if hasattr(ax, "panel_label")]
    fig.draw_without_rendering()
    fig.set_layout_engine("none")
    width, height = fig.bbox.width, fig.bbox.height
    y = max(ax.get_window_extent().y1 for ax in labelled) / height + 5 / 72 / fig.get_figheight()
    for ax in labelled:
        letter, heading = ax.panel_label
        x = ax.get_tightbbox().x0 / width
        fig.text(x, y, letter, fontsize=LETTER, fontweight="bold", ha="left", va="baseline")
        fig.text(x + 10 / 72 / fig.get_figwidth(), y, heading, fontsize=LABEL, ha="left", va="baseline")


def category_axis(ax, positions, labels):
    ax.set_yticks(positions, labels)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)


def save(fig, name, rows, *, png=False):
    """Write the vector master, the plotted numbers, and optionally a 300 dpi PNG."""
    FIG.mkdir(exist_ok=True)
    label_panels(fig)
    fig.savefig(FIG / f"{name}.pdf", dpi=600, metadata={"CreationDate": None})
    if png:
        fig.savefig(FIG / f"{name}.png", dpi=300, facecolor="white")
    plt.close(fig)
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with (FIG / f"{name}_source_data.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=keys, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in row.items()})


def reference_figure():
    with np.load(HERE.parent / "examples/mini/chr22_ldscores.npz") as data:
        names = list(data["ancestries"])
        eur = names.index("EUR")
        scores = data["scores"]
        available = data["available"] & (data["maf"] >= float(data["maf_gwas"]))
        keep = data["maf"][eur] >= float(data["maf_regression"])
    reference = scores[eur, eur, keep]
    rho = np.full((len(names), len(names)), 0.8)
    np.fill_diagonal(rho, 1.0)
    shares = (0.10, 0.25, 0.50)
    residuals = np.empty((len(GROUPS), len(shares)))
    fig, (scatter, matrix) = row_figure(64, [1.0, 1.0], wspace=0.12)
    rows = []
    print("Other group   Share   OLS kappa   Residual score variance (%)")
    for i, name in enumerate(GROUPS):
        for j, share in enumerate(shares):
            fractions = np.zeros(len(names))
            fractions[eur], fractions[names.index(name)] = 1 - share, share
            omega, n = meta_weights(fractions, available)
            matched = meta_ld_scores(scores, omega, rho=rho)[keep]
            n = n[keep]
            x, y = n * reference / n.mean(), n * matched / n.mean()
            slope = single_reference_bias(matched, reference, sample_sizes=n).kappa
            residuals[i, j] = 100 * (1 - np.corrcoef(x, y)[0, 1]**2)
            rows.append({"panel": "b", "other_group": name, "other_share": share, "kappa_ols": slope,
                         "residual_variance_percent": residuals[i, j]})
            print(f"{name:>11}   {share:.2f}       {slope:.3f}       {residuals[i, j]:.2f}")
            if name == "AFR" and share == 0.25:
                scatter.scatter(x, y, s=1.2, alpha=0.25, color=TEAL, linewidths=0, rasterized=True)
                grid = np.array([0, 61])
                scatter.plot(grid, grid, color=GREY, lw=0.75, ls=(0, (4, 2.5)))
                fit = y.mean() + slope * (grid - x.mean())
                scatter.plot(grid, fit, color=RUST, lw=1.0)
                scatter.text(grid[1] + 1, grid[1], "Equal scores", color=GREY, fontsize=SMALL, va="center")
                scatter.text(grid[1] + 1, fit[1], f"Fitted slope\n{slope:.3f}", color=RUST, fontsize=SMALL,
                             va="center", linespacing=1.1)
                pair = [{"panel": "a", "eur_score_scaled": float(a), "matched_score_scaled": float(b)}
                        for a, b in zip(x, y)]
    rows = pair + rows
    panel(scatter, "a", f"75% EUR and 25% AFR, {keep.sum():,} SNPs")
    scatter.set(xlim=(0, 74), ylim=(0, 64), xticks=[0, 20, 40, 60], yticks=[0, 20, 40, 60],
                xlabel="EUR score, scaled by sample size", ylabel="Matched score, same scaling")
    scatter.spines["bottom"].set_bounds(0, 64)
    panel(matrix, "b", "Matched-score variation beyond the EUR score (%)")
    cmap = LinearSegmentedColormap.from_list("residual", ["#EEF5F3", "#8CC3B7", TEAL])
    mesh = matrix.pcolormesh(np.arange(4) - 0.5, np.arange(5) - 0.5, residuals, cmap=cmap, vmin=0, vmax=9,
                      edgecolors="white", linewidth=0.5)
    matrix.set(xticks=range(3), xticklabels=["10%", "25%", "50%"], yticks=range(4),
               yticklabels=GROUPS, xlabel="Other group's share of the sample")
    matrix.set(xlim=(-0.5, 2.5), ylim=(3.5, -0.5))
    matrix.spines[:].set_visible(False)
    matrix.tick_params(length=0)
    for i in range(len(GROUPS)):
        for j in range(len(shares)):
            value = residuals[i, j]
            rgb = np.asarray(cmap(mesh.norm(value))[:3])
            linear = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
            luminance = linear @ [.2126, .7152, .0722]
            matrix.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=LABEL,
                        color="white" if luminance < .179 else "black",
                        fontweight="bold" if (i, j) == (0, 1) else "normal")
    matrix.add_patch(Rectangle((0.53, -0.47), 0.94, 0.94, fill=False, edgecolor=RUST, lw=1.0))
    save(fig, "reference_composition", rows)


def asthma_figure():
    data = json.loads((HERE / "asthma_score_shape.json").read_text())
    stats, chromosomes = data["summary"], data["chromosomes"]
    fig, (scale, risk) = row_figure(58, [0.82, 1.5], wspace=0.10)
    rows = []
    panel(scale, "a", "Asthma heritability")
    for y, (key, label, color) in enumerate([("matched_h2", "Matched score", TEAL), ("eur_h2", "EUR score", RUST)]):
        value, se = stats[key]["estimate"], stats[key]["se"]
        scale.errorbar(value, y, xerr=T21 * se, fmt="o", color=color, ms=3.6, **BAR)
        scale.annotate(f"{value:.3f}", (value, y), xytext=(0, 5), textcoords="offset points",
                       ha="center", va="bottom", fontsize=LABEL, fontweight="bold", color=color)
        rows.append({"panel": "a", "reference": label, "h2": value, "se": se,
                     "ci95_low": value - T21 * se, "ci95_high": value + T21 * se})
    category_axis(scale, [0, 1], ["Matched score", "EUR score"])
    scale.set(ylim=(-0.6, 1.6), xlim=(0.10, 0.19), xticks=[0.10, 0.13, 0.16, 0.19],
              xlabel="SNP heritability, balanced observed scale")
    scale.grid(axis="x")
    panel(risk, "b", "Held-out prediction error, one chromosome at a time")
    chrom = np.array([r["chr"] for r in chromosomes])
    values = np.array([100 * (r["eur_sse"] - r["matched_sse"]) / r["eur_sse"] for r in chromosomes])
    colors = np.where(values >= 0, TEAL, RUST)
    risk.axhline(0, color=GREY, lw=0.5)
    risk.vlines(chrom, 0, values, colors=colors, lw=0.75)
    risk.scatter(chrom, values, c=colors, s=7, zorder=3, linewidths=0)
    gain = stats["gain_percent"]
    risk.axvline(23.3, color=GRID, lw=0.5)
    risk.errorbar(25, gain["estimate"], yerr=T21 * gain["se"], color=INK, fmt="D", ms=3.4, **BAR)
    # The advantage an exact matched score would have over the best affine EUR prediction,
    # b^2 Var_w(u) as a share of the EUR error (Supplementary Method S3), from the pooled cross-products.
    cross = sum(np.array(r["weighted_crossproduct"]) for r in chromosomes)   # intercept, EUR, matched, z^2
    w = cross[0, 0]
    mean_e, mean_m = cross[0, 1] / w, cross[0, 2] / w
    var_e, var_m = cross[1, 1] / w - mean_e**2, cross[2, 2] / w - mean_m**2
    kappa = (cross[1, 2] / w - mean_e * mean_m) / var_e
    exact = 100 * stats["matched_h2"]["estimate"]**2 * (var_m - kappa**2 * var_e) * w / sum(r["eur_sse"] for r in chromosomes)
    risk.hlines(exact, 23.9, 26.1, color=TEAL, lw=0.75, ls=(0, (2, 1.5)))
    risk.text(25, 0.029, f"Fitted mean\nbenchmark\n+{exact:.4f}", color=TEAL, fontsize=SMALL, ha="center", va="bottom",
              linespacing=1.1)
    risk.text(0.6, 0.118, "Matched score predicts better", color=TEAL, fontsize=SMALL, va="center")
    risk.text(0.6, -0.105, "EUR score predicts better", color=RUST, fontsize=SMALL, va="center")
    risk.set(xticks=[1, 5, 10, 15, 20, 25], xticklabels=["1", "5", "10", "15", "20", "Pooled"],
             xlim=(0, 26.6), ylim=(-0.12, 0.13), yticks=[-0.1, -0.05, 0, 0.05, 0.1],
             xlabel="Held-out chromosome", ylabel="Reduction in squared error (%)")
    risk.grid(axis="y")
    rows += [{"panel": "b", "chromosome": int(c), "reduction_percent": float(v)} for c, v in zip(chrom, values)]
    rows.append({"panel": "b", "chromosome": "pooled", "reduction_percent": gain["estimate"], "se": gain["se"],
                 "ci95_low": gain["estimate"] - T21 * gain["se"], "ci95_high": gain["estimate"] + T21 * gain["se"]})
    rows.append({"panel": "b", "chromosome": "fitted mean vs best affine EUR", "reduction_percent": exact})
    save(fig, "asthma_prediction", rows, png=True)


def wilson_interval(hits, total):
    p, z = hits / total, 1.9599639845
    divisor = 1 + z*z/total
    center = (p + z*z/(2*total)) / divisor
    radius = z * np.sqrt(p*(1-p)/total + z*z/(4*total**2)) / divisor
    return 100 * np.array([center - radius, center + radius])


def simulation_figure():
    data = json.loads((HERE / "score_shape_simulation.json").read_text())
    n = data["replicates"]
    fig, axes = row_figure(52, [1.0, 1.0], wspace=0.10)
    styles = [(None, "Population LD", INK, "D", 0.22), (6000, "6,000 people", SLATE, "o", 0.0),
              (400, "400 people", PALE, "s", -0.22)]
    rows = []
    for ax, model, letter, heading, target, limit in zip(
            axes, ("EUR", "matched"), "ab",
            ("False positives: GWAS follows the EUR score", "Power: GWAS follows the matched score"),
            (5, 80), ((0, 10), (0, 104))):
        panel(ax, letter, heading)
        ax.axvline(target, ls=(0, (4, 2.5)), color=GREY, lw=0.75)
        for panel_n, label, color, marker, offset in styles:
            cells = sorted((r for r in data["cells"] if r["panel_n"] == panel_n and r["generating_model"] == model),
                           key=lambda r: r["other_share"])
            hits = np.array([r["rejected_zero"] for r in cells])
            p = 100 * hits / n
            lo, hi = wilson_interval(hits, n)
            y = np.array([2, 1, 0]) + offset
            ax.errorbar(p, y, xerr=[p - lo, hi - p], color=color, fmt="none", **BAR)
            # At 50:50 the Wilson intervals span only about 3 pt on the power axis.
            ax.scatter(p, y, s=[8, 8, 1.2 if model == "matched" else 8],
                       color=color, marker=marker, linewidths=0, zorder=3)
            if model == "matched":
                ax.text(lo[-1] - 2, y[-1], f"{lo[-1]:.1f}–{hi[-1]:.1f}",
                        ha="right", va="center", color=GREY, fontsize=SMALL)
            if model == "EUR":
                ax.text(hi[0] + 0.15, 2 + offset, label, color=color if color != PALE else GREY,
                        fontsize=SMALL, va="center")
            rows += [{"panel": letter, "reference_panel": label, "other_share": r["other_share"],
                      "rejected": int(k), "replicates": n, "percent": float(q), "wilson_low": float(a),
                      "wilson_high": float(b)} for r, k, q, a, b in zip(cells, hits, p, lo, hi)]
        ax.set(ylim=(-0.5, 2.5), xlim=limit)
        category_axis(ax, [2, 1, 0], ["90 : 10", "75 : 25", "50 : 50"] if model == "EUR" else [])
        ax.grid(axis="x")
    axes[0].set(xlabel="Zero residual slope rejected (%)", ylabel="Simulated E : F mixture",
                xticks=[0, 2.5, 5, 7.5, 10], xticklabels=["0", "2.5", "5", "7.5", "10"])
    axes[1].set(xlabel="Zero residual slope rejected (%)", xticks=[0, 20, 40, 60, 80, 100])
    save(fig, "score_shape_power", rows)


def heterogeneity_figure():
    sim = json.loads((HERE / "q_heterogeneity_simulation.json").read_text())
    asthma = json.loads((HERE / "asthma_heterogeneity.json").read_text())
    fig, (ax, cor) = row_figure(61, [1.25, 1.0], wspace=0.10)
    rows = []

    # a: genetic covariance relative to the truth (simulation) or to the two-strata estimate (asthma)
    panel(ax, "a", "Genetic covariance from each input")
    ax.axvline(1, ls=(0, (4, 2.5)), color=GREY, lw=0.75)
    cells = [("Simulation\n50 : 50", sim["P1 EUR-EAS share 0.5 rho 0.74 inf"]),
             ("Simulation\n85 : 15", sim["P1 EUR-EAS share 0.85 rho 0.74 inf"]),
             ("Simulation 85 : 15\nintercepts 1.08, 1.0", sim["P1 EUR-EAS share 0.85 rho 0.74 inf intercepts 1.08 1.0"])]
    g = asthma["strata"]["g"]
    weights = (("Asthma\nIVW", "meta_inverse_variance"), ("Asthma\nsample size", "meta_sample_size"))
    series = (("strata", None, "Both strata", INK, "D", INK),
              ("ZQ", "Z_and_Q", "Z and Q, one intercept each", TEAL, "o", "white"),
              ("ZQ3", "Z_and_Q_three_intercepts", "Z and Q, three intercepts", TEAL, "o", TEAL),
              ("Z", "Z_only", "Z only", RUST, "s", RUST))
    labels = [c[0] for c in cells] + [w[0] for w in weights]
    positions = np.arange(len(labels))[::-1].astype(float)
    for k, (sim_key, real_key, label, color, marker, face) in enumerate(series):
        offset = 0.3 - 0.2 * k
        x, err = [], []
        for name, cell in cells:
            x.append(cell[sim_key]["g_mean"] / cell[sim_key]["g_truth"])
            err.append(cell[sim_key]["g_sd"] / cell[sim_key]["g_truth"])
        for name, key in weights:
            est = g if real_key is None else asthma[key][real_key]["g"]
            x.append(est["estimate"] / g["estimate"])
            err.append(est["se"] / g["estimate"])
        ax.errorbar(x, positions + offset, xerr=err, fmt=marker, color=color, mfc=face, mec=color,
                    mew=0.75, ms=3.2, **BAR)
        key_y = positions[0] + 0.35 - 0.32 * k
        ax.plot(1.47, key_y, marker, color=color, mfc=face, mec=color, mew=0.75, ms=3.2)
        ax.text(1.52, key_y, label, color=color, fontsize=SMALL, va="center")
        rows += [{"panel": "a", "row": r.replace("\n", " "), "input": label, "g_relative": float(v),
                  "spread_relative": float(e), "spread_kind": "SD across replicates" if i < len(cells) else "jackknife SE"}
                 for i, (r, v, e) in enumerate(zip(labels, x, err))]
    category_axis(ax, positions, labels)
    ax.set(xlim=(-0.45, 2.45), ylim=(-0.6, len(labels) - 0.4), xticks=[0, 0.5, 1, 1.5],
           xlabel="$g$ relative to the truth (simulation) or to both strata (asthma)")
    ax.spines["bottom"].set_bounds(-0.45, 1.75)
    ax.grid(axis="x")

    # b: correlation between ancestries; after the within-ancestry correction the ratio is a normalized covariance
    panel(cor, "b", "Cross-ancestry estimates")
    one, two = sim["P2 share 0.5 within 0.8 ancestry 1.0"], sim["P2 share 0.5 within 0.8 ancestry 0.85"]
    corr = asthma["correlation"]
    labels_b = [f"Shared effects\nρ = {cell['corrected_truth']:.2f}" for cell in (one, two)] + ["Asthma\nEUR and EAS"]
    rows_b = np.array([2.0, 1.0, 0.0])
    for key, real_key, label, color, marker, offset in (("naive", "naive", "Uncorrected", RUST, "s", 0.16),
                                                         ("corrected", "corrected_both_ceilings", "Corrected", TEAL, "o", -0.16)):
        x = [one[f"{key}_median"], two[f"{key}_median"], corr[real_key]["estimate"]]
        err = [one[f"{key}_robust_sd"], two[f"{key}_robust_sd"], corr[real_key]["se"]]
        cor.errorbar(x, rows_b + offset, xerr=err, fmt=marker, color=color, ms=3.2, **BAR)
        cor.text(x[2] + err[2] + 0.012, offset, label, color=color, fontsize=SMALL, va="center")
        targets = [cell[f"{key}_truth"] for cell in (one, two)]
        cor.plot(targets, rows_b[:2] + offset, "|", color=INK, ms=7, mew=1.0)
        rows += [{"panel": "b", "row": r.replace("\n", " "), "input": label, "estimate": float(v),
                  "simulation_target": targets[i] if i < 2 else "",
                  "spread": float(e), "spread_kind": "robust SD across replicates" if i < 2 else "jackknife SE"}
                 for i, (r, v, e) in enumerate(zip(labels_b, x, err))]
    cor.plot(.708, 2.43, "|", color=INK, ms=7, mew=1.0)
    cor.text(.728, 2.43, "Target for each estimate", color=INK, fontsize=SMALL, va="center",
             bbox=dict(facecolor="white", edgecolor="none", pad=0.3))
    category_axis(cor, rows_b, labels_b)
    cor.set(xlim=(0.6, 1.12), ylim=(-0.5, 2.62), xlabel="Marginal ratio or normalized covariance")
    cor.grid(axis="x")
    save(fig, "heterogeneity", rows)


def main():
    reference_figure()
    asthma_figure()
    simulation_figure()
    heterogeneity_figure()


if __name__ == "__main__":
    main()
