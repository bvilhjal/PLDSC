"""Figures for the multi-ancestry measurements (optional, needs matplotlib).

Three plots carry the live project (STRATEGY §2/§4): the κ heatmap of the
headline table (report Table B.3), the per-chromosome κ profile the
genome-wide step 1 produces, and the before/after forest plot of published
h² the casualty step 3 produces. They are deliberately thin wrappers: all
numbers are computed with the tested functions in ``pldsc.multiancestry``;
this module only draws arrays.

matplotlib is imported inside the functions, so the core package keeps its
numpy-only dependency; install the extra with ``pip install -e ".[plot]"``.
Every function returns the ``Axes`` it drew on and writes nothing unless
the caller passes ``path``.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
from numpy.typing import ArrayLike

from ._common import reject_masked

__all__ = ["kappa_heatmap", "kappa_profile", "forest_plot"]


def _ax(ax):
    import matplotlib.pyplot as plt
    return plt.gca() if ax is None else ax


def _save(ax, path):
    if path is not None:
        ax.figure.savefig(path, dpi=200, bbox_inches="tight")


def kappa_heatmap(
    kappa: ArrayLike,
    row_labels: Sequence[str],
    col_labels: Sequence[str],
    *,
    ax=None,
    title: str | None = None,
    cmap: str = "YlOrRd",
    path: str | None = None,
):
    """Heatmap of panel plug-in slope ratios (the chromosome 22 grid).

    ``kappa`` is ``(R, C)``; the first row is drawn at the top, as in
    ``imshow``'s default. Finite cells are annotated at three decimals.
    A ratio of one denotes equal slopes in the panel projection.
    """
    reject_masked("kappa", kappa)
    K = np.asarray(kappa, dtype=np.float64)
    if K.ndim != 2 or K.shape != (len(row_labels), len(col_labels)):
        raise ValueError("kappa must have shape (len(row_labels), len(col_labels))")
    observed = np.isfinite(K)
    finite = K[observed]
    if not finite.size:
        raise ValueError("kappa must contain at least one finite cell")
    ax = _ax(ax)
    im = ax.imshow(K, origin="upper", cmap=cmap, vmin=min(finite.min(), 0.99), vmax=max(finite.max(), 1.0))
    ax.set_xticks(range(K.shape[1]), [str(c) for c in col_labels])
    ax.set_yticks(range(K.shape[0]), [str(r) for r in row_labels])
    for i, j in zip(*np.nonzero(observed)):
        ax.text(j, i, f"{K[i, j]:.3f}", ha="center", va="center",
                color="black" if np.dot(im.cmap(im.norm(K[i, j]))[:3], [.299, .587, .114]) > .5 else "white")
    cb = ax.figure.colorbar(im, ax=ax, shrink=0.85)
    cb.set_label(r"Panel plug-in $\kappa$")
    if title:
        ax.set_title(title)
    _save(ax, path)
    return ax


def kappa_profile(
    per_chromosome: ArrayLike,
    chromosomes: Sequence[int],
    *,
    ancestries: Sequence[str] | None = None,
    ax=None,
    title: str | None = None,
    path: str | None = None,
):
    """κ per chromosome, one line per non-reference ancestry (step 1).

    ``per_chromosome`` is ``(n_chromosomes, A)`` for the A non-reference
    ancestries at the rule cell (e.g. EUR 0.75 + X, ρ = 0.8). Draws the
    1.0 reference line and the pre-stated gate (κ ≤ 0.90, STRATEGY §4
    step 1) so the reader can see the gate, not just the lines.
    """
    reject_masked("per_chromosome", per_chromosome)
    reject_masked("chromosomes", chromosomes)
    K = np.asarray(per_chromosome, dtype=np.float64)
    if K.ndim != 2 or K.shape[0] != len(chromosomes):
        raise ValueError("per_chromosome must have one row per chromosome")
    if not len(chromosomes):
        raise ValueError("per_chromosome must have at least one chromosome row")
    if ancestries is None:
        ancestries = [f"X{i + 1}" for i in range(K.shape[1])]
    if K.shape[1] != len(ancestries):
        raise ValueError("one column per ancestry (or pass ancestries)")
    ax = _ax(ax)
    x = np.asarray(chromosomes)
    for a in range(K.shape[1]):
        ax.plot(x, K[:, a], marker="o", ms=3, lw=1, label=str(ancestries[a]))
    ax.axhline(1.0, color="grey", lw=0.8, ls=":")
    ax.axhline(0.90, color="black", lw=0.8, ls="--")
    ax.text(x[-1], 0.90, " gate κ ≤ 0.90 ", va="center", ha="left", fontsize=8)
    ax.set_xlabel("chromosome")
    ax.set_ylabel(r"$\kappa$ (rule cell: EUR 0.75 + X, $\rho$ = 0.8)")
    ax.legend(frameon=False, ncol=min(4, K.shape[1]))
    if title:
        ax.set_title(title)
    _save(ax, path)
    return ax


def forest_plot(
    labels: Sequence[str],
    published: ArrayLike,
    corrected: ArrayLike,
    se: ArrayLike,
    *,
    ax=None,
    title: str | None = None,
    path: str | None = None,
):
    """Published h² vs the recomputed (meta-score) h², per trait (step 3).

    Each row joins a hollow marker at the published estimate to the
    recomputed estimate. Whiskers centered on the latter show ±1.96 times
    its standard error. Pass ``se=None`` to omit whiskers. A paired
    difference and its standard error belong on a difference scale.
    """
    reject_masked("published", published)
    reject_masked("corrected", corrected)
    reject_masked("se", se)
    pub = np.asarray(published, dtype=np.float64)
    cor = np.asarray(corrected, dtype=np.float64)
    whiskers = None if se is None else np.asarray(se, dtype=np.float64)
    if (pub.shape != cor.shape or pub.shape != (len(labels),)
            or (whiskers is not None and whiskers.shape != pub.shape)):
        raise ValueError("published, corrected, labels and se must match in length")
    # biggest relative loss first; a zero recomputed estimate has no ratio and sorts last
    order = np.argsort(np.divide(pub, cor, out=np.full(pub.shape, np.inf), where=cor != 0))
    labels = [labels[i] for i in order]
    pub, cor = pub[order], cor[order]
    ax = _ax(ax)
    y = np.arange(len(labels))[::-1]
    for yi, p, c in zip(y, pub, cor):
        ax.plot([c, p], [yi, yi], color="lightgrey", lw=1, zorder=1)
    ax.scatter(pub, y, marker="s", facecolors="none", edgecolors="black",
               zorder=2, label="published (EUR score)")
    ax.scatter(cor, y, marker="o", color="crimson", zorder=3,
               label="recomputed (meta score)")
    if whiskers is not None:
        s = whiskers[order]
        ax.hlines(y, cor - 1.96 * s, cor + 1.96 * s, color="crimson", lw=1)
    ax.set_yticks(y, labels)
    ax.set_xlabel(r"$h^2$")
    ax.legend(frameon=False, loc="lower right")
    if title:
        ax.set_title(title)
    _save(ax, path)
    return ax
