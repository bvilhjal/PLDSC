"""D2 follow-up: how sensitive is an LDSC intercept to the noise-floor denominator?

The D2 kill-test (experiments/relatedness_d2_killtest.py) found interleaved-half
PC-adjusted N_eff ratios below one on every real 1000G panel. This script
propagates an imposed denominator into the LDSC intercept. The result is a
sensitivity to that denominator, not an effect of relatives: the squared
finite-SNP GRM keeps marker self-products and LD.

On real 1000G chr22 genotypes (EUR and FULL panels, PC-residualized scores):

1. Compute windowed LD scores twice: with the package-default denominator
   ``residual_df - 1`` (naive) and with ``pair_df = effective_pair_df(K, PCs)``
   (the imposed "corrected" score, report Appendix C.10.1, Eq. M22).
2. Simulate chi2_j = z_j^2 with E[chi2_j] = 1 + slope * ell_j,
   taking the corrected score clipped at zero as ell, at two realistic chi2
   slopes: 0.05 (N=100k, h2=0.5, M=1M) and 0.3 (biobank scale).
3. Regress chi2 on the naive and the corrected score (pldsc.ld_score_regression,
   block jackknife) over Monte Carlo replicates. Pair each intercept contrast
   on the same simulated statistics. Since OLS is linear in its response,
   the contrast fitted to E[chi2] gives the exact conditional mean shift.
   The independent-noise replicates only check that calculation.

4. With the chr21 cache present, repeat 1-3 with the denominator estimated from
   the chr22 x chr21 trace cross-product. Neither estimate is ground truth.

Run:  python experiments/d2_intercept_propagation.py
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import realdata_1000g_benchmarks as bench  # noqa: E402
from relatedness_d2_killtest import _project  # noqa: E402
from pldsc import effective_pair_df, local_ld_scores, ld_score_regression  # noqa: E402

MAF = 0.05
K_PC = 10
WINDOW_BP = 250_000.0   # the ±250 kb window of benchmarks B1-B6 (positions in bp)
N_REPS = 200
SLOPES = (0.05, 0.3)
N_BLOCKS = 50
SEED = 20260811


def _common(G: np.ndarray) -> np.ndarray:
    p = G.mean(0) / 2.0
    return (np.minimum(p, 1 - p) >= MAF) & (G.var(0) > 0)


def _grm(G: np.ndarray) -> np.ndarray:
    Z = bench.std(G).astype(np.float32)
    return ((Z @ Z.T) / Z.shape[1]).astype(np.float64)


def cross_pair_df(K: np.ndarray, K_other: np.ndarray, pcs: np.ndarray) -> float:
    """``effective_pair_df`` with tr(Atilde^2) taken across two disjoint GRMs."""
    Q = np.linalg.qr(np.column_stack((np.ones(len(K)), pcs)))[0]
    A, B = _project(K, Q), _project(K_other, Q)
    return float((0.5 * (np.trace(A) + np.trace(B))) ** 2 / np.sum(A * B) - 1.0)


def propagate(name: str, G: np.ndarray, pos: np.ndarray, rng,
              G_other: np.ndarray | None = None) -> None:
    """Intercept shift for the chr22 GRM denominator, or for the cross-chromosome
    one when ``G_other`` (same samples, another chromosome) is given."""
    keep = _common(G)
    G, pos = G[:, keep], pos[keep]
    K = _grm(G)
    pcs = np.linalg.eigh(K)[1][:, -K_PC:]
    if G_other is None:
        pair_df = effective_pair_df(K, pcs)
    else:
        pair_df = cross_pair_df(K, _grm(G_other[:, _common(G_other)]), pcs)

    kw = dict(covariates=pcs, window_cm=WINDOW_BP)
    ell_corr = local_ld_scores(G, pos, pair_df=pair_df, **kw)
    ell_naive = local_ld_scores(G, pos, **kw)  # default pair_df = residual_df - 1
    bias = ell_naive - ell_corr
    print(f"  {name}: N={G.shape[0]}, M={G.shape[1]}, N_eff={pair_df + 1:.0f}, "
          f"mean score difference {bias.mean():+.4f} (sd {bias.std():.4f})")

    ell_true = np.clip(ell_corr, 0.0, None)
    for slope in SLOPES:
        ints_naive = np.empty(N_REPS)
        ints_corr = np.empty(N_REPS)
        amp = np.sqrt(slope * ell_true)
        for r in range(N_REPS):
            z = amp * rng.standard_normal(ell_true.size) + rng.standard_normal(ell_true.size)
            chi2 = z * z
            ints_naive[r] = ld_score_regression(chi2, ell_naive, n_blocks=N_BLOCKS).intercept
            ints_corr[r] = ld_score_regression(chi2, ell_corr, n_blocks=N_BLOCKS).intercept
        delta = ints_naive - ints_corr
        mean = 1 + slope * ell_true
        exact = (ld_score_regression(mean, ell_naive, n_blocks=N_BLOCKS).intercept
                 - ld_score_regression(mean, ell_corr, n_blocks=N_BLOCKS).intercept)
        print(f"    slope={slope:<5} intercept naive  {ints_naive.mean():.4f} "
              f"+- {ints_naive.std(ddof=1):.4f}   imposed {ints_corr.mean():.4f} "
              f"+- {ints_corr.std(ddof=1):.4f}   "
              f"paired shift {delta.mean():+.5f} (MCSE {delta.std(ddof=1)/np.sqrt(N_REPS):.5f}, "
              f"analytic {exact:+.5f})")


def main():
    t0 = time.time()
    print("D2 intercept sensitivity: residual-df vs imposed noise-floor denominator")
    samples, G22, pos22 = bench.load_chrom(22)  # default THIN[22]=10 cache (t10)
    pop, superpop = bench.load_panel()
    masks = bench.cohort_masks(samples, pop, superpop)
    rng = np.random.default_rng(SEED)
    for cname in ("EUR", "FULL"):
        propagate(f"{cname} chr22 GRM", G22[masks[cname]], pos22.astype(np.float64), rng)
        print(f"    ({time.time() - t0:.0f}s)")
    if all(os.path.isfile(p) for p in bench.cache_paths(21)):
        s21, G21, _ = bench.load_chrom(21)
        assert s21 == samples, "sample order mismatch across chromosomes"
        rng = np.random.default_rng(SEED)
        for cname in ("EUR", "FULL"):
            propagate(f"{cname} chr22 x chr21", G22[masks[cname]], pos22.astype(np.float64),
                      rng, G_other=G21[masks[cname]])
            print(f"    ({time.time() - t0:.0f}s)")
    else:
        print("  chr21 1-in-25 cache absent: cross-chromosome control skipped")
    print("\nRead: shifts are sensitivity to the imposed denominator. The chr22 GRM "
          "value is confounded by marker self-products and LD, so it does not "
          "isolate relatedness; neither denominator is ground truth.")


if __name__ == "__main__":
    main()
