"""M3: null association statistics under relatedness and admixture.

Compare intercept-only OLS, PC-adjusted OLS and the oracle LOCO mixed model.
The mean null chi-square is the average of x' P V P x / (x' P x) over target
SNPs. Only the separate Monte Carlo check fits an LD regression (M6).

Run:  python experiments/m3_relatedness_admixture.py
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pldsc._lmm import ld_scores, null_inflation, residual_precision, score_pieces  # noqa: E402
from pldsc.genome import standardize  # noqa: E402
from pldsc.simulate import simulate_admixture, simulate_relatedness as build_relatedness  # noqa: E402

SEED = 20260718


def fit_intercept_slope(x, y):
    A = np.column_stack((np.ones_like(x), x))
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    return coef[0], coef[1]


def build_admixture(rng, chrom_sizes, n_indiv, rho, fst, families=False, sibs=4):
    return simulate_admixture(rng, chrom_sizes, n_indiv, fst=fst, rho=rho,
                              families=families, sibs=sibs)


def mean_relatedness_offdiag(K, thresh=0.35):
    """Count/mean of clearly-related pairs (GRM off-diag above the marker-noise
    floor). thresh=0.35 catches true sibs/parent-offspring (~0.5) while ignoring
    the ~1/sqrt(m) finite-marker noise in a small GRM."""
    n = K.shape[0]
    upper = K[np.triu_indices(n, 1)]
    hits = upper > thresh
    return float(np.mean(upper[hits]) if np.any(hits) else 0.0), int(np.sum(hits))


def _analyze_impl(name, G, chrom, pos, sigma_g2, sigma_e2, target_h2_infl,
                  window, pc_list, rng, mc_check=False, n_rep=4000):
    keep = G.var(0) > 0
    G, chrom, pos = G[:, keep], chrom[keep], pos[keep]
    N = G.shape[0]
    tgt = chrom == 0
    off = ~tgt
    Xc = standardize(G[:, tgt])
    Mc = Xc.shape[1]
    Zoff = standardize(G[:, off])
    Kloco = (Zoff @ Zoff.T) / Zoff.shape[1]
    Vc = sigma_g2 * Kloco + sigma_e2 * np.eye(N)

    one = np.ones((N, 1))
    identity = np.eye(N)
    P_c = residual_precision(Vc, one)
    pcs_all = np.linalg.eigh(Kloco)[1][:, ::-1]

    def null_chi2(P):
        return null_inflation(P, Xc, Vc).mean()

    rel_mean, n_rel = mean_relatedness_offdiag(Kloco)
    print(f"\n{'='*74}\nSCENARIO: {name}")
    print(f"  N={N}  target-chr SNPs={Mc}  sigma_g2={sigma_g2} sigma_e2={sigma_e2}")
    print(f"  clearly-related pairs (GRM off-diag>0.35): {n_rel}  mean={rel_mean:.2f}")
    print("\n  mean null chi^2 (association tests, target 1.000):")
    print(f"    intercept-only OLS     : {null_chi2(residual_precision(identity, one)):.3f}")
    for k in pc_list:
        Ck = np.column_stack((one, pcs_all[:, :k]))
        print(f"    PC-adjusted OLS ({k:2d} PC): {null_chi2(residual_precision(identity, Ck)):.3f}")
    print(f"    PLDSC (full GRM)       : {null_chi2(P_c):.3f}   <-- mixed-model oracle")

    if mc_check:
        PXc, q = score_pieces(P_c, Xc)
        L_full = ld_scores(P_c, Xc, PX=PXc, q=q)
        tau2 = target_h2_infl / np.mean(L_full)
        Lv = np.linalg.cholesky(Vc)
        Bmat = rng.standard_normal((Mc, n_rep)) * np.sqrt(tau2)
        E = Lv @ rng.standard_normal((N, n_rep))
        Y = Xc @ Bmat + E
        z2 = np.mean((PXc.T @ Y / np.sqrt(q)[:, None]) ** 2, axis=1)
        a, b = fit_intercept_slope(L_full, z2)
        print(f"  [M6 MC check, PLDSC] regress z^2 on full L: "
              f"(intercept, slope)=({a:.3f}, {b:.4g})  vs tau2={tau2:.4g}")


def main():
    rng = np.random.default_rng(np.random.PCG64(SEED))
    cs = [80, 80, 80]
    pc_list = [2, 5, 10, 20, 50]
    print("PLDSC M3: relatedness / admixture -- oracle vs OLS score tests")
    print(f"seed={SEED} bitgen=PCG64")

    G, chrom, pos = build_relatedness(rng, cs, n_fam=100, sibs=4, rho=0.6)
    _analyze_impl("A. cryptic relatedness (100 sibships x 4, homogeneous)",
                  G, chrom, pos, 0.7, 0.3, 0.5, 1.5, pc_list, rng,
                  mc_check=True, n_rep=15000)

    G, chrom, pos = build_admixture(rng, cs, n_indiv=400, rho=0.6, fst=0.15,
                                    families=False)
    _analyze_impl("B. continuous admixture (unrelated, fst=0.15)",
                  G, chrom, pos, 0.7, 0.3, 0.5, 1.5, pc_list, rng, mc_check=False)

    G, chrom, pos = build_admixture(rng, cs, n_indiv=400, rho=0.6, fst=0.15,
                                    families=True, sibs=4)
    _analyze_impl("C. admixture + relatedness (biobank-like, fst=0.15)",
                  G, chrom, pos, 0.7, 0.3, 0.5, 1.5, pc_list, rng, mc_check=False)


if __name__ == "__main__":
    main()
