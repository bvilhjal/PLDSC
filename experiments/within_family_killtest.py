"""Family contrasts and oracle score variances (Appendix D.10).

For full-sib membership matrix B, the expected pedigree relationship is
R = (I + B B.T)/2. Removing family means gives M R M = M/2. Part 1 compares
this identity with a realized LOCO GRM. Part 2 uses the true null variance
for both the association test and its LD score. It compares full and
windowed regressions, without estimating a cluster-robust standard error.
Part 3 describes realized leverage against a windowed genotype score.

Run:  python experiments/within_family_killtest.py
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pldsc._lmm import residual_precision, ld_scores  # noqa: E402
from pldsc.simulate import (  # noqa: E402
    simulate_admixture,
    simulate_relatedness,
    standardize,
)

SEED = 20260718


def fam_block(n_fam, sibs):
    B = np.zeros((n_fam * sibs, n_fam))
    for f in range(n_fam):
        B[f * sibs:(f + 1) * sibs, f] = 1.0
    return B


def fe_projector(B):
    C = np.column_stack([np.ones(B.shape[0]), B])
    return np.eye(B.shape[0]) - C @ np.linalg.pinv(C.T @ C) @ C.T


def windowed_mask(m, half=15):
    p = np.arange(m)
    return (np.abs(p[:, None] - p[None, :]) <= half).astype(float)


def fit(x, y):
    A = np.column_stack([np.ones_like(x), x])
    c, *_ = np.linalg.lstsq(A, y, rcond=None)
    return c[0], c[1]


def build(kind, rng, cs, n_fam, sibs, fst=0.15):
    if kind == "homog":
        G, chrom, _ = simulate_relatedness(rng, cs, n_fam=n_fam, sibs=sibs, rho=0.6)
    else:
        G, chrom, _ = simulate_admixture(rng, cs, n_indiv=n_fam * sibs, fst=fst,
                                         rho=0.6, families=True, sibs=sibs)
    keep = G.var(0) > 0
    return G[:, keep], chrom[keep]


# --------------------------------------------------------------------------- #
# Part 1: the surviving within-family covariance is a pure scale (M_B R M_B = c M_B)
# --------------------------------------------------------------------------- #
def part1_scale_not_confounding(rng, cs):
    print("=" * 78)
    print("PART 1  Expected pedigree scale 0.5 versus the realized LOCO GRM")
    print("-" * 78)
    print(f"  {'scenario':32s} {'c_hat':>12s} {'||resid||/||M_B K M_B||':>24s}")
    for kind, nf, s in [("homog", 120, 2), ("homog", 60, 4),
                        ("admix", 120, 2), ("admix", 60, 4)]:
        G, chrom = build(kind, rng, cs, nf, s)
        Zoff = standardize(G[:, chrom != 0])
        K = (Zoff @ Zoff.T) / Zoff.shape[1]
        B = fam_block(nf, s)
        M = fe_projector(B)
        MRM = M @ K @ M
        # best scale c minimising ||MRM - c M||_F  => c = <MRM,M>/<M,M>
        c = np.sum(MRM * M) / np.sum(M * M)
        resid = MRM - c * M
        frac = np.linalg.norm(resid) / (np.linalg.norm(MRM) + 1e-300)
        print(f"  {kind+f'  {nf}x{s} sibs':32s} {c:12.3f} {frac:24.3f}")


def matched_scores(Op, X, Y, V_true, V_y, window):
    """Use v_j = x_j' Op V_true Op x_j for each test and both LD scores."""
    TX = Op @ X
    var = np.einsum("ij,ij->j", TX, V_true @ TX)
    if np.any(var <= 0):
        raise ValueError("A target SNP has no residual score variance")
    overlap = (TX.T @ X) ** 2
    z2 = (TX.T @ Y) ** 2 / var[:, None]
    # Check the full moment independently from the phenotype covariance.
    mu = np.einsum("ij,ij->j", TX, V_y @ TX) / var
    return z2, mu, overlap.sum(1) / var, (window * overlap).sum(1) / var


def part2_slope_calibration(rng, cs):
    reps = 8000
    target_excess = 0.4
    print(f"\nPART 2  Oracle null variances, {reps} phenotypes, slopes divided by tau^2")
    print("  panel        operator          score    exact intercept  slope   MC slope (MCSE)")
    for kind, nf, s, sg2, sc2, se2 in [("homog", 120, 2, 0.7, 0.0, 0.3),
                                       ("homog", 60, 4, 0.5, 0.2, 0.3),
                                       ("admix", 60, 4, 0.5, 0.2, 0.3)]:
        G, chrom = build(kind, rng, cs, nf, s)
        N = G.shape[0]
        tgt = chrom == 0
        Xc = standardize(G[:, tgt])
        Mc = Xc.shape[1]
        Zoff = standardize(G[:, ~tgt])
        K = (Zoff @ Zoff.T) / Zoff.shape[1]
        B = fam_block(nf, s)
        Bn = B @ B.T
        V_true = sg2 * K + sc2 * Bn + se2 * np.eye(N)
        wm = windowed_mask(Mc)

        # operators
        M_fe = fe_projector(B)
        Kped = 0.5 * (np.eye(N) + Bn)
        one = np.ones((N, 1))
        P_ped = residual_precision(sg2 * Kped + sc2 * Bn + se2 * np.eye(N), one)
        P_or = residual_precision(V_true, one)

        # Set the mean excess chi-square for the full oracle score.
        L_or_full = ld_scores(P_or, Xc)
        tau2 = target_excess / np.mean(L_or_full)

        Lc = np.linalg.cholesky(V_true)
        Beta = rng.standard_normal((Mc, reps)) * np.sqrt(tau2)
        Y = Xc @ Beta + Lc @ rng.standard_normal((N, reps))

        V_y = V_true + tau2 * (Xc @ Xc.T)
        for name, Op in [("within-sib FE", M_fe), ("PLDSC pedigree", P_ped),
                         ("PLDSC oracle", P_or)]:
            z2, mu, full, local = matched_scores(Op, Xc, Y, V_true, V_y, wm)
            for scope, L in [("full", full), ("window", local)]:
                a, b = fit(L, mu)
                x = L - L.mean()
                slopes = (x @ z2) / ((x @ x) * tau2)
                se = slopes.std(ddof=1) / np.sqrt(reps)
                print(f"  {kind+f' {nf}x{s}':12s} {name:16s} {scope:6s} "
                      f"{a:12.4f} {b/tau2:10.4f} {slopes.mean():10.4f} ({se:.4f})")


def part3_wall1(rng, cs):
    print("PART 3  Leverage and the windowed FE genotype score (unit noise)")
    print("-" * 78)
    print(f"  {'scenario':22s} {'corr(FE leverage, windowed L_FE)':>34s}")
    for kind, nf, s in [("homog", 120, 2), ("homog", 60, 4), ("admix", 60, 4)]:
        G, chrom = build(kind, rng, cs, nf, s)
        tgt = chrom == 0
        Xc = standardize(G[:, tgt])
        Zoff = standardize(G[:, ~tgt])
        K = (Zoff @ Zoff.T) / Zoff.shape[1]
        B = fam_block(nf, s)
        M = fe_projector(B)
        # per-SNP surviving off-target genetic leverage x_j^T M K M x_j
        MX = M @ Xc
        lev = np.einsum("ij,ij->j", MX, K @ MX) / np.einsum("ij,ij->j", Xc, MX)
        L = ld_scores(M, Xc, windowed_mask(Xc.shape[1]))
        r = np.corrcoef(lev, L)[0, 1]
        print(f"  {kind+f' {nf}x{s}':22s} {r:34.3f}")


def main():
    rng = np.random.default_rng(np.random.PCG64(SEED))
    cs = [80, 80, 80]
    print("PLDSC WITHIN-FAMILY SCORE CHECK")
    print(f"seed={SEED} bitgen=PCG64\n")
    part1_scale_not_confounding(rng, cs)
    part2_slope_calibration(rng, cs)
    part3_wall1(rng, cs)


if __name__ == "__main__":
    main()
