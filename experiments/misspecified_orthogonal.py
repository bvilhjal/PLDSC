"""Mean null chi2 under batch effects, GRM thinning and a shared environment.

For six panels per setting, average the SNP-specific null means from M15.
(a) Add variance along a unit batch indicator balanced within populations.
    Its squared projection on the first ten GRM PCs measures how much of
    the batch direction those PCs capture.
(b) Build P_c using every tenth off-chromosome SNP. The true covariance
    uses the full GRM.
(c) In admixed sibships, add a family-shared environmental covariance
    v E_fam to the true covariance. Compare the full and thinned GRMs
    with the oracle based on the true covariance.

Run:  python experiments/misspecified_orthogonal.py
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pldsc._lmm import null_inflation, residual_precision  # noqa: E402
from pldsc.simulate import ar1_haps, simulate_admixture, standardize  # noqa: E402

SEED = 20260719
CHROMS = [150, 600]         # chr0 = target; chr1 = off-chromosome background
N_POP = 150
N_POPS = 3
FST = 0.10
RHO = 0.6
SG2, SE2 = 0.7, 0.3
V_SWING = [0.25, 0.5, 1.0, 2.0]     # v / sigma_e2
PRUNE = 10                          # keep every 10th off-chr SNP in K_pruned
REPS = 6


def multipop_freqs(rng, m, fst, npops):
    anc = rng.uniform(0.1, 0.9, m)
    a, b = anc * (1 - fst) / fst, (1 - anc) * (1 - fst) / fst
    return [rng.beta(a, b) for _ in range(npops)]


def simulate(rng):
    freqs = [multipop_freqs(rng, m, FST, N_POPS) for m in CHROMS]
    blocks = []
    for g in range(N_POPS):
        h = np.hstack([ar1_haps(rng, np.tile(freqs[c][g], (2 * N_POP, 1)), RHO)
                       for c in range(len(CHROMS))])
        blocks.append(h[0::2] + h[1::2])
    G = np.vstack(blocks)
    chrom = np.concatenate([np.full(m, c) for c, m in enumerate(CHROMS)])
    keep = G.var(0) > 0
    return G[:, keep], chrom[keep]


def mean_null_chi2(P, Xc, V_true):
    return float(np.mean(null_inflation(P, Xc, V_true)))


def main():
    print("Mean null chi2 under covariance misspecification")
    print(f"seed={SEED} bitgen=PCG64  reps={REPS}  sigma_g2={SG2} sigma_e2={SE2}")

    # ---- arms (a) and (b): discrete multipop cohort -------------------------
    a_rows = {v: [] for v in V_SWING}
    b_rows = []
    proj_report = []
    for r in range(REPS):
        rng = np.random.default_rng(np.random.PCG64(SEED + 500 + r))
        G, chrom = simulate(rng)
        off, tgt = chrom == 1, chrom == 0
        n = G.shape[0]
        Xc = standardize(G[:, tgt])
        Zoff = standardize(G[:, off])
        K_full = (Zoff @ Zoff.T) / Zoff.shape[1]
        Vc = SG2 * K_full + SE2 * np.eye(n)
        one = np.ones((n, 1))

        # (a) batch axis: first half within each population, centered
        batch = np.zeros(n)
        for g in range(N_POPS):
            lo = g * N_POP
            batch[lo:lo + N_POP // 2] = 1.0
        u = batch - batch.mean()
        u = u / np.linalg.norm(u)
        w, U = np.linalg.eigh(K_full)
        proj = float(np.sum((U[:, -10:].T @ u) ** 2))
        proj_report.append(proj)
        P = residual_precision(Vc, one)
        for v in V_SWING:
            V_true = Vc + v * SE2 * np.outer(u, u)
            a_rows[v].append(mean_null_chi2(P, Xc, V_true))

        # (b) pruned GRM
        Zpr = Zoff[:, ::PRUNE]
        K_pr = (Zpr @ Zpr.T) / Zpr.shape[1]
        P_pr = residual_precision(SG2 * K_pr + SE2 * np.eye(n), one)
        b_rows.append(mean_null_chi2(P_pr, Xc, Vc))

    print("\n(a) BATCH axis (shared microenvironment), squared projection of u onto the")
    print(f"    top-10 GRM eigenvectors = {np.mean(proj_report):.4f}")
    print("    v/sigma_e2:      " + "  ".join(f"{v:<8g}" for v in V_SWING))
    print("    mean null chi2:  " + "  ".join(f"{np.mean(a_rows[v]):<8.3f}"
                                               for v in V_SWING))

    print("\n(b) PRUNED-GRM estimation error (K from every "
          f"{PRUNE}th off-chr SNP; truth uses the full GRM):")
    print(f"    mean null chi2:  {np.mean(b_rows):.3f}   (control with full GRM"
          " would be 1.000)")

    # ---- arm (c): admixed sibships + family-shared environment --------------
    c_oracle, c_full, c_pruned = [], {v: [] for v in V_SWING}, {v: [] for v in V_SWING}
    for r in range(REPS):
        rng = np.random.default_rng(np.random.PCG64(SEED + 9000 + r))
        G, chrom, _ = simulate_admixture(rng, CHROMS, n_indiv=400, fst=0.15,
                                         rho=RHO, families=True, sibs=4)
        keep = G.var(0) > 0
        G, chrom = G[:, keep], chrom[keep]
        off, tgt = chrom == 1, chrom == 0
        n = G.shape[0]
        Xc = standardize(G[:, tgt])
        Zoff = standardize(G[:, off])
        K_full = (Zoff @ Zoff.T) / Zoff.shape[1]
        Vc = SG2 * K_full + SE2 * np.eye(n)
        one = np.ones((n, 1))

        n_fam = n // 4
        F = np.zeros((n, n_fam))
        F[np.arange(n), np.arange(n) // 4] = 1.0
        E_fam = F @ F.T

        Zpr = Zoff[:, ::PRUNE]
        K_pr = (Zpr @ Zpr.T) / Zpr.shape[1]
        P_pr = residual_precision(SG2 * K_pr + SE2 * np.eye(n), one)
        P_full = residual_precision(Vc, one)
        for v in V_SWING:
            V_true = Vc + v * SE2 * E_fam
            c_oracle.append(mean_null_chi2(residual_precision(V_true, one), Xc, V_true))
            c_full[v].append(mean_null_chi2(P_full, Xc, V_true))
            c_pruned[v].append(mean_null_chi2(P_pr, Xc, V_true))

    print("\n(c) FAMILY-SHARED environment on admixed sibships (100 sibships x4):")
    print(f"    oracle (P_c from V_true):            {np.mean(c_oracle):.3f}"
          "   <- must be 1.000")
    print("    v/sigma_e2:      " + "  ".join(f"{v:<8g}" for v in V_SWING))
    print("    full GRM:        " + "  ".join(f"{np.mean(c_full[v]):<8.3f}"
                                               for v in V_SWING))
    print("    pruned GRM:      " + "  ".join(f"{np.mean(c_pruned[v]):<8.3f}"
                                               for v in V_SWING))

    print("Equation M15 depends on covariance errors along tested score directions.")


if __name__ == "__main__":
    main()
