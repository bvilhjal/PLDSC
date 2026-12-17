"""Power of the local-LD interaction in one simulated GWAS (Appendix C.14).

For each discrete-population panel, compute PCs and local LD from sample-RMS
genotypes. Regress each phenotype's squared marginal scores on an intercept,
the squared loading on PC1, and its product with centred local LD. Use the
interaction t as a ranking statistic. Its one-sided threshold is the 95th
percentile across phenotypes on separate environmental-null panels.

ENV shifts the phenotype along PC1. DIR projects that direction onto the
target genotypes and uses the same noise. HET weights target effect variances
by (squared loading / mean squared loading)**kappa before signal rescaling.
Match mean chi-square across arms within a panel. Report uncertainty over
evaluation panels conditional on the fitted threshold.

Run: python experiments/local_adaptation_channel.py
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pldsc.simulate import ar1_haps  # noqa: E402

SEED = 20260719
CHROMS = [400, 600]         # chr0 = target; both feed the GRM
FST = 0.10
RHO = 0.6
REPS_PHENO = 2000           # phenotype replicates per arm per realization


def multipop_freqs(rng, m, fst, npops):
    anc = rng.uniform(0.1, 0.9, m)
    a, b = anc * (1 - fst) / fst, (1 - anc) * (1 - fst) / fst
    return [rng.beta(a, b) for _ in range(npops)]


def simulate(rng, npops, n_pop):
    """Discrete multipop cohort (like wild-population studies)."""
    freqs = [multipop_freqs(rng, m, FST, npops) for m in CHROMS]
    blocks = []
    for g in range(npops):
        h = np.hstack([ar1_haps(rng, np.tile(freqs[c][g], (2 * n_pop, 1)), RHO)
                       for c in range(len(CHROMS))])
        blocks.append(h[0::2] + h[1::2])
    G = np.vstack(blocks)
    chrom = np.concatenate([np.full(m, c) for c, m in enumerate(CHROMS)])
    keep = G.var(0) > 0
    return G[:, keep], chrom[keep]


def windowed_ldscore(X, half=20):
    """ell_j^local = sum_{|k-j|<=half} r_jk^2 (in-sample; no reference panel)."""
    N, M = X.shape
    R = (X.T @ X) / N
    p = np.arange(M)
    mask = (np.abs(p[:, None] - p[None, :]) <= half).astype(float)
    return ((R ** 2) * mask).sum(1)


def fit3(c2, Lc, z2):
    """One interaction statistic per phenotype, with the same design for all."""
    A = np.column_stack([np.ones_like(c2), c2, c2 * Lc])
    pinv = np.linalg.pinv(A)
    coef = pinv @ z2
    resid = z2 - A @ coef
    s2 = np.sum(resid ** 2, axis=0) / (len(c2) - 3)
    return coef[2] / np.sqrt((pinv[2] @ pinv[2]) * s2)


def run_arm(Xc, direction, c2, Lc, kappa, target_chi2, seed):
    """One amplitude-matched arm; returns (t_interaction, mean_chi2).

    direction=None -> HET arm; otherwise a fixed per-individual direction
    (u1 for ENV, its projection into col(Xc) for DIR)."""
    N, Mc = Xc.shape
    rloc = np.random.default_rng(np.random.PCG64(seed))
    if direction is None:
        w = (c2 / c2.mean()) ** kappa
        B = rloc.standard_normal((Mc, REPS_PHENO)) * np.sqrt(w)[:, None]
        Gsig = Xc @ B
        Gsig = Gsig / Gsig.std(0, keepdims=True)
    else:
        Gsig = (direction / direction.std())[:, None]
    Ei = rloc.standard_normal((N, REPS_PHENO))
    Zsig = (Xc.T @ Gsig) / np.sqrt(N)
    Znoise = (Xc.T @ Ei) / np.sqrt(N)
    a = np.sqrt(max(target_chi2 - np.mean(Znoise ** 2), 0.0) / np.mean(Zsig ** 2))
    z2 = (a * Zsig + Znoise) ** 2
    return fit3(c2, Lc, z2), float(np.mean(z2))


def run_setting(label, npops, n_pop, kappa, target_chi2, n_real):
    calibration, t_env, t_dir, t_het, means = [], [], [], [], []
    for r in range(2 * n_real):
        # Disjoint genotype and phenotype streams across panels. Pair ENV and DIR.
        panel, axis, het = np.random.SeedSequence([SEED, npops, n_pop, r]).spawn(3)
        G, chrom = simulate(np.random.default_rng(panel), npops, n_pop)
        Xall = (G - G.mean(0)) / G.std(0)
        Xc = Xall[:, chrom == 0]
        u1 = np.linalg.eigh((Xall @ Xall.T) / Xall.shape[1])[1][:, -1]
        c2 = ((Xc.T @ u1) / np.sqrt(len(Xc))) ** 2
        Lc = windowed_ldscore(Xc)
        Lc -= Lc.mean()
        env, m_env = run_arm(Xc, u1, c2, Lc, kappa, target_chi2, axis)
        if r < n_real:
            calibration.append(env)
            continue
        g_dir = Xc @ np.linalg.lstsq(Xc, u1, rcond=None)[0]
        direction, _ = run_arm(Xc, g_dir, c2, Lc, kappa, target_chi2, axis)
        alt, m_het = run_arm(Xc, None, c2, Lc, kappa, target_chi2, het)
        t_env.append(env)
        t_dir.append(direction)
        t_het.append(alt)
        means.append((m_env, m_het))

    thr = np.quantile(calibration, 0.95)
    def rate(stats):
        rates = np.mean(np.asarray(stats) > thr, axis=1)
        return rates.mean(), rates.std(ddof=1) / np.sqrt(n_real)

    size, se_null = rate(t_env)
    power, se = rate(t_het)
    m_env, m_het = np.mean(means, axis=0)
    print(f"  {label:26s} groups={npops} calibration/test={n_real}/{n_real}"
          f"  thr95={thr:.3f}  ENV={size:.4f} ({se_null:.4f})  DIR={rate(t_dir)[0]:.4f}"
          f"  HET={power:.4f} ({se:.4f})  meanChi2={m_env:.2f}/{m_het:.2f}")
    return dict(label=label, thr=thr, power=power, med_het=float(np.median(t_het)))


def main():
    print("Local-adaptation channel kill-test (report Appendix C.14 scope boundary)")
    print(f"seed={SEED} bitgen=PCG64  chroms={CHROMS}  fst={FST}  rho={RHO}"
          f"  pheno reps={REPS_PHENO}")
    print("arms: ENV (null, rank-1 axis shift) / DIR (projected genetic control) /"
          " HET (loading-dependent variance). Parentheses give panel MCSE at fixed threshold.\n")

    results = []
    # gradient-strength sweep at moderate signal (N=600)
    for kappa in (0.5, 1.0, 2.0):
        results.append(run_setting(f"N600 chi2=2.5 kappa={kappa}", 3, 200,
                                   kappa, 2.5, 24))
    # signal-strength sweep at kappa=1 (N=600)
    for tc in (1.5, 4.0):
        results.append(run_setting(f"N600 chi2={tc} kappa=1", 3, 200, 1.0, tc, 24))
    # Hold the group count fixed, then reproduce the four-group design.
    results.append(run_setting("N1200 chi2=2.5 kappa=1", 3, 400, 1.0, 2.5, 16))
    results.append(run_setting("N1200 chi2=2.5 kappa=1", 4, 300, 1.0, 2.5, 16))
    # strongest setting (the KILL criterion arm)
    results.append(run_setting("N600 chi2=4.0 kappa=2", 3, 200, 2.0, 4.0, 24))

    moderate = next(r for r in results if r["label"] == "N600 chi2=2.5 kappa=1.0")
    strongest = results[-1]
    print("\n" + "=" * 74)
    print("ORIGINAL POWER RULE: PASS = power>=0.80 at N600/chi2=2.5/kappa=1;")
    print("KILL = power<0.50 at chi2=4.0/kappa=2; else MARGINAL.")
    if moderate["power"] >= 0.80:
        verdict = "PASS"
    elif strongest["power"] < 0.50:
        verdict = "KILL"
    else:
        verdict = "MARGINAL"
    print(f"moderate power = {moderate['power']:.2f}   strongest power = "
          f"{strongest['power']:.2f}   ->  VERDICT: {verdict}")


if __name__ == "__main__":
    main()
