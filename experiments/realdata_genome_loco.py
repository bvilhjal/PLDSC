"""Rotating LOCO structure shares on thinned 1000 Genomes chromosomes.

For each cohort and target chromosome, build the intercept-only precision
from the other chromosomes. Compare ordinary LD scores with the D1 scores
from unit columns of A @ X, where A.T @ A = P_c. Both the +/-1 cM and the
unrestricted scores sum pairs on the target chromosome only. Pool the
per-SNP scores across targets before taking the relative difference.

Run:  python experiments/realdata_genome_loco.py

  --- SCALING to all 22 autosomes ---
Memory is the only constraint, and this demo driver does NOT yet stream: `run()`
loads every requested chromosome's genotypes into `geno` up front. That is fine
for the cached, thinned three chromosomes (~0.5 GB) but would exhaust memory on
22 full autosomes (~10 GB per chromosome at common-SNP density). The genome-wide
run therefore needs one refactor, noted here rather than silently shipped:

  * hold only a THINNED common-SNP fodder subset resident for all 22 chromosomes
    (~50-100k SNPs genome-wide is ample for the GRM; N x N eigendecomposition is
    trivial at N=2504), and
  * stream each target chromosome's full common SNPs in for its LD-score pass,
    then release it (one chromosome resident at a time).

The download is ~15 GB of phase-3 VCFs (chr1 1.1 GB ... chr22 0.2 GB); the
parser/cacher in `realdata_1000g_benchmarks.py` already streams and thins them.
The genetic maps are the SHAPEIT4 GRCh37 maps converted to PLINK format already in
`.scratch_1000g/maps/`. See `download_plan()` for the concrete manifest.
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

from pldsc.genome import (  # noqa: E402
    grm_eigh,
    interpolate_cm,
    pc_whitener,
    read_plink_genetic_map,
    spectral_full_scores,
    standardize,
    structure_share,
    unit_columns,
    windowed_scores,
)
import realdata_1000g_benchmarks as B  # noqa: E402

MAPS = os.path.join(HERE, "..", ".scratch_1000g", "maps")
COHORTS = ("EUR", "AMR", "AMRall", "AFR", "FULL")
WINDOW_CM = 1.0            # LD-score window in genetic distance
GRM_H2 = 0.5              # assumed h2 in the P_c operator
GRM_THIN = 4              # extra thinning of fodder SNPs for the LOCO GRM


def map_path(chrom):
    return os.path.join(MAPS, f"plink.chr{chrom}.GRCh37.map")


def cohort_common(G, mask, pos):
    """Common (MAF>=0.05 in FULL), cohort-polymorphic SNP columns for a cohort."""
    keep = np.flatnonzero(np.minimum(G.mean(0) / 2, 1 - G.mean(0) / 2) >= B.MAF_COMMON)
    Gsub = G[mask][:, keep]
    cm = B._cmask(Gsub)
    return Gsub[:, cm], pos[keep][cm]


def loco_grm_eig(geno, mask, targets, this_chrom):
    """Eigendecomposition of a LOCO GRM: thinned fodder from all but this_chrom."""
    fodder = []
    for c in targets:
        if c == this_chrom:
            continue
        G = geno[c][mask]
        fodder.append(G[:, ::GRM_THIN])
    X = standardize(np.hstack(fodder))
    return grm_eigh(X)


def run(chroms):
    t0 = time.time()
    print("Rotating LOCO structure shares (full = unrestricted within target chromosome)")
    print(f"  chromosomes: {chroms}   window: {WINDOW_CM} cM   P_c h2: {GRM_H2}")
    pop, superpop = B.load_panel()

    geno, posbp, cmpos, samples = {}, {}, {}, None
    for c in chroms:
        s, G, p = B.load_chrom(c)
        if samples is None:
            samples = s
        else:
            assert s == samples, f"sample order mismatch on chr{c}"
        geno[c], posbp[c] = G, p
        mbp, mcm = read_plink_genetic_map(map_path(c))
        cmpos[c] = interpolate_cm(p.astype(float), mbp, mcm)
    masks = B.cohort_masks(samples, pop, superpop)
    print(f"  AMR = CLM, MXL and PUR (N={masks['AMR'].sum()}). "
          f"AMRall includes PEL (N={masks['AMRall'].sum()}).")
    print(f"  loaded {len(chroms)} chromosomes, {len(samples)} samples "
          f"({time.time() - t0:.0f}s)\n")

    # accumulate SNP-weighted structure shares per cohort
    agg = {cn: {"win_o": 0.0, "win_w": 0.0, "full_o": 0.0, "full_w": 0.0, "m": 0}
           for cn in COHORTS}

    header = (f"  {'chr':>4s} {'cohort':>6s} {'M':>7s} {'ord_win':>8s} "
              f"{'struct%win':>11s} {'struct%full':>12s}")
    for target in chroms:
        print(header)
        for cn in COHORTS:
            mask = masks[cn]
            Gc, bp = cohort_common(geno[target], mask, posbp[target])
            cm = interpolate_cm(bp.astype(float),
                                *read_plink_genetic_map(map_path(target)))
            X = standardize(Gc)
            Xn, _ = unit_columns(X)

            w, U = loco_grm_eig(geno, mask, chroms, target)
            Xw_n, _ = unit_columns(pc_whitener(w, U, GRM_H2) @ X)

            o_win = windowed_scores(Xn, cm, WINDOW_CM)
            w_win = windowed_scores(Xw_n, cm, WINDOW_CM)
            o_full = spectral_full_scores(Xn)
            w_full = spectral_full_scores(Xw_n)

            s_win = structure_share(o_win, w_win) * 100
            s_full = structure_share(o_full, w_full) * 100
            m = X.shape[1]
            a = agg[cn]
            a["win_o"] += o_win.sum(); a["win_w"] += w_win.sum()
            a["full_o"] += o_full.sum(); a["full_w"] += w_full.sum()
            a["m"] += m
            print(f"  {target:>4d} {cn:>6s} {m:>7d} {o_win.mean():>8.3f} "
                  f"{s_win:>10.3f}% {s_full:>11.3f}%")
        print()

    print("  === Pooled shares across target chromosomes ===")
    print(f"  {'cohort':>6s} {'M':>8s} {'struct%win':>11s} {'struct%full':>12s}")
    for cn in COHORTS:
        a = agg[cn]
        sw = (a["win_o"] - a["win_w"]) / a["win_o"] * 100
        sf = (a["full_o"] - a["full_w"]) / a["full_o"] * 100
        print(f"  {cn:>6s} {a['m']:>8d} {sw:>10.3f}% {sf:>11.3f}%")
    print(f"\n  runtime {time.time() - t0:.0f}s")
    print("  NOTE: three chromosomes is a demonstration of the machinery; the")
    print("  genome-wide headline needs all 22 autosomes (see download_plan()).")


def download_plan():
    print("Fetch inputs for the thinned cache with")
    print("    python scripts/fetch_1000g.py --chrom {1..22} --maps all --panel --build-cache {1..22}")
    print("S3 v5a VCFs are checked by MD5. EBI v5b uses byte sizes and SHA-256 where recorded.")
    print("The original chr22 VCF was v5b. The chr10 and chr21 releases are unknown.")
    print("The script converts SHAPEIT4 b37 maps to PLINK format.")
    print("The full-density run still needs target streaming. See the module docstring.")


if __name__ == "__main__":
    if "--plan" in sys.argv:
        download_plan()
    else:
        cached = [c for c in (22, 21, 10)
                  if os.path.exists(B.cache_paths(c)[0])
                  or os.path.exists(B.vcf_path(c))]
        run(cached)
