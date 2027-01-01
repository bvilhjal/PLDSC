"""Thorough 1000 Genomes benchmarks for the LD-score decomposition.

Follow-up to the chr22 pilot (`realdata_1000g_structure.py`), whose caveats this
suite is designed to close. Three chromosomes (22, 21, 10), a caching parser
(each VCF is parsed once into `.scratch_1000g/cache/`), and six benchmarks:

  B1  DENSITY x PHYSICAL WINDOW (chr22) -- compare the dense and sparse sets.
  B2  LOCO vs IN-CHROMOSOME GRM (chr22 target) -- compare the chr21+10
      GRM to the chr22 GRM. All other benchmarks use the chr22 GRM.
  B3  PC PROJECTION vs P_c (FULL, chr22) -- compare changes in mean score
      with and without a physical window. Separately measure the concentration
      of the squared HWE-scaled GRM spectrum.
  B4  METRIC SENSITIVITY (chr22) -- P_c at h2 in {0.1, 0.5, 0.9}; the pilot
      claimed insensitivity without checking.
  B5  MAF GRADIENT (chr22) -- per-SNP structure share in MAF bins
      [0.01-0.05, 0.05-0.2, 0.2-0.5], EUR and FULL.
  B6  ANCESTRY GRADIENT (chr22) -- EUR, AMR subset (CLM/MXL/PUR,
      N=262), AFR and FULL,
      each requiring within-cohort variation and MAF >= 0.01.

Caveats carried from the pilot: the cache requires complete, phased
biallelic calls; SNP sets are thinned
(1-in-10 for chr22, 1-in-25 for chr21/10 -- GRM fodder only); P_c uses an
intercept-only design (no covariates) throughout.

Run:  python experiments/realdata_1000g_benchmarks.py
"""
from __future__ import annotations

from contextlib import contextmanager, ExitStack
import gzip
import hashlib
import re
from pathlib import Path
import warnings
import os
import sys
import tempfile
import time

import numpy as np

try:
    import fcntl
except ImportError:
    fcntl = None

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from pldsc.genome import pc_whitener, spectral_full_scores, unit_columns  # noqa: E402
from pldsc.genome import pc_operator as pcov  # noqa: E402,F401 - precision for direct checks

SCRATCH = os.path.join(HERE, "..", ".scratch_1000g")
CACHE = os.path.join(SCRATCH, "cache")
PANEL = os.path.join(SCRATCH, "samples.panel")

MAF_CACHE = 0.01          # MAF floor stored in the cache (full panel)
MAF_COMMON = 0.05         # common-SNP set for cross-cohort comparisons
THIN = {22: 10, 21: 25, 10: 25}
WINDOWS_KB = (100, 250, 1000)


# ---------------------------------------------------------------- data layer

def vcf_path(chrom):
    return os.path.join(SCRATCH, f"ALL.chr{chrom}.vcf.gz")


def cache_paths(chrom):
    t = THIN[chrom]
    return (os.path.join(CACHE, f"chr{chrom}_t{t}_geno.npy"),
            os.path.join(CACHE, f"chr{chrom}_t{t}_pos.npy"),
            os.path.join(CACHE, f"chr{chrom}_t{t}_samples.txt"))


@contextmanager
def chromosome_cache(chrom):
    """Keep the cache generation stable through parsing and any caller reads."""
    paths = cache_paths(chrom)
    os.makedirs(CACHE, exist_ok=True)
    lock = Path(CACHE) / f"chr{chrom}.lock"
    if fcntl is not None:
        # Keep the inode in place so every waiter acquires the same lock.
        with lock.open("a") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            _parse_and_cache(chrom, paths)
            yield paths
    else:
        while True:
            try:
                lock.touch(exist_ok=False)
                break
            except FileExistsError:
                time.sleep(0.05)
        try:
            _parse_and_cache(chrom, paths)
            yield paths
        finally:
            lock.unlink()


def parse_and_cache(chrom):
    with chromosome_cache(chrom):
        pass


def _parse_and_cache(chrom, paths):
    gp, pp, sp = paths
    source = Path(vcf_path(chrom))
    key = Path(gp + ".source")
    complete = all(os.path.isfile(p) for p in (gp, pp, sp))
    previous = key.read_text() if key.exists() else None
    settings = f"thin={THIN[chrom]} maf={MAF_CACHE}"
    if complete and not source.exists():
        if previous is None:
            warnings.warn(f"chr{chrom}: historical cache without a source VCF digest", stacklevel=2)
        elif not re.fullmatch(r"sha256=[0-9a-f]{64} " + re.escape(settings), previous):
            raise ValueError(f"chr{chrom}: incomplete or incompatible cache. Restore {source} to rebuild it.")
        return
    digest = hashlib.sha256()
    with source.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
        identity = f"sha256={digest.hexdigest()} {settings}"
        if complete and previous == identity:
            return
        t0 = time.time()
        thin_every = THIN[chrom]
        kept_lines, pos = [], []
        # Parse the hashed stream: the path may be replaced meanwhile.
        stream.seek(0)
        with gzip.open(stream, "rt") as f:
            samples = None
            n_seen = 0
            for line in f:
                if line.startswith("##"):
                    continue
                if line.startswith("#"):
                    samples = line.rstrip("\n").split("\t")[9:]
                    continue
                tab = line.find("\t")
                p1 = line.find("\t", tab + 1)
                p2 = line.find("\t", p1 + 1)
                p3 = line.find("\t", p2 + 1)
                p4 = line.find("\t", p3 + 1)
                ref = line[p2 + 1:p3]
                alt = line[p3 + 1:p4]
                if len(ref) != 1 or len(alt) != 1 or alt == ".":
                    continue
                n_seen += 1
                if n_seen % thin_every:
                    continue
                kept_lines.append(line)
                pos.append(int(line[tab + 1:p1]))
    n, m = len(samples), len(kept_lines)
    G = np.empty((n, m), dtype=np.float32)
    dosages = {"0|0": 0.0, "0|1": 1.0, "1|0": 1.0, "1|1": 2.0}
    for j, line in enumerate(kept_lines):
        fields = line.rstrip("\n").split("\t")
        if len(fields) != 9 + n or fields[8].split(":", 1)[0] != "GT":
            raise ValueError(f"chr{chrom}:{pos[j]}: expected GT first in FORMAT and {n} sample fields")
        try:
            G[:, j] = [dosages[gt.split(":", 1)[0]] for gt in fields[9:]]
        except KeyError as e:
            raise ValueError(f"chr{chrom}:{pos[j]}: unsupported GT {e.args[0]!r}; expected a phased biallelic call") from None
    p = G.mean(0) / 2.0
    maf = np.minimum(p, 1 - p)
    keep = maf >= MAF_CACHE
    G, pos = G[:, keep], np.array(pos, dtype=np.int64)[keep]
    # Stage all writes before invalidating the old generation. The marker
    # refuses a partial generation if replacement stops before the new key.
    with ExitStack() as cleanup:
        staged = []
        for path, value in ((key, "building"), (gp, G), (pp, pos), (sp, "\n".join(samples)), (key, identity)):
            path = Path(path)
            as_text = isinstance(value, str)
            with tempfile.NamedTemporaryFile(mode="w" if as_text else "wb", dir=path.parent,
                                             prefix=path.name + ".", delete=False) as fh:
                cleanup.callback(Path(fh.name).unlink, missing_ok=True)
                staged.append((fh.name, path))
                if as_text:
                    fh.write(value)
                else:
                    np.save(fh, value)
        for tmp, dest in staged:
            os.replace(tmp, dest)
    print(f"  [cache] chr{chrom}: {n_seen} SNP lines, kept {G.shape[1]} "
          f"(1-in-{thin_every}, MAF>={MAF_CACHE}), {time.time()-t0:.0f}s")


def load_chrom(chrom):
    with chromosome_cache(chrom) as paths:
        return read_cache(chrom, paths)


def read_cache(chrom, paths):
    """Read a stable cache under the caller's chromosome lock."""
    gp, pp, sp = paths
    with open(sp) as fh:
        samples = fh.read().splitlines()
    G, positions = np.load(gp), np.load(pp)
    if positions.ndim != 1 or G.shape != (len(samples), len(positions)):
        raise ValueError(f"chr{chrom}: cache shape mismatch: genotypes {G.shape}, "
                         f"{len(samples)} samples, positions {positions.shape}")
    return samples, G, positions


def load_panel():
    pop, superpop = {}, {}
    with open(PANEL) as f:
        cols = f.readline().strip().split("\t")
        i_s, i_p, i_sp = cols.index("sample"), cols.index("pop"), cols.index("super_pop")
        for line in f:
            parts = line.rstrip("\n").split("\t")
            pop[parts[i_s]] = parts[i_p]
            superpop[parts[i_s]] = parts[i_sp]
    return pop, superpop


# ---------------------------------------------------------------- operators

def std(G):
    p = G.mean(0) / 2.0
    s = np.sqrt(2.0 * p * (1.0 - p))
    s = np.where(s == 0, 1.0, s)
    return (G.astype(np.float64) - 2.0 * p) / s


def eigh_grm(X):
    K = (X @ X.T) / X.shape[1]
    return np.linalg.eigh(K)


def project(X, U, k):
    Uk = U[:, ::-1][:, :k]
    return X - Uk @ (Uk.T @ X)


def ld_scores(X, pos, windows_kb=(), block=1000):
    """Squared correlations on chr22, unrestricted ('full') and windowed.

    For D1, supply A @ X with A.T @ A = P_c. Normalize after transformation.
    """
    M = X.shape[1]
    Xn, dead = unit_columns(X)
    out = {"full": np.zeros(M), "n_excluded": int(dead.sum())}
    for w in windows_kb:
        out[w] = np.zeros(M)
    if not windows_kb and M > X.shape[0]:
        out["full"] = spectral_full_scores(Xn)   # sample Gram, the smaller axis
        return out
    for lo in range(0, M, block):
        hi = min(M, lo + block)
        R2 = (Xn[:, lo:hi].T @ Xn) ** 2
        out["full"][lo:hi] = R2.sum(1)
        for jj in range(lo, hi):
            for w in windows_kb:
                w0 = np.searchsorted(pos, pos[jj] - w * 1000, "left")
                w1 = np.searchsorted(pos, pos[jj] + w * 1000, "right")
                out[w][jj] += R2[jj - lo, w0:w1].sum()
    return out


def _cmask(Gc, min_maf=0.01):
    """Boolean mask of cohort-polymorphic variants (guards zero-variance cols)."""
    p = Gc.mean(0) / 2.0
    maf = np.minimum(p, 1 - p)
    # An all-heterozygote column has MAF 0.5 but no defined correlation.
    return (maf >= min_maf) & (Gc.min(0) < Gc.max(0))


def pc_score(X, w, U, k=10):
    Uk = U[:, ::-1][:, :k]
    lam = w[::-1][:k]
    # HWE scaling need not give sample variance one. Normalize the small
    # projection matrix instead of making another copy of the panel.
    norm2 = np.einsum("ij,ij->j", X, X)
    c2 = (X.T @ Uk) ** 2 / np.where(norm2 > 0, norm2, 1.0)[:, None]
    return (lam[None, :] / lam.sum() * c2).sum(1)


def shares(scores_o, scores_w, key):
    so, sw = scores_o[key], scores_w[key]
    fo, fw = scores_o["full"], scores_w["full"]
    return (fo.mean(), fw.mean(), (fo - fw).mean() / fo.mean() * 100,
            (so.mean() - sw.mean()) / so.mean() * 100)


def cohort_masks(samples, pop, superpop):
    """AMR is the historical CLM/MXL/PUR subset. AMRall includes PEL as well."""
    pops = np.array([pop[s] for s in samples])
    sps = np.array([superpop[s] for s in samples])
    return {
        "EUR": sps == "EUR",
        "AMR": np.isin(pops, ["CLM", "MXL", "PUR"]),
        "AMRall": sps == "AMR",
        "AFR": sps == "AFR",
        "FULL": np.ones(len(samples), bool),
    }


def sparse_subset(pos, min_gap_bp=13000):
    keep, last = [], -10**18
    for j, p in enumerate(pos):
        if p - last >= min_gap_bp:
            keep.append(j)
            last = p
    return np.array(keep)


# ---------------------------------------------------------------- benchmarks

def bench_B1(G, pos, masks):
    print("\n== B1  DENSITY x PHYSICAL WINDOW (chr22; SNP set MAF>=0.05 FULL) ==")
    keep = np.flatnonzero(_cmask(G, MAF_COMMON))
    sparse = keep[sparse_subset(pos[keep])]
    print(f"  dense: {len(keep)} SNPs (~{int(np.median(np.diff(pos[keep]))/1000)} kb); "
          f"sparse: {len(sparse)} SNPs (~{int(np.median(np.diff(pos[sparse]))/1000)} kb)")
    print(f"  {'cohort':6s} {'density':7s} {'full_ord':>9s} {'full_wht':>9s} "
          f"{'struct%full':>11s} {'struct%250kb':>12s}")
    for cname in ("EUR", "FULL"):
        for dname, idx in (("dense", keep), ("sparse", sparse)):
            Gsub = G[masks[cname]][:, idx]
            cm = _cmask(Gsub)
            Gc, pc = Gsub[:, cm], pos[idx][cm]
            X = std(Gc)
            w, U = eigh_grm(X)
            so = ld_scores(X, pc, WINDOWS_KB)
            sw = ld_scores(pc_whitener(w, U, 0.5) @ X, pc, WINDOWS_KB)
            fo, fw, sfull, s250 = shares(so, sw, 250)
            print(f"  {cname:6s} {dname:7s} {fo:9.2f} {fw:9.2f} {sfull:10.3f}% {s250:11.3f}%")


def bench_B2(G, pos, masks, loco_grm):
    print("\n== B2  LOCO (chr21+10 GRM) vs IN-CHROMOSOME GRM (chr22 target) ==")
    keep = np.flatnonzero(_cmask(G, MAF_COMMON))
    print(f"  {'cohort':6s} {'GRM':12s} {'full_wht':>9s} {'struct%full':>11s} "
          f"{'struct%250kb':>12s}")
    for cname in ("EUR", "FULL"):
        Gsub = G[masks[cname]][:, keep]
        cm = _cmask(Gsub)
        Gc, pc = Gsub[:, cm], pos[keep][cm]
        X = std(Gc)
        so = ld_scores(X, pc, (250,))
        for gname, (w, U) in (("in-chrom", eigh_grm(X)), ("LOCO", loco_grm[cname])):
            sw = ld_scores(pc_whitener(w, U, 0.5) @ X, pc, (250,))
            fo, fw, sfull, s250 = shares(so, sw, 250)
            print(f"  {cname:6s} {gname:12s} {fw:9.2f} {sfull:10.3f}% {s250:11.3f}%")


def bench_B3(G, pos, masks):
    print("\n== B3  PC PROJECTION vs P_c (FULL, chr22, same-chromosome GRM) ==")
    keep = np.flatnonzero(_cmask(G, MAF_COMMON))
    Gc, pc = G[masks["FULL"]][:, keep], pos[keep]
    X = std(Gc)
    w, U = eigh_grm(X)
    so = ld_scores(X, pc, (250,))
    sw = ld_scores(pc_whitener(w, U, 0.5) @ X, pc, (250,))
    fo, fw = so["full"].mean(), sw["full"].mean()
    wo, ww = so[250].mean(), sw[250].mean()
    print("  Mean score change relative to P_c (h2=0.5)")
    print("  operator            full_mean  full_change  250kb_change")
    for k in (2, 5, 10, 20, 50):
        sp = ld_scores(project(X, U, k), pc, (250,))
        full = (fo - sp["full"].mean()) / (fo - fw) * 100
        win = (wo - sp[250].mean()) / (wo - ww) * 100
        print(f"  project top-{k:<3d} PCs {sp['full'].mean():9.2f} {full:10.1f}% {win:11.1f}%")

    # The squared Frobenius norm of the HWE GRM is sum(w**2). D2 instead
    # uses the correlation GRM, and neither spectrum measures the D1 change.
    capture = np.cumsum(w[::-1]**2)
    capture /= capture[-1]
    print("  Unrestricted chr22 HWE GRM, fraction of sum of squared eigenvalues")
    print("   " + "  ".join(f"top-{k}: {capture[k-1]*100:.1f}%" for k in (1, 2, 5, 10, 20, 50, 100)))


def bench_B4(G, pos, masks):
    print("\n== B4  METRIC SENSITIVITY: P_c at h2 in {0.1, 0.5, 0.9} (chr22) ==")
    keep = np.flatnonzero(_cmask(G, MAF_COMMON))
    for cname in ("EUR", "FULL"):
        Gsub = G[masks[cname]][:, keep]
        cm = _cmask(Gsub)
        Gc, pc = Gsub[:, cm], pos[keep][cm]
        X = std(Gc)
        w, U = eigh_grm(X)
        so = ld_scores(X, pc, (250,))
        line = f"  {cname:6s}"
        for h2 in (0.1, 0.5, 0.9):
            sw = ld_scores(pc_whitener(w, U, h2) @ X, pc, (250,))
            _, _, sfull, s250 = shares(so, sw, 250)
            line += f"   h2={h2}: full {sfull:.1f}% / win {s250:.1f}%"
        print(line)


def bench_B5(G, pos, masks):
    print("\n== B5  MAF GRADIENT of the structure share (chr22) ==")
    bins = ((0.01, 0.05), (0.05, 0.2), (0.2, 0.5))
    for cname in ("EUR", "FULL"):
        Gc = G[masks[cname]]
        p = Gc.mean(0) / 2.0
        maf = np.minimum(p, 1 - p)
        keep = _cmask(Gc, MAF_CACHE)
        Gk, mafk = Gc[:, keep], maf[keep]
        X = std(Gk)
        w, U = eigh_grm(X)
        so = ld_scores(X, pos[keep], ())
        sw = ld_scores(pc_whitener(w, U, 0.5) @ X, pos[keep], ())
        share_j = (so["full"] - sw["full"]) / so["full"]
        line = f"  {cname:6s}"
        for lo, hi in bins:
            b = (mafk >= lo) & (mafk < hi)
            line += f"   MAF[{lo},{hi}): {np.mean(share_j[b])*100:.0f}% (n={b.sum()})"
        print(line)


def bench_B6(G, pos, masks):
    print("\n== B6  ANCESTRY GRADIENT (chr22, MAF>=0.05 FULL, >=0.01 in cohort) ==")
    keep = np.flatnonzero(_cmask(G, MAF_COMMON))
    print(f"  {'cohort':6s} {'N':>5s} {'lambda1':>8s} {'struct%full':>11s} "
          f"{'struct%250kb':>12s} {'corr(struct,PC10)':>17s}")
    print("  AMR subset includes CLM, MXL and PUR only.")
    for cname in ("EUR", "AMR", "AFR", "FULL"):
        Gsub = G[masks[cname]][:, keep]
        cm = _cmask(Gsub)
        Gc, pc = Gsub[:, cm], pos[keep][cm]
        X = std(Gc)
        w, U = eigh_grm(X)
        so = ld_scores(X, pc, (250,))
        sw = ld_scores(pc_whitener(w, U, 0.5) @ X, pc, (250,))
        _, _, sfull, s250 = shares(so, sw, 250)
        struct_j = so["full"] - sw["full"]
        c = np.corrcoef(struct_j, pc_score(X, w, U))[0, 1]
        print(f"  {cname:6s} {X.shape[0]:5d} {w[-1]:8.1f} {sfull:10.3f}% "
              f"{s250:11.3f}% {c:17.5f}")


def main():
    t0 = time.time()
    print("1000G chr22 decomposition (full = unrestricted within chr22)")
    print("GRM from chr22 except B2 LOCO. D1 h2=0.5 except B4. Windows are +/- kb.")
    pop, superpop = load_panel()
    samples, G22, pos22 = load_chrom(22)
    assert np.all(np.diff(pos22) > 0)
    masks = cohort_masks(samples, pop, superpop)
    print(f"  chr22 loaded: {G22.shape[1]} SNPs x {G22.shape[0]} samples "
          f"({time.time()-t0:.0f}s)")

    # LOCO GRMs from chr21+chr10 (sample order reconciled by name)
    s21, G21, _ = load_chrom(21)
    s10, G10, _ = load_chrom(10)
    assert s21 == s10 == samples, "sample order mismatch across chromosomes"
    loco_grm = {}
    for cname in ("EUR", "FULL"):
        m = masks[cname]
        Xl = std(np.hstack([G21[m], G10[m]]))
        loco_grm[cname] = eigh_grm(Xl)
        del Xl
    print(f"  LOCO GRMs built ({time.time()-t0:.0f}s)")

    bench_B1(G22, pos22, masks)
    bench_B2(G22, pos22, masks, loco_grm)
    bench_B3(G22, pos22, masks)
    bench_B4(G22, pos22, masks)
    bench_B5(G22, pos22, masks)
    bench_B6(G22, pos22, masks)
    print(f"\nTotal runtime {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
