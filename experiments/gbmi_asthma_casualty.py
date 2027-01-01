"""The GBMI asthma casualty: rho from the ancestry metas, then h2 on two scores (STRATEGY step 3)

GBMI estimated SNP-heritability from its all-biobank meta-analyses with LDSC
and UK Biobank LD scores. Asthma: h2_SNP = 0.0867 on the liability
scale, on 153,763 cases and 1,647,022 controls (Zhou et al. 2022, Table S9,
doi 10.1016/j.xgen.2022.100192). The 0.085 quoted by Tsuo et al. 2022
(doi 10.1016/j.xgen.2022.100212, reference 56) is the SBayesS estimate of
Wang et al. (doi 10.1016/j.xgen.2022.100241). The population prevalence is the
pooled sample prevalence, 0.0854. This script compares
heritability estimates using EUR and meta LD scores on the real asthma meta.
It estimates rho from GBMI's single-ancestry
metas, as STRATEGY step 3 asks, instead of bracketing it.

Data. GBMI release 052021, asthma, six files: the all-biobank meta (ALL) and
the EUR, AFR, EAS, AMR and SAS metas, from gbmi-sumstats.s3.amazonaws.com, in
.scratch_gbmi/asthma/ (gitignored; sha256 values in SHA256 below). They are
GRCh38 and joined to the 1000G scores by rsID only. LD scores: the genome-wide
1000G cache that multiancestry_genome_kappa.py writes (run it first). It holds
1.36M regression variants and the 5 x 5 within- and cross-ancestry scores,
over a reference of M = 1,664,534 variants.

Method, fixed before the GBMI files were read (2026-10-08):

  Variants. Biallelic SNPs whose rsID occurs once in the file, dropping GBMI's
  is_strand_flip and is_diff_AF_gnomAD flags. A stratum's (REF, ALT) must equal
  the ALL file's or be its swap, in which case z is negated; anything else is
  dropped. Regression variants: EUR MAF >= 0.05 in 1000G, outside the MHC
  (chr6:25-34 Mb), polymorphic in every panel the regression uses, and
  chi2 <= max(80, 0.001 times the file's median effective N among the
  currently eligible SNPs) in every file it uses.

  Sample size. Per variant and file, N is the effective N implied by the
  standard error, N = 4 / (se^2 * 2 p (1 - p)), with p the file's own meta
  allele frequency. Totals of N_case and N_ctrl would overstate the N of a
  meta whose biobanks differ in case fraction. h2 is therefore on the
  observed scale at P = 0.5. It is converted to the liability scale only for
  the comparison with GBMI, using K = 153,763 / 1,800,785, GBMI's choice.

  Regressions. chi2_j ~ a + b (N_j l_j) gives h2 = b M. z_aj z_bj ~ a + b
  (sqrt(N_aj N_bj) l^ab_j) gives the genetic covariance g_ab = b M. Then
  rho_ab = g_ab / sqrt(h2_a h2_b), on the standardized scale MA2 uses. Weights
  are 1 / max(l, 1), with l the regression's own within score, or the
  geometric mean of the two for a cross regression. The intercept is free.
  SEs come from a 200-block jackknife over contiguous genomic intervals. The
  estimated rho values are refitted on those same deletions when computing the
  meta-score and paired differences. Eligibility and LD reference scores are
  held fixed; their uncertainty is not captured by these SEs.

  rho used in MA2. A pair's estimate is used, clipped to [-1, 1], when both
  strata have an h2 z-score > 4. Otherwise that pair uses a common sensitivity
  value at 0.6, 0.8, or the largest value yielding positive-semidefinite full
  and delete-block correlation matrices. The old 1.0 upper point is invalid
  when combined with the estimated EUR–EAS correlation.

  The casualty. The ALL file's chi2 is regressed on N_j l^EUR_j (what GBMI
  did, with a 1000G EUR score in place of the UKB one) and on N_j L_j. Here
  L_j is MA2 with inverse-variance weights from the per-variant stratum N,
  the 1000G variances, the rho above and eta = 1. N_j is the ALL file's N.
  Both fits use the same variants, weights and blocks. Regression variants
  must also appear in the EUR stratum file.

Pre-stated rules:

  C1 (STRATEGY step 3's gate). CASUALTY if |h2_meta - h2_EUR| > 2 SE(h2_EUR),
     with the jackknife SE of the EUR-score estimate, at the rho actually used.
     Otherwise this becomes a practice note (STRATEGY section 7).
  C2 (does MA6 predict it?). Descriptive check: the observed ratio
     h2_EUR / h2_meta should lie within 2 paired-jackknife SEs of the kappa
     that single_reference_bias predicts from the same L, l^EUR, N_j and
     weights.

Everything else is descriptive: per-stratum h2, the full rho matrix, the
rho brackets, the ALL-file coverage check (strata N summed over the ALL N),
the N_j = sum-of-strata row, and the liability-scale comparison with GBMI's
0.0867. That comparison cannot be exact. GBMI's LD scores were UKB-based and
denser, and its N convention is not stated.

Run:  python -I experiments/gbmi_asthma_casualty.py
Historical caches without map/source provenance require --allow-legacy-scores.
Use --shape-out FILE for the subsequent fixed-rho, held-out chromosome pilot.

Outcome (2026-10-08, 110 s; report Table B.7). 953,596
regression SNPs. Strata N sum to the ALL N (median ratio 1.011).

  Per stratum, h2 z is 10.7 for EUR and 9.4 for EAS. AFR (2.1), SAS (3.4)
  and AMR (0.4) fall below four, so only EUR-EAS enters the score at its
  estimated rho = 0.755
  (SE 0.046). The other pairs are bracketed. Their point estimates
  (EUR-AFR 0.73, EUR-SAS 0.83) fall inside the bracket.
  C1 NOT MET ROBUSTLY. h2_EUR is 0.133 (SE 0.012). h2_meta is 0.159 / 0.156 /
     0.154 at valid brackets 0.6 / 0.8 / 0.901. The shift is 2.2 / 1.9 / 1.8 SE(h2_EUR),
     so at the central bracket asthma is a practice note. The shift itself is
     +0.023 with a paired SE of 0.0023 after propagating rho. The gate's SE is mostly
     genome-wide noise that the two estimates share.
  C2 consistent (ratio 0.852 vs kappa 0.850). Table C4 shows the check is
     nearly mechanical: the two regressors correlate 0.9965.

Post hoc (Table C4): the composition-weighted mean of the per-stratum h2,
each on its own ancestry's score, is 0.154 (SE 0.012). That matches h2_meta
(0.156) and is about 16% above our 1000 Genomes EUR fit (0.133).
GBMI used UK Biobank LD scores for its estimate of 0.0867. We could
not verify the precise LD subset or sample-size convention. These results do not establish calibration
of either score against the true heritability.
"""
from __future__ import annotations

import gzip
import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
from statistics import NormalDist

import allelign
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from pldsc.multiancestry import meta_ld_scores, meta_weights, single_reference_bias  # noqa: E402
import multiancestry_genome_kappa as GK  # noqa: E402
from q_model import correlation  # noqa: E402

GBMI_DIR = os.path.join(ROOT, ".scratch_gbmi", "asthma")
PATTERN = "Asthma_Bothsex_{}inv_var_meta_GBMI_052021_nbbkgt1.txt.gz"
STRATA = {"ALL": "", "EUR": "eur_", "AFR": "afr_", "EAS": "eas_", "SAS": "sas_", "AMR": "amr_"}
SHA256 = {                          # the 2026-10-08 download, recorded before the first run
    "ALL": "eba2007927274725e05d8f77049fab14e9f29b6d308df52049e8c7b873499591",
    "EUR": "83fec73908cebc20ec896597b36c9aee47527bd90aceaabf82154d18df682a88",
    "AFR": "80d59a041dc78eefba9576e145e86394abddbc8b23eb0177ebf7a73e8c9fec7b",
    "EAS": "3c24d2df1fb0149502c472b047f937e8a4f88d3b2f3116551989c5436f516f86",
    "SAS": "f29d8d8c51cdf0c3b714363fb980aaeca082001733f0ed346ef2d9d04179028e",
    "AMR": "aa3ea725321f3d22a354b2e42a5caeaec1f6ea7b803f181e81a4e1e1918dbe98",
}
ANC = GK.ANCESTRIES                 # EUR AFR EAS SAS AMR (score-cache order)
E = 0
N_CASES, N_TOTAL = 153_763, 153_763 + 1_647_022
H2_GBMI = 0.0867
Z_MIN = 4.0
RHO_BRACKET = (0.6, 0.8, 1.0)
N_BLOCKS = 200


# -------------------------------------------------------------------- data

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def load_scores(*, allow_legacy=False):
    """Load only caches bound to the current panel, maps and scoring source."""
    chroms = list(range(1, 23))
    got = {k: GK.sha256(f"{GK.BFILE}.{k}") for k in GK.CHECKSUMS}
    data_sha = hashlib.sha256("".join(got[k] for k in sorted(got)).encode()).hexdigest()
    ds = []
    legacy = []
    for c in chroms:
        d = np.load(os.path.join(GK.OUT, f"chr{c}.npz"), allow_pickle=False)
        cfg = str(d["config"])
        if cfg != GK.config(data_sha, c):
            if not allow_legacy or cfg != GK.legacy_config(data_sha):
                raise ValueError(f"chr{c} score cache does not match current inputs, map and source; "
                                 "rebuild with experiments/multiancestry_genome_kappa.py "
                                 "or explicitly use --allow-legacy-scores for historical caches")
            legacy.append(c)
        j = len(d["pos"])
        a = len(ANC)
        if (d["scores"].shape != (a, a, j) or d["available"].shape != (a, j)
                or d["variances"].shape != (a, j) or d["maf"].shape != (a, j)
                or d["rsid"].shape != (j,) or np.any(np.diff(d["pos"]) < 0)
                or int(d["n_reference"]) < j):
            raise ValueError(f"chr{c} score cache has inconsistent dimensions or ordering")
        ds.append(d)
    if legacy:
        print("  [warning] legacy score caches have unverified map and source provenance: "
              + ", ".join(map(str, legacy)))
    D = GK.pooled(ds, chroms)
    D["M"] = sum(int(d["n_reference"]) for d in ds)
    if np.unique(D["rsid"]).size != D["rsid"].size:
        raise ValueError("reference score cache contains duplicated rsIDs")
    return D


def read_gbmi(path, index):
    """Read cached variants with allelign, retaining the pre-stated GBMI rules."""
    # GBMI files are large. Select reference IDs while streaming, and retain
    # all their rows so allelign can remove duplicates even when one copy has
    # a failing GBMI-specific flag. The flags are not allelign fields.
    flags, seen, duplicates = [], set(), set()
    with tempfile.TemporaryDirectory(prefix="pldsc-gbmi-") as tmp:
        selected = os.path.join(tmp, "selected.tsv")
        with gzip.open(path, "rt") as source, open(selected, "w") as out:
            header = source.readline()
            fields = header.rstrip("\r\n").split("\t")
            c = {k: fields.index(k) for k in ("rsid", "REF", "ALT", "is_strand_flip", "is_diff_AF_gnomAD")}
            out.write(header)
            for line in source:
                rs = line.split("\t", c["rsid"] + 1)[c["rsid"]]
                j = index.get(rs)
                if j is None:
                    continue
                if j in seen:
                    duplicates.add(j)
                seen.add(j)
                f = line.rstrip("\r\n").split("\t")
                flags.append(len(f[c["REF"]]) == 1 and len(f[c["ALT"]]) == 1
                             and f[c["is_strand_flip"]] != "yes" and f[c["is_diff_AF_gnomAD"]] != "yes")
                out.write(line)
        # The experiment's N is derived below, not from GBMI's pooled case and
        # control counts. The temporary constant N permits ordinary file QC.
        ss = allelign.read_sumstats(selected, ea="ALT", oa="REF", beta="inv_var_meta_beta",
                                    se="inv_var_meta_sebeta", eaf="all_meta_AF", n_eff=1.0)
    if len(ss) != len(flags):
        raise ValueError("GBMI row selection and allelign parsing disagree")
    keep, _ = allelign.qc_sumstats(ss, min_n_ratio=1.0, min_maf=0.0, min_info=0.0)
    p = ss.eaf
    keep &= np.asarray(flags, dtype=bool) & np.isfinite(p) & (p > 0) & (p < 1)
    ss = ss.subset(keep)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        ss.n_eff = 4.0 / (ss.se * ss.se * 2.0 * ss.eaf * (1.0 - ss.eaf))
    ss = ss.subset(np.isfinite(ss.n_eff) & (ss.n_eff > 0))
    ss.parse_log["n_eff_source"] = "GBMI SE and allele-frequency formula"
    rows = np.fromiter((index[rs] for rs in ss.id), dtype=np.int64, count=len(ss))
    return rows, ss, len(duplicates)


def load_gbmi(D):
    index = {rs: j for j, rs in enumerate(D["rsid"])}
    J = D["rsid"].size
    Z = np.full((len(STRATA), J), np.nan)
    N = np.zeros((len(STRATA), J))
    ref0 = alt0 = reference = all_rows = None
    for s, (name, tok) in enumerate(STRATA.items()):
        path = os.path.join(GBMI_DIR, PATTERN.format(tok))
        t0 = time.time()
        rows, ss, ndup = read_gbmi(path, index)
        if name == "ALL":
            ref0, alt0 = np.full(J, ""), np.full(J, "")
            ref0[rows], alt0[rows] = ss.oa, ss.ea
            # The score cache is GRCh37, while the GWAS is GRCh38. The
            # historical protocol deliberately joins on unique rsID only.
            reference = ss.as_variants()
            reference.pos = np.zeros(len(ss), dtype=np.int64)
            reference.freeze()
            all_rows = rows.copy()
            Z[s, rows], N[s, rows] = ss.z, ss.n_eff
        else:
            same = (ref0[rows] == ss.oa) & (alt0[rows] == ss.ea)
            swap = (ref0[rows] == ss.ea) & (alt0[rows] == ss.oa)
            # The pre-stated protocol permits direct or swapped alleles,
            # including palindromic pairs, but not strand complementation.
            ok = same | swap
            h = allelign.harmonize(ss.subset(ok), reference, drop_ambiguous=False)
            rows = all_rows[h.var_index]
            Z[s, rows], N[s, rows] = h.beta / h.se, h.n_eff
        print(f"  [gbmi] {name}: {rows.size} variants at the 1000G regression set "
              f"({ndup} duplicated rsIDs dropped), median N {np.median(N[s, rows]):.0f} ({time.time() - t0:.0f}s)")
    return Z, N


# ------------------------------------------------------------- regressions

def block_stats(x, y, w, blocks):
    """Per-block WLS sufficient statistics for y ~ a + b x: (B, 5)."""
    cols = np.stack([w, w * x, w * y, w * x * x, w * x * y], axis=1)
    return np.add.reduceat(cols, blocks, axis=0)


def block_stats_at_indices(x, y, w, indices, edges):
    """WLS sums on the same genomic deletions as a different SNP subset."""
    group = np.searchsorted(edges[1:-1], indices, side="right")
    B = len(edges) - 1
    return np.stack([np.bincount(group, weights=v, minlength=B)
                     for v in (w, w*x, w*y, w*x*x, w*x*y)], axis=1)


def varying_predictor_deletions(x, y, w, starts, derivatives, deltas):
    """Delete-block WLS slopes when a fitted predictor changes per deletion.

    ``derivatives[k]`` is dx/d(rho_k) and ``deltas[b,k]`` is the change in
    that fitted correlation after deleting block b. Block sufficient sums avoid
    constructing and fitting a full predictor for every deletion.
    """
    base = block_stats(x, y, w, starts)
    kept = base.sum(axis=0) - base
    sw, sx, sy, sxx, sxy = kept.T
    def kept_sum(v):
        s = np.add.reduceat(v, starts)
        return s.sum() - s
    for k, dk in enumerate(derivatives):
        delta = deltas[:, k]
        sx = sx + delta * kept_sum(w * dk)
        sxy = sxy + delta * kept_sum(w * dk * y)
        sxx = sxx + 2.0 * delta * kept_sum(w * x * dk)
        for l in range(k + 1):
            sxx = sxx + (1.0 if l == k else 2.0) * delta * deltas[:, l] * kept_sum(w * dk * derivatives[l])
    return (sw * sxy - sx * sy) / (sw * sxx - sx * sx)


def largest_psd_bracket(rho, usable, rho_deleted=None):
    """Largest shared unknown correlation valid for the full and delete fits."""
    matrices = [rho]
    if rho_deleted is not None and np.all(np.isfinite(rho_deleted[:, usable])):
        matrices.extend(rho_deleted)
    matrices = np.asarray(matrices)

    def margin(r):
        return np.linalg.eigvalsh(np.where(usable, matrices, r))[:, 0].min()

    def feasible(r):
        return margin(r) >= -1e-12

    low = next((v for v in np.linspace(1., -1., 201) if feasible(v)), None)
    if low is None:
        # The minimum eigenvalue is concave in the common entry. Find its
        # maximum when a narrow feasible interval falls between grid points.
        left, right = -1., 1.
        for _ in range(64):
            step = (right - left) / 3.
            a, b = left + step, right - step
            if margin(a) < margin(b):
                left = a
            else:
                right = b
        low = (left + right) / 2.
        if not feasible(low):
            raise ValueError("no valid uniform bracket for the estimated correlations")
    if low == 1.0:
        return 1.0
    high = 1.0
    for _ in range(50):
        mid = (low + high) / 2.0
        if feasible(mid):
            low = mid
        else:
            high = mid
    return float(low)


def slope_full_and_deleted(S):
    """Slope and intercept from the full sums and from each delete-one-block sum."""
    def solve(T):
        sw, sx, sy, sxx, sxy = T[..., 0], T[..., 1], T[..., 2], T[..., 3], T[..., 4]
        b = (sw * sxy - sx * sy) / (sw * sxx - sx * sx)
        return b, (sy - b * sx) / sw
    tot = S.sum(axis=0)
    return solve(tot), solve(tot[None, :] - S)


def jk_se(full, deleted):
    B = deleted.shape[0]
    return float(np.sqrt((B - 1) / B * np.sum((deleted - deleted.mean()) ** 2)))


def block_starts(n, n_blocks=N_BLOCKS):
    return np.linspace(0, n, min(n_blocks, n) + 1).astype(int)[:-1]


def chi2_ok(Z, N, s, sel):
    nbar = np.median(N[s][sel]) if sel.any() else 0.0
    return np.nan_to_num(Z[s] ** 2, nan=np.inf) <= max(80.0, 0.001 * nbar)


def liability(h2_obs50, K):
    t = NormalDist().inv_cdf(1.0 - K)
    phi = NormalDist().pdf(t)
    return h2_obs50 * K ** 2 * (1 - K) ** 2 / (0.25 * phi ** 2)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--allow-legacy-scores", action="store_true",
                    help="allow historical caches whose map and score source are unverified")
    ap.add_argument("--score-dir", help="directory with genome-wide chromosome score caches")
    ap.add_argument("--shape-out", help="write the fixed-rho chromosome prediction results to JSON")
    args = ap.parse_args()
    if args.score_dir:
        GK.OUT = args.score_dir
    if args.shape_out and args.allow_legacy_scores:
        ap.error("the prediction analysis requires source- and map-bound scores")
    t0 = time.time()
    file_hashes = {}
    for name, tok in STRATA.items():
        path = os.path.join(GBMI_DIR, PATTERN.format(tok))
        got = sha256(path)
        file_hashes[name] = got
        if SHA256 and got != SHA256.get(name):
            if args.shape_out:
                raise ValueError(f"{name} differs from the recorded asthma input")
            print(f"  [warn] {name} sha256 {got[:12]}... differs from the recorded download")
    D = load_scores(allow_legacy=args.allow_legacy_scores)
    M = D["M"]
    base = GK.regression_set(D)
    print(f"1000G scores: {D['rsid'].size} regression variants, M = {M}, "
          f"{base.sum()} with EUR MAF >= {GK.MAF_REGRESSION} outside the MHC")
    Z, N = load_gbmi(D)
    S = D["scores"]
    names = list(STRATA)                     # ALL EUR AFR EAS SAS AMR
    panel = {name: ANC.index(name) for name in names[1:]}

    def present(*ss):
        m = base.copy()
        for s in ss:
            si = names.index(s)
            m &= np.isfinite(Z[si]) & (N[si] > 0)
            if s != "ALL":
                m &= D["available"][panel[s]]
        for s in ss:
            m &= chi2_ok(Z, N, names.index(s), m)
        return m

    def h2_and_cov(pairs, sel):
        """Joint jackknife of h2 per stratum and g per pair on one selection."""
        idx = np.flatnonzero(sel)
        bl = block_starts(idx.size)
        out = {}
        for key in pairs:
            a, b = key
            ia, ib = names.index(a), names.index(b)
            pa, pb = panel.get(a, E), panel.get(b, E)
            ell = S[pa, pb][idx]
            if a == b:
                x, y, w = N[ia][idx] * ell, Z[ia][idx] ** 2, 1.0 / np.maximum(ell, 1.0)
            else:
                x = np.sqrt(N[ia][idx] * N[ib][idx]) * ell
                y = Z[ia][idx] * Z[ib][idx]
                w = 1.0 / np.maximum(np.sqrt(np.maximum(S[pa, pa][idx], 1.0) * np.maximum(S[pb, pb][idx], 1.0)), 1.0)
            (b_f, a_f), (b_d, _) = slope_full_and_deleted(block_stats(x, y, w, bl))
            out[key] = (b_f * M, b_d * M, a_f)
        return out

    # Table C1. Per-stratum h2.
    print("\nTable C1. Per-stratum h2 (observed scale at P = 0.5; liability at GBMI's K for reference)")
    K = N_CASES / N_TOTAL
    h2z, h2_of = {}, {}
    for s in names:
        sel = present(s)
        r = h2_and_cov([(s, s)], sel)[(s, s)]
        se = jk_se(r[0], r[1])
        h2z[s] = r[0] / se
        h2_of[s] = (r[0], se, np.median(N[names.index(s)][sel]))
        print(f"  {s:>4s}: {sel.sum():7d} variants, median N {np.median(N[names.index(s)][sel]):8.0f}, "
              f"mean chi2 {np.mean(Z[names.index(s)][sel] ** 2):.3f}, h2 {r[0]:.4f} (SE {se:.4f}, z {h2z[s]:.1f}), "
              f"intercept {r[2]:.3f}, liability {liability(r[0], K):.3f}")

    # Table C2. rho for every pair of ancestry strata.
    print(f"\nTable C2. rho_ab (SE); used in MA2 when both strata have h2 z > {Z_MIN:g}")
    A = len(ANC)
    rho_hat = np.eye(A)
    usable = np.eye(A, dtype=bool)
    pair_selection = {}
    for i in range(A):
        for k in range(i + 1, A):
            a, b = ANC[i], ANC[k]
            sel = present(a, b)
            if sel.sum() < 10 * N_BLOCKS:
                print(f"  {a}-{b}: {sel.sum()} shared variants, not estimated")
                continue
            r = h2_and_cov([(a, a), (b, b), (a, b)], sel)
            full = correlation(r[(a, b)][0], r[(a, a)][0], r[(b, b)][0])
            dele = correlation(r[(a, b)][1], r[(a, a)][1], r[(b, b)][1])
            se = jk_se(full, dele) if np.isfinite(full) and np.all(np.isfinite(dele)) else np.nan
            ok = h2z[a] > Z_MIN and h2z[b] > Z_MIN and np.isfinite(full)
            rho_hat[i, k] = rho_hat[k, i] = np.clip(full, -1.0, 1.0) if ok else np.nan
            usable[i, k] = usable[k, i] = ok
            if ok:
                pair_selection[i, k] = sel
            print(f"  {a}-{b}: rho {full:.3f} (SE {se:.3f}) on {sel.sum()} variants"
                  f"{'' if ok else '  [bracketed]'}")

    # Table C3. The casualty.
    sel = present("ALL", "EUR")
    idx = np.flatnonzero(sel)
    iA = names.index("ALL")
    strata_n = N[1:, idx]                                       # stratum order = names[1:]
    order = [names[1:].index(a) for a in ANC]                   # -> score-cache order
    n_anc = strata_n[order]
    avail = (n_anc > 0) & D["available"][:, idx]
    cover = n_anc.sum(axis=0) / N[iA][idx]
    print(f"\nTable C3. The casualty on the ALL meta: {idx.size} variants; strata N / ALL N: "
          f"median {np.median(cover):.3f} (IQR {np.quantile(cover, 0.25):.3f}-{np.quantile(cover, 0.75):.3f})")
    sub = {k: S[..., idx] for k in ("scores",)}
    var = D["variances"][:, idx]
    om, _ = meta_weights(n_anc, avail, variances=var, scheme="ivw")
    lE = S[E, E][idx]
    w = 1.0 / np.maximum(lE, 1.0)
    bl = block_starts(idx.size)
    y = Z[iA][idx] ** 2

    # Re-estimate every usable correlation on the casualty's physical genomic
    # deletions. The per-pair regression rows can differ from the casualty rows.
    edges = np.r_[0, idx[bl[1:]], D["rsid"].size]
    rho_deleted = np.broadcast_to(rho_hat, (len(bl), A, A)).copy()
    for (i, k), selection in pair_selection.items():
        a, b = ANC[i], ANC[k]
        ia, ib = names.index(a), names.index(b)
        ii = np.flatnonzero(selection)
        la, lb, lab = S[i, i, ii], S[k, k, ii], S[i, k, ii]
        wa, wb = 1.0 / np.maximum(la, 1.0), 1.0 / np.maximum(lb, 1.0)
        wc = 1.0 / np.sqrt(np.maximum(la, 1.0) * np.maximum(lb, 1.0))
        rows = ((N[ia, ii] * la, Z[ia, ii] ** 2, wa),
                (N[ib, ii] * lb, Z[ib, ii] ** 2, wb),
                (np.sqrt(N[ia, ii] * N[ib, ii]) * lab, Z[ia, ii] * Z[ib, ii], wc))
        deleted = [slope_full_and_deleted(block_stats_at_indices(x, v, wt, ii, edges))[1][0]
                   for x, v, wt in rows]
        rho_d = correlation(deleted[2], deleted[0], deleted[1])
        rho_deleted[:, i, k] = rho_deleted[:, k, i] = np.clip(rho_d, -1.0, 1.0)

    def casualty(rho, n_j, label, *, propagate_rho=True):
        L = meta_ld_scores(sub["scores"], om, rho=rho)
        (bE, aE), (bEd, _) = slope_full_and_deleted(block_stats(n_j * lE, y, w, bl))
        (bL, aL), (bLd, _) = slope_full_and_deleted(block_stats(n_j * L, y, w, bl))
        fixed_bLd = bLd.copy()
        pairs = list(pair_selection) if propagate_rho else []
        deleted_matrices = np.where(usable[None, :, :], rho_deleted, rho[None, :, :])
        valid_deleted = (np.all(np.isfinite(deleted_matrices)) and
                         all(np.linalg.eigvalsh(r)[0] >= -1e-10 for r in deleted_matrices))
        if pairs and valid_deleted:
            derivatives = [n_j * 2.0 * om[i, k] * sub["scores"][i, k] for i, k in pairs]
            deltas = np.stack([rho_deleted[:, i, k] - rho[i, k] for i, k in pairs], axis=1)
            bLd = varying_predictor_deletions(n_j * L, y, w, bl, derivatives, deltas)
        elif pairs:
            bLd = np.full_like(bLd, np.nan)
        hE, hL = bE * M, bL * M
        seE, seL = jk_se(hE, bEd * M), jk_se(hL, bLd * M)
        se_diff = jk_se(hL - hE, (bLd - bEd) * M)
        ratio, ratio_d = hE / hL, bEd / bLd
        kap = single_reference_bias(L, lE, sample_sizes=n_j, weights=w).kappa
        fixed_diff = jk_se(hL - hE, (fixed_bLd - bEd) * M)
        print(f"  {label}: h2_EUR {hE:.4f} (SE {seE:.4f}, int {aE:.3f}) | h2_meta {hL:.4f} "
              f"(SE {seL:.4f}, int {aL:.3f}) | diff {hL - hE:+.4f} = {(hL - hE) / seE:+.1f} SE(h2_EUR) "
              f"(paired SE {se_diff:.4f}; fixed-rho {fixed_diff:.4f}) | ratio {ratio:.3f} "
              f"(SE {jk_se(ratio, ratio_d):.3f}) vs panel plug-in kappa {kap:.3f}")
        return hE, hL, seE, ratio, jk_se(ratio, ratio_d), kap

    n_all = N[iA][idx]
    primary, brackets = None, []
    if usable.all():
        if np.linalg.eigvalsh(rho_hat)[0] >= -1e-10:
            primary = casualty(rho_hat, n_all, "rho estimated")
        else:
            print("  rho estimated: invalid correlation matrix; skipped")
    else:
        try:
            upper = largest_psd_bracket(rho_hat, usable, rho_deleted)
        except ValueError as e:
            print(f"  Estimated-correlation brackets skipped ({e})")
        else:
            for r in sorted(set((0.6, 0.8, upper))):
                R = np.where(usable, rho_hat, r)
                if np.linalg.eigvalsh(R)[0] < -1e-10:
                    print(f"  rho estimated where usable, else {r:.4f}: invalid correlation matrix; skipped")
                    continue
                brackets.append((r, casualty(R, n_all, f"rho estimated where usable, else {r:.4f}")))
    for r in RHO_BRACKET:
        R = np.full((A, A), r)
        np.fill_diagonal(R, 1.0)
        casualty(R, n_all, f"all pairs rho = {r} (bracket)", propagate_rho=False)
        if r == 0.8 and args.shape_out:
            from score_shape import asthma_result
            fixed_score = meta_ld_scores(sub["scores"], om, rho=R)
            result = asthma_result(D["chrom"][idx], n_all * lE / M, n_all * fixed_score / M, y, w)
            result.update(reference_variant_count=M, gbmi_sha256=file_hashes)
            with open(args.shape_out, "w") as out:
                json.dump(result, out, indent=2, allow_nan=False)
                out.write("\n")
            print("  Held-out chromosome pilot (fixed rho = 0.8):", result["summary"])
    R_used = rho_hat if usable.all() else np.where(usable, rho_hat, 0.8)
    if np.linalg.eigvalsh(R_used)[0] < -1e-10:
        print("  Central rho matrix is not positive semidefinite; skipping the N sensitivity and Table C4")
    else:
        casualty(R_used, n_anc.sum(axis=0), "N_j = sum of strata N (sensitivity)")

        # Table C4 is post hoc and descriptive.
        L_used = meta_ld_scores(sub["scores"], om, rho=R_used)
        f = np.array([h2_of[a][2] for a in ANC])
        f = f / f.sum()
        mix = float(sum(fa * h2_of[a][0] for fa, a in zip(f, ANC)))
        mix_se = float(np.sqrt(sum((fa * h2_of[a][1]) ** 2 for fa, a in zip(f, ANC))))
        print("\nTable C4 (post hoc). corr(N l_EUR, N L) on the casualty set = "
              f"{np.corrcoef(n_all * lE, n_all * L_used)[0, 1]:.4f}, which makes C2 nearly "
              "mechanical. The composition-weighted mean of the per-stratum h2, each on its own "
              "ancestry's score (f = " + ", ".join(f"{a} {fa:.3f}" for a, fa in zip(ANC, f))
              + f"), is {mix:.4f} (SE {mix_se:.4f}, strata treated as independent)")

    print("\nVerdicts")
    cells = [("rho estimated", primary)] if primary else [(f"bracket {r}", c) for r, c in brackets]
    for label, (hE, hL, seE, ratio, se_ratio, kap) in cells:
        c1 = abs(hL - hE) > 2 * seE
        c2 = abs(ratio - kap) <= 2 * se_ratio
        print(f"  {label}: C1 {'CASUALTY' if c1 else 'practice note'} (|diff| = {abs(hL - hE) / seE:.1f} SE); "
              f"C2 observed ratio {ratio:.3f} vs kappa {kap:.3f} -> {'consistent' if c2 else 'NOT consistent'}")
        print(f"     liability scale (K = {K:.4f}): h2_EUR {liability(hE, K):.3f}, h2_meta {liability(hL, K):.3f}; "
              f"GBMI reported {H2_GBMI}")
    print(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
