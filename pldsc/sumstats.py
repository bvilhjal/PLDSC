"""Read, QC and align GWAS summaries with allelign before LDSC."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import gzip
import inspect
from os import PathLike
from pathlib import Path
import warnings
import zlib

import numpy as np
import allelign

from .ldsc import LDSCResult, ldsc_chi2_keep, ldsc_h2
from .bivariate import LDSCRgResult, ldsc_rg_z
from ._common import _as_float_array, _finite_control, _require_bool, reject_masked


@dataclass
class SumstatsLDSCResult:
    """LDSC estimate and per-trait QC and alignment records.

    ``reference_index`` contains the retained reference rows; ``n_common``
    counts aligned rows before the chi-square cap and ``n_chi2_dropped``
    counts rows removed by that cap. ``qc`` and ``alignment`` follow the
    input-trait order.
    """
    estimate: LDSCResult | LDSCRgResult
    reference_index: np.ndarray
    qc: tuple[dict, ...]
    alignment: tuple[dict, ...]
    n_common: int
    n_chi2_dropped: int


@contextmanager
def _input_errors(path):
    """Attach the input path to decompression and decoding errors."""
    try:
        yield
    except (EOFError, gzip.BadGzipFile, zlib.error, UnicodeDecodeError) as exc:
        raise ValueError(f"{path}: {exc}") from None


def _reference(variants, ld_scores):
    if isinstance(variants, (str, PathLike)):
        with _input_errors(variants):
            variants = allelign.read_variants(variants).freeze()
    for name in ("chrom", "pos", "id", "a1", "a2", "alternate_id"):
        col = getattr(variants, name, None)
        if name == "pos" or np.ma.isMaskedArray(col):
            reject_masked(name, col)
    scores = _as_float_array("ld_scores", ld_scores)
    if scores.ndim != 1 or len(variants) != scores.size:
        raise ValueError("ld_scores must have one value per reference variant")
    # Genomic blocks must be contiguous. Chromosome order itself need not be
    # numerical, but a chromosome may not recur and positions must increase.
    chrom = np.asarray(variants.chrom)
    pos = np.asarray(variants.pos)
    if chrom.shape != scores.shape or pos.shape != scores.shape or not scores.size:
        raise ValueError("reference requires chromosome and position for every variant")
    if pos.dtype.kind not in "iu" and (pos.dtype.kind != "f" or not np.isfinite(pos).all()
                                      or np.any(pos != np.floor(pos))):
        raise ValueError("reference positions must be finite integers")
    if np.any(pos <= 0):
        raise ValueError("reference positions must be positive")
    labels, inv = np.unique(chrom, return_inverse=True)
    normalized = np.array([allelign.normalize_chrom(str(c)) for c in labels])
    cc = normalized[inv]
    starts = np.r_[True, cc[1:] != cc[:-1]]
    if np.unique(cc[starts]).size != np.count_nonzero(starts):
        raise ValueError("reference chromosomes must form contiguous blocks")
    if np.any((cc[1:] == cc[:-1]) & (pos[1:] < pos[:-1])):
        raise ValueError("reference positions must be sorted within chromosomes")
    return variants, scores


_Z_COLUMNS = ("Z", "ZSCORE", "Z_SCORE")
_EFFECT_FIELDS = ("beta", "or", "se", "pval", "log10p")
_HGI_N = "all_inv_var_meta_effective"
_EFFECTIVE_N_COLUMNS = {"n_eff", "neff", "n_effective", "effective_n", _HGI_N}


def _balanced_n(ss, *, from_file):
    """HGI stores a quarter of balanced N. Two Allelign 0.3.3 revisions differ here."""
    log = ss.parse_log or {}
    if log.get("n_eff_source") != "column:" + _HGI_N:
        return ss
    scale = log.get("n_eff_scale")
    if scale is None and from_file:
        # Older readers pass through the raw column. Only change fresh reads,
        # never a caller's table whose N may already have been adjusted.
        ss.n_eff *= 4
        log["n_eff_scale"] = {"column": _HGI_N, "factor": 4.0, "reason": "PLDSC balanced HGI N"}
    elif not isinstance(scale, dict) or scale.get("column") != _HGI_N or scale.get("factor") != 4:
        raise ValueError("unverified COVID-HGI effective N scale; pass the original file to PLDSC")
    return ss


def _check_effective_n(path, header, options):
    """Refuse a header offering several effective-N columns unless one is selected."""
    if any(options.get(k) is not None for k in ("n_eff", "n_cases", "n_controls")):
        return
    sizes = [h for h in header if h.strip().lower() in _EFFECTIVE_N_COLUMNS]
    if len(sizes) > 1:
        raise ValueError(f"{path}: multiple effective N columns ({', '.join(sizes)}), select one with n_eff=...")


def read_ldsc_munged(path, *, n_eff=None, **columns):
    """Read a z-score file, such as ldsc ``munge_sumstats.py`` output (``SNP A1 A2 N Z``).

    Z is with respect to the effect allele (A1). The file goes through
    :func:`allelign.read_sumstats` with the Z column as ``beta`` and ``se``
    set to 1, so ``beta / se`` is the z score and every rule of the ordinary
    reader applies: the ``TEST`` filter, coordinates, INFO and allele
    frequency for QC, and the choice and scale of the sample size (an
    effective-N column wins over total N). ``n_eff`` and ``columns`` are
    passed to that reader. Rows missing Z or a positive N are dropped and counted.
    """
    reject_masked("n_eff", n_eff)
    for name, value in columns.items():
        reject_masked(name, value)
    if columns.keys() & set(_EFFECT_FIELDS):
        raise ValueError("a z-score file takes no effect, SE or p-value column")
    options = {**columns, "n_eff": n_eff}
    header = allelign.inspect_columns(path, **options)["header"]
    return _read_ldsc_z(path, header, options, drop_invalid=True)


def _read_ldsc_z(path, header, options, *, drop_invalid):
    z = [h for h in header if h.strip().upper() in _Z_COLUMNS]
    if not z:
        raise ValueError(f"{path}: no Z column ({', '.join(_Z_COLUMNS)})")
    if len(z) > 1:
        raise ValueError(f"{path}: multiple Z columns ({', '.join(z)})")
    _check_effective_n(path, header, options)
    with warnings.catch_warnings():
        # allelign's odds-ratio heuristic reads the beta column, here a z score.
        warnings.filterwarnings("ignore", "BETA values are almost all positive", RuntimeWarning)
        ss = allelign.read_sumstats(path, beta=z[0], **options)
    fields = ss.parse_log["columns"].keys()
    if "id" not in fields and not {"chrom", "pos"} <= fields:
        raise ValueError(f"{path}: need a variant identifier or chromosome and position")
    keep = np.isfinite(ss.beta) & np.isfinite(ss.n_eff) & (ss.n_eff > 0)
    dropped = len(ss) - int(np.count_nonzero(keep))
    if drop_invalid:
        if dropped == len(ss):
            raise ValueError(f"{path}: no rows with a finite Z and positive N")
        if dropped:
            ss = ss.subset(keep)
    ss.se.fill(1.0)
    log = ss.parse_log
    for key in ("suspected_odds_ratio_in_beta", "n_se_from_pval"):
        log.pop(key, None)
    log["columns"] = {("z" if f == "beta" else f): c for f, c in log["columns"].items()
                      if f not in _EFFECT_FIELDS[1:]}
    log["format"] = "ldsc-munged"
    log["n_dropped_missing_z_or_n"] = dropped
    return _balanced_n(ss, from_file=True)


def _read(path, read_options):
    options = dict(read_options or {})
    for name, value in options.items():
        reject_masked(name, value)
    # Inspect with the same indexed overrides as the reader. Only read_sumstats
    # takes require_n, which controls missing data rather than column mapping.
    mapping = {k: v for k, v in options.items() if k != "require_n"}
    try:
        preflight = allelign.inspect_columns(path, **mapping)
    except ValueError:
        # A duplicate header can prevent even inspection. Check N independently
        # before propagating the mapping error.
        if Path(path).is_file():
            opener = gzip.open if str(path).endswith((".gz", ".bgz", ".bgzip")) else open
            with opener(path, "rt", encoding="utf-8-sig") as stream:
                line = stream.readline().rstrip("\r\n")
            delim = "\t" if "\t" in line else "," if "," in line else None
            _check_effective_n(path, line.split(delim), options)
        raise
    header = preflight["header"]
    _check_effective_n(path, header, options)
    try:
        ss = allelign.read_sumstats(path, **options)
    except ValueError as exc:
        if options.keys() & set(_EFFECT_FIELDS) or not Path(path).is_file():
            raise
        missing = preflight["missing"]
        if "beta/or" not in missing or "ea" in missing or "oa" in missing:
            raise
        try:
            return _read_ldsc_z(path, header, options, drop_invalid=False)
        except ValueError as munged_exc:
            raise ValueError(f"{exc}; nor is it a z-score file ({munged_exc})") from None
    if (len(ss) and not options.keys() & set(_EFFECT_FIELDS)
            and any(h.strip().upper() in _Z_COLUMNS for h in header) and not np.isfinite(ss.se).any()):
        raise ValueError(f"{path}: BETA or OR has no finite SE. Supply SE or a usable P value, "
                         "or use read_ldsc_munged to select signed Z explicitly.")
    return _balanced_n(ss, from_file=True)


def _prepare(data, variants, read_options, qc_options, drop_ambiguous, liftover):
    if isinstance(data, (str, PathLike)):
        with _input_errors(data):
            data = _read(data, read_options)
    elif read_options:
        raise ValueError("read_options apply only to a summary-statistics file")
    elif isinstance(data, allelign.Sumstats):
        for name in ("beta", "se", "n_eff", "info", "eaf", "pos", "chrom", "id", "ea", "oa"):
            col = getattr(data, name)
            if name not in ("chrom", "id", "ea", "oa") or np.ma.isMaskedArray(col):
                reject_masked(name, col)
    if not isinstance(data, allelign.Sumstats):
        raise TypeError("sumstats must be an allelign.Sumstats or a path")
    _balanced_n(data, from_file=False)
    options = dict(qc_options or {})
    for name, value in options.items():
        reject_masked(name, value)
    # Exclude invalid rows before allelign chooses the N anchor or counts
    # duplicates. Keep the original row numbers for caller-provided statuses.
    finite = (np.isfinite(data.beta) & np.isfinite(data.se) & (data.se > 0)
              & np.isfinite(data.n_eff))
    valid = finite & (data.n_eff > 0)
    dropped = len(data) - np.count_nonzero(valid)
    if dropped:
        status = options.get("status")
        if status is not None:
            from allelign import status as codes
            codes.check_status(status, len(data))
            options["status"] = status[valid]
        nonpositive = np.isfinite(data.n_eff) & (data.n_eff <= 0)
        data = data.subset(valid)
    keep, qc = allelign.qc_sumstats(data, **options)
    if dropped:
        qc["n_input"] += dropped
        qc["n_drop_nonfinite"] += dropped
        qc["n_drop_nonpositive_n"] = int(nonpositive.sum())
        if status is not None:
            status[valid] = options["status"]
            codes.mark(status, codes.NONFINITE, ~finite)
            codes.mark(status, codes.NONPOSITIVE_N, nonpositive)
    offered = data.subset(keep)
    alignment_options = {"drop_ambiguous": drop_ambiguous}
    if liftover is not None and "liftover" in inspect.signature(allelign.harmonize).parameters:
        alignment_options["liftover"] = liftover
    h = allelign.harmonize(offered, variants, **alignment_options)
    try:
        qc = {**qc, "reference_coverage": allelign.reference_coverage(offered, variants, h)}
    except Exception as exc:  # diagnostic only; never block a fit on it
        qc = {**qc, "reference_coverage": {"error": str(exc)}}
    return h, qc


def _label(data, name):
    """Name the input in an error: its path when it is a file."""
    return str(data) if isinstance(data, (str, PathLike)) else name


def _coverage_note(qc):
    """The reference-coverage diagnosis as a clause: its reason and example rows."""
    coverage = qc.get("reference_coverage") or {}
    reason = coverage.get("reason")
    if not reason:
        return ""
    examples = coverage.get("examples") or []
    return f"reference coverage: {reason}" + (f" ({'; '.join(examples[:3])})" if examples else "")


def _no_rows(label, qc):
    """Why QC and alignment left no regression row, with the counts that show it."""
    counts = {key[len("n_drop_"):]: str(value) for key, value in qc.items()
              if key.startswith("n_drop_") and value}
    if "nonfinite" in counts and "nonpositive_n" in counts:
        counts["nonfinite"] += f" (including nonpositive_n={counts.pop('nonpositive_n')})"
    dropped = ", ".join(f"{name}={value}" for name, value in counts.items())
    text = (f"{label}: no variant survived QC and alignment ({qc.get('n_input', 0):,} rows read, "
            f"{qc.get('n_kept', 0):,} kept by QC" + (f", dropped by {dropped}" if dropped else "") + ")")
    coverage = qc.get("reference_coverage") or {}
    if "n_sumstats_offered" in coverage:
        text += (f"; alignment matched {coverage.get('n_matched', 0):,} of "
                 f"{coverage['n_sumstats_offered']:,} offered rows")
    note = _coverage_note(qc)
    return text + (f"; {note}" if note else "")


def _cap_removed_all(label, n_aligned):
    return (f"{label}: the chi-square cap removed all {n_aligned:,} aligned variants; "
            "pass chi2_cap=False to keep them")


def _w_ld(w_ld, scores):
    if w_ld is None:
        return None
    w = _as_float_array("w_ld", w_ld)
    if w.shape != scores.shape or not np.all(np.isfinite(w)):
        raise ValueError("w_ld must have one finite value per reference variant")
    return w


def ldsc_h2_sumstats(sumstats, variants, ld_scores, *, m_snps, read_options=None,
                     qc_options=None, drop_ambiguous=True, chi2_cap=None,
                     n_blocks=None, n_iter=2, constrain_intercept=None,
                     ldsc_compat=False, w_ld=None, ncores=1, liftover=None):
    """Read, QC and align a GWAS, then estimate SNP heritability.

    ``variants`` is an allelign Variants table or .bim/.pvar path with one
    ``ld_scores`` entry per row; ``m_snps`` is the full reference count M.
    Numeric ``read_options['n_eff']`` overrides detected per-variant N. Caller
    QC status arrays follow parsed row order (including invalid rows); see
    :func:`allelign.qc_sumstats` and check ``alignment`` for any liftover.

    ``liftover=None`` uses the installed allelign default; ``liftover=False``
    keeps original coordinates. ``drop_ambiguous=False`` retains palindromic
    rows. Fit options follow :func:`ldsc_h2`; ``chi2_cap=None`` defaults on
    normally and off with ``ldsc_compat=True``, where ``w_ld`` supplies
    optional separate over-counting scores per reference row.
    Call ``variants.freeze()`` to reuse the matching index across fits.
    """
    m_snps = _finite_control("m_snps", m_snps, lower=1.0)
    _require_bool("drop_ambiguous", drop_ambiguous)
    _require_bool("ldsc_compat", ldsc_compat)
    if chi2_cap is None:
        chi2_cap = not ldsc_compat
    _require_bool("chi2_cap", chi2_cap)
    variants, scores = _reference(variants, ld_scores)
    w = _w_ld(w_ld, scores)
    h, qc = _prepare(sumstats, variants, read_options, qc_options, drop_ambiguous, liftover)
    z = h.beta / h.se
    keep = ldsc_chi2_keep(z * z, h.n_eff)[0] if chi2_cap else np.ones(len(h), bool)
    idx = h.var_index[keep]
    if not idx.size:
        label = _label(sumstats, "sumstats")
        raise ValueError(_cap_removed_all(label, len(h)) if len(h) else _no_rows(label, qc))
    estimate = ldsc_h2(z[keep] ** 2, scores[idx], h.n_eff[keep], m_snps=m_snps,
                       n_blocks=n_blocks, n_iter=n_iter,
                       constrain_intercept=constrain_intercept, ldsc_compat=ldsc_compat,
                       w_ld=None if w is None else w[idx], ncores=ncores)
    return SumstatsLDSCResult(estimate, idx, (qc,), (h.log,), len(h), int((~keep).sum()))


def ldsc_rg_sumstats(sumstats1, sumstats2, variants, ld_scores, *, m_snps,
                     read_options1=None, read_options2=None, qc_options1=None,
                     qc_options2=None, drop_ambiguous=True, chi2_cap=None,
                     n_blocks=200, n_iter=2, constrain_intercept=None, ncores=1,
                     ldsc_compat=False, w_ld=None, liftover=None):
    """QC and harmonize two GWAS files to a reference, then estimate genetic correlation.

    ``m_snps`` counts the variants summed in the LD scores, not the common
    regression rows. Sign flips are performed by allelign. By default both
    traits must pass the default LDSC chi-square cap; with ``ldsc_compat=True``
    (or ``chi2_cap=False``) no cap is applied, as in :func:`ldsc_h2_sumstats`.
    ``read_options1``/``read_options2`` and ``qc_options1``/``qc_options2`` are
    the per-trait readers and QC settings of :func:`ldsc_h2_sumstats`, and
    ``drop_ambiguous``, ``n_blocks``, ``n_iter`` and ``constrain_intercept``
    behave as there. ``ncores`` accelerates independent
    jackknife fits when Numba is available. ``constrain_intercept`` fixes the
    cross-trait intercept; the marginal intercepts remain free. Check the
    genome builds and each alignment log for automatic coordinate conversion
    by allelign 0.3+. See ``docs/LDSC.md``
    for inputs, examples, and interpretation. ``liftover``, ``ldsc_compat``, ``w_ld`` and
    ``chi2_cap=None`` behave as in :func:`ldsc_h2_sumstats`.
    Call ``variants.freeze()`` to reuse the matching index across traits and fits.
    """
    m_snps = _finite_control("m_snps", m_snps, lower=1.0)
    _require_bool("drop_ambiguous", drop_ambiguous)
    _require_bool("ldsc_compat", ldsc_compat)
    if chi2_cap is None:
        chi2_cap = not ldsc_compat
    _require_bool("chi2_cap", chi2_cap)
    variants, scores = _reference(variants, ld_scores)
    w = _w_ld(w_ld, scores)
    h1, q1 = _prepare(sumstats1, variants, read_options1, qc_options1, drop_ambiguous, liftover)
    h2, q2 = _prepare(sumstats2, variants, read_options2, qc_options2, drop_ambiguous, liftover)
    label1, label2 = _label(sumstats1, "trait 1"), _label(sumstats2, "trait 2")
    if not len(h1):
        raise ValueError(_no_rows(label1, q1))
    if not len(h2):
        raise ValueError(_no_rows(label2, q2))
    idx, i, j = np.intersect1d(h1.var_index, h2.var_index, assume_unique=True, return_indices=True)
    if not idx.size:
        notes = [note for note in (_coverage_note(q1), _coverage_note(q2)) if note]
        raise ValueError(f"no variant is shared by {label1} and {label2} after alignment "
                         f"({len(h1):,} and {len(h2):,} aligned rows"
                         + (f"; {'; '.join(notes)}" if notes else "") + ")")
    z1, z2 = h1.beta[i] / h1.se[i], h2.beta[j] / h2.se[j]
    n1, n2 = h1.n_eff[i], h2.n_eff[j]
    keep = (ldsc_chi2_keep(z1 * z1, n1)[0] & ldsc_chi2_keep(z2 * z2, n2)[0]
            if chi2_cap else np.ones(idx.size, bool))
    if not keep.any():
        raise ValueError(_cap_removed_all("both traits", int(idx.size)))
    estimate = ldsc_rg_z(z1[keep], z2[keep], scores[idx[keep]], n1[keep], n2[keep],
                         m_snps=m_snps, n_blocks=n_blocks, n_iter=n_iter,
                         constrain_intercept=constrain_intercept, ncores=ncores,
                         ldsc_compat=ldsc_compat, w_ld=None if w is None else w[idx[keep]])
    return SumstatsLDSCResult(estimate, idx[keep], (q1, q2), (h1.log, h2.log),
                              idx.size, int((~keep).sum()))
