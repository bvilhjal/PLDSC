#!/usr/bin/env python3
"""Fetch the 1000 Genomes phase-3 data the real-data experiments need.

A fresh clone of this repository is 100% data-free: `.scratch_1000g/` is
gitignored and no downloader used to exist, so the four data-carrying
experiments (`multiancestry_1000g_meta.py`, `realdata_genome_loco.py`,
`realdata_1000g_benchmarks.py`, `realdata_1000g_structure.py`) all died
instantly on missing files. This
script is the documented path back (see experiments/README.md and
report Appendix B).

What it fetches, and from where:

  VCFs         1000G phase 3 (20130502 release), one per autosome. The S3
               mirror is primary because the EBI FTP was unreachable from
               the 2026-09-25 environment. THE TWO MIRRORS SERVE DIFFERENT
               RELEASES OF THE SAME CALLSET: S3 has the original `v5a`
               files, EBI has `v5b` (a later re-release). v5a is the default
               and every autosome is verified against VCF_A_MD5; the EBI
               `v5b` fallback is checked against the recorded EBI byte size,
               and against VCF_B_SHA256 where one exists, and accepted with
               a printed warning that numbers may differ in the last digits.
               A checksum mismatch is fatal for the selected release.
               Switching to a different release would hide an integrity
               failure and change the input.
               Both are written to the expected local name
               `ALL.chrN.vcf.gz` (the docstring recipe in
               multiancestry_1000g_meta.py used a manual symlink for this).
               The local copies that produced the recorded results are gone;
               the chr22 one was the EBI `v5b` file, hashed into
               VCF_B_SHA256. The chr10 and chr21 releases are unknown.
  panel        integrated_call_samples_v3.20130502.ALL.panel -> samples.panel.
  maps         the SHAPEIT4 GRCh37 genetic map tarball (odelaneau/shapeit4),
               extracted per chromosome to `chrN.b37.gmap.gz` (the format
               multiancestry_1000g_meta.py reads), AND converted to plink
               format `plink.chrN.GRCh37.map` (the format
               realdata_genome_loco.py reads). The conversion is needed
               because the historical Beagle host for the plink-format maps
               (bochet.gcc.biostat.washington.edu) returned 404 on
               2026-09-25; the generated files carry a provenance header
               and are a marker-for-marker reformatting of the same map, so
               cM windows agree to interpolation resolution.
  baselineLD   v2.2 annotation tarball (Alkes group; the host moved from
               data.broadinstitute.org to alkesgroup.broadinstitute.org --
               both are tried). Only needed for the D1 annotation gate work.
  bigsnpr set  not fetched here. experiments/multiancestry_genome_kappa.py
               reads bigsnpr's 1000G_phase3_common_norel PLINK files
               (bigsnpr::download_1000G in R); place or symlink them in
               .scratch_1000g/. Their sha256 values are in that script.
  cache        --build-cache re-runs the thinned VCF parser in
               experiments/realdata_1000g_benchmarks.py (pure Python; budget
               minutes per chromosome).

Every download is checked against a recorded digest or byte size, and a
fetch without one is an error. Files that match are skipped, so the script
is resumable.

Usage:
  python scripts/fetch_1000g.py --maps 22 --chrom 22 --panel
  python scripts/fetch_1000g.py --chrom 1 ... 22 --maps all --build-cache 1 ... 22
"""
from __future__ import annotations

import argparse
import contextlib
import gzip
import hashlib
from http.client import HTTPException
import os
import shutil
import sys
import tarfile
import tempfile
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SCRATCH = os.path.join(ROOT, ".scratch_1000g")
MAPS = os.path.join(SCRATCH, "maps")
CACHE = os.path.join(SCRATCH, "cache")

S3 = "https://1000genomes.s3.amazonaws.com/release/20130502"
EBI = "https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/release/20130502"
VCF_A = ("ALL.chr{c}.phase3_shapeit2_mvncall_integrated_v5a."
         "20130502.genotypes.vcf.gz")
VCF_B = ("ALL.chr{c}.phase3_shapeit2_mvncall_integrated_v5b."
         "20130502.genotypes.vcf.gz")
SHAPEIT4_MAPS = ("https://raw.githubusercontent.com/odelaneau/shapeit4/"
                 "master/maps/genetic_maps.b37.tar.gz")
BASELINELD = ("https://alkesgroup.broadinstitute.org/LDSCORE/"
              "baselineLD_v2.2.tgz")
BASELINELD_OLD = ("https://data.broadinstitute.org/alkesgroup/LDSCORE/"
                  "baselineLD_v2.2.tgz")

# sha256 of the copies that produced the recorded results.
CHECKSUMS = {
    "samples.panel": "b4023dc6ee2d62ee89c8d4d347db4d348e65518d66d346574cdae7a4bbd76858",
    "baselineLD_v2.2.tgz": "f7f4596eedf7e7598dc153203abbbb59539e664d0ae5caa1c195bc3a6031cac4",
    "genetic_maps.b37.tar.gz": "25a5eab7b4a9b47203cd2889fc77b7941242bdbae934aa7a7f3e1ad3184346e0",
}

# Phase-3 VCFs. The release publishes no checksum file, so the v5a md5 values
# are the Zenodo mirror manifest (record 3359882), whose sizes equal the S3
# objects for all 22 autosomes; chr21 and chr22 were downloaded from S3 on
# 2026-12-17 and matched both the manifest md5 and the sha256 below. The EBI
# v5b re-release has no published digest: VCF_B_SIZE holds the byte sizes its
# server reports and only chr22 was hashed. The recorded chr21 and chr10
# copies are gone and their sha256 values are not those of the S3 v5a objects
# (chr21 checked on 2026-12-17, chr10 not checked), so they are not used here.
VCF_A_MD5 = {
    1: "609b38c12de89175b3d85c1588e4905c",
    2: "774370621affaf125e6994089f975ed7",
    3: "189c5954194dffb8c596928505fdde80",
    4: "811b8984ac57263509fd8a1038b757da",
    5: "b8264a389a775ed0719ad5febaa84426",
    6: "9be06b094cc80281c9aec651d657abb9",
    7: "c9c134cb8f212a55426a522afccf8ec7",
    8: "1e70c4c26b7e58713ce040908457f2fc",
    9: "f05ff2cfd56820bb9be0059b4563cde1",
    10: "02989c18b5b0cec2bb04c63e544bc1b5",
    11: "485a2030161438bd0e8d8bd4a5f90052",
    12: "151bb5d5717c2939c6be7e8d4338f760",
    13: "0eece6b326742ba21e34086683ba9119",
    14: "c05112d23b4d96ac3a6496ddd40d10d6",
    15: "f086da52a7debafa8f0ab8e66c245814",
    16: "d31c6ef7d2db68f36ed78e8c81f0dc64",
    17: "c2501a3d1b2b00128fc4199b129d8d69",
    18: "2105db9cb91205c6a41df9e799238e49",
    19: "ee2fbab428b8a2ef7c11fcb2e7ce5d28",
    20: "249325e845faf8e0f35410e439ad61a2",
    21: "0fd8e99bf33a978dc51921d378fafcde",
    22: "ad7d6e0c05edafd7faed7601f7f3eaba",
}
VCF_A_SHA256 = {
    21: "086fc3a2e13cdf256f217509477669f7ec1f609c21cdb6f58c17588bf99acc39",
    22: "5d52145d6e3be132dc19ff525af2ae2e792511e60c49c148cb8eee669f114c2c",
}
VCF_B_SIZE = {
    1: 1165011543, 2: 1255861869, 3: 1058895733, 4: 1071020149, 5: 946995712,
    6: 959144250, 7: 870098463, 8: 824304010, 9: 644258549, 10: 741683063,
    11: 734583405, 12: 710187972, 13: 533918831, 14: 485261255, 15: 438397058,
    16: 473472094, 17: 415901551, 18: 418186091, 19: 344793450, 20: 327135853,
    21: 209774472, 22: 205612353,
}
VCF_B_SHA256 = {
    22: "a90c16c4ff2b3196476d506ae13cb3047fae8670163c7c932c4b0239aef3daf5",
}


def digest(path, kind):
    """Hex digest of path under `kind`, or its size in bytes for kind="size"."""
    if kind == "size":
        return str(os.path.getsize(path))
    h = hashlib.new(kind)
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@contextlib.contextmanager
def staged(dest):
    """Yield a private sibling of dest; publish it on success, remove it otherwise."""
    with tempfile.NamedTemporaryFile(dir=os.path.dirname(dest), prefix=os.path.basename(dest) + ".",
                                     delete=False) as fh:
        tmp = fh.name
    try:
        yield tmp
        os.chmod(tmp, 0o644)        # temporary files start owner-only
        os.replace(tmp, dest)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def fetch(url, dest, expect, label=""):
    """Stream url to dest (resumable at file granularity, not byte ranges).

    `expect` lists recorded (kind, value) pairs, e.g. [("md5", "...")]; every
    one must match, and a fetch without any is an error. An integrity failure
    exits with a one-line diagnostic before publishing the download.
    """
    if not expect:
        raise ValueError(f"no recorded checksum for {os.path.basename(dest)}")
    if os.path.exists(dest) and all(digest(dest, k) == v for k, v in expect):
        print(f"  [ok] {os.path.basename(dest)} already present")
        return dest
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    print(f"  [get] {label or os.path.basename(dest)} <- {url}")
    with staged(dest) as tmp:
        with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as out:
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                out.write(chunk)
        for kind, value in expect:
            got = digest(tmp, kind)
            if got != value:
                raise SystemExit(f"{kind} mismatch for {label or dest}: {got} != {value}")
    print(f"  [done] {dest} ({os.path.getsize(dest) / 1e6:.0f} MB)")
    return dest


def fetch_vcf(chrom):
    """Fetch S3 v5a, with EBI v5b as a fallback for transfer failures."""
    dest = os.path.join(SCRATCH, f"ALL.chr{chrom}.vcf.gz")
    v5a = [("md5", VCF_A_MD5[chrom])]
    if chrom in VCF_A_SHA256:
        v5a.append(("sha256", VCF_A_SHA256[chrom]))
    try:
        fetch(f"{S3}/{VCF_A.format(c=chrom)}", dest, v5a,
              label=f"chr{chrom} v5a (S3)")
        return
    except (OSError, HTTPException) as e:
        print(f"  [warn] S3 v5a failed ({e}); trying the EBI v5b fallback")
    v5b = [("size", VCF_B_SIZE[chrom])]
    if chrom in VCF_B_SHA256:
        v5b.append(("sha256", VCF_B_SHA256[chrom]))
    fetch(f"{EBI}/{VCF_B.format(c=chrom)}", dest, v5b, label=f"chr{chrom} v5b (EBI)")
    print(f"  [warn] chr{chrom} is the v5b re-release, not the v5a default -- "
          "expect agreement only to the last digits")


def fetch_panel():
    fetch(f"{S3}/integrated_call_samples_v3.20130502.ALL.panel",
          os.path.join(SCRATCH, "samples.panel"),
          expect=[("sha256", CHECKSUMS["samples.panel"])], label="samples.panel")


def fetch_maps(chroms):
    """SHAPEIT4 gmap files, plus plink-format maps derived from them."""
    tar_path = fetch(SHAPEIT4_MAPS, os.path.join(MAPS, "genetic_maps.b37.tar.gz"),
                     expect=[("sha256", CHECKSUMS["genetic_maps.b37.tar.gz"])],
                     label="SHAPEIT4 b37 maps")
    os.makedirs(MAPS, exist_ok=True)
    # plink-format maps for realdata_genome_loco.py: `chrom . cM bp` per line.
    # The Beagle host for these died (404, 2026-09-25), so reformat the same
    # SHAPEIT4 markers; read_plink_genetic_map skips short/header lines.
    with tarfile.open(tar_path) as tf:
        for c in chroms:
            member = f"chr{c}.b37.gmap.gz"
            # Neither map is replaced until the whole member has converted.
            with staged(os.path.join(MAPS, member)) as src, \
                    staged(os.path.join(MAPS, f"plink.chr{c}.GRCh37.map")) as dst:
                with tf.extractfile(member) as packed, open(src, "wb") as out:
                    shutil.copyfileobj(packed, out)
                with gzip.open(src, "rt") as inp, open(dst, "w") as out:
                    # keep the header to <= 3 whitespace fields; the reader skips
                    # short lines and '#'-leading lines
                    out.write("# SHAPEIT4-GRCh37-derived (scripts/fetch_1000g.py)\n")
                    for i, line in enumerate(inp):
                        if i == 0:                       # `pos chr cM` header
                            continue
                        pos, _, cm = line.split()
                        out.write(f"{c}\t.\t{cm}\t{pos}\n")
            print(f"  [ok] plink.chr{c}.GRCh37.map (converted from SHAPEIT4)")


def fetch_baselineld():
    try:
        fetch(BASELINELD, os.path.join(SCRATCH, "baselineLD_v2.2.tgz"),
              expect=[("sha256", CHECKSUMS["baselineLD_v2.2.tgz"])],
              label="baselineLD v2.2")
    except Exception as e:                      # noqa: BLE001 - fall through
        print(f"  [warn] alkesgroup host failed ({e}); trying the old data. host")
        fetch(BASELINELD_OLD, os.path.join(SCRATCH, "baselineLD_v2.2.tgz"),
              expect=[("sha256", CHECKSUMS["baselineLD_v2.2.tgz"])],
              label="baselineLD v2.2")


def build_cache(chroms):
    """Run the experiments' own thinned VCF parser (pure Python; minutes/chr)."""
    sys.path.insert(0, os.path.join(ROOT, "experiments"))
    import realdata_1000g_benchmarks as B      # noqa: E402
    for c in chroms:
        B.THIN.setdefault(c, 25)                # 1-in-10 only for chr22
        if not os.path.isfile(B.vcf_path(c)):
            raise FileNotFoundError(f"fetch chr{c} with --chrom before --build-cache")
        B.parse_and_cache(c)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--chrom", type=int, nargs="+", default=[],
                    help="autosomes to fetch (e.g. 21 22, or 1 ... 22)")
    ap.add_argument("--panel", action="store_true", help="fetch samples.panel")
    ap.add_argument("--maps", nargs="*", default=None, metavar="CHR",
                    help="fetch genetic maps; 'all' = 1..22, no value = 21 22 10")
    ap.add_argument("--baselineld", action="store_true",
                    help="fetch the baselineLD v2.2 annotation tarball")
    ap.add_argument("--build-cache", type=int, nargs="+", default=[], metavar="CHR",
                    help="parse fetched VCFs into the thinned .scratch_1000g/cache")
    args = ap.parse_args()

    for c in args.chrom:
        fetch_vcf(c)
    if args.panel:
        fetch_panel()
    if args.maps is not None:
        chroms = list(range(1, 23)) if "all" in args.maps else \
            [int(x) for x in args.maps] if args.maps else [21, 22, 10]
        fetch_maps(chroms)
    if args.baselineld:
        fetch_baselineld()
    if args.build_cache:
        build_cache(args.build_cache)


if __name__ == "__main__":
    main()
