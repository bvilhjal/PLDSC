import os
import tempfile
import unittest

import numpy as np

from pldsc.genome import (
    brute_full_scores,
    grm_eigh,
    hard_projection,
    interpolate_cm,
    pc_operator,
    pc_whitener,
    read_plink_genetic_map,
    spectral_full_scores,
    standardize,
    structure_share,
    unit_columns,
    windowed_scores,
)


def _toy_genotypes(seed=0, n=60, m=40):
    rng = np.random.default_rng(np.random.PCG64(seed))
    p = rng.uniform(0.1, 0.9, size=m)
    return (rng.random((n, m)) < p).astype(float) + (rng.random((n, m)) < p)


class StandardizeTests(unittest.TestCase):
    def test_columns_are_centered_and_hwe_scaled(self):
        G = _toy_genotypes()
        X = standardize(G)
        np.testing.assert_allclose(X.mean(axis=0), 0.0, atol=1e-12)
        # Column j must equal (g_j - 2 p_j) / sqrt(2 p_j (1 - p_j)) exactly.
        p = G.mean(axis=0) / 2.0
        expected = (G - 2.0 * p) / np.sqrt(2.0 * p * (1.0 - p))
        np.testing.assert_allclose(X, expected, rtol=0, atol=1e-12)

    def test_monomorphic_column_is_left_centered_not_nan(self):
        G = _toy_genotypes(seed=99, n=30, m=5)
        G[:, 2] = 2.0  # fixed homozygote -> zero variance
        X = standardize(G)
        self.assertTrue(np.all(np.isfinite(X)))
        np.testing.assert_allclose(X[:, 2], 0.0, atol=1e-12)

    def test_rejects_missing_codes_and_out_of_range_dosages(self):
        for value in (-9.0, -1e-6, 2.5, 3.0, np.nan, np.inf):
            G = _toy_genotypes(n=30, m=5)
            G[4, 2] = value
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "between 0 and 2"):
                standardize(G)


class SpectralFullScoreTests(unittest.TestCase):
    def test_spectral_matches_brute_force(self):
        # The whole point of the engine: the O(M N^2) spectral score equals the
        # O(M^2) brute-force sum of squared correlations, exactly.
        Xn, _ = unit_columns(standardize(_toy_genotypes(seed=1, n=50, m=70)))
        np.testing.assert_allclose(
            spectral_full_scores(Xn), brute_full_scores(Xn), rtol=0, atol=1e-9
        )

    def test_spectral_matches_brute_force_after_whitening(self):
        # D1 uses X.T @ P @ X. Normalising P @ X instead would square P,
        # even though the spectral and brute sums on those columns agree.
        X = standardize(_toy_genotypes(seed=2, n=48, m=64))
        w, U = grm_eigh(X)
        P = pc_operator(w, U, 0.5)
        gram = X.T @ P @ X
        q = np.diag(gram)
        expected = (gram**2 / np.outer(q, q)).sum(axis=1)
        Xn, _ = unit_columns(pc_whitener(w, U, 0.5) @ X)
        np.testing.assert_allclose(spectral_full_scores(Xn), expected, rtol=0, atol=1e-9)

    def test_self_term_is_one_per_snp(self):
        # Each SNP's own r^2 = 1 contributes exactly 1; with independent columns
        # the score should sit just above 1.
        rng = np.random.default_rng(np.random.PCG64(3))
        Xn, _ = unit_columns(rng.standard_normal((200, 5)))
        scores = spectral_full_scores(Xn)
        self.assertTrue(np.all(scores >= 1.0 - 1e-9))


class WindowedScoreTests(unittest.TestCase):
    def test_full_window_equals_genome_wide_score(self):
        Xn, _ = unit_columns(standardize(_toy_genotypes(seed=4, n=40, m=30)))
        coord = np.arange(30, dtype=float)
        windowed = windowed_scores(Xn, coord, window=100.0)  # spans everything
        np.testing.assert_allclose(
            windowed, brute_full_scores(Xn), rtol=0, atol=1e-9
        )

    def test_window_is_a_subset_of_the_full_score(self):
        Xn, _ = unit_columns(standardize(_toy_genotypes(seed=5, n=40, m=50)))
        coord = np.sort(np.random.default_rng(6).uniform(0, 10, 50))
        narrow = windowed_scores(Xn, coord, window=0.5)
        full = brute_full_scores(Xn)
        # Squared correlations are nonnegative, so a window never exceeds the
        # full sum and always includes the self-term.
        self.assertTrue(np.all(narrow <= full + 1e-9))
        self.assertTrue(np.all(narrow >= 1.0 - 1e-9))

    def test_include_self_toggle(self):
        Xn, _ = unit_columns(standardize(_toy_genotypes(seed=7, n=40, m=20)))
        coord = np.arange(20, dtype=float)
        with_self = windowed_scores(Xn, coord, 100.0, include_self=True)
        without = windowed_scores(Xn, coord, 100.0, include_self=False)
        np.testing.assert_allclose(with_self - without, 1.0, rtol=0, atol=1e-9)

    def test_dense_window_crosses_both_tile_boundaries(self):
        # Identical columns give one per neighbour. Repeated coordinates and
        # variants at exactly one unit exercise the inclusive window edges.
        n_tied = 2050
        coord = np.r_[np.zeros(n_tied), 1.0, 2.0, 3.0]
        unit = np.ones((1, coord.size))
        expected = np.r_[np.full(n_tied, n_tied), n_tied + 1, 2, 1]
        np.testing.assert_array_equal(
            windowed_scores(unit, coord, 1.0, include_self=False), expected
        )

    def test_include_self_must_be_boolean(self):
        for value in ("False", 1, None):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "include_self must be a Boolean"):
                windowed_scores(np.eye(3), np.arange(3.0), 1.0, include_self=value)

    def test_rejects_unsorted_coord(self):
        Xn, _ = unit_columns(standardize(_toy_genotypes(seed=8, n=40, m=10)))
        with self.assertRaisesRegex(ValueError, "nondecreasing"):
            windowed_scores(Xn, np.arange(10)[::-1].astype(float), 1.0)


class OperatorTests(unittest.TestCase):
    def test_pc_operator_matches_benchmark_definition(self):
        X = standardize(_toy_genotypes(seed=9, n=40, m=55))
        w, U = grm_eigh(X)
        P = pc_operator(w, U, 0.5)
        # Reproduce the benchmark's pcov closed form independently.
        d = 1.0 / (0.5 * w + 0.5)
        Vinv = (U * d) @ U.T
        v1 = Vinv @ np.ones(40)
        expected = Vinv - np.outer(v1, v1) / v1.sum()
        np.testing.assert_allclose(P, expected, rtol=0, atol=1e-10)

    def test_whitener_projects_the_whitened_intercept(self):
        # A non-centred GRM distinguishes the GLS intercept from simple centring.
        w, U = grm_eigh(_toy_genotypes(seed=13, n=20, m=32))
        A = pc_whitener(w, U, 0.7)
        np.testing.assert_allclose(A.T @ A, pc_operator(w, U, 0.7), rtol=0, atol=1e-12)

    def test_pc_operator_annihilates_the_intercept(self):
        X = standardize(_toy_genotypes(seed=10, n=36, m=48))
        w, U = grm_eigh(X)
        P = pc_operator(w, U, 0.7)
        np.testing.assert_allclose(P @ np.ones(36), 0.0, atol=1e-9)
        np.testing.assert_allclose(np.ones(36) @ P, 0.0, atol=1e-9)

    def test_hard_projection_removes_top_eigenvectors(self):
        X = standardize(_toy_genotypes(seed=11, n=40, m=50))
        w, U = grm_eigh(X)
        Xp = hard_projection(X, U, 3)
        top = U[:, ::-1][:, :3]
        np.testing.assert_allclose(top.T @ Xp, 0.0, atol=1e-9)

    def test_pc_operator_rejects_degenerate_h2(self):
        X = standardize(_toy_genotypes(seed=12, n=30, m=30))
        w, U = grm_eigh(X)
        for bad in (0.0, 1.0, -0.1, 1.2):
            with self.assertRaises(ValueError):
                pc_operator(w, U, bad)
            with self.assertRaises(ValueError):
                pc_whitener(w, U, bad)


class StructureShareTests(unittest.TestCase):
    def test_no_whitening_is_zero_share(self):
        s = np.array([2.0, 3.0, 4.0])
        self.assertAlmostEqual(structure_share(s, s), 0.0, places=12)

    def test_half_removed_is_half_share(self):
        o = np.array([4.0, 4.0])
        w = np.array([2.0, 2.0])
        self.assertAlmostEqual(structure_share(o, w), 0.5, places=12)

    def test_rejects_length_mismatch(self):
        with self.assertRaisesRegex(ValueError, "same length"):
            structure_share(np.array([2.0, 3.0]), np.array([2.0, 3.0, 4.0]))


class InterpolateCmTests(unittest.TestCase):
    def test_linear_map_interpolates_exactly(self):
        map_bp = np.array([0.0, 1e6, 2e6])
        map_cm = np.array([0.0, 1.0, 2.0])  # 1 cM per Mb
        bp = np.array([5e5, 1.5e6])
        np.testing.assert_allclose(
            interpolate_cm(bp, map_bp, map_cm), [0.5, 1.5], rtol=0, atol=1e-12
        )

    def test_extrapolation_uses_flanking_rate_not_flat(self):
        map_bp = np.array([1e6, 2e6, 3e6])
        map_cm = np.array([1.0, 3.0, 4.0])  # 2 cM per Mb, then 1
        # Each side keeps moving at its own end rate, not clamped.
        cm = interpolate_cm(np.array([0.0, 5e6]), map_bp, map_cm)
        np.testing.assert_allclose(cm, [-1.0, 6.0], rtol=0, atol=1e-9)

    def test_cm_is_monotonic_across_the_boundary(self):
        map_bp = np.array([1e6, 2e6])
        map_cm = np.array([1.0, 3.0])
        bp = np.array([0.5e6, 1.0e6, 1.5e6, 2.0e6, 2.5e6])
        cm = interpolate_cm(bp, map_bp, map_cm)
        self.assertTrue(np.all(np.diff(cm) > 0))

    def test_rejects_nonincreasing_map(self):
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            interpolate_cm(np.array([1.0]), np.array([2.0, 1.0]), np.array([0.0, 1.0]))


class ReadPlinkMapTests(unittest.TestCase):
    def _write(self, text):
        fd, path = tempfile.mkstemp(suffix=".map")
        with os.fdopen(fd, "w") as fh:
            fh.write(text)
        self.addCleanup(os.remove, path)
        return path

    def test_parses_chr_marker_cm_bp_layout(self):
        path = self._write(
            "22\t.\t0.000000\t16051347\n"
            "22\t.\t0.010291\t16052618\n"
            "22\t.\t0.018472\t16053624\n"
        )
        map_bp, map_cm = read_plink_genetic_map(path)
        np.testing.assert_allclose(map_bp, [16051347, 16052618, 16053624])
        np.testing.assert_allclose(map_cm, [0.0, 0.010291, 0.018472])

    def test_collapses_duplicate_bp_to_stay_strictly_increasing(self):
        path = self._write(
            "1 . 0.0 1000\n"
            "1 . 0.5 2000\n"
            "1 . 0.7 2000\n"   # duplicate bp
            "1 . 1.0 3000\n"
        )
        map_bp, map_cm = read_plink_genetic_map(path)
        np.testing.assert_array_equal(map_bp, [1000, 2000, 3000])
        np.testing.assert_array_equal(map_cm, [0.0, 0.5, 1.0])  # the first cM is kept
        # The reader's output must be directly usable by interpolate_cm.
        cm = interpolate_cm(np.array([1500.0, 2500.0]), map_bp, map_cm)
        np.testing.assert_allclose(cm, [0.25, 0.75])

    def test_skips_comment_lines(self):
        # scripts/fetch_1000g.py stamps a provenance header on the maps it
        # converts; a prose header must not reach the float parser.
        path = self._write(
            "# SHAPEIT4-GRCh37-derived (scripts/fetch_1000g.py)\n"
            "22 . 0.000000 16051347\n"
            "22 . 0.010291 16052618\n"
        )
        map_bp, map_cm = read_plink_genetic_map(path)
        np.testing.assert_allclose(map_bp, [16051347, 16052618])
        np.testing.assert_allclose(map_cm, [0.0, 0.010291])


def test_map_and_window_domains():
    import pytest
    np.testing.assert_array_equal(windowed_scores(np.eye(2), [1, 1], 0), [1, 1])
    for coord, width in [([1, np.nan], 0), ([1, 2], np.inf), ([1, 2], -1)]:
        with pytest.raises(ValueError):
            windowed_scores(np.eye(2), coord, width)
    for bp, anchors, cm in [([np.inf], [1, 2], [0, 1]), ([1], [1, np.nan], [0, 1]),
                            ([1], [1, 2], [np.nan, 1]), ([1], [1, 2], [1, 0])]:
        with pytest.raises(ValueError):
            interpolate_cm(bp, anchors, cm)


def test_brute_requires_positive_integral_block():
    import pytest
    for block in (-1, 0, True, 1.5):
        with pytest.raises(ValueError, match="block"):
            brute_full_scores(np.eye(3), block)


if __name__ == "__main__":
    unittest.main()
