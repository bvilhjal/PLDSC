import unittest

import numpy as np

from pldsc.simulate import ar1_haps, ndtri, simulate_admixture


class AdmixtureFamilyTests(unittest.TestCase):
    def test_returns_exactly_n_indiv_when_divisible(self):
        rng = np.random.default_rng(np.random.PCG64(5))
        G, chrom, pos = simulate_admixture(rng, [10, 12], 8, families=True, sibs=4)
        self.assertEqual(G.shape, (8, 22))

    def test_rejects_indivisible_family_sizes(self):
        rng = np.random.default_rng(np.random.PCG64(6))
        with self.assertRaisesRegex(ValueError, "multiple"):
            simulate_admixture(rng, [10, 12], 10, families=True, sibs=4)


    def test_endpoint_frequencies_are_exact(self):
        rng = np.random.default_rng(np.random.PCG64(7))
        freqs = np.column_stack((np.zeros(3), np.ones(3)))
        haplotypes = ar1_haps(rng, freqs, 0.6)
        np.testing.assert_array_equal(haplotypes[:, 0], 0.0)
        np.testing.assert_array_equal(haplotypes[:, 1], 1.0)
        thresholds = ndtri(np.array([0.0, 1.0]))
        self.assertTrue(np.isneginf(thresholds[0]))
        self.assertTrue(np.isposinf(thresholds[1]))

    def test_rejects_out_of_range_frequencies(self):
        rng = np.random.default_rng(np.random.PCG64(8))
        for bad in (-1e-12, 1.0 + 1e-12, np.nan, np.inf):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, "within"):
                    ar1_haps(rng, np.array([[0.5, bad]]), 0.6)


if __name__ == "__main__":
    unittest.main()
