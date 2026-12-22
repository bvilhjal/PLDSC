"""Smoke tests for pldsc.plotting (skipped when matplotlib is absent)."""
import os
import tempfile
import unittest
import warnings

import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")
    HAS_MPL = True
except ImportError:                                  # pragma: no cover
    HAS_MPL = False

from pldsc.plotting import forest_plot, kappa_heatmap, kappa_profile  # noqa: E402


@unittest.skipUnless(HAS_MPL, "matplotlib not installed")
class PlottingSmokeTests(unittest.TestCase):
    def setUp(self):
        fd, self.png = tempfile.mkstemp(suffix=".png")
        os.close(fd)
        self.addCleanup(os.remove, self.png)
        import matplotlib.pyplot as plt
        plt.close("all")

    def test_heatmap_origin_independent_of_style(self):
        with matplotlib.rc_context({"image.origin": "lower"}):
            ax = kappa_heatmap([[.5], [1]], ["a", "b"], ["c"])
        self.assertEqual(ax.images[0].origin, "upper")

    def test_kappa_heatmap_annotates_grid(self):
        rng = np.random.default_rng(1)
        K = rng.uniform(0.6, 1.0, size=(3, 3))
        ax = kappa_heatmap(K, ["EUR 0.9+AFR", "EUR 0.75+AFR", "EUR 0.5+AFR"],
                           ["rho=1", "rho=0.8", "rho=0.6"], path=self.png)
        self.assertEqual(len(ax.texts), 9)
        self.assertGreater(os.path.getsize(self.png), 0)
        # imshow draws row 0 at the top, as the docstring states.
        self.assertGreater(ax.get_ylim()[0], ax.get_ylim()[1])

    def test_kappa_heatmap_limits_use_observed_cells(self):
        ax = kappa_heatmap([[.61, np.nan], [np.inf, 1.03]], ["a", "b"], ["c", "d"], path=self.png)
        im = ax.images[0]
        self.assertEqual(im.get_clim(), (.61, 1.03))
        np.testing.assert_array_equal(im.get_array().mask, [[False, True], [True, False]])
        self.assertEqual([t.get_text() for t in ax.texts], ["0.610", "1.030"])
        self.assertGreater(os.path.getsize(self.png), 0)

    def test_kappa_heatmap_requires_observed_cells(self):
        with self.assertRaisesRegex(ValueError, "at least one finite"):
            kappa_heatmap([[np.nan, -np.inf]], ["a"], ["b", "c"])
        with self.assertRaisesRegex(ValueError, "at least one finite"):
            kappa_heatmap(np.empty((0, 1)), [], ["c"])

    def test_kappa_profile_draws_gate_lines(self):
        K = np.full((5, 2), 0.75)
        ax = kappa_profile(K, [18, 19, 20, 21, 22], ancestries=["AFR", "EAS"],
                           path=self.png)
        # one dashed gate line + one dotted reference line among 2 data lines
        self.assertEqual(sum(line.get_linestyle() in ("--", ":")
                             for line in ax.lines), 2)

    def test_forest_plot_orders_by_relative_change(self):
        ax = forest_plot(["t1", "t2", "t3"], [0.2, 0.2, 0.2],
                         [0.1, 0.15, 0.19], [0.01, 0.01, 0.01], path=self.png)
        labels = [t.get_text() for t in ax.get_yticklabels()]
        self.assertEqual(labels, ["t3", "t2", "t1"])   # bottom-up; t1 on top

    def test_kappa_profile_rejects_an_empty_chromosome_list(self):
        with self.assertRaises(ValueError):
            kappa_profile(np.zeros((0, 1)), [])

    def test_forest_plot_checks_se_and_orders_a_zero_estimate_last(self):
        with self.assertRaises(ValueError):
            forest_plot(["t1", "t2"], [0.3, 0.2], [0.25, 0.18], [0.02])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            ax = forest_plot(["t1", "t2"], [0.3, 0.2], [0.0, 0.18], [0.02, 0.02],
                             path=self.png)
        self.assertEqual([str(w.message) for w in caught if "divide by zero" in str(w.message)], [])
        self.assertEqual([t.get_text() for t in ax.get_yticklabels()], ["t2", "t1"])

    def test_shape_mismatches_raise(self):
        with self.assertRaises(ValueError):
            kappa_heatmap(np.zeros((2, 2)), ["a"], ["b", "c"])
        with self.assertRaises(ValueError):
            kappa_profile(np.zeros((3, 2)), [1, 2])


if __name__ == "__main__":
    unittest.main()
