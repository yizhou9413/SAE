"""Synthetic tests only. Do not export or sample real training rows."""
import unittest
import numpy as np

from scripts.selection.protocol import (baseline, budget_count, pool_mask, proportional_counts,
                                        shared_seed, training_pools, uniform_times, validation_subset)
from scripts.selection.audit_pools import solar_altitude


class ProtocolTest(unittest.TestCase):
    def test_timestamp_boundary(self):
        logs = np.array(["A", "A", "A", "B", "B"])
        t = np.array([0, 499800, 990000, 0, 489999])
        np.testing.assert_array_equal(pool_mask(logs, t, 0.5), [1, 0, 1, 1, 0])
        np.testing.assert_array_equal(pool_mask(logs, t, 0.5, 10000), [1, 1, 1, 1, 0])
        self.assertEqual(budget_count(85109, 50), 42555)

    def test_common_training_pool(self):
        plan = dict(train_size=8, seed_size=1, tolerance_us=0,
                    budgets=[dict(percent=25, gap_s=1, pool_size=4)])
        pool = training_pools(np.array(["A"]*8+["B"]*2), np.arange(10)*500000,
                              np.arange(10) < 8, plan)[25]
        np.testing.assert_array_equal(np.flatnonzero(pool), [0, 2, 4, 6])
        plan["budgets"][0]["percent"] = 50
        with self.assertRaises(ValueError):
            training_pools(np.array(["A"]*10), np.arange(10)*500000, np.arange(10) < 8, plan)

    def test_identical_seed_across_non_nested_pools(self):
        pools = {15: np.array([1, 1, 1, 0], bool), 25: np.array([0, 1, 1, 1], bool)}
        seed = shared_seed(pools, 0, 2)
        np.testing.assert_array_equal(seed, [0, 1, 1, 0])
        with self.assertRaises(ValueError):
            shared_seed(pools, 0, 3)

    def test_controls(self):
        logs = np.array(["B", "A"]*20)
        times = np.arange(40)*500000
        pool = np.arange(40) % 3 != 0
        seed = pool & (np.arange(40) < 5)
        for method in ("pool_random", "uniform_time"):
            args = (method, pool, seed, 14, logs, times, 42)
            sample = baseline(*args)
            np.testing.assert_array_equal(sample, baseline(*args))
            self.assertEqual(sample.sum(), 14)
            self.assertTrue(sample[seed].all() and not sample[~pool].any())
            with self.assertRaises(ValueError):
                baseline(method, pool, ~pool, 14, logs, times, 42)
        times = np.array([0, 1, 10, 11, 12, 15, 95, 99])
        for n in range(len(times)+1):
            idx = uniform_times(times, n)
            self.assertEqual(len(set(idx)), n)
            self.assertTrue(np.all(np.diff(idx) > 0))
        np.testing.assert_array_equal(uniform_times(np.arange(11), 2), [2, 7])

    def test_validation_is_stable(self):
        rows = [("A" if i < 4 else "B", i, str(i)) for i in range(10)]
        self.assertEqual(validation_subset(rows, 5), validation_subset(rows[::-1], 5))
        self.assertEqual([r[0] for r in validation_subset(rows, 5)], ["A"]*2 + ["B"]*3)
        np.testing.assert_array_equal(proportional_counts([1, 1, 1], 2), [1, 1, 0])
        with self.assertRaises(ValueError):
            validation_subset(rows, 11)

    def test_utc_solar_proxy(self):
        t = np.array(["2021-03-20T00:00", "2021-03-20T12:00"], dtype="datetime64[us]").astype(np.int64)
        midnight, noon = solar_altitude(t, 0., 0.)
        self.assertLess(midnight, -85)
        self.assertGreater(noon, 85)


if __name__ == "__main__":
    unittest.main()
