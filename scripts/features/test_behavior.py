"""Regression tests for time, coordinate and missing-data conventions."""
import math
import unittest

import numpy as np

from scripts.features.extract_behavior import deduplicate, describe, pose
from scripts.features.prepare_behavior import standardize


def frame(i, x, yaw, boxes, names, tracks, speeds):
    return dict(token=str(i), sample_next=str(i + 1), frame_idx=i, log_name="A", timestamp=i * 500000,
                ego2global_translation=[x, 0., 0.],
                ego2global_rotation=[math.cos(yaw/2), 0., 0., math.sin(yaw/2)],
                ego_dynamic_state=[10., 0., -1., 0.],
                anns=dict(gt_boxes=np.asarray(boxes, dtype=float).reshape(-1, 7),
                          gt_velocity_3d=np.asarray([[s, 0, 0] for s in speeds]).reshape(-1, 3),
                          gt_names=names, track_tokens=tracks))


def run(frames, k=2):
    return describe(frames, 0, [pose(f) for f in frames], 2, k)


class BehaviorTest(unittest.TestCase):
    def test_direction_and_shapes(self):
        first = frame(0, 0., 0., [[16.049, 0, 0, 4, 2, 1, 0], [1, 0, 0, 1, 1, 1, 0]],
                      ["vehicle", "barrier"], ["car", "barrier"], [5, 0])
        second = frame(1, 5., math.pi/2, [[0, -11.049, 0, 4, 2, 1, 0]], ["vehicle"], ["car"], [0])
        result = run([first, second])
        np.testing.assert_array_equal(result["static_counts"], [0, 1, 0, 0])
        np.testing.assert_array_equal(result["agent_mask"], [True, False])
        np.testing.assert_allclose(result["agent_features"][0, 4:8], [4, 2, -5, 0])
        np.testing.assert_allclose(result["agent_future_xy"][0, 0], [16.049, 0.], atol=1e-5)
        np.testing.assert_array_equal(result["agent_future_mask"][0], [True, False])
        np.testing.assert_allclose(result["lead_features"], [10., 5., 2.])
        np.testing.assert_allclose(result["ego_features"][0], [5, 0, math.pi/2, 10, -1, 0, math.pi, math.pi/10])

    def test_occlusion_and_lead_outside_k(self):
        first = frame(0, 0, 0, [[12, 0, 0, 4, 2, 1, 0], [1, 0, 0, 1, 1, 1, 0]],
                      ["vehicle", "pedestrian"], ["A", "B"], [15., 0.])
        second = frame(1, 0, 0, [], [], [], [])
        result = run([first, second], 1)
        self.assertEqual(result["agent_type_ids"][0], 2)
        self.assertFalse(result["agent_future_mask"].any())
        np.testing.assert_array_equal(result["lead_mask"], [True, True, False])
        self.assertFalse(result["curvature_mask"].any())

    def test_gap_wrap_and_padding(self):
        frames = [frame(i, i, math.radians(yaw), [], [], [], [])
                  for i, yaw in enumerate([179, -179, -178])]
        frames[2]["timestamp"] += 500000
        a = run(frames)
        self.assertFalse(a["agent_mask"].any() or a["lead_mask"].any())
        np.testing.assert_array_equal(a["ego_mask"], [True, False])
        self.assertAlmostEqual(a["ego_features"][0, 2], math.radians(2))
        frames[0]["sample_next"] = None
        self.assertFalse(run(frames)["ego_mask"].any())

    def test_train_only_standardization(self):
        valid = np.array([True, True, False, True])
        train = np.array([True, True, True, False])
        values = np.array([1., 3., 800., 101.])
        x, stats = standardize(values, valid, train)
        np.testing.assert_allclose(x, [-1., 1., 0., 99.])
        self.assertEqual(stats, dict(valid_train=2, mean=2., std=1.))
        np.testing.assert_array_equal(standardize(np.ones(4), valid, train)[0], np.zeros(4))
        with self.assertRaises(ValueError):
            standardize(values, ~train, train)

    def test_time_filter(self):
        keep = deduplicate(np.array(["B", "A", "A", "B", "A"]),
                           np.array([0, 2000000, 0, 1999999, 500000]), 2.)
        np.testing.assert_array_equal(keep, [True, True, True, False, False])


if __name__ == "__main__":
    unittest.main()
