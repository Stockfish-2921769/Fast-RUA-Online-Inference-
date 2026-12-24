#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""verify_tcp.py 离线单元测试，不连接机械臂。"""

import math
import os
import sys
import unittest

VISION = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, VISION)

import verify_tcp as vt  # noqa: E402


class FakeRobot:
    box_id = 0

    def __init__(self, result):
        self.result = result
        self.calls = []

    def _rpc(self, command, *args, **kwargs):
        self.calls.append((command, args, kwargs))
        return self.result


class TcpMathTests(unittest.TestCase):
    def test_as_six_rejects_bad_data(self):
        with self.assertRaises(vt.VerificationError):
            vt.as_six([1, 2, 3], "短数据")
        with self.assertRaises(vt.VerificationError):
            vt.as_six([1, 2, 3, 4, 5, float("nan")], "非有限数据")

    def test_rotation_angle_uses_full_orientation(self):
        base = [100, 200, 300, 180, 0, 0]
        rotated = [100, 200, 300, 180, 0, 30]
        self.assertAlmostEqual(vt.rotation_angle_deg(base, rotated), 30.0, places=6)
        self.assertAlmostEqual(vt.rotation_angle_deg(base, base), 0.0, places=6)

    def test_rotation_angle_handles_rpy_wrap(self):
        base = [0, 0, 0, 170, 0, -170]
        same = [0, 0, 0, 170, 0, 190]
        self.assertAlmostEqual(vt.rotation_angle_deg(base, same), 0.0, delta=1e-5)

    def test_orientation_diversity_checks_all_previous_samples(self):
        base = [0, 0, 0, 180, 0, 0]
        rx = [0, 0, 0, 160, 0, 0]
        small_rz = [0, 0, 0, 180, 0, 5]
        self.assertTrue(vt.orientation_is_diverse(rx, [base], 10.0))
        self.assertFalse(vt.orientation_is_diverse(small_rz, [base, rx], 10.0))


class FourPointTests(unittest.TestCase):
    def test_exact_match_passes(self):
        result = vt.evaluate_four_point(
            [43.5, 43.5, 174.5, 0, 0, 0],
            [43.5, 43.5, 174.5, 0, 0, 0],
            2.0,
        )
        self.assertTrue(result["position_passed"])
        self.assertEqual(result["error_3d_mm"], 0.0)

    def test_uses_3d_error_and_threshold(self):
        result = vt.evaluate_four_point(
            [43.5, 43.5, 174.5, 0, 0, 0],
            [44.5, 44.5, 174.5, 0, 0, 0],
            2.0,
        )
        self.assertAlmostEqual(result["error_3d_mm"], math.sqrt(2.0))
        self.assertTrue(result["position_passed"])

        result = vt.evaluate_four_point(
            [43.5, 43.5, 174.5, 0, 0, 0],
            [45.5, 45.5, 174.5, 0, 0, 0],
            2.0,
        )
        self.assertAlmostEqual(result["error_3d_mm"], math.sqrt(8.0))
        self.assertFalse(result["position_passed"])

    def test_orientation_difference_does_not_change_position_result(self):
        result = vt.evaluate_four_point(
            [43.5, 43.5, 174.5, 0, 0, 0],
            [43.5, 43.5, 174.5, 90, 90, 90],
            2.0,
        )
        self.assertTrue(result["position_passed"])

    def test_controller_command_contains_four_default_tcp_poses(self):
        robot = FakeRobot([43.5, 43.5, 174.5, 0, 0, 0, 0.98, 0, 0, 0, 0])
        samples = [
            [100 + index, 200, 300, 180 - index * 15, index * 5, 0]
            for index in range(4)
        ]
        raw = vt.calculate_four_point(robot, samples)
        self.assertEqual(raw[6], 0.98)
        self.assertEqual(len(robot.calls), 1)
        command, args, kwargs = robot.calls[0]
        self.assertEqual(command, "CalTcp4P")
        self.assertEqual(len(args), 25)  # boxID + 4 * 6 位姿
        self.assertEqual(args[0], 0)
        self.assertEqual(list(args[1:7]), samples[0])
        self.assertEqual(list(args[19:25]), samples[3])
        self.assertEqual(kwargs["timeout"], 30.0)

    def test_four_point_requires_exactly_four_samples(self):
        robot = FakeRobot([])
        with self.assertRaises(ValueError):
            vt.calculate_four_point(robot, [[0, 0, 0, 0, 0, 0]] * 3)
        self.assertEqual(robot.calls, [])

    def test_short_controller_response_is_rejected(self):
        robot = FakeRobot([1, 2, 3])
        with self.assertRaises(vt.VerificationError):
            vt.calculate_four_point(robot, [[0, 0, 0, 0, 0, 0]] * 4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
