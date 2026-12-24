"""两份实测方向要求的离线回归；不连接机械臂，也不证明实物已标定。"""
import ast
import contextlib
import copy
import io
import json
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

VISION = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VISION))
import grasp_geometry as geom
import grasp_target as gt
from test_route_a import _grasp_fixture, _FakeRobot, _FakeGripper


class AxisXYTests(unittest.TestCase):
    def setUp(self):
        self.cfg = json.loads((VISION / 'config_elfin.json').read_text(encoding='utf8'))
        # Historical replay uses the old 12 mm / 174.5 mm numbers, not 12-17 flange_xy.
        self.cfg['robot']['flange_to_tip_m'] = .1745
        self.cfg['gripper']['xy_compensation']['flange_xy_m'] = [0.0, 0.0]
        self.cfg['gripper']['xy_compensation']['distance_m'] = .012

    def test_negative_distance_has_confirmed_reverse_directions(self):
        self.cfg['gripper']['xy_compensation']['distance_m'] = -.012
        cases = [(7.126432942846577, [-.011907297716967174, -.0014887112142750612]),
                 (146.5727206949681, [-.010015028126798288, .006610537922093723])]
        for yaw, expected in cases:
            actual = geom.get_xy_compensation(self.cfg, yaw)['offset_base_m']
            for a, b in zip(actual, expected):
                self.assertAlmostEqual(a, b)

    def record(self, suffix):
        path = VISION / ('results/20261209_' + suffix) / 'grasp_runtime.log'
        if not path.exists():
            self.skipTest('现场日志未拷贝')
        line = next(s for s in path.read_text(encoding='utf8').splitlines()
                    if 'grasp_result={' in s)
        return ast.literal_eval(line.split('grasp_result=', 1)[1])

    def plan(self, suffix):
        recorded = self.record(suffix)
        payload, _ = _grasp_fixture()
        payload.update(tcp_name='TCP', standoff_m=.2045, tool_z_offset_m=.1745,
                       box_grasp=recorded['box_grasp'], descent_confirmed=False)
        return payload, recorded, gt.prepare_grasp(payload, self.cfg)

    def test_021_preserves_previous_tcp_minus12_physical_effect(self):
        _, old, plan = self.plan('134021')
        theta = math.radians(old['target_rz_deg'])
        expected = [.012 * math.cos(theta), .012 * math.sin(theta)]
        self.assertEqual(plan['box']['center_base_xy_m'], old['box_grasp']['center_base_xy_m'])
        for i in range(2):
            self.assertAlmostEqual(plan['xy_compensation']['offset_base_m'][i], expected[i])
        # Switching from tip TCP_1 to flange TCP changes commanded Z, not physical tip Z.
        self.assertAlmostEqual(plan['hover'][2], old['contact_geometry']['box_top_m'] * 1000 + 30 + 174.5)
        self.assertAlmostEqual(plan['grasp'][2], old['contact_geometry']['tip_grasp_m'] * 1000 + 174.5)

    def test_822_reverses_old_offset_with_24mm_change(self):
        _, old, plan = self.plan('134822')
        theta = math.radians(old['target_rz_deg'])
        old_shift = [.012 * math.cos(theta), .012 * math.sin(theta)]
        new_shift = plan['xy_compensation']['offset_base_m']
        for i in range(2):
            self.assertAlmostEqual(new_shift[i], -old_shift[i])
        self.assertAlmostEqual(math.hypot(*(new_shift[i] - old_shift[i] for i in range(2))), .024)

    def test_same_box_different_start_angles_keeps_xy_and_shortest_turn(self):
        payload, _, _ = self.plan('134822')
        final_xy = []
        final_yaw = []
        for initial in [-33.427279305, 146.572720695]:
            cfg = copy.deepcopy(self.cfg)
            cfg['gripper']['home_before_grasp'] = False
            robot = _FakeRobot()
            robot.pose[5] = initial
            gripper = _FakeGripper((1000, 1), (420, 2, True), (420, 2))
            with patch.object(gt, 'gripper', gripper), patch.object(gt.time, 'sleep'), contextlib.redirect_stdout(io.StringIO()):
                result = gt.execute_grasp(robot, payload, cfg)
            self.assertEqual(result['stage'], 'hover_aligned')
            self.assertEqual(len(robot.moves), 2)
            self.assertEqual(gripper.grab_timeouts, [])
            self.assertEqual(robot.moves[0][0][:3], robot.moves[1][0][:3])
            final_xy.append(result['grasp_target_base_m'][:2])
            final_yaw.append(result['target_rz_deg'])
        self.assertEqual(final_xy[0], final_xy[1])
        self.assertAlmostEqual(final_yaw[1] - final_yaw[0], 180)

    def test_pca_sign_and_full_turns_do_not_flip_compensation(self):
        for yaw in [5.3286, -33.4273, -60, 60]:
            expected = geom.get_xy_compensation(self.cfg, yaw)['offset_base_m']
            for k in [-4, -1, 1, 2, 4]:
                actual = geom.get_xy_compensation(self.cfg, yaw + k * 180)['offset_base_m']
                for a, b in zip(actual, expected):
                    self.assertAlmostEqual(a, b)

    def test_uncertain_boundary_refused_before_motion(self):
        reference = self.cfg['gripper']['xy_compensation']['reference_rz_deg']
        for delta in [85.01, 89.99, 90, 90.01, 94.99, -89.99]:
            with self.assertRaisesRegex(ValueError, '分界'):
                geom.get_xy_compensation(self.cfg, reference + delta)

    def test_tcp1_double_compensation_rejected(self):
        self.cfg['robot']['tcp_name'] = 'TCP_1'
        with self.assertRaisesRegex(ValueError, '禁止叠加'):
            geom.get_xy_compensation(self.cfg, 5)

    def test_zero_disables_correction_and_signed_value_is_supported(self):
        original = geom.get_xy_compensation(self.cfg, 5)['offset_base_m']
        self.cfg['gripper']['xy_compensation']['distance_m'] = -.012
        opposite = geom.get_xy_compensation(self.cfg, 5)['offset_base_m']
        for a, b in zip(original, opposite):
            self.assertAlmostEqual(a, -b)
        self.cfg['gripper']['xy_compensation']['distance_m'] = 0
        self.cfg['robot']['tcp_name'] = 'TCP_1'
        self.assertEqual(geom.get_xy_compensation(self.cfg, 95)['offset_base_m'], [0, 0])

    def test_old_tcp_and_config_targets_are_rejected(self):
        payload, _, _ = self.plan('134021')
        payload['tcp_name'] = 'TCP_1'
        with self.assertRaisesRegex(ValueError, '重新发布'):
            gt.prepare_grasp(payload, self.cfg)
        payload['tcp_name'] = 'TCP'
        payload['grasp_config_signature'] = geom.grasp_config_signature(self.cfg)
        changed = copy.deepcopy(self.cfg)
        changed['gripper']['xy_compensation']['distance_m'] = .010
        with self.assertRaisesRegex(ValueError, '配置不一致'):
            gt.prepare_grasp(payload, changed)


if __name__ == '__main__':
    unittest.main()
