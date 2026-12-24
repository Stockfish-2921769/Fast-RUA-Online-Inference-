import json
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import tip_plan as tp


class TipPlanTests(unittest.TestCase):
    def test_tool_tcp_matches_screenshot(self):
        tcp = tp.load_tool_tcp()
        self.assertEqual(tcp[:3], [1.645, -2.243, 190.078])

    def test_flange_is_above_tip_when_pointing_down(self):
        tip = [0.40, -0.50, 0.30]
        flange = tp.flange_pose_for_tip(tip, [0, 0, 100.0, 0, 0, 0], 0)
        self.assertAlmostEqual(flange[2] / 1000.0, 0.40, places=5)
        recovered = tp.tip_from_flange_pose(flange, [0, 0, 100.0, 0, 0, 0])
        np.testing.assert_allclose(recovered, tip, atol=1e-9)

    def test_tcp4_roundtrip(self):
        tip = [0.45, -0.52, 0.28]
        flange = tp.flange_pose_for_tip(tip, tp.TOOL_TCP_MM, 10)
        recovered = tp.tip_from_flange_pose(flange, tp.TOOL_TCP_MM)
        np.testing.assert_allclose(recovered, tip, atol=1e-9)

    def test_click_plan_hover_uses_config(self):
        xyz = np.zeros((20, 20, 3), float)
        xyz[:, :] = (0.40, -0.50, 0.30)
        snap = {
            'xyz': xyz,
            'act_pos': {'pose': [0, 0, 0, 0, 0, 0], 'tcp_pose': [0] * 6, 'ucs_pose': [0] * 6},
        }
        calib = json.loads((HERE / 'eye_in_hand.json').read_text(encoding='utf8'))
        calib['rotation'] = np.eye(3).tolist()
        calib['translation'] = [0, 0, 0]
        cfg = json.loads((HERE / 'config_elfin.json').read_text(encoding='utf8'))
        cfg['motion']['max_step_mm'] = 2000.0
        plan = tp.make_touch_plan(snap, (10, 10), calib, cfg, tool_tcp_mm=[0, 0, 100, 0, 0, 0], rz_deg=0)
        self.assertAlmostEqual(plan['target_base_m'][2], 0.30, places=4)
        self.assertAlmostEqual(plan['hover_tip_m'][2], 0.30 + cfg['robot']['tip_hover_m'], places=6)

    def test_mask_uses_highest_points(self):
        xyz = np.zeros((20, 20, 3), float)
        xyz[:, :] = (0.20, -0.50, 0.25)
        xyz[3:6, 6:14] = (0.20, -0.50, 0.35)
        mask = np.zeros((20, 20), bool)
        mask[3:16, 6:14] = True
        target, _ = tp.tip_from_mask(xyz, mask, np.eye(4))
        self.assertGreater(target[2], 0.30)

    def test_plan_from_mask_hovers_above_top(self):
        xyz = np.zeros((20, 20, 3), float)
        xyz[:, :] = (0.20, -0.50, 0.25)
        xyz[3:6, 6:14] = (0.20, -0.50, 0.35)
        mask = np.zeros((20, 20), bool)
        mask[3:16, 6:14] = True
        snap = {
            'xyz': xyz,
            'act_pos': {'pose': [0, 0, 0, 0, 0, 0], 'tcp_pose': [0] * 6, 'ucs_pose': [0] * 6},
        }
        calib = json.loads((HERE / 'eye_in_hand.json').read_text(encoding='utf8'))
        calib['rotation'] = np.eye(3).tolist()
        calib['translation'] = [0, 0, 0]
        cfg = json.loads((HERE / 'config_elfin.json').read_text(encoding='utf8'))
        cfg['motion']['max_step_mm'] = 2000.0
        plan = tp.make_touch_plan(
            snap, (10, 8), calib, cfg, tool_tcp_mm=[0, 0, 100, 0, 0, 0], rz_deg=0, mask=mask)
        self.assertEqual(plan['target_source'], 'sam_top')
        self.assertGreater(plan['target_base_m'][2], 0.30)
        self.assertAlmostEqual(
            plan['hover_tip_m'][2], plan['target_base_m'][2] + cfg['robot']['tip_hover_m'], places=6)
        self.assertAlmostEqual(plan['hover_tip_m'][0], plan['target_base_m'][0])
        self.assertAlmostEqual(plan['hover_tip_m'][1], plan['target_base_m'][1])

    def test_335_goes_to_wrist_look_not_tip_hover(self):
        xyz = np.zeros((20, 20, 3), float)
        xyz[:, :] = (0.20, -0.50, 0.25)
        xyz[3:6, 6:14] = (0.20, -0.50, 0.35)
        mask = np.zeros((20, 20), bool)
        mask[3:16, 6:14] = True
        snap = {
            'source': '335',
            'xyz': xyz,
            'act_pos': {'pose': [0, 0, 400, 180, 0, 0], 'tcp_pose': [0] * 6, 'ucs_pose': [0] * 6},
        }
        calib = json.loads((HERE / 'eye_in_hand.json').read_text(encoding='utf8'))
        calib['rotation'] = np.eye(3).tolist()
        calib['translation'] = [0, 0, 0]
        cfg = json.loads((HERE / 'config_elfin.json').read_text(encoding='utf8'))
        cfg['motion']['max_step_mm'] = 2000.0
        cfg['robot']['wrist_look_m'] = 0.30
        plan = tp.make_touch_plan(
            snap, (10, 8), calib, cfg, tool_tcp_mm=[0, 0, 100, 0, 0, 0],
            mask=mask, camera=np.eye(4))
        self.assertEqual(plan['stage'], 'first')
        self.assertAlmostEqual(plan['hover_m'], 0.30)
        self.assertAlmostEqual(plan['hover_flange'][2] / 1000.0,
                               plan['target_base_m'][2] + 0.30, places=3)

    def test_335_table_depth_still_plans_wrist_shot(self):
        xyz = np.zeros((20, 20, 3), float)
        xyz[:, :] = (0.20, -0.50, 0.25)
        mask = np.zeros((20, 20), bool)
        mask[:, 8:12] = True
        snap = {
            'source': '335',
            'xyz': xyz,
            'act_pos': {'pose': [0, 0, 400, 180, 0, 0], 'tcp_pose': [0] * 6, 'ucs_pose': [0] * 6},
        }
        calib = json.loads((HERE / 'eye_in_hand.json').read_text(encoding='utf8'))
        calib['rotation'] = np.eye(3).tolist()
        calib['translation'] = [0, 0, 0]
        cfg = json.loads((HERE / 'config_elfin.json').read_text(encoding='utf8'))
        cfg['motion']['max_step_mm'] = 2000.0
        cfg['robot']['wrist_look_m'] = 0.30
        plan = tp.make_touch_plan(
            snap, (10, 10), calib, cfg, tool_tcp_mm=[0, 0, 100, 0, 0, 0],
            mask=mask, camera=np.eye(4))
        self.assertEqual(plan['target_source'], 'mask_xy_table')
        self.assertEqual(plan['stage'], 'first')

    def test_tall_mask_with_only_table_depth_is_rejected(self):
        xyz = np.zeros((20, 20, 3), float)
        xyz[:, :] = (0.20, -0.50, 0.25)
        mask = np.zeros((20, 20), bool)
        mask[:, 8:12] = True
        with self.assertRaisesRegex(ValueError, '无法识别顶端'):
            tp.tip_from_mask(xyz, mask, np.eye(4))

    def test_rod_depth_keeps_top_not_table(self):
        xyz = np.zeros((20, 20, 3), float)
        xyz[:, :] = (0.20, -0.50, 0.25)
        xyz[2:18, 7:14] = (0.20, -0.50, 0.28)
        xyz[2:5, 7:14] = (0.20, -0.50, 0.42)
        mask = np.zeros((20, 20), bool)
        mask[2:18, 7:14] = True
        target, _ = tp.tip_from_mask(xyz, mask, np.eye(4))
        self.assertGreater(target[2], 0.38)
        self.assertLess(target[2], 0.45)

    def test_error_norm(self):
        flange = tp.flange_pose_for_tip([0.4, -0.5, 0.3], [0, 0, 100, 0, 0, 0])
        err = tp.tip_error_mm(flange, [0.4, -0.5, 0.302], [0, 0, 100, 0, 0, 0])
        self.assertAlmostEqual(err['z_mm'], -2.0, places=3)


if __name__ == '__main__':
    unittest.main()
