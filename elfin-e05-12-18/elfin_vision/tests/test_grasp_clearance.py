"""抓取中心、水平间隙、旧配置与开爪反馈的离线回归。"""
import contextlib
import copy
import io
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

VISION = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VISION))
import grasp_geometry as geom
import grasp_target as gt
import publish_target as pt
from test_route_a import _grasp_fixture, _FakeRobot, _FakeGripper


class ClearanceTests(unittest.TestCase):
    def test_width_threshold_and_each_side_gap(self):
        _, cfg = _grasp_fixture()
        cfg['gripper'].update(max_grasp_width_m=.0785, jaw_side_clearance_m=.00075)
        result = geom.get_opening_clearance(cfg, {'short_m':.0785})
        self.assertAlmostEqual(result['worst_side_clearance_m'], .00075)
        with self.assertRaisesRegex(ValueError, '抓取上限'):
            geom.get_opening_clearance(cfg, {'short_m':.078501})
        with self.assertRaisesRegex(ValueError, '抓取上限'):
            geom.get_opening_clearance(cfg, {'short_m':.0738, 'collision_width_m':.079})
        cfg['gripper']['center_uncertainty_m'] = .015
        with self.assertRaisesRegex(ValueError, '横向余量不足'):
            geom.get_opening_clearance(cfg, {'short_m':.0738})

    def test_cloud_center_and_top_used_without_xy_compensation(self):
        payload, cfg = _grasp_fixture()
        payload['box_grasp']['center_base_xy_m'] = [.31,-.09]
        payload['box_grasp']['top_m'] = .055
        plan = gt.prepare_grasp(payload,cfg)
        self.assertAlmostEqual(plan['target_m'][0], .31)
        self.assertAlmostEqual(plan['target_m'][1], -.09)
        self.assertAlmostEqual(plan['hover'][2], 85)
        self.assertEqual(plan['hover'][:2], plan['grasp'][:2])
        cfg['gripper']['center_offset_base_m'] = {'negative_x':-.015}
        with self.assertRaisesRegex(ValueError, '已撤除'):
            gt.prepare_grasp(payload,cfg)

    def test_density_bias_does_not_define_center(self):
        points = [[.3+i*.003,-.1+j*.0025,.05] for i in range(-20,21) for j in range(-8,9)]
        points += [[.24,-.1+j*.0025,.05] for j in range(-8,9)]*30
        box = pt.estimate_box_grasp(points,pt.EyeToHandCalib.from_identity())
        self.assertLess(box['point_mean_base_xy_m'][0], .28)
        self.assertAlmostEqual(box['center_base_xy_m'][0],.3,places=3)
        self.assertAlmostEqual(box['center_base_xy_m'][1],-.1,places=3)

    def test_reject_published_config_if_executor_stale(self):
        payload,cfg = _grasp_fixture()
        payload['grasp_config_signature'] = geom.grasp_config_signature(cfg)
        cfg['gripper']['jaw_rz_offset_deg'] = 20.428
        with self.assertRaisesRegex(ValueError,'发布与执行配置不一致'):
            gt.prepare_grasp(payload,cfg)

    def test_insufficient_actual_opening_blocks_before_motion(self):
        payload,cfg = _grasp_fixture()
        payload['box_grasp'].update(long_m=.12,short_m=.078)
        robot = _FakeRobot()
        fake = _FakeGripper((950,1),(420,2,True),(420,2))
        with patch.object(gt,'gripper',fake), contextlib.redirect_stdout(io.StringIO()):
            result = gt.execute_grasp(robot,payload,cfg)
        self.assertEqual(result['stage'],'open_clearance')
        self.assertEqual(robot.moves,[])
        self.assertEqual(fake.grab_timeouts,[])

    def test_only_travel_is_faster(self):
        payload,cfg = _grasp_fixture()
        cfg['app']['speed_line'] = 50
        cfg['gripper']['descend_speed_mm_s'] = 20
        robot = _FakeRobot()
        fake = _FakeGripper((1000,1),(420,2,True),(420,2))
        with patch.object(gt,'gripper',fake), contextlib.redirect_stdout(io.StringIO()):
            result=gt.execute_grasp(robot,payload,cfg)
        self.assertTrue(result['ok'])
        self.assertEqual([m[1] for m in robot.moves],[50,50,20,20])

    def test_uncertain_center_can_be_checked_at_hover_but_not_confirmed(self):
        payload,cfg = _grasp_fixture()
        cfg['gripper'].update(alignment_check_only=True,center_uncertainty_m=.015)
        payload['box_grasp']['short_m']=.054
        plan=gt.prepare_grasp(payload,cfg)
        self.assertFalse(plan['opening_clearance']['can_descend'])
        robot=_FakeRobot()
        fake=_FakeGripper((1000,1),(420,2,True),(420,2))
        with patch.object(gt,'gripper',fake),contextlib.redirect_stdout(io.StringIO()):
            result=gt.execute_grasp(robot,payload,cfg,plan)
        self.assertEqual(result['stage'],'hover_clearance_blocked')
        self.assertEqual(len(robot.moves),2)
        self.assertEqual(fake.grab_timeouts,[])
        payload['descent_confirmed']=True
        with self.assertRaisesRegex(ValueError,'横向余量不足'):
            gt.prepare_grasp(payload,cfg)

    def test_latest_cloud_center_and_rejection_without_publication(self):
        result=VISION/'results/20261208_110704/result.json'
        if not result.exists():
            self.skipTest('现场点云未随部署拷贝')
        cfg=json.loads((VISION/'config_elfin.json').read_text(encoding='utf8'))
        # 此测试验证78.5mm规则，不依赖现场后来调整的79.8mm等配置。
        cfg['gripper'].update(max_grasp_width_m=.0785,jaw_side_clearance_m=.00075,
                              center_uncertainty_m=.015)
        calib=pt.EyeToHandCalib.from_dict(json.loads((VISION/'eye_to_hand.json').read_text(encoding='utf8')))
        box=pt.estimate_box_grasp(pt._read_ply_points(result.parent/'mask_pointcloud.ply'),calib)
        delta=math.hypot(*(a-b for a,b in zip(box['center_base_xy_m'],box['point_mean_base_xy_m'])))
        self.assertTrue(.010 < delta < .015)
        with self.assertRaises(ValueError):
            geom.get_opening_clearance(cfg,box)
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            pending=Path(tmp)/'pending.json'
            test_config=Path(tmp)/'config.json'
            test_config.write_text(json.dumps(cfg),encoding='utf8')
            rc=pt.main([str(result),'--config',str(test_config),
                        '--calib',str(VISION/'eye_to_hand.json'),'--action','grasp',
                        '--pending',str(pending)])
            self.assertEqual(rc,2)
            self.assertFalse(pending.exists())
            rc=pt.main([str(result),'--config',str(test_config),
                        '--calib',str(VISION/'eye_to_hand.json'),'--action','grasp','--dry-run'])
            self.assertEqual(rc,2)


if __name__=='__main__':
    unittest.main()
