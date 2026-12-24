"""未启用XY补偿时仍保留直接点云中心路径，旧字段不得静默生效。"""
import contextlib
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

VISION=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(VISION))
import grasp_geometry as geom
import grasp_target as gt
from test_route_a import _grasp_fixture,_FakeRobot,_FakeGripper


class NoXYTests(unittest.TestCase):
    def test_angles_do_not_change_cloud_center_xy(self):
        for rz in [-179,-39,9,90,140,179]:
            payload,cfg=_grasp_fixture(close_angle=rz)
            payload['box_grasp']['center_base_xy_m']=[.31,-.09]
            plan=gt.prepare_grasp(payload,cfg)
            self.assertEqual(plan['target_m'][:2],[.31,-.09])
            self.assertEqual(plan['hover'][:2],[310,-90])
            self.assertEqual(plan['grasp'][:2],[310,-90])

    def test_180_equivalent_selection_changes_only_orientation(self):
        payload,cfg=_grasp_fixture(close_angle=9)
        robot=_FakeRobot();robot.pose[5]=279
        fake=_FakeGripper((1000,1),(420,2,True),(420,2))
        with patch.object(gt,'gripper',fake),patch.object(gt.time,'sleep'),contextlib.redirect_stdout(io.StringIO()):
            result=gt.execute_grasp(robot,payload,cfg)
        self.assertTrue(result['ok'])
        for move in robot.moves:self.assertEqual(move[0][:2],[300,-100])
        self.assertNotIn('center_offset_base_m',result)
        self.assertNotIn('center_offset_profile',result)

    def test_old_position_parameters_rejected(self):
        for key,value in [('center_offset_base_m',{'negative_x':.015}),
                          ('center_offset_frame','tool_reference'),
                          ('center_offset_profiles',[])]:
            payload,cfg=_grasp_fixture();cfg['gripper'][key]=value
            with self.assertRaisesRegex(ValueError,'已撤除'):gt.prepare_grasp(payload,cfg)

    def test_active_tcp_uses_tool_length_once(self):
        cfg=json.loads((VISION/'config_elfin.json').read_text(encoding='utf8'))
        self.assertEqual(cfg['robot']['tcp_name'],'TCP')
        g=geom.get_grasp_geometry(cfg)
        self.assertAlmostEqual(g['tool_z_offset_m'],.168455)
        self.assertAlmostEqual(g['standoff_m'],.198455)
        self.assertEqual(cfg['gripper']['center_uncertainty_m'],0)
        for key in cfg['gripper']:self.assertFalse(key.startswith('center_offset_'))


if __name__=='__main__':unittest.main()
