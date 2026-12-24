"""侧面中点优先、凹面避让时上移、小盒比例余量的几何回归。"""
import contextlib
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import grasp_geometry as geom
import grasp_target as gt
from test_route_a import _grasp_fixture, _FakeRobot, _FakeGripper


def contact(height_mm,bottom_mm=0):
    _,cfg=_grasp_fixture()
    box={'height_m':height_mm/1000,'bottom_m':bottom_mm/1000}
    return geom.get_contact_geometry(cfg,box,(height_mm+bottom_mm)/1000)


class AdaptiveContactTests(unittest.TestCase):
    def test_short_box_proportional_table_gap(self):
        c=contact(20)
        self.assertEqual(c['contact_strategy'],'short_box_clearance')
        self.assertAlmostEqual(c['safety_margin_m'],.002)
        self.assertAlmostEqual(c['used_length_m'],.016)
        self.assertAlmostEqual(c['tip_grasp_m'],.002)
        self.assertAlmostEqual(c['contact_center_m'],.010)
        self.assertAlmostEqual(c['top_clearance_m'],.002)

    def test_medium_box_keeps_midpoint(self):
        c=contact(40)
        self.assertEqual(c['contact_strategy'],'box_midpoint')
        self.assertAlmostEqual(c['contact_center_m'],.020)
        self.assertAlmostEqual(c['tip_grasp_m'],.0065)
        self.assertAlmostEqual(c['used_length_m'],.027)
        self.assertAlmostEqual(c['groove_clearance_m'],.0205)

    def test_tall_box_raises_instead_of_rejecting_or_shrinking(self):
        c=contact(110)
        self.assertEqual(c['contact_strategy'],'raised_for_groove')
        self.assertAlmostEqual(c['used_length_m'],.027)
        self.assertAlmostEqual(c['tip_grasp_m'],.059)
        self.assertAlmostEqual(c['contact_center_m'],.0725)
        self.assertAlmostEqual(c['contact_center_shift_m'],.0175)
        self.assertAlmostEqual(c['groove_clearance_m'],.003)
        self.assertAlmostEqual(c['top_clearance_m'],.024)

    def test_even_taller_box_keeps_full_contact_near_top(self):
        c=contact(200)
        self.assertAlmostEqual(c['tip_grasp_m'],.149)
        self.assertAlmostEqual(c['contact_center_m'],.1625)
        self.assertAlmostEqual(c['used_length_m'],.027)
        self.assertAlmostEqual(c['groove_clearance_m'],.003)

    def test_boundary_is_continuous(self):
        before,at,after=[contact(h) for h in (74.99,75,75.01)]
        self.assertEqual(before['contact_strategy'],'box_midpoint')
        self.assertAlmostEqual(at['contact_center_shift_m'],0)
        self.assertEqual(after['contact_strategy'],'raised_for_groove')
        self.assertLess(after['tip_grasp_m']-before['tip_grasp_m'],.00002)

    def test_translation_preserves_clearances(self):
        low,high=contact(110),contact(110,250)
        for key in ('tip_grasp_m','contact_center_m','box_top_m','box_bottom_m'):
            self.assertAlmostEqual(high[key]-low[key],.25)
        for key in ('groove_clearance_m','bottom_clearance_m','top_clearance_m'):
            self.assertAlmostEqual(high[key],low[key])

    def test_sweep_all_supported_heights_respects_constraints(self):
        with contextlib.redirect_stdout(io.StringIO()):
            for half_mm in range(10,601):
                c=contact(half_mm/2)
                margin=c['safety_margin_m']
                self.assertLessEqual(margin,c['box_height_m']*.1+1e-9)
                self.assertGreater(c['used_length_m'],0)
                self.assertLessEqual(c['used_length_m'],.027+1e-9)
                for key in ('groove_clearance_m','bottom_clearance_m','top_clearance_m'):
                    self.assertGreaterEqual(c[key]+1e-9,margin)
                self.assertGreaterEqual(c['contact_center_m']+1e-9,c['box_side_center_m'])
                self.assertGreater(c['descent_m'],0)

    def test_impossible_tool_geometry_still_refused(self):
        _,cfg=_grasp_fixture()
        cfg['gripper']['groove_from_tip_m']=.004
        with self.assertRaisesRegex(ValueError,'安全余量'):
            geom.get_contact_geometry(cfg,{'height_m':.11},.11)

    def test_execution_uses_raised_tip_height(self):
        payload,cfg=_grasp_fixture()
        payload['target_base_m'][2]=.11
        payload['box_grasp'].update(height_m=.11,bottom_m=0,top_m=.11)
        robot=_FakeRobot()
        fake=_FakeGripper((1000,1),(420,2,True),(420,2))
        with patch.object(gt,'gripper',fake),patch.object(gt.time,'sleep'),contextlib.redirect_stdout(io.StringIO()):
            result=gt.execute_grasp(robot,payload,cfg)
        self.assertTrue(result['ok'])
        self.assertAlmostEqual(robot.moves[2][0][2],59)
        self.assertEqual(result['contact_geometry']['contact_strategy'],'raised_for_groove')


if __name__=='__main__':
    unittest.main()
