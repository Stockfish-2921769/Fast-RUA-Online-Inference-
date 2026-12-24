"""包络被少量分离深度点撑大时的检查；不放宽夹爪宽度限制。"""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

VISION=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(VISION))
import publish_target as pt
import grasp_geometry as geom


def cloud():
    return [[.3+i*.003,-.1+j*.0025,.05+j*.0005]
            for i in range(-20,21) for j in range(-8,9)]


class CloudEdgeTests(unittest.TestCase):
    def test_normal_cloud_unchanged(self):
        points=cloud();calib=pt.EyeToHandCalib.from_identity()
        self.assertEqual(pt.estimate_box_grasp(points,calib),pt._estimate_box_grasp_raw(points,calib))

    def test_few_disconnected_depth_points_do_not_define_width(self):
        body=cloud();points=body+[[.3,.15+k*.0002,.2] for k in range(3)]
        calib=pt.EyeToHandCalib.from_identity()
        raw=pt._estimate_box_grasp_raw(points,calib)
        self.assertGreater(raw['collision_width_m'],raw['short_m']*1.25)
        box=pt.estimate_box_grasp(points,calib)
        self.assertEqual(box['depth_outlier_filter']['removed_point_count'],3)
        self.assertEqual(box['point_count'],len(body))
        self.assertAlmostEqual(box['short_m'],.04,delta=.003)
        self.assertLess(box['collision_width_m'],.045)

    def test_ambiguous_subject_is_refused(self):
        points=cloud()+[[.3,.15+k*.0002,.2] for k in range(3)]
        with patch.object(pt,'_cloud_components',return_value=[list(range(500)),list(range(500,len(points)))]):
            with self.assertRaisesRegex(ValueError,'主体'):
                pt.estimate_box_grasp(points,pt.EyeToHandCalib.from_identity())

    def test_wide_continuous_object_still_rejected(self):
        points=[[.3+i*.003,-.1+j*.0025,.05] for i in range(-25,26) for j in range(-18,19)]
        box=pt.estimate_box_grasp(points,pt.EyeToHandCalib.from_identity())
        with self.assertRaisesRegex(ValueError,'抓取上限'):
            geom.get_opening_clearance({'gripper':{'max_opening_m':.08,
                'max_grasp_width_m':.0798,'jaw_side_clearance_m':.0001}},box)

    def test_110215_replay_and_good_reference_preserved(self):
        folder=VISION/'results/20261209_110215'
        if not folder.exists():self.skipTest('现场点云未拷贝')
        calib=pt.EyeToHandCalib.from_dict(json.loads((VISION/'eye_to_hand.json').read_text(encoding='utf8')))
        points=pt._read_ply_points(folder/'mask_pointcloud.ply')
        raw=pt._estimate_box_grasp_raw(points,calib);box=pt.estimate_box_grasp(points,calib)
        self.assertAlmostEqual(raw['collision_width_m']*1000,137.8213,places=3)
        self.assertEqual(box['depth_outlier_filter']['removed_point_count'],127)
        self.assertAlmostEqual(box['collision_width_m']*1000,77.43996,places=3)
        self.assertAlmostEqual(box['close_angle_base_deg'],raw['close_angle_base_deg'],delta=.1)
        self.assertGreater(box['long_m'],box['short_m'])
        good=pt._read_ply_points(VISION/'results/20261209_102325/mask_pointcloud.ply')
        self.assertEqual(pt.estimate_box_grasp(good,calib),pt._estimate_box_grasp_raw(good,calib))


if __name__=='__main__':unittest.main()
