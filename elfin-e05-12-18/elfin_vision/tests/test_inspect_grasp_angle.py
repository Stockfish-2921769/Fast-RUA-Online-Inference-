"""离线角度诊断的几何与180度等价回归。"""
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inspect_grasp_angle import minimum_rectangle, offset_candidate, line_delta


class AngleTests(unittest.TestCase):
    def test_rectangle_under_rotation_and_translation(self):
        for deg in (-89, -40, 0, 30, 89, 140):
            a = math.radians(deg)
            # 包括高度变化和不均匀的重复点，矩形方向不随采样密度改变。
            xy = [(0.44 + x*math.cos(a)-y*math.sin(a),
                   -0.5+x*math.sin(a)+y*math.cos(a))
                  for x, y in [(-.05,-.025),(-.05,.025),(.05,-.025),(.05,.025)]]
            xy += [xy[0]] * 300
            rect = minimum_rectangle(xy)
            self.assertAlmostEqual(rect['long_m'], .1)
            self.assertAlmostEqual(rect['short_m'], .05)
            self.assertAlmostEqual(line_delta(rect['close_angle_base_deg'], deg+90), 0)

    def test_offset_is_total_not_increment_and_wraps(self):
        self.assertAlmostEqual(offset_candidate(-40, 'x', 160), 20)
        self.assertAlmostEqual(offset_candidate(-40, 'x', -20), 20)
        self.assertAlmostEqual(offset_candidate(-40, 'y', 70), 20)
        self.assertAlmostEqual(offset_candidate(-40, 'x', 120), -20)

    def test_bad_data(self):
        with self.assertRaises(ValueError):
            minimum_rectangle([(0,0),(1,1),(2,2)])
        with self.assertRaises(ValueError):
            offset_candidate(0, 'x', float('nan'))


if __name__ == '__main__':
    unittest.main()
