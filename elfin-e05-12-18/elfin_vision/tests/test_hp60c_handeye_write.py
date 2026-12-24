"""手眼写入与 HISTORICAL_TCP 替换；不连相机。"""
import json
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / 'tools'))
import hp60c_handeye_solve as eih


class HandeyeWriteTests(unittest.TestCase):
    def test_write_eye_in_hand_parent_is_flange_zero(self):
        X = np.eye(4)
        X[:3, 3] = [0.01, -0.02, 0.03]
        best = {'convention': 'ZYX', 'scatter_mm': 2.1, 'X': X}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'eye_in_hand.json'
            out = eih.write_eye_in_hand(str(path), best)
            data = json.loads(path.read_text(encoding='utf8'))
            self.assertEqual(data['parent_tcp_mm_deg'], [0.0] * 6)
            self.assertAlmostEqual(data['scatter_mm'], 2.1)
            self.assertEqual(out['convention'], 'ZYX')

    def test_set_historical_tcp_replaces_assignment(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'app.py'
            path.write_text('HISTORICAL_TCP=[0.956,-4.125,168.455,0,0,0]\nprint(1)\n', encoding='utf8')
            eih.set_historical_tcp(str(path), [0, 0, 0, 0, 0, 0])
            self.assertIn('HISTORICAL_TCP=[0,0,0,0,0,0]', path.read_text(encoding='utf8'))

    def test_parse_board_from_app(self):
        sys.path.insert(0, str(HERE))
        try:
            from hp60c_handeye_app import parse_board
        except ImportError:
            self.skipTest('无PyQt5')
        self.assertEqual(parse_board('9x6'), (9, 6))
        with self.assertRaises(ValueError):
            parse_board('9')


if __name__ == '__main__':
    unittest.main()
