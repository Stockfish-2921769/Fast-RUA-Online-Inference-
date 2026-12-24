"""夹针闭爪脚本：只测开合逻辑，不连真机。"""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import hold_tcp_probe
import gripper


class FakeRobot:
    def disconnect(self):
        pass


def _cfg():
    path = Path(tempfile.mkdtemp()) / "config_elfin.json"
    path.write_text(json.dumps({
        "elfin_home": "../elfin_jetson",
        "network": {"host": "127.0.0.1", "port": 10003},
        "gripper": {"force": 40, "speed": 60, "grip_timeout_s": 15,
                    "grasp_check_min_pos": 50},
    }), encoding="utf-8")
    return str(path)


class HoldProbeTests(unittest.TestCase):
    def test_hold_clamps_probe_without_moving_arm(self):
        robot = FakeRobot()
        cfg = _cfg()
        with patch.object(hold_tcp_probe, "_connect", return_value=robot), \
             patch.object(gripper, "set_speed") as speed, \
             patch.object(gripper, "set_force", return_value=40) as force, \
             patch.object(gripper, "open_gripper") as opened, \
             patch.object(gripper, "wait_done", return_value=(1000, 1)), \
             patch.object(gripper, "grab", return_value=(420, 2, True)) as grab:
            rc = hold_tcp_probe.main(["hold", "--config", cfg, "--yes"])
        self.assertEqual(rc, 0)
        speed.assert_called()
        force.assert_called()
        opened.assert_called_once()
        grab.assert_called_once()
        self.assertFalse(hasattr(robot, "move_line") and robot.__dict__.get("moves"))

    def test_hold_rejects_empty_close(self):
        cfg = _cfg()
        with patch.object(hold_tcp_probe, "_connect", return_value=FakeRobot()), \
             patch.object(gripper, "set_speed"), \
             patch.object(gripper, "set_force", return_value=40), \
             patch.object(gripper, "open_gripper"), \
             patch.object(gripper, "wait_done", return_value=(1000, 1)), \
             patch.object(gripper, "grab", return_value=(5, 1, False)):
            rc = hold_tcp_probe.main(["hold", "--config", cfg, "--yes"])
        self.assertEqual(rc, 2)


if __name__ == "__main__":
    unittest.main()
