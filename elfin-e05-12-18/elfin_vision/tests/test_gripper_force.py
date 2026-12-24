"""按PGI V3.1表2.5测试力设定地址及写入无效时的执行拦截。"""
import contextlib
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gripper
import grasp_target as gt
from test_route_a import _grasp_fixture, _FakeRobot, _FakeGripper


class ForceRegisterRobot(_FakeRobot):
    def __init__(self, ignore_write=False, response=None):
        super().__init__()
        self.setting = 100
        self.ignore_write = ignore_write
        self.response = response
        self.writes = []
        self.reads = []

    def write_end_modbus(self, slave, function, address, values):
        if address == 0x0102:
            raise AssertionError('不得将力设定写入0x0102')
        self.writes.append((slave, function, address, values))
        if address == 0x0101 and not self.ignore_write:
            self.setting = values[0]

    def read_end_modbus(self, slave, function, address, count):
        self.reads.append((slave, function, address, count))
        if address != 0x0101:
            raise AssertionError('力设定应回读0x0101')
        return self.response if self.response is not None else [str(self.setting)]


class ForceTests(unittest.TestCase):
    def test_force_40_writes_and_reads_documented_address(self):
        robot = ForceRegisterRobot()
        self.assertEqual(gripper.set_force(robot, 40), 40)
        self.assertEqual(robot.writes, [(1, 6, 0x0101, [40])])
        self.assertEqual(robot.reads, [(1, 3, 0x0101, 1)])

    def test_acknowledged_but_ignored_write_is_failure(self):
        robot = ForceRegisterRobot(ignore_write=True)
        with self.assertRaisesRegex(gripper.GripperError, '请求40%.*回读100%'):
            gripper.set_force(robot, 40)

    def test_read_failures_are_not_success(self):
        for values in [[], ['invalid'], [0], [101], [40.5], [40, 40]]:
            with self.subTest(values=values), self.assertRaises(gripper.GripperError):
                gripper.set_force(ForceRegisterRobot(response=values), 40)

    def test_invalid_requested_values_do_not_write(self):
        for value in [19, 101, 40.5, None, float('nan')]:
            robot = ForceRegisterRobot()
            with self.subTest(value=value), self.assertRaises(gripper.GripperError):
                gripper.set_force(robot, value)
            self.assertEqual(robot.writes, [])

    def test_valid_limits_and_custom_slave(self):
        for value in [20, 100]:
            robot = ForceRegisterRobot()
            self.assertEqual(gripper.set_force(robot, value, slave_id=2), value)
            self.assertEqual(robot.writes[0][:3], (2, 6, 0x0101))
            self.assertEqual(robot.reads[0][:3], (2, 3, 0x0101))

    def test_force_not_applied_prevents_arm_motion_and_closing(self):
        payload, cfg = _grasp_fixture()
        robot = ForceRegisterRobot(ignore_write=True)

        class RealForceGripper(_FakeGripper):
            def set_force(self, target, force):
                return gripper.set_force(target, force)

        fake = RealForceGripper((1000, 1), (420, 2, True), (420, 2))
        with patch.object(gt, 'gripper', fake), contextlib.redirect_stdout(io.StringIO()):
            result = gt.execute_grasp(robot, payload, cfg)
        self.assertFalse(result['ok'])
        self.assertEqual(result['stage'], 'force')
        self.assertEqual(robot.moves, [])
        self.assertEqual(fake.grab_timeouts, [])
        self.assertEqual([entry[2] for entry in robot.writes], [0x0101])


if __name__ == '__main__':
    unittest.main()
