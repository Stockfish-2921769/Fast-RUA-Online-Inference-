#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""只打开夹爪，不点动机械臂。标定结束取针、或放针前开爪都用这个。

    python3 open_gripper.py

示教器 HYGripper 插件若显示已连接，先在插件里断开。
"""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import gripper  # noqa: E402
from elfin_point_controller import DEFAULT_CONFIG, load_elfin  # noqa: E402


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    config = DEFAULT_CONFIG
    if argv and argv[0] == "--config" and len(argv) >= 2:
        config = argv[1]
    print("注意：夹爪会张开，手指远离指间。示教器夹爪插件须先断开。")
    with open(config, "r", encoding="utf-8") as handle:
        cfg = json.load(handle)
    ElfinRobot, _ = load_elfin(cfg)
    robot = ElfinRobot(cfg)
    try:
        print("[夹爪接口] %s" % gripper.check_modbus_api(robot))
        robot.connect(power_on=False, enable=False)
        grip_cfg = cfg.get("gripper", {})
        gripper.set_speed(robot, int(grip_cfg.get("speed", 60)))
        gripper.open_gripper(robot)
        pos, grip = gripper.wait_done(robot, float(grip_cfg.get("grip_timeout_s", 15)))
        print("位置 %d‰ | 夹持状态 %d（%s）"
              % (pos, grip, gripper.GRIP_TEXT.get(grip, "?")))
        print("已开爪。")
        return 0
    except (gripper.GripperError, KeyboardInterrupt) as exc:
        print("失败：%s" % exc)
        return 2
    finally:
        try:
            robot.disconnect()
        except Exception:
            pass


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
