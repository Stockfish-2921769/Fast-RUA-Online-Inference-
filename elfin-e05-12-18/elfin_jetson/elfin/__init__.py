# -*- coding: utf-8 -*-
"""华沿 / 大族 Elfin 机械臂 Python 控制库（Jetson / Linux / Windows 通用）。

只依赖 Python 标准库，Python 3.8+。

快速开始::

    from elfin import ElfinRobot
    robot = ElfinRobot.from_config("config.json")
    robot.connect()
    print(robot.read_status().summary())
    robot.move_joint([0, 0, 90, 0, 90, 0], speed=15)
    robot.disconnect()

注意：本库不是安全部件。急停、安全围栏、安全限位必须由机器人和
现场安全回路保证，上位机程序只负责"发合法指令"。
"""

from .errors import (
    ElfinCommandError,
    ElfinConnectError,
    ElfinError,
    ElfinNotReady,
    ElfinProtocolError,
    ElfinSafetyStop,
    ElfinTimeout,
    fsm_name,
)
from .protocol import ElfinLink, build_frame
from .robot import ElfinRobot, RobotStatus

__all__ = [
    "ElfinRobot",
    "RobotStatus",
    "ElfinLink",
    "build_frame",
    "ElfinError",
    "ElfinConnectError",
    "ElfinTimeout",
    "ElfinProtocolError",
    "ElfinCommandError",
    "ElfinNotReady",
    "ElfinSafetyStop",
    "fsm_name",
]

__version__ = "0.1.0"
