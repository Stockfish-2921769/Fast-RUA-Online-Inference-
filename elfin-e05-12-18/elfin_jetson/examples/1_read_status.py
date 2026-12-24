# -*- coding: utf-8 -*-
"""示例 1：只读 —— 连上机器人，把状态/型号/关节/位姿读出来。

不改任何状态、不发运动指令，适合第一次联调时确认网络和协议通不通。

用法::

    python examples/1_read_status.py                 # 读一次
    python examples/1_read_status.py --watch 2       # 每 2 秒打印一次
    python examples/1_read_status.py --power-on      # 机器人还没上电时，让它上电
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from elfin import ElfinError, ElfinRobot, fsm_name  # noqa: E402


def build_robot(logger):
    cfg = os.environ.get("ELFIN_CONFIG", os.path.join(ROOT, "config.json"))
    return ElfinRobot.from_config(cfg, logger=logger)


def show(robot: ElfinRobot) -> None:
    status = robot.read_status()
    fsm_code, fsm_text = robot.read_fsm()
    joints = robot.read_joints()
    act = robot.read_act_pos()
    pose = act["pose"]
    print("-" * 62)
    print("状态机      : %s (%s)" % (fsm_text, fsm_code))
    print("状态        : %s" % status.summary())
    print("速度比例    : %d%%" % robot.read_override())
    print("关节角(°)   : %s" % ", ".join("%8.2f" % v for v in joints))
    print("位姿 X/Y/Z  : %8.1f %8.1f %8.1f  (mm)" % tuple(pose[:3]))
    print("位姿 RX/RY/RZ: %7.1f %7.1f %7.1f (°)" % tuple(pose[3:6]))
    print("TCP/UCS 名  : %s / %s" % (robot.tcp_name, robot.ucs_name))


def main() -> int:
    parser = argparse.ArgumentParser(description="Elfin 只读状态检查")
    parser.add_argument("--watch", type=float, default=0.0,
                        help="每隔多少秒循环刷新（0 表示只读一次）")
    parser.add_argument("--power-on", action="store_true",
                        help="机器人未上电时执行上电流程（约 50 秒）")
    parser.add_argument("--enable", action="store_true",
                        help="顺带使能（只读检查一般不需要）")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(message)s",
                        datefmt="%H:%M:%S")
    logger = logging.getLogger("elfin")

    robot = build_robot(logger)
    try:
        robot.connect(power_on=args.power_on, enable=args.enable)
        print("型号        : %s" % robot.read_model())
        print("版本        : %s" % " | ".join(robot.read_version()[:4]))
        if args.watch <= 0:
            show(robot)
        else:
            while True:
                show(robot)
                time.sleep(args.watch)
    except KeyboardInterrupt:
        print("\n已中断")
    except ElfinError as exc:
        print("\n[失败] %s" % exc, file=sys.stderr)
        print("提示：控制器没启动时，加 --power-on 让机器人上电；"
              "网络不通时先 ping 一下 config.json 里的 host。", file=sys.stderr)
        return 1
    finally:
        robot.disconnect()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
