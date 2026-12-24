# -*- coding: utf-8 -*-
"""示例 4：IO —— 末端 DO（夹爪）、电箱 DO/DI 的读写。

Jetson 侧最典型的用法：相机看到目标 -> 机械臂到位 -> 末端 DO 触发夹爪闭合
-> 读 DI 确认"已夹住" -> 抬升。

用法::

    python examples/4_io_gripper.py --read                 # 打印所有 IO 状态
    python examples/4_io_gripper.py --end-do 0 --state on  # 末端 DO0 置高（夹爪闭合）
    python examples/4_io_gripper.py --end-do 0 --state off # 末端 DO0 置低（张开）
    python examples/4_io_gripper.py --box-do 3 --state on  # 电箱 CO3 置高
    python examples/4_io_gripper.py --pulse 0 --ms 300     # 末端 DO0 脉冲 300ms

IO 电气规格（来自电箱说明书）：PNP 型，24V，单路输出最大 1A。
夹爪/电磁阀若需要更大电流，请经继电器或 IO 模块转接，不要直接挂。
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from elfin import ElfinError, ElfinRobot  # noqa: E402


def dump_io(robot: ElfinRobot) -> None:
    box_do = [int(robot.read_box_do(i)) for i in range(8)]
    box_di = [int(robot.read_box_di(i)) for i in range(8)]
    # 末端 IO 实际是 3 路 DI + 3 路 DO（见电气说明书 2.11 末端 IO 接口）
    end_do = [int(robot.read_end_do(i)) for i in range(3)]
    end_di = [int(robot.read_end_di(i)) for i in range(3)]
    print("-" * 62)
    print("电箱 DO (CO0-CO7): %s" % " ".join(map(str, box_do)))
    print("电箱 DI (CI0-CI7): %s" % " ".join(map(str, box_di)))
    print("末端 DO (DO0-DO2): %s" % " ".join(map(str, end_do)))
    print("末端 DI (DI0-DI2): %s" % " ".join(map(str, end_di)))
    print("-" * 62)


def main() -> int:
    parser = argparse.ArgumentParser(description="Elfin IO 示例")
    parser.add_argument("--read", action="store_true", help="只读、打印 IO 状态")
    parser.add_argument("--end-do", type=int, default=None, help="末端 DO 编号")
    parser.add_argument("--box-do", type=int, default=None, help="电箱 DO 编号")
    parser.add_argument("--state", choices=["on", "off"], default="on")
    parser.add_argument("--pulse", type=int, default=None,
                        help="末端 DO 编号，输出一个脉冲")
    parser.add_argument("--ms", type=int, default=300, help="脉冲宽度 ms")
    parser.add_argument("--power-on", action="store_true", help="需要时先上电")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(message)s",
                        datefmt="%H:%M:%S")
    logger = logging.getLogger("elfin")

    cfg = os.environ.get("ELFIN_CONFIG", os.path.join(ROOT, "config.json"))
    robot = ElfinRobot.from_config(cfg, logger=logger)
    on = args.state == "on"

    try:
        # IO 不需要使能，但需要控制器已启动
        robot.connect(power_on=args.power_on, enable=False)

        if args.read or (args.end_do is None and args.box_do is None
                         and args.pulse is None):
            dump_io(robot)
            return 0

        if args.end_do is not None:
            robot.set_end_do(args.end_do, on)
            time.sleep(0.05)
            print("末端 DO%d -> %s（回读 %s）"
                  % (args.end_do, "ON" if on else "OFF",
                     robot.read_end_do(args.end_do)))
        if args.box_do is not None:
            robot.set_box_do(args.box_do, on)
            time.sleep(0.05)
            print("电箱 DO%d -> %s（回读 %s）"
                  % (args.box_do, "ON" if on else "OFF",
                     robot.read_box_do(args.box_do)))
        if args.pulse is not None:
            print("末端 DO%d 脉冲 %dms" % (args.pulse, args.ms))
            robot.set_end_do(args.pulse, True)
            time.sleep(args.ms / 1000.0)
            robot.set_end_do(args.pulse, False)

        dump_io(robot)
    except ElfinError as exc:
        print("\n[失败] %s" % exc, file=sys.stderr)
        return 1
    finally:
        robot.disconnect()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
