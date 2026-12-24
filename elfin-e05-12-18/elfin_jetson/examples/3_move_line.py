# -*- coding: utf-8 -*-
"""示例 3：直线运动（MoveL）—— 在当前位姿基础上沿某个轴平移。

这是"视觉抓取"里最常用的一步：相机给出目标点后，先关节运动到目标上方，
再沿 Z 直线下插。本示例只动一个轴、位移很小，方便在示教器旁边盯着看。

用法::

    python examples/3_move_line.py --axis z --delta -20     # 沿 Z 下移 20mm
    python examples/3_move_line.py --axis x --delta 30 --speed 30
    python examples/3_move_line.py --yes                    # 脚本化时跳过确认

注意：目标位姿是在 ``config.json`` 的 ``ucs_name``（默认 Base）坐标系下解释的，
姿态角沿用当前姿态；若要在用户坐标系里动，把 ucs_name 改成示教器里那个坐标系名。
"""

from __future__ import annotations

import argparse
import logging
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from elfin import ElfinError, ElfinRobot  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Elfin 直线运动示例")
    parser.add_argument("--axis", type=str, default="z",
                        choices=["x", "y", "z", "X", "Y", "Z"], help="平移轴")
    parser.add_argument("--delta", type=float, default=-20.0,
                        help="位移量 mm（默认 -20，即沿该轴负方向）")
    parser.add_argument("--speed", type=float, default=None, help="mm/s")
    parser.add_argument("--yes", action="store_true", help="跳过确认")
    parser.add_argument("--power-on", action="store_true", help="需要时先上电")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(message)s",
                        datefmt="%H:%M:%S")
    logger = logging.getLogger("elfin")

    cfg = os.environ.get("ELFIN_CONFIG", os.path.join(ROOT, "config.json"))
    robot = ElfinRobot.from_config(cfg, logger=logger)
    speed = args.speed if args.speed is not None else min(robot.speed_line, 50.0)

    try:
        robot.connect(power_on=args.power_on)
        current = robot.read_pose()
        target = list(current)
        index = "xyz".index(args.axis.lower())
        target[index] += args.delta

        print("-" * 62)
        print("当前位姿: X=%.1f Y=%.1f Z=%.1f RX=%.1f RY=%.1f RZ=%.1f"
              % tuple(current))
        print("目标位姿: X=%.1f Y=%.1f Z=%.1f RX=%.1f RY=%.1f RZ=%.1f"
              % tuple(target))
        print("沿 %s 轴移动 %.1f mm，速度 %.1f mm/s"
              % (args.axis.upper(), args.delta, speed))
        print("-" * 62)

        if not args.yes:
            answer = input("确认要运动吗？输入 yes 继续：").strip().lower()
            if answer not in ("yes", "y"):
                print("已取消")
                return 0

        robot.set_override(robot.config["motion"]["override_percent"])
        robot.move_line(target, speed=speed)

        done = robot.read_pose()
        print("到位位姿: X=%.1f Y=%.1f Z=%.1f" % tuple(done[:3]))
        print("位置误差: %.2f mm"
              % (sum((d - t) ** 2 for d, t in zip(done[:3], target[:3])) ** 0.5))
    except ElfinError as exc:
        print("\n[失败] %s" % exc, file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\n收到 Ctrl+C，立即下发软停")
        try:
            robot.stop()
        except ElfinError:
            pass
    finally:
        robot.disconnect()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
