# -*- coding: utf-8 -*-
"""示例 2：关节空间小幅度运动（MoveJ）。

默认只动 1 轴、10°，而且先打印"现在在哪 / 要去哪"再要求手输 yes，
避免在没看清的情况下让机械臂动起来。

用法::

    python examples/2_move_joint.py                        # J1 +10°，速度 10°/s
    python examples/2_move_joint.py --axis 3 --delta -15   # J3 反向 15°
    python examples/2_move_joint.py --to 0,0,90,0,90,0     # 直接给目标关节角
    python examples/2_move_joint.py --yes                  # 跳过确认（脚本化时用）
"""

from __future__ import annotations

import argparse
import logging
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from elfin import ElfinError, ElfinRobot  # noqa: E402


def parse_target(text: str):
    values = [float(v) for v in text.replace("，", ",").split(",") if v.strip()]
    if len(values) != 6:
        raise argparse.ArgumentTypeError("需要 6 个关节角，例：0,0,90,0,90,0")
    return values


def main() -> int:
    parser = argparse.ArgumentParser(description="Elfin 关节运动示例")
    parser.add_argument("--axis", type=int, default=1, choices=range(1, 7),
                        help="要动的轴号 1~6（默认 1）")
    parser.add_argument("--delta", type=float, default=10.0,
                        help="相对当前角度的变化量（度，默认 +10）")
    parser.add_argument("--to", type=parse_target, default=None,
                        help="直接指定目标关节角，给了就不看 --axis/--delta")
    parser.add_argument("--speed", type=float, default=None, help="°/s")
    parser.add_argument("--yes", action="store_true", help="跳过确认")
    parser.add_argument("--power-on", action="store_true", help="需要时先上电")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(message)s",
                        datefmt="%H:%M:%S")
    logger = logging.getLogger("elfin")

    cfg = os.environ.get("ELFIN_CONFIG", os.path.join(ROOT, "config.json"))
    robot = ElfinRobot.from_config(cfg, logger=logger)
    speed = args.speed if args.speed is not None else min(robot.speed_joint, 20.0)

    try:
        robot.connect(power_on=args.power_on)
        current = robot.read_joints()
        target = list(args.to) if args.to else list(current)
        if not args.to:
            target[args.axis - 1] += args.delta

        print("-" * 62)
        print("当前关节角: %s" % ", ".join("%8.2f" % v for v in current))
        print("目标关节角: %s" % ", ".join("%8.2f" % v for v in target))
        print("速度      : %.1f °/s    速度比例: %d%%"
              % (speed, robot.read_override()))
        print("-" * 62)

        if not args.yes:
            answer = input("确认要运动吗？输入 yes 继续：").strip().lower()
            if answer not in ("yes", "y"):
                print("已取消")
                return 0

        # 联调期间统一把全局速度比例压低，改 config.json 的 override_percent
        robot.set_override(robot.config["motion"]["override_percent"])
        robot.move_joint(target, speed=speed)

        done = robot.read_joints()
        print("到位关节角: %s" % ", ".join("%8.2f" % v for v in done))
        print("误差(°):    %s" % ", ".join("%8.3f" % (d - t) for d, t in zip(done, target)))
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
