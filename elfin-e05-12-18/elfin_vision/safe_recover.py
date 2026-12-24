#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
safe_recover.py — Elfin 安全恢复工具（无示教器场景）

用途：
  1) 读取机械臂状态/位姿（只读，不动）
  2) 清除报警并重新使能
  3) 沿基座系 Z+ 抬升指定距离（默认 100mm，低速），用于松开被压物体
  4) 直线运动到指定的安全位姿（"复位"，需显式给定目标）

安全设计：
  - 运动前必须人工输入 yes 确认
  - 默认低速 20 mm/s
  - 复用 elfin_jetson 库自带的安全限幅（max_step_mm / 急停检测）

用法：
  python3 safe_recover.py status            # 只看状态（建议先跑这个）
  python3 safe_recover.py lift              # 抬升 100mm（默认）
  python3 safe_recover.py lift --dz 150     # 抬升 150mm
  python3 safe_recover.py goto --pose X Y Z RX RY RZ   # 到指定位姿(mm/°)
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CONFIG = os.path.join(HERE, "config_elfin.json")


def load_elfin(cfg):
    home = os.path.abspath(os.path.join(
        HERE, os.environ.get("ELFIN_HOME", cfg.get("elfin_home", "../elfin_jetson"))))
    if home not in sys.path:
        sys.path.insert(0, home)
    from elfin import ElfinRobot  # noqa: E402
    return ElfinRobot


def fmt(p):
    return "[" + ", ".join("%.1f" % v for v in p) + "]"


def print_status(robot):
    st = robot.read_status()
    print("机械臂状态:")
    print("  急停 emergency : %s" % st.emergency)
    print("  安全保护 safeguard: %s" % st.safeguard)
    print("  报警 error     : %s (code=%s 轴=%s)" % (st.error, st.error_code, st.error_axis))
    print("  运动中 moving  : %s" % st.moving)
    print("  使能 enabled   : %s" % st.enabled)
    print("当前位姿 (mm/°): %s" % fmt(robot.read_pose()))
    return st


def confirm(msg):
    ans = input("%s 输入 yes 执行: " % msg).strip().lower()
    return ans == "yes"


def main():
    ap = argparse.ArgumentParser(description="Elfin 安全恢复工具")
    ap.add_argument("action", choices=["status", "lift", "goto"])
    ap.add_argument("--dz", type=float, default=100.0, help="lift 抬升高度 mm")
    ap.add_argument("--pose", type=float, nargs=6, metavar=("X", "Y", "Z", "RX", "RY", "RZ"),
                    help="goto 目标位姿 mm/°")
    ap.add_argument("--speed", type=float, default=20.0, help="运动速度 mm/s (默认 20)")
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    ElfinRobot = load_elfin(cfg)
    robot = ElfinRobot(cfg)

    print("连接机械臂 %s ..." % cfg.get("controller", cfg.get("ip", "?")))
    robot.connect()
    try:
        st = print_status(robot)

        if args.action == "status":
            return

        # 有报警/安全停止时先清警
        if st.emergency or st.safeguard or st.error:
            print("\n检测到报警/安全停止，先执行复位清警...")
            if not confirm("将执行 GrpReset 清除报警。"):
                print("已取消")
                return
            robot.reset()
            st = print_status(robot)
            if st.emergency:
                print("!! 仍处于急停状态，请先松开硬件急停按钮再试")
                return

        # 确保使能
        if not st.enabled:
            print("机械臂未使能，执行上电使能...")
            if not confirm("将执行 enable（上电）。"):
                print("已取消")
                return
            robot.enable()
            print_status(robot)

        cur = robot.read_pose()

        if args.action == "lift":
            target = list(cur)
            target[2] += args.dz
            print("\n抬升方案: 当前 %s -> 目标 %s (Z+%.1fmm, %.1fmm/s)"
                  % (fmt(cur), fmt(target), args.dz, args.speed))
            if not confirm("确认抬升？请确认上方无遮挡、手在急停旁。"):
                print("已取消")
                return
            robot.move_line(target, speed=args.speed)
            print("到位: %s" % fmt(robot.read_pose()))

        elif args.action == "goto":
            if not args.pose:
                print("!! goto 需要 --pose X Y Z RX RY RZ")
                return
            print("\n运动方案: 当前 %s -> 目标 %s (%.1fmm/s)"
                  % (fmt(cur), fmt(args.pose), args.speed))
            if not confirm("确认运动？请确认路径无遮挡、手在急停旁。"):
                print("已取消")
                return
            robot.move_line(args.pose, speed=args.speed)
            print("到位: %s" % fmt(robot.read_pose()))

    finally:
        robot.disconnect()
        print("已断开连接")


if __name__ == "__main__":
    main()
