#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
tcp_tool.py — 查询/创建控制器上的工具坐标系(TCP)

用途：
  1) list   : 列出控制器中保存的全部 TCP 名称及参数（只读）
  2) create : 在控制器上新建一个命名 TCP（如 TCP_GRIPPER）

原理：厂商协议 ReadTCPList / ReadTCPByName / ConfigTCP
（见 elfin_jetson/vendor/CPS.py 第 2801~2981 行）

用法：
  python3 tcp_tool.py list
  python3 tcp_tool.py create --name TCP_GRIPPER --offset 0 0 170 0 0 0
  python3 tcp_tool.py pose    # 读当前激活 TCP 下的实际位姿（先在网页切换当前TCP）
"""
import argparse
import json
import logging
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


def main():
    ap = argparse.ArgumentParser(description="Elfin TCP 查询/创建工具")
    ap.add_argument("action", choices=["list", "create", "pose"])
    ap.add_argument("--name", default="TCP_GRIPPER", help="TCP 名称")
    ap.add_argument("--offset", type=float, nargs=6,
                    metavar=("X", "Y", "Z", "RX", "RY", "RZ"),
                    help="TCP 偏移 mm/°（法兰系，如爪尖: 0 0 170 0 0 0）")
    ap.add_argument("--power-on", action="store_true", help="需要时先执行上电流程")
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(message)s",
                        datefmt="%H:%M:%S")

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    ElfinRobot = load_elfin(cfg)
    robot = ElfinRobot(cfg)

    robot.connect(power_on=args.power_on, enable=False)
    try:
        if args.action == "pose":
            pose = robot.read_pose()
            print("当前激活 TCP 下的实际位姿 (X,Y,Z,RX,RY,RZ) mm/°:")
            print("  %s" % ", ".join("%.3f" % v for v in pose))
            print("（对比法：网页切换 当前TCP 后再跑一次本命令，两组读数之差")
            print(" 就是该 TCP 偏移在当前姿态下的体现；工具朝下时 Z 差≈Z偏移）")
            return
        data = robot._rpc("ReadTCPList", 0, timeout=15.0)
        names = [s for s in data if s and not s.replace(".", "").replace("-", "").isdigit()]
        print("控制器中保存的 TCP 列表: %s" % (names if names else data))

        for name in names:
            try:
                vals = robot._rpc("ReadTCPByName", 0, name, timeout=15.0)
                print("  %-16s = %s" % (name, vals))
            except Exception as exc:
                print("  %-16s 读取失败: %s" % (name, exc))

        if args.action == "create":
            if not args.offset:
                print("!! create 需要 --offset X Y Z RX RY RZ")
                return
            if args.name in names:
                print("!! '%s' 已存在（见上方参数）。如确认无误可直接使用，"
                      "把 config_elfin.json 的 tcp_name 改为它即可。" % args.name)
                return
            print("\n将创建 TCP: %s = %s" % (args.name, args.offset))
            ans = input("确认写入控制器？输入 yes 执行: ").strip().lower()
            if ans != "yes":
                print("已取消")
                return
            robot._rpc("ConfigTCP", 0, args.name, *args.offset, timeout=15.0)
            print("已写入。回读验证:")
            vals = robot._rpc("ReadTCPByName", 0, args.name, timeout=15.0)
            print("  %s = %s" % (args.name, vals))
            print("\n下一步: config_elfin.json 的 tcp_name 改为 '%s'" % args.name)
    finally:
        robot.disconnect()


if __name__ == "__main__":
    main()
