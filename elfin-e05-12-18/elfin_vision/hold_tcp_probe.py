#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""夹爪夹持 TCP 四点标定针。只动夹爪，不点动机械臂。

流程：开爪 → 手把尖针放进指面 → 闭爪夹住并保持。
示教器里仍用官方四点法对桌面尖点；本脚本不写 TCP、不 MoveL。

用法（Jetson / elfin_vision 目录）::

    python3 hold_tcp_probe.py status
    python3 hold_tcp_probe.py open
    python3 hold_tcp_probe.py hold
    python3 hold_tcp_probe.py release

hold 会先开爪，等你确认针已放好后再闭爪。针尖必须伸出指面，且夹在两指中线。
示教器 HYGripper 插件若显示已连接，先在插件里断开，否则总线被占用。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import gripper  # noqa: E402
from elfin_point_controller import DEFAULT_CONFIG, load_elfin  # noqa: E402


def _connect(cfg):
    ElfinRobot, _ = load_elfin(cfg)
    robot = ElfinRobot(cfg)
    api_path = gripper.check_modbus_api(robot)
    print("[夹爪接口] %s" % api_path)
    robot.connect(power_on=False, enable=False)
    return robot


def _print_feed(pos, grip):
    print("位置 %d‰ | 夹持状态 %d（%s）"
          % (pos, grip, gripper.GRIP_TEXT.get(grip, "?")))


def cmd_status(robot, _args, _cfg):
    pos, grip = gripper.read_feed(robot)
    _print_feed(pos, grip)
    print("力设定回读 %d%%" % gripper.read_force(robot))
    return 0


def cmd_open(robot, args, cfg):
    grip_cfg = cfg.get("gripper", {})
    gripper.set_speed(robot, int(args.speed or grip_cfg.get("speed", 60)))
    gripper.open_gripper(robot)
    pos, grip = gripper.wait_done(robot, float(grip_cfg.get("grip_timeout_s", 15)))
    _print_feed(pos, grip)
    print("已开爪。把尖针放在两指中线，针尖伸出指面后再运行 hold。")
    return 0


def cmd_hold(robot, args, cfg):
    grip_cfg = cfg.get("gripper", {})
    timeout = float(grip_cfg.get("grip_timeout_s", 15))
    force = int(args.force or grip_cfg.get("force", 40))
    speed = int(args.speed or grip_cfg.get("speed", 60))
    min_pos = int(grip_cfg.get("grasp_check_min_pos", 50))
    gripper.set_speed(robot, speed)
    gripper.set_force(robot, force)
    gripper.open_gripper(robot)
    pos, grip = gripper.wait_done(robot, timeout)
    _print_feed(pos, grip)
    print("手指与针远离指间后再继续。针放好：两指中线、夹紧段贴指面、针尖露出。")
    if not args.yes:
        answer = input("尖针已放好？Enter=闭爪夹住，q=取消: ").strip().lower()
        if answer == "q":
            print("已取消，夹爪保持张开。")
            return 1
    pos, grip, grabbed = gripper.grab(robot, timeout=timeout, min_pos=min_pos)
    _print_feed(pos, grip)
    if not grabbed:
        print("未夹住（需要状态=夹住且位置>%d‰）。请检查针是否在指间、力是否过小。"
              % min_pos)
        return 2
    print("已夹住标定针。断开本脚本后夹爪仍保持闭合。")
    print("下一步：示教器切到法兰零偏置 TCP（名称 TCP），配置→设置TCP→新建，")
    print("四点对碰桌面尖点；四个姿态差开，质量差则重采当前点。")
    print("四点标的是针尖，不是指面中点。针尖到指尖的伸出量要量出来，抓取时再减掉。")
    return 0


def cmd_release(robot, args, cfg):
    grip_cfg = cfg.get("gripper", {})
    gripper.set_speed(robot, int(args.speed or grip_cfg.get("speed", 60)))
    gripper.open_gripper(robot)
    pos, grip = gripper.wait_done(robot, float(grip_cfg.get("grip_timeout_s", 15)))
    _print_feed(pos, grip)
    print("已开爪，可取走标定针。")
    return 0


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="夹爪夹持 TCP 标定针（不动机械臂）")
    ap.add_argument("cmd", choices=["status", "open", "hold", "release"])
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--force", type=int, default=None, help="闭爪力 20~100，默认读配置")
    ap.add_argument("--speed", type=int, default=None, help="夹爪速度 1~100，默认读配置")
    ap.add_argument("--yes", action="store_true", help="hold 时跳过确认（仅测试）")
    args = ap.parse_args(argv)

    if args.cmd in ("hold", "open", "release"):
        print("注意：夹爪会物理开合，手指远离指间。示教器夹爪插件须先断开。")

    with open(args.config, "r", encoding="utf-8") as handle:
        cfg = json.load(handle)
    robot = _connect(cfg)
    try:
        if args.cmd == "status":
            return cmd_status(robot, args, cfg)
        if args.cmd == "open":
            return cmd_open(robot, args, cfg)
        if args.cmd == "release":
            return cmd_release(robot, args, cfg)
        return cmd_hold(robot, args, cfg)
    except (gripper.GripperError, EOFError, KeyboardInterrupt) as exc:
        print("失败：%s" % exc)
        return 2
    finally:
        try:
            robot.disconnect()
        except Exception:
            pass


if __name__ == "__main__":
    sys.exit(main())
