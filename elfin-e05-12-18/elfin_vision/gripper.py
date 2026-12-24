#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""gripper.py — 大寰 PGI 电动夹爪控制模块（elfin_vision 用）

寄存器口径按用户提供的《PGI系列-产品操作手册 V3.1 250701》：
PGI-140-80 全行程 80 mm（PDF 第2页）；初始化 PDF 第14页、
力值 PDF 第15页表2.5、位置/速度第16页、夹持状态第17页、位置反馈第18页：

    0x0100 写1=初始化       0x0101 力设定 20~100(%，可读写)
    0x0103 位置 0~1000（写=运动，0 全闭 / 1000 全开）
    0x0104 速度 1~100
    0x0201 夹持状态（0=运动中 1=到位未夹物 2=夹住 3=物体掉落）
    0x0202 实时位置（只读）

原理：控制器是末端 485 的 Modbus 主站（与示教器 HYGripper 插件同一条
总线），elfin 库 read_end_modbus/write_end_modbus 转发读写，零新硬件。

注意：
  * 示教器 HYGripper 插件页保持"已连接"时，先在插件里断开再用本模块
    （控制器是唯一主站，插件会话独占总线）。
  * Modbus 转发不要求机械臂使能；但本模块常与运动脚本配合，运动时
    仍需正常上电使能。
  * 关夹会夹手——close/grab 前确保手指与工具远离指间。
"""
from __future__ import annotations

import os
import time

SLAVE_ID = 1              # PGI Modbus 从站号（与示教器插件配置一致）
FUNC_READ = 3             # 0x03 读保持寄存器
FUNC_WRITE = 6            # 0x06 写单个保持寄存器

REG_HOME = 0x0100         # PGI：写 1 = 初始化（单向回零）
REG_FORCE = 0x0101        # 力设定 20-100（%），表2.5；0x0102不是力设定地址
REG_POS = 0x0103          # 位置 0-1000，写=运动（0 全闭 / 1000 全开）
REG_SPEED = 0x0104        # 速度 1-100
REG_GRIP = 0x0201         # PGI 夹持状态：0运动/1到位/2夹住/3掉落
REG_FEED = 0x0202         # PGI 实时位置（只读）

GRIP_TEXT = {0: "运动中", 1: "到位未夹物", 2: "夹住物体", 3: "物体掉落"}

POS_OPEN = 1000           # 全开
POS_CLOSED = 0            # 全闭


class GripperError(Exception):
    """夹爪读写/等待失败。"""


def check_modbus_api(robot):
    """确认当前实际加载的控制库支持末端 Modbus，并返回类文件路径。

    Jetson 若仍使用旧版 elfin_jetson/elfin/robot.py，直接调用会得到
    ``ElfinRobot object has no attribute write_end_modbus``。在动作前把实际
    文件和缺失接口打印出来，避免误判为夹爪、寄存器或机械臂故障。
    """
    import inspect

    try:
        module_path = os.path.abspath(inspect.getfile(type(robot)))
    except (TypeError, OSError):
        module_path = repr(type(robot))
    missing = [name for name in ("read_end_modbus", "write_end_modbus")
               if not callable(getattr(robot, name, None))]
    if missing:
        raise GripperError(
            "当前控制库缺少末端Modbus接口 %s；实际加载: %s。"
            "请同步 haoranv1/elfin_jetson/elfin/robot.py 到 Jetson 同级 "
            "elfin_jetson/elfin/robot.py，并检查 config_elfin.json 的 "
            "elfin_home 及环境变量 ELFIN_HOME；同步后重启程序再测试"
            % (", ".join(missing), module_path))
    return module_path


def read_feed(robot, slave_id=SLAVE_ID):
    """分别读 0x0202 位置和 0x0201 状态，返回 (位置‰, 夹持状态)。

    PGI 的两个反馈地址不连续，不能从 0x0202 连读两个寄存器。
    """
    try:
        check_modbus_api(robot)
        pos_regs = robot.read_end_modbus(slave_id, FUNC_READ, REG_FEED, 1)
        grip_regs = robot.read_end_modbus(slave_id, FUNC_READ, REG_GRIP, 1)
        if not pos_regs or not grip_regs:
            raise ValueError("控制器返回空寄存器数据")
        pos = int(float(pos_regs[0]))
        grip = int(float(grip_regs[0]))
        if not 0 <= pos <= 1000:
            raise ValueError("位置反馈超出 0~1000：%d" % pos)
        if grip not in GRIP_TEXT:
            raise ValueError("未知夹持状态：%d" % grip)
        return pos, grip
    except Exception as exc:  # noqa: BLE001 - 统一成 GripperError
        raise GripperError("读夹爪反馈失败（位置0x0202/状态0x0201）: %s" % exc)


def write_reg(robot, addr, value, slave_id=SLAVE_ID):
    """写单个保持寄存器。"""
    try:
        check_modbus_api(robot)
        robot.write_end_modbus(slave_id, FUNC_WRITE, addr, [int(value)])
    except Exception as exc:  # noqa: BLE001
        raise GripperError("写夹爪寄存器 0x%04X=%s 失败: %s"
                           % (addr, value, exc))


def home(robot, slave_id=SLAVE_ID):
    """回零（断电重上电后需要先做一次；爪会先闭后开，物理动作）。"""
    write_reg(robot, REG_HOME, 1, slave_id)


def set_pos(robot, pos, slave_id=SLAVE_ID):
    """写目标位置 0~1000（0 全闭 / 1000 全开），立即开始运动。"""
    if not 0 <= int(pos) <= 1000:
        raise GripperError("位置需 0~1000，收到 %r" % (pos,))
    write_reg(robot, REG_POS, int(pos), slave_id)


def open_gripper(robot, slave_id=SLAVE_ID):
    set_pos(robot, POS_OPEN, slave_id)


def close_gripper(robot, slave_id=SLAVE_ID):
    set_pos(robot, POS_CLOSED, slave_id)


def read_force(robot, slave_id=SLAVE_ID):
    """读取0x0101的力设定百分比；不是实测牛顿值。"""
    try:
        check_modbus_api(robot)
        registers = robot.read_end_modbus(slave_id, FUNC_READ, REG_FORCE, 1)
        if not registers or len(registers) != 1:
            raise ValueError("应返回一个力设定寄存器")
        value = float(registers[0])
        if not value.is_integer() or not 20 <= value <= 100:
            raise ValueError("力设定反馈不是20~100的整数：%r" % (registers[0],))
        return int(value)
    except Exception as exc:
        raise GripperError("读夹爪力设定0x0101失败: %s" % exc) from exc


def set_force(robot, force, slave_id=SLAVE_ID):
    """写入0x0101并回读核对；失败时禁止调用方继续抓取。"""
    try:
        requested = int(force)
        valid = float(force) == requested and 20 <= requested <= 100
    except (TypeError, ValueError, OverflowError):
        valid = False
    if not valid:
        raise GripperError("力需 20~100，收到 %r" % (force,))
    write_reg(robot, REG_FORCE, requested, slave_id)
    actual = read_force(robot, slave_id)
    if actual != requested:
        raise GripperError("夹爪力设定未生效：0x0101请求%d%%，回读%d%%；禁止继续抓取"
                           % (requested, actual))
    return actual


def set_speed(robot, speed, slave_id=SLAVE_ID):
    """设速度 1~100。"""
    if not 1 <= int(speed) <= 100:
        raise GripperError("速度需 1~100，收到 %r" % (speed,))
    write_reg(robot, REG_SPEED, int(speed), slave_id)


def wait_done(robot, timeout=15.0, slave_id=SLAVE_ID):
    """等夹爪运动结束，返回 (pos, grip)；超时抛 GripperError。

    状态 3 立即返回，由调用方明确报告“物体掉落”，绝不能当作夹持成功。
    正常状态 1/2 必须等位置连续 3 次稳定才接受，避免把上一动作的旧状态
    （例如开爪后的状态 1）误当成本次闭爪结果。状态 0 的稳定位置也保留
    兼容退出，后续开爪位置阈值和闭合状态+位置判断仍会再次校验。
    """
    last, stable = None, 0
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        pos, grip = read_feed(robot, slave_id)
        if grip == 3:
            return pos, grip
        if pos == last:
            stable += 1
            if stable >= 2:
                return pos, grip
        else:
            stable = 0
        last = pos
        time.sleep(0.15)
    raise GripperError("等待夹爪到位超时（%.0fs）" % timeout)


def grab(robot, timeout=15.0, slave_id=SLAVE_ID, min_pos=50):
    """全闭并等待，返回 (pos, grip, grabbed: bool)。

    grabbed=True 必须同时满足：夹持状态==2（夹住·力达标）且
    当前位置>min_pos（未走到近全闭）。避免把夹空/异常到位当成成功。
    """
    close_gripper(robot, slave_id)
    pos, grip = wait_done(robot, timeout, slave_id)
    return pos, grip, grip == 2 and pos > int(min_pos)


# ---------------------------------------------------------------------------
# CLI：python3 gripper.py status|home|open|close|pos <0-1000>|force|speed
# ---------------------------------------------------------------------------
def _cli(argv=None):
    import argparse
    import json
    import os
    import sys

    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, here)
    from elfin_point_controller import DEFAULT_CONFIG, load_elfin

    ap = argparse.ArgumentParser(description="PGI 夹爪 CLI（走控制器末端 Modbus）")
    ap.add_argument("cmd", choices=["status", "home", "open", "close",
                                    "pos", "force", "speed"])
    ap.add_argument("value", type=int, nargs="?", default=None)
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    args = ap.parse_args(argv)

    if args.cmd in ("close", "home"):
        print("⚠️  夹爪会物理动作——手指与工具远离指间。")

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    ElfinRobot, _ = load_elfin(cfg)
    robot = ElfinRobot(cfg)
    try:
        api_path = check_modbus_api(robot)
        print("[夹爪接口] 实际加载: %s" % api_path)
        print("[夹爪接口] read_end_modbus/write_end_modbus: OK")
        robot.connect(power_on=False, enable=False)  # Modbus 转发不要求使能
        if args.cmd == "status":
            pos, grip = read_feed(robot)
            print("位置 %d‰ | 夹持状态 %d（%s）"
                  % (pos, grip, GRIP_TEXT.get(grip, "?")))
            print("力设定回读 %d%%（0x0101，非实测夹持力）" % read_force(robot))
        elif args.cmd == "home":
            home(robot)
            print("✅ 回零指令已发（爪会先闭后开）")
        elif args.cmd == "open":
            open_gripper(robot)
            pos, grip = wait_done(robot)
            print("✅ 全开到位：%d‰（%s）" % (pos, GRIP_TEXT.get(grip, "?")))
        elif args.cmd == "close":
            close_gripper(robot)
            pos, grip = wait_done(robot)
            print("✅ 全闭到位：%d‰（%s）" % (pos, GRIP_TEXT.get(grip, "?")))
        elif args.cmd == "pos":
            if args.value is None:
                print("❌ pos 需要 0~1000 目标值")
                return 1
            set_pos(robot, args.value)
            pos, grip = wait_done(robot)
            print("✅ 到位：%d‰（%s）" % (pos, GRIP_TEXT.get(grip, "?")))
        elif args.cmd == "force":
            if args.value is None:
                print("❌ force 需要 20~100")
                return 1
            actual = set_force(robot, args.value)
            print("✅ 力设定0x0101已写入并回读确认 %d%%" % actual)
        elif args.cmd == "speed":
            if args.value is None:
                print("❌ speed 需要 1~100")
                return 1
            set_speed(robot, args.value)
            print("✅ 速度已设 %d" % args.value)
        return 0
    except GripperError as exc:
        print("❌ %s" % exc)
        return 2
    finally:
        try:
            robot.disconnect()
        except Exception:  # noqa: BLE001
            pass


if __name__ == "__main__":
    import sys as _sys
    _sys.exit(_cli())
