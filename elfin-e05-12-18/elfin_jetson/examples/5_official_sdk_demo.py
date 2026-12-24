# -*- coding: utf-8 -*-
"""示例 5：用**官方** HuayanRobot Python SDK（CPS.py）做同样的事。

为什么还留这个示例：你目录里的 `V6SDK新.zip` 已经带了官方 SDK，其中
`pyc文件/3.10.9/CPS.py` 是**纯 Python** 实现——没有 .so/.pyd，Jetson（ARM64）
上直接就能跑。有人更愿意用官方库，这个示例给出正确用法（含一个坑的绕法）。

用法::

    # 1) 把官方 SDK 的 CPS.py 拷到本文件同目录，或指定目录
    cp "V6SDK新/HansRobotPythonSDK/pyc文件/3.10.9/CPS.py" examples/
    # 2) 先只读
    python examples/5_official_sdk_demo.py
    # 3) 再做一个小幅关节运动
    python examples/5_official_sdk_demo.py --move --yes

⚠️ 官方 SDK 的 `waitMoveDone()` 在机器人进入错误状态时会直接 `os._exit(0)`
把进程杀掉（源码 `_waitMotion()` 里可以搜到）。长期运行的程序不要用它，
本示例用 `wait_motion_done()` 自己轮询状态。
"""

from __future__ import annotations

import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SDK_DIR = os.environ.get("ELFIN_SDK_DIR", HERE)
sys.path.insert(0, SDK_DIR)

try:
    from CPS import CPSClient            # 官方 SDK
except ImportError:
    print("找不到官方 SDK 的 CPS.py。\n"
          "请把 V6SDK新.zip 里 HansRobotPythonSDK/pyc文件/<版本>/CPS.py 拷到\n"
          "  %s\n或设置环境变量 ELFIN_SDK_DIR 指向它所在目录。" % HERE,
          file=sys.stderr)
    raise SystemExit(2)

BOX_ID = 0
RBT_ID = 0
TCP_NAME = "TCP"      # 必须与示教器「配置→设置TCP」里的名字一致
UCS_NAME = "Base"


def check(nret, what):
    if nret != 0:
        raise RuntimeError("%s 失败，错误码 %s" % (what, nret))


def wait_motion_done(cps, timeout=120.0, poll=0.05):
    """自己实现的等待：不调用会 os._exit 的 waitMoveDone。"""
    deadline = time.monotonic() + timeout
    while True:
        ret = []
        check(cps.HRIF_ReadRobotState(BOX_ID, RBT_ID, ret), "ReadRobotState")
        moving, enabled, error = ret[0], ret[1], ret[2]
        emergency, safeguard = ret[7], ret[8]
        blending_done = ret[11]
        if emergency == "1":
            raise RuntimeError("急停被按下")
        if safeguard == "1":
            raise RuntimeError("安全保护停止被触发")
        if error == "1":
            raise RuntimeError("机器人报警，错误码 %s" % ret[3])
        if enabled == "0":
            raise RuntimeError("机器人已去使能")
        if blending_done == "1" and moving == "0":
            return
        if time.monotonic() > deadline:
            cps.HRIF_GrpStop(BOX_ID, RBT_ID)
            raise TimeoutError("等待运动完成超时")
        time.sleep(poll)


def main() -> int:
    parser = argparse.ArgumentParser(description="官方 HuayanRobot Python SDK 示例")
    parser.add_argument("--ip", default="192.168.0.10", help="控制器 IP")
    parser.add_argument("--port", type=int, default=10003)
    parser.add_argument("--power-on", action="store_true",
                        help="执行 Electrify/StartMaster（约 50 秒）")
    parser.add_argument("--move", action="store_true", help="做一次 J1 +5° 的运动")
    parser.add_argument("--yes", action="store_true", help="跳过确认")
    args = parser.parse_args()

    cps = CPSClient()

    # ---- 连接（顺序与官方文档 3.1 一致）----
    check(cps.HRIF_Connect(BOX_ID, args.ip, args.port), "HRIF_Connect")
    print("已连接 %s:%s" % (args.ip, args.port))
    check(cps.HRIF_Connect2Box(BOX_ID), "HRIF_Connect2Box")
    if args.power_on:
        print("上电中（约 45 秒）…")
        check(cps.HRIF_Electrify(BOX_ID), "HRIF_Electrify")
        check(cps.HRIF_Connect2Controller(BOX_ID), "HRIF_Connect2Controller")
        deadline = time.monotonic() + 60
        while True:
            ret = []
            cps.HRIF_IsControllerStarted(BOX_ID, ret)
            if ret and ret[0] == "1":
                break
            if time.monotonic() > deadline:
                raise TimeoutError("控制器 60 秒内未启动")
            time.sleep(0.5)

    try:
        # ---- 读状态 ----
        model, version = [], []
        cps.HRIF_ReadRobotModel(BOX_ID, RBT_ID, model)
        cps.HRIF_ReadVersion(BOX_ID, RBT_ID, version)
        print("型号: %s" % (model[0] if model else "?"))
        print("版本: %s" % (version[0] if version else "?"))

        state, joints, act = [], [], []
        check(cps.HRIF_ReadRobotState(BOX_ID, RBT_ID, state), "ReadRobotState")
        print("状态: 运动=%s 使能=%s 报警=%s 上电=%s 电箱连接=%s"
              % (state[0], state[1], state[2], state[9], state[10]))
        check(cps.HRIF_ReadActJointPos(BOX_ID, RBT_ID, joints), "ReadActJointPos")
        print("关节角: %s" % ", ".join("%8.2f" % float(v) for v in joints))
        check(cps.HRIF_ReadActPos(BOX_ID, RBT_ID, act), "ReadActPos")
        print("位姿:   X=%.1f Y=%.1f Z=%.1f RX=%.1f RY=%.1f RZ=%.1f"
              % tuple(float(v) for v in act[6:12]))

        if not args.move:
            return 0

        # ---- 使能 + 小幅运动 ----
        cps.HRIF_GrpReset(BOX_ID, RBT_ID)
        # 已经使能时 HRIF_GrpEnable 会返回 20005，属于正常，用状态位复核
        cps.HRIF_GrpEnable(BOX_ID, RBT_ID)
        check(cps.HRIF_ReadRobotState(BOX_ID, RBT_ID, state), "ReadRobotState")
        if state[1] != "1":
            raise RuntimeError("使能失败，请检查示教器报警")
        cps.HRIF_SetOverride(BOX_ID, RBT_ID, 15)

        target = [float(v) for v in joints]
        target[0] += 5.0
        print("目标: J1 %.2f -> %.2f" % (float(joints[0]), target[0]))
        if not args.yes:
            if input("确认要运动吗？输入 yes 继续：").strip().lower() not in ("yes", "y"):
                print("已取消")
                return 0

        # isJoint=1：按关节角走，位置字段传 0 即可
        check(cps.HRIF_MoveJ(BOX_ID, RBT_ID, [0.0] * 6, target, TCP_NAME, UCS_NAME,
                             10.0, 30.0, 0.0, 1, 0, 0, 0, "1"), "HRIF_MoveJ")
        wait_motion_done(cps)
        done = []
        cps.HRIF_ReadActJointPos(BOX_ID, RBT_ID, done)
        print("到位: %s" % ", ".join("%8.2f" % float(v) for v in done))
        return 0
    finally:
        try:
            cps.HRIF_GrpDisable(BOX_ID, RBT_ID)
        except Exception:      # noqa: BLE001
            pass
        cps.HRIF_DisConnect(BOX_ID)
        print("已断开")


if __name__ == "__main__":
    raise SystemExit(main())
