# -*- coding: utf-8 -*-
"""不接真机也能跑的自检：启一个假控制器，把整条链路走一遍。

用法::

    python tests/test_mock.py

全部通过时最后打印 ``ALL PASSED``，退出码 0；任何一步失败都会抛出断言
并返回非 0，方便放进 CI 或上机前的自检脚本。
"""

from __future__ import annotations

import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

from elfin import (  # noqa: E402
    ElfinCommandError,
    ElfinNotReady,
    ElfinRobot,
    ElfinSafetyStop,
    build_frame,
)
from elfin.errors import fsm_name  # noqa: E402
from elfin.protocol import format_value  # noqa: E402
from mock_controller import MockController  # noqa: E402

PASSED = []


def check(name: str, condition: bool, detail: str = "") -> None:
    if not condition:
        raise AssertionError("FAILED: %s %s" % (name, detail))
    PASSED.append(name)
    print("  ok  %s" % name)


def expect_raise(name: str, exc_type, func) -> None:
    try:
        func()
    except exc_type as exc:
        PASSED.append(name)
        print("  ok  %s  (%s)" % (name, str(exc)[:70]))
        return
    except Exception as exc:  # noqa: BLE001
        raise AssertionError("FAILED: %s 期望 %s，实际 %s: %s"
                             % (name, exc_type.__name__, type(exc).__name__, exc))
    raise AssertionError("FAILED: %s 期望抛 %s，但没有抛"
                         % (name, exc_type.__name__))


def test_frame_format() -> None:
    print("[1] 帧格式")
    check("无参数命令", build_frame("Electrify") == "Electrify,;",
          build_frame("Electrify"))
    check("单参数命令", build_frame("ReadActPos", [0]) == "ReadActPos,0,;",
          build_frame("ReadActPos", [0]))
    check("浮点去掉多余的 0", format_value(0.1 + 0.2) == "0.3",
          format_value(0.1 + 0.2))
    check("极小值不出现科学计数法", format_value(1e-9) == "0",
          format_value(1e-9))
    check("布尔转 0/1", format_value(True) == "1" and format_value(False) == "0")
    check("状态机名称", "急停" in fsm_name(5), fsm_name(5))


def test_full_flow(server: MockController) -> None:
    print("[2] 连接 / 使能 / 读写")
    config = {
        "network": {
            "host": "127.0.0.1",
            "port": server.port,
            "connect_timeout_s": 2.0,
            "command_timeout_s": 5.0,
            "heartbeat": True,
        },
        "motion": {
            "speed_joint": 20.0,
            "accel_joint": 60.0,
            "speed_line": 50.0,
            "accel_line": 150.0,
            "override_percent": 30,
            "wait_timeout_s": 10.0,
            "max_step_deg": 45.0,
            "max_step_mm": 100.0,
        },
    }
    robot = ElfinRobot(config)
    robot.connect()
    check("连接成功", robot.connected)

    status = robot.read_status()
    check("已使能", status.enabled, status.summary())
    check("已上电", status.electrified, status.summary())
    check("电箱已连接", status.box_connected, status.summary())

    fsm_code, fsm_text = robot.read_fsm()
    check("状态机可读", fsm_text == fsm_name(fsm_code), "%s %s" % (fsm_code, fsm_text))

    check("型号可读", robot.read_model() == "ELFIN-MOCK")
    check("版本可读", robot.read_version()[0].startswith("6.4"))

    joints = robot.read_joints()
    check("读关节角", joints == [0.0, 0.0, 90.0, 0.0, 90.0, 0.0], joints)
    pose = robot.read_pose()
    check("读笛卡尔位姿", len(pose) == 6, pose)

    robot.set_override(25)
    check("速度比例写入生效", robot.read_override() == 25)
    check("SetOverride 线上是小数", abs(server.override - 0.25) < 1e-9,
          "server.override=%r" % (server.override,))
    check("SetOverride 帧格式",
          build_frame("SetOverride", (0, 0.05)) == "SetOverride,0,0.05,;")
    expect_raise("SetOverride 传百分数被拒（真机 20006）", ElfinCommandError,
                 lambda: robot._link.execute("SetOverride", 0, 30.0))

    print("[3] 运动")
    robot.move_joint([10.0, 5.0, 90.0, 0.0, 90.0, 0.0], speed=10.0)
    check("MoveJ 到达目标",
          robot.read_joints()[:2] == [10.0, 5.0], robot.read_joints())

    target = list(robot.read_pose())
    target[0] += 10.0
    robot.move_line(target, speed=20.0)
    check("MoveL 到达目标",
          abs(server.pose[0] - target[0]) < 1e-6, server.pose)

    check("WayPoint 记录了 TCP/UCS 名",
          server.waypoints[-1]["tcp"] == "TCP"
          and server.waypoints[-1]["ucs"] == "Base",
          server.waypoints[-1])

    print("[4] 安全拦截")
    expect_raise("单次关节位移过大被拦",
                 ElfinSafetyStop,
                 lambda: robot.move_joint([120.0, 5.0, 90.0, 0.0, 90.0, 0.0], speed=10.0))
    expect_raise("超关节限位被拦",
                 ElfinSafetyStop,
                 lambda: robot.move_joint([0.0, 0.0, 179.0, 0.0, 0.0, 0.0], speed=10.0))
    expect_raise("超速被拦",
                 ElfinSafetyStop,
                 lambda: robot.move_joint([10.0, 5.0, 90.0, 0.0, 90.0, 0.0], speed=500.0))
    expect_raise("非法参数被拦",
                 ValueError,
                 lambda: robot.move_joint([0.0, 0.0, 90.0], speed=10.0))

    print("[5] IO")
    robot.set_end_do(0, True)
    check("末端 DO 写入", server.end_do[0] == 1, server.end_do)
    robot.set_box_do(3, True)
    check("电箱 DO 写入", server.box_do[3] == 1, server.box_do)
    robot.set_box_do(3, False)
    check("电箱 DO 复位", server.box_do[3] == 0, server.box_do)
    check("读电箱 DI", robot.read_box_di(0) is False)

    robot.write_end_modbus(1, 6, 0x0103, [1000])
    check("末端 Modbus 单寄存器写入",
          server.end_modbus.get((1, 0x0103)) == 1000
          and "WriteHoldingRegisters,0,1,6,259,1,1000" in server.commands,
          server.commands[-1])
    check("末端 Modbus 寄存器读回",
          robot.read_end_modbus(1, 3, 0x0103, 1) == ["1000"],
          server.commands[-1])
    robot.write_end_modbus(1, 16, 0x0202, [456, 2])
    check("末端 Modbus 多寄存器写入并分址读回",
          robot.read_end_modbus(1, 3, 0x0202, 2) == ["456", "2"])

    print("[6] 异常状态")
    server.error = True
    expect_raise("报警时拒绝运动",
                 ElfinCommandError,
                 lambda: robot.move_joint([10.0, 5.0, 90.0, 0.0, 90.0, 0.0], speed=10.0))
    robot.reset()
    check("复位后报警清除", robot.read_status().error is False)

    server.emergency = True
    expect_raise("急停时等待运动立即报错",
                 ElfinSafetyStop,
                 lambda: robot.wait_motion_done(timeout=1.0))
    server.emergency = False

    print("[7] 去使能 / 重新使能")
    robot.disable()
    check("已去使能", robot.read_status().enabled is False)
    expect_raise("未使能时拒绝运动",
                 ElfinNotReady,
                 lambda: robot.move_joint([10.0, 5.0, 90.0, 0.0, 90.0, 0.0], speed=10.0))
    robot.enable()
    check("重新使能成功", robot.read_status().enabled is True)
    robot.enable()
    check("重复使能走 GrpEnable 分支", robot.read_status().enabled is True)

    print("[8] 断开")
    robot.disconnect()
    check("断开后 connected=False", robot.connected is False)

    print("[9] 重连")
    robot.connect()
    check("重连后可用", robot.connected and robot.read_status().enabled)
    robot.disconnect()


def test_preconnected() -> None:
    """真机现场：开机时电箱已自动上电/启动，ConnectToBox 返回 20018。

    connect() 必须把它当"已在目标状态"跳过，而不是当失败。
    """
    print("[10] 电箱已启动时连接（ConnectToBox -> 20018）")
    with MockController(motion_time=0.2, preconnected=True) as server:
        cfg = {
            "network": {"host": "127.0.0.1", "port": server.port,
                        "connect_timeout_s": 5.0, "command_timeout_s": 15.0,
                        "heartbeat": True},
            "robot": {"tcp_name": "TCP", "ucs_name": "Base",
                      "box_id": 0, "robot_id": 0},
            "motion": {"speed_joint": 20.0, "accel_joint": 60.0,
                       "speed_line": 50.0, "accel_line": 150.0,
                       "override_percent": 30, "wait_timeout_s": 30.0,
                       "max_step_deg": 45.0, "max_step_mm": 100.0},
            "limits": {"joint_min": [-175.0] * 6, "joint_max": [175.0] * 6},
        }
        robot = ElfinRobot(cfg)
        robot.connect()
        check("20018 被跳过且连接成功", robot.connected)
        check("状态显示已上电", robot.read_status().electrified)
        robot.move_joint([0, 0, 90, 0, 90, 0], speed=20)
        check("已启动状态下可运动", True)
        robot.disconnect()


def test_repeatability_tool(tmp_dir: str) -> None:
    """重复性测试工具在 mock 上跑通（确定性假臂 → 散布应≈0）。"""
    print("[11] 重复性测试工具（mock 冒烟）")
    import repeatability_test as rt
    out = os.path.join(tmp_dir, "rep_report.json")
    with MockController(motion_time=0.05) as server:
        cfg = {
            "network": {"host": "127.0.0.1", "port": server.port,
                        "connect_timeout_s": 3.0, "command_timeout_s": 5.0,
                        "heartbeat": True},
            "robot": {"tcp_name": "TCP", "ucs_name": "Base",
                      "box_id": 0, "robot_id": 0},
            "motion": {"speed_joint": 20.0, "accel_joint": 60.0,
                       "speed_line": 50.0, "accel_line": 150.0,
                       "max_speed_joint": 90.0, "max_speed_line": 200.0,
                       "override_percent": 20, "wait_timeout_s": 10.0,
                       "max_step_deg": 120.0, "max_step_mm": 600.0},
            "limits": {"joint_min": [-175.0] * 6, "joint_max": [175.0] * 6},
        }
        cfg_path = os.path.join(tmp_dir, "rep_config.json")
        with open(cfg_path, "w", encoding="utf-8") as f:
            json.dump(cfg, f)
        rc = rt.main(["--config", cfg_path, "--runs", "2", "--path-runs", "2",
                      "--variants", "1", "--yes", "--out", out])
        check("repeatability 退出码 0", rc == 0)
    with open(out, "r", encoding="utf-8") as f:
        report = json.load(f)
    check("实验A在场且散布≈0",
          report["A_same_start"]["joint_max_spread_deg"] < 0.01,
          repr(report["A_same_start"]["joint_max_spread_deg"]))
    # mock 的 MoveL 不做 IK（关节停在参考值），支路一致性只在真机有意义；
    # 冒烟仅验证 B 的机制：结果表完整、差值已计算
    b = report["B_multistart"]
    check("实验B在场且结果完整",
          len(b["results"]) == 2 and "max_diff_deg" in b)
    check("实验C在场且路径一致",
          report["C_path"] is not None
          and report["C_path"]["worst_std_deg"] < 0.05)


def main() -> int:
    started = time.time()
    test_frame_format()
    with MockController(motion_time=0.2) as server:
        print("     假控制器监听 127.0.0.1:%d" % server.port)
        test_full_flow(server)
    test_preconnected()
    import tempfile, shutil
    tmp_dir = tempfile.mkdtemp(prefix='rep_test_')
    try:
        test_repeatability_tool(tmp_dir)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    print("\n共 %d 项检查通过，用时 %.2fs" % (len(PASSED), time.time() - started))
    print("ALL PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
