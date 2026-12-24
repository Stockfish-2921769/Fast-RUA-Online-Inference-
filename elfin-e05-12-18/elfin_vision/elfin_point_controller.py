#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Elfin 指向控制器（路线 A 的执行端，替代 v7 的 robot_point_controller.py）。

常驻监听 pending_target.json（由 publish_target.py 落盘，GUI 触发），
计算悬停位姿后通过 elfin_jetson 控制库直接 MoveL——**不需要 ROS/MoveIt**，
轨迹插补由 Elfin 控制器完成。

用法::

    # 终端 1（先启动，保持运行）
    python3 elfin_point_controller.py                  # 常驻监听
    python3 elfin_point_controller.py --dry-run        # 读目标只算不动
    python3 elfin_point_controller.py --once           # 处理一个目标即退出（测试）
    python3 elfin_point_controller.py --no-confirm     # 跳过交互确认（无人值守）

    # 终端 2：GUI
    python3 335_medicine_box_app_v7.py
    # GUI: 打开相机 → 冻结画面 → 点文字框 → 分割 → 导出点云 → 🎯发送目标

文件流：pending_target.json →（原子接管）→ pending_target.working.json
      →（执行完）→ pending_target.done.json（保留最近一次，便于复盘/重试）

接近方向 approach（来自 publish_target.py）：
  top  : 悬停在目标正上方 standoff 米，姿态 RX=180（工具朝下）[默认，已验证约定]
  keep : 位置同 top，姿态保持当前姿态
  vec  : 沿给定向量退 standoff 米；姿态由向量构造（RPY 约定待现场首跑验证）
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import sys
import time

from grasp_geometry import resolve_target_geometry

HERE = os.path.dirname(os.path.abspath(__file__))
PENDING = os.path.join(HERE, "pending_target.json")
WORKING = os.path.join(HERE, "pending_target.working.json")
DONE = os.path.join(HERE, "pending_target.done.json")
RUNTIME_LOG = os.path.join(HERE, "pending_target.runtime.log")

DEFAULT_CONFIG = os.path.join(HERE, "config_elfin.json")


# ---------------------------------------------------------------------------
# elfin_jetson 控制库定位：ELFIN_HOME 环境变量 → ../elfin_jetson → 同目录
# ---------------------------------------------------------------------------
def load_elfin(config):
    home = os.environ.get(
        "ELFIN_HOME", config.get("elfin_home", "../elfin_jetson"))
    if not os.path.isabs(home):
        home = os.path.normpath(os.path.join(HERE, home))
    if not os.path.isdir(home):
        sys.exit("❌ 找不到 elfin_jetson 工程目录: %s\n"
                 "   请把 elfin_jetson 与 elfin_vision 放同级，或设置 "
                 "ELFIN_HOME，或在 config_elfin.json 改 elfin_home。" % home)
    sys.path.insert(0, home)
    from elfin import ElfinRobot, ElfinError           # noqa: E402
    return ElfinRobot, ElfinError


# ---------------------------------------------------------------------------
# 指向位姿（与 v7 compute_pointing_pose 同构，纯标准库）
# ---------------------------------------------------------------------------
def _normalize(v):
    n = math.sqrt(sum(x * x for x in v))
    if n < 1e-9:
        return None
    return [x / n for x in v]


def _cross(a, b):
    return [a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0]]


def frame_from_approach(approach_vec):
    """构造末端姿态：工具 Z 轴 = -approach（指向目标）。

    返回 3x3 旋转矩阵（列向量 = 工具 x/y/z 在基座系的表示）。
    """
    z = [-approach_vec[0], -approach_vec[1], -approach_vec[2]]
    world_axes = [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    ref = min(world_axes, key=lambda ax: abs(sum(a * b for a, b in zip(ax, z))))
    x = _normalize(_cross(ref, z)) or [1.0, 0.0, 0.0]
    y = _normalize(_cross(z, x)) or _cross(z, x)
    return [[x[0], y[0], z[0]],
            [x[1], y[1], z[1]],
            [x[2], y[2], z[2]]]


def rotation_to_rpy_zyx(R):
    """旋转矩阵 → (roll, pitch, yaw)（R = Rz(yaw)·Ry(pitch)·Rx(roll)，度）。

    ⚠️ Elfin 控制器 RPY 约定以现场首跑验证为准；top 预设不经过本函数。
    """
    pitch = -math.asin(max(-1.0, min(1.0, R[2][0])))
    roll = math.atan2(R[2][1], R[2][2])
    yaw = math.atan2(R[1][0], R[0][0])
    return [math.degrees(roll), math.degrees(pitch), math.degrees(yaw)]


def compute_hover_pose(target_base_m, standoff_m, approach, current_pose):
    """返回 Elfin MoveL 目标 [X,Y,Z,RX,RY,RZ]（mm / °）。"""
    t = [float(v) for v in target_base_m]
    mode, vec = approach.get("mode", "top"), approach.get("vector")

    if mode == "vec" and vec:
        v = _normalize(vec)
        pos_m = [t[i] + v[i] * standoff_m for i in range(3)]
        rpy = rotation_to_rpy_zyx(frame_from_approach(v))
    else:
        # top / keep / 异常回退：悬停在正上方
        pos_m = [t[0], t[1], t[2] + standoff_m]
        if mode == "keep" and current_pose:
            rpy = [float(v) for v in current_pose[3:6]]
        else:
            rpy = [180.0, 0.0, 0.0]
    return [pos_m[0] * 1000.0, pos_m[1] * 1000.0, pos_m[2] * 1000.0] + rpy


# ---------------------------------------------------------------------------
# 控制器主体
# ---------------------------------------------------------------------------
def process_target(robot, payload, cfg, dry_run=False, no_confirm=False,
                   t_pickup=None):
    app_cfg = cfg.get("app", {})
    target_m = payload["target_base_m"]
    try:
        standoff, tool_z_offset, hover_m = resolve_target_geometry(payload, cfg)
    except (TypeError, ValueError) as exc:
        message = "目标参数校验失败：%s；机械臂和夹爪未动作" % exc
        if payload.get("action") == "grasp":
            payload["grasp_result"] = {
                "ok": False, "stage": "validate", "message": message}
        print("❌ %s" % message)
        return False

    # 先确保连接（keep 模式和"当前位姿"显示都依赖已连接）
    if not robot.connected:
        try:
            robot.connect(power_on=app_cfg.get("power_on", True),
                          enable=app_cfg.get("enable", True))
        except Exception as exc:                # noqa: BLE001 - 顶层守护
            message = "连接机械臂失败：%s；机械臂和夹爪未动作" % exc
            if payload.get("action") == "grasp":
                payload["grasp_result"] = {
                    "ok": False, "stage": "connect", "message": message}
            print("❌ %s" % message)
            return False

    try:
        current_pose = robot.read_pose()
    except Exception as exc:                    # noqa: BLE001
        print("⚠️ 读当前位姿失败: %s" % exc)
        current_pose = None

    hover = compute_hover_pose(target_m, standoff,
                               payload.get("approach", {}), current_pose)

    print("─" * 60)
    print("🎯 新目标（%s）" % payload.get("created", "?"))
    print("   基座系表面点: %.1f, %.1f, %.1f mm"
          % tuple(v * 1000.0 for v in target_m))
    if payload.get("target_cam_m"):
        print("   相机系目标:   %s m"
              % ", ".join("%.4f" % float(v) for v in payload["target_cam_m"]))
    print("   工具 TCP:     %s；Z 补偿 %.3f m；爪尖悬停 %.3f m"
          % (cfg.get("robot", {}).get("tcp_name", "TCP"), tool_z_offset, hover_m))
    if current_pose:
        print("   当前位姿:    %s" % ", ".join("%.1f" % v for v in current_pose))
    print("   目标位姿:    %s  (mm/°)" % ", ".join("%.1f" % v for v in hover))
    print("   接近模式:    %s%s" % (payload.get("approach", {}).get("mode", "top"),
          " %s" % payload["approach"]["vector"]
          if payload.get("approach", {}).get("vector") else ""))
    grasp_action = "仅悬停（不主动控制夹爪）"
    if payload.get("action") == "grasp":
        if (cfg.get("gripper", {}).get("alignment_check_only", False)
                and not payload.get("descent_confirmed", False)):
            grasp_action = "悬停方向核对（等待GUI二次确认，不下降、不闭爪）"
        else:
            grasp_action = "完整夹取（先原位初始化/开爪）"
    print("   目标动作:    %s" % grasp_action)

    grasp_plan = None
    if payload.get("action") == "grasp":
        try:
            from grasp_target import prepare_grasp, print_grasp_plan
            grasp_plan = prepare_grasp(payload, cfg, require_box=True)
            descend_speed = float(cfg.get("gripper", {}).get("descend_speed_mm_s", 20.0))
            print_grasp_plan(grasp_plan, cfg, descend_speed)
        except (ImportError, KeyError, TypeError, ValueError) as exc:
            payload["grasp_result"] = {
                "ok": False, "stage": "validate", "message": str(exc)}
            print("❌ 夹取计划校验失败: %s" % exc)
            return False
    if dry_run:
        if payload.get("action") == "grasp":
            payload["grasp_result"] = {
                "ok": False, "stage": "dry_run",
                "message": "常驻控制器正以 --dry-run 运行：只计算，机械臂和夹爪未动作；"
                           "请去掉 --dry-run 重启后再点击开始夹取"}
        print("🔍 Dry-run：只计算，不运动")
        return True

    if not no_confirm and sys.stdin.isatty() and app_cfg.get("confirm_when_tty", True):
        try:
            ans = input("确认运动？[yes/N] ").strip().lower()
        except EOFError:
            ans = ""
        if ans not in ("y", "yes"):
            if payload.get("action") == "grasp":
                payload["grasp_result"] = {
                    "ok": False, "stage": "confirm",
                    "message": "控制器终端未确认执行，机械臂和夹爪未动作"}
            print("⏭ 已跳过本目标")
            return False

    if payload.get("action") == "grasp":
        try:
            from grasp_target import execute_grasp
            result = execute_grasp(robot, payload, cfg, grasp_plan)
        except Exception as exc:  # noqa: BLE001 - 记录给 GUI，机械臂现场需人工核对
            result = {"ok": False, "stage": "execute",
                      "message": "夹取异常：%s；请检查机械臂/夹爪当前姿态" % exc}
        payload["grasp_result"] = result
        if result.get("stage") == "hover_aligned" and result.get("ok"):
            summary = "🟠 悬停核对完成，等待GUI二次确认"
        else:
            summary = "✅ 夹取成功" if result.get("ok") else "❌ 夹取失败"
        print("%s %s" % (summary, result.get("message", "")))
        return bool(result.get("ok"))

    speed = float(app_cfg.get("speed_line", 40.0))
    try:
        robot.set_override(int(cfg.get("motion", {}).get("override_percent", 20)))
        # —— 阶段计时：命令下发 → 开始运动 → 运动结束 ——
        t_send = time.time()
        robot.move_line(hover, speed=speed, wait=False)
        t_ack = time.time()
        t_moving, t_done = None, None
        deadline = t_ack + robot.wait_timeout
        settle = 0
        while time.time() < deadline:
            st = robot.read_status()
            now = time.time()
            if st.moving and t_moving is None:
                t_moving = now
            if t_moving is not None and not st.moving:
                settle += 1
                if settle >= 2:
                    t_done = now
                    break
            else:
                settle = 0
            time.sleep(0.01)
        robot.wait_motion_done()      # 完成态立即返回；异常状态由它统一抛出
        if t_done is None:
            t_done = time.time()
        print("✅ 到位: %s" % ", ".join("%.1f" % v for v in robot.read_pose()))

        # —— 三段耗时汇总 ——
        timing = payload.get("timing") or {}
        t0, t_pub = timing.get("t0_search"), timing.get("t_publish_done")
        print()
        print("⏱ ===== 三段耗时 =====")
        if t0 and t_pub:
            print("  阶段1 搜索开始(含OCR)→终点坐标得出   : %6.2f s"
                  % (t_pub - t0))
        else:
            print("  阶段1 : （无计时起点——GUI 需新版或手动 publish）")
        if t_pub and t_pickup:
            print("     └ 坐标落盘→控制器接管            : %6.2f s (watch 轮询)"
                  % max(0.0, t_pickup - t_pub))
        if t_moving is not None:
            print("  阶段2 命令下发→开始运动(含控制器解算) : %6.3f s"
                  % (t_moving - t_send))
            print("  阶段3 运动开始→运动结束              : %6.2f s"
                  % (t_done - t_moving))
        print("⏱ ======================")
        return True
    except Exception as exc:                    # noqa: BLE001 - 顶层守护
        print("❌ 运动失败: %s" % exc)
        print("   目标位姿已保留在 %s，排除问题后可手工重试" % WORKING)
        return False


def grasp_runtime_log_path(payload):
    """真实夹取日志放在本次 results 目录，GUI 与终端同时读取同一份内容。"""
    source = payload.get("source_result")
    if source:
        return os.path.join(os.path.dirname(os.path.abspath(source)),
                            "grasp_runtime.log")
    return RUNTIME_LOG


class _Tee(object):
    """把 print 同步写终端和文本文件，不改变现有抓取逻辑。"""

    def __init__(self, terminal, log_file):
        self.terminal = terminal
        self.log_file = log_file

    def write(self, text):
        self.terminal.write(text)
        self.log_file.write(text)
        self.log_file.flush()
        return len(text)

    def flush(self):
        self.terminal.flush()
        self.log_file.flush()


def process_picked_target(robot, payload, cfg, dry_run, no_confirm, t_pickup):
    """接管一个目标；grasp 的全部终端输出实时镜像给 GUI 状态日志。"""
    is_grasp = payload.get("action") == "grasp"
    log_file = None
    tee = None
    if is_grasp:
        log_path = grasp_runtime_log_path(payload)
        payload["runtime_log"] = os.path.abspath(log_path)
        try:
            log_file = open(log_path, "w", encoding="utf-8", buffering=1)
            tee = _Tee(sys.stdout, log_file)
        except OSError as exc:
            print("⚠️ 无法创建GUI运行日志 %s: %s；终端日志仍保留" % (log_path, exc))
    try:
        with contextlib.ExitStack() as stack:
            if tee is not None:
                stack.enter_context(contextlib.redirect_stdout(tee))
                stack.enter_context(contextlib.redirect_stderr(tee))
            print("\n[接管] 已把 pending_target.json 接管为 working；action=%s；source=%s"
                  % (payload.get("action", "hover"), payload.get("source_result", "?")))
            if tee is not None:
                print("[GUI日志] 本文件实时显示于状态日志框: %s" % payload["runtime_log"])
            try:
                process_target(robot, payload, cfg,
                               dry_run=dry_run, no_confirm=no_confirm,
                               t_pickup=t_pickup)
            finally:
                try:
                    if payload.get("grasp_result") is not None:
                        with open(WORKING, "w", encoding="utf-8") as f:
                            json.dump(payload, f, ensure_ascii=False, indent=2)
                    os.replace(WORKING, DONE)       # 成败都留档
                    if is_grasp:
                        print("[回传] 夹取结果已写入 %s；grasp_result=%s"
                              % (DONE, payload.get("grasp_result")))
                except OSError as exc:
                    print("⚠️ 结果文件写入失败: %s" % exc)
    finally:
        if log_file is not None:
            log_file.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Elfin 指向控制器（路线 A）")
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--once", action="store_true", help="处理一个目标即退出")
    parser.add_argument("--dry-run", action="store_true", help="只算不动")
    parser.add_argument("--no-confirm", action="store_true", help="跳过交互确认")
    parser.add_argument("--interval", type=float, default=None,
                        help="轮询间隔秒 [默认取配置 0.5]")
    args = parser.parse_args(argv)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    ElfinRobot, _ElfinError = load_elfin(cfg)
    robot = ElfinRobot(cfg)

    interval = args.interval or cfg.get("app", {}).get("watch_interval_s", 0.5)
    print("Elfin 指向控制器已启动（%s 模式，控制器 %s:%s）"
          % ("dry-run" if args.dry_run else ("once" if args.once else "常驻"),
             cfg.get("network", {}).get("host", "?"),
             cfg.get("network", {}).get("port", 10003)))
    print("工具 TCP: %s" % cfg.get("robot", {}).get("tcp_name", "?"))
    grip_cfg = cfg.get("gripper", {})
    print("运行版本: 盒侧中点夹取；真实夹取先原位初始化/开爪，成功后机械臂才运动")
    print("夹爪参数: 有效指面 %.1f mm；凹面距爪尖 %.1f mm；开爪阈值 %s‰"
          % (float(grip_cfg.get("effective_length_m", 0.0)) * 1000.0,
             float(grip_cfg.get("groove_from_tip_m", 0.0)) * 1000.0,
             grip_cfg.get("open_min_pos", 900)))
    print("方向参数: 本地 %s 轴闭合；安装补偿 %.1f°；姿态容差 %.1f°；仅悬停核对=%s"
          % (str(grip_cfg.get("jaw_close_local_axis", "x")).upper(),
             float(grip_cfg.get("jaw_rz_offset_deg", 0.0)),
             float(grip_cfg.get("alignment_tolerance_deg", 2.0)),
             bool(grip_cfg.get("alignment_check_only", False))))
    print("配置文件: %s" % os.path.abspath(args.config))
    print("监听: %s" % PENDING)
    print("按 Ctrl+C 退出\n")

    # 首个目标到来时才连接机械臂（保持常驻低开销、避免长时间占连接）
    # ——已连接则复用（心跳保活）。
    try:
        while True:
            if not os.path.exists(PENDING):
                time.sleep(interval)
                continue
            try:
                os.replace(PENDING, WORKING)       # 原子接管
            except OSError:
                time.sleep(interval)               # 与写入方竞争，下轮再取
                continue
            t_pickup = time.time()
            with open(WORKING, "r", encoding="utf-8") as f:
                payload = json.load(f)
            process_picked_target(robot, payload, cfg,
                                  dry_run=args.dry_run,
                                  no_confirm=args.no_confirm,
                                  t_pickup=t_pickup)
            if args.once:
                return 0
    except KeyboardInterrupt:
        print("\n再见")
        try:
            robot.disconnect()
        except Exception:                           # noqa: BLE001
            pass
        return 0


if __name__ == "__main__":
    sys.exit(main())
