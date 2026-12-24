#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""标定实时取景调姿器：相机画面 + 键盘调姿合在一个窗口（找种子位姿用）。

背景：tools/calibrate_handeye.py 的 collect 是纯终端盲调，看不到相机
画面，找"棋盘格清晰完整可见"的种子位姿全靠试。本工具在**一个 OpenCV
窗口**里同时给：相机实时画面（棋盘格检出画绿角点）+ 键盘点动调姿，
并支持直接采样 / 一键扫掠，输出与 collect 完全同格式（frame_XX.png +
poses.json + intrinsics.json），之后直接::

    python3 tools/calibrate_handeye.py solve [--apply]

用法::

    python3 tools/calib_live.py [--board 9x6] [--speed 15]

窗口按键（先把键盘焦点点在相机窗口上）：
  w / s        选中轴 +步长 / -步长（可按住连发，运动中忽略）
  a / d        轴切换（J1↔J6 循环）；或直接按 1~6 跳轴
  z / x        步长 1/2/5/10° 缩小 / 放大（单次点动恒 ≤10°）
  空格         采样（全分辨率复检棋盘格，成功写入 calib_data/）
  g            自动扫掠 13 个邻域姿态——**5 秒内连按两次**确认，
               运动中画面保持刷新，Esc 软停并中止扫掠
  p            终端打印当前关节角与位姿
  h            终端再打一遍按键说明
  q / Esc      退出（运动中会先软停）

安全与约束：
  * 单次点动 ≤10°、扫掠单关节增量 ≤20°，点动速度默认取 config 的
    app.jog_speed_joint（15°/s，--speed 可调），override 按 motion 配置压限。
  * 相机与控制器 10003 均为单客户端——本工具运行时勿同时开 GUI /
    collect / point_controller。
  * 需要桌面显示（cv2.imshow）；纯 SSH 无显示时用 collect 终端版。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

from calibrate_handeye import (             # 同目录共用
    _frame_to_bgr, detect_corners, read_intrinsics, start_camera,
)

HERE = os.path.dirname(os.path.abspath(__file__))
VISION = os.path.dirname(HERE)

DEFAULT_DATA = os.path.join(VISION, "calib_data")
DEFAULT_CONFIG = os.path.join(VISION, "config_elfin.json")

WIN = "calib_live"
STEPS_DEG = (1.0, 2.0, 5.0, 10.0)
MAX_JOG_DEG = 10.0        # 单次点动上限（比 collect 终端版的 30° 更保守）
OVERLAY_WIDTH = 1280      # 叠加检测宽度：与采样同档（绿角点=采样可信度）

# 与 collect 的 auto_sweep 保持一致的 13 个邻域姿态
SWEEP_DELTAS = [
    [0, 0, 0, 0, 0, 0],                          # 种子本身
    [0, 0, 0, 20, 0, 0], [0, 0, 0, -20, 0, 0],   # 腕转 ±
    [0, 0, 0, 0, 15, 0], [0, 0, 0, 0, -15, 0],   # 腕摆 ±
    [0, 0, 0, 0, 0, 20], [0, 0, 0, 0, 0, -20],   # 法兰转 ±
    [10, 0, -8, 10, 0, 0], [-10, 0, 8, -10, 0, 0],   # 位置+姿态混合
    [0, 10, 0, 0, 10, 0], [0, -10, 0, 0, -10, 0],
    [12, 6, -10, 15, 10, -15], [-12, -6, 10, -15, -10, 15],  # 大差异组
]

KEY_HELP = """窗口按键（焦点在相机窗口上）：
  w / s     选中轴 +步长 / -步长（可按住连发）
  a / d     轴切换；或 1~6 直接跳轴
  z / x     步长 1/2/5/10° 缩小 / 放大
  空格       采样（棋盘格可见才成功）
  g         自动扫掠 13 姿态（5 秒内连按两次确认；Esc 中止）
  p         终端打印关节角/位姿
  h         本帮助    q / Esc  退出（运动中先软停）"""


class QuitRequested(Exception):
    """用户关掉了显示窗口。"""


# ---------------------------------------------------------------------------
# 纯逻辑（可离线单测）
# ---------------------------------------------------------------------------
def handle_key(state, key):
    """把 waitKey 键值翻译成动作。

    state: {"axis": 0..5, "step_idx": 0..len(STEPS_DEG)-1}（只读，不修改）。
    返回 (action, value)：action ∈ jog/axis/step/sample/sweep/print/help/
    quit/None；jog 的 value 为带符号角度，axis/step 的 value 为新下标。
    """
    ch = key & 0xFF
    if key == 27 or ch in (ord("q"), ord("Q")):
        return "quit", None
    if ch in (ord("w"), ord("W")):
        return "jog", STEPS_DEG[state["step_idx"]]
    if ch in (ord("s"), ord("S")):
        return "jog", -STEPS_DEG[state["step_idx"]]
    if ch in (ord("d"), ord("D")):
        return "axis", (state["axis"] + 1) % 6
    if ch in (ord("a"), ord("A")):
        return "axis", (state["axis"] + 5) % 6
    if ch in (ord("z"), ord("Z")):
        return "step", max(0, state["step_idx"] - 1)
    if ch in (ord("x"), ord("X")):
        return "step", min(len(STEPS_DEG) - 1, state["step_idx"] + 1)
    if ch == ord(" "):
        return "sample", None
    if ch in (ord("g"), ord("G")):
        return "sweep", None
    if ch in (ord("p"), ord("P")):
        return "print", None
    if ch in (ord("h"), ord("H")):
        return "help", None
    if ord("1") <= ch <= ord("6"):
        return "axis", ch - ord("1")
    return None, None


def jog_target(joints, axis, delta):
    """点动目标关节角；轴号/单次步长越界抛 ValueError。"""
    if not 0 <= axis < 6:
        raise ValueError("axis must be 0..5, got %r" % (axis,))
    if abs(delta) > MAX_JOG_DEG + 1e-9:
        raise ValueError("单次点动 %.1f° 超上限 %.1f°" % (delta, MAX_JOG_DEG))
    out = list(joints)
    out[axis] += delta
    return out


def load_records(out_dir):
    """读已有 poses.json（与 collect 同格式，可续采）。"""
    path = os.path.join(out_dir, "poses.json")
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return []


def append_record(out_dir, records, bgr, pose, board=None):
    """存一帧 + 位姿并即时落盘（断电不丢已采样本）。返回序号。

    board 写进记录供 solve 防呆（collect/solve 板型不一致直接拒绝）。
    """
    os.makedirs(out_dir, exist_ok=True)
    idx = len(records) + 1
    img_path = os.path.join(out_dir, "frame_%02d.png" % idx)
    cv2.imwrite(img_path, bgr)
    rec = {"image": img_path, "pose": [float(v) for v in pose]}
    if board is not None:
        rec["board"] = [int(board[0]), int(board[1])]
    records.append(rec)
    with open(os.path.join(out_dir, "poses.json"), "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    return idx


# ---------------------------------------------------------------------------
# 画面
# ---------------------------------------------------------------------------
def draw_board_overlay(bgr, board):
    """棋盘叠加检测并画角点，宽度封顶 OVERLAY_WIDTH（默认与采样同档）。

    绿角点 = 采样大概率会成功——两处用同一档分辨率，避免"看得到绿
    角点但采样说不可见"的错位。修改并返回 (bgr, ok)。
    """
    h, w = bgr.shape[:2]
    scale = min(1.0, float(OVERLAY_WIDTH) / w)
    if scale < 1.0:
        small = cv2.resize(bgr, (int(round(w * scale)), int(round(h * scale))))
    else:
        small = bgr
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    ok, corners = cv2.findChessboardCorners(
        gray, board,
        cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
    if ok:
        corners = corners.astype(np.float32) / scale
        cv2.drawChessboardCorners(bgr, board, corners, True)
    return bgr, ok


def _put(img, text, org, color, scale=0.45, thick=1):
    """带黑描边的英文 HUD 文本（cv2.putText 不支持中文）。"""
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale,
                (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale,
                color, thick, cv2.LINE_AA)


def draw_hud(bgr, joints, state, board_ok, samples, jog_speed, msg, moving):
    h, w = bgr.shape[:2]
    _put(bgr, "AXIS J%d   STEP %.0fdeg   SPEED %.0fdeg/s%s"
         % (state["axis"] + 1, STEPS_DEG[state["step_idx"]], jog_speed,
            "   >> MOVING (Esc=STOP)" if moving else ""),
         (10, 22), (255, 255, 255))
    x = 10
    for i, v in enumerate(joints):
        color = (0, 255, 0) if i == state["axis"] else (255, 255, 255)
        _put(bgr, "J%d %6.1f" % (i + 1, v), (x, 48), color,
             thick=2 if i == state["axis"] else 1)
        x += 100
    _put(bgr, "BOARD: %s   SAMPLES: %d"
         % ("OK" if board_ok else "NOT FOUND", samples),
         (10, 74), (0, 255, 0) if board_ok else (0, 165, 255))
    if msg:
        _put(bgr, msg, (10, 100), (0, 0, 255))
    _put(bgr, "[w/s jog] [a/d axis] [z/x step] [SPC sample] "
              "[g x2 sweep] [p print] [h help] [q quit]",
         (10, h - 10), (200, 200, 200), scale=0.4)


# ---------------------------------------------------------------------------
# 相机（start_camera/read_intrinsics/_frame_to_bgr 均与 collect 共用，
# 定义在 calibrate_handeye.py）
# ---------------------------------------------------------------------------
def grab_and_detect(pipe, board, miss_path=None):
    """取最新彩色帧并做全分辨率棋盘检测。

    返回 (bgr, ok, corners, reason)。检测失败且拿到了图像时，若给出
    miss_path 则把当时画面存下（miss_XX.png）——板太小/太斜/反光/
    板型参数不符，看一眼取证图即可定位，不用盲猜。
    """
    frame_bgr = None
    decode_fail = 0
    for _ in range(8):                        # 丢几帧热身取最新
        frames = pipe.wait_for_frames(500)
        if frames is None:
            continue
        cf = frames.get_color_frame()
        if cf is None:
            continue
        bgr = _frame_to_bgr(cf)
        if bgr is not None:
            frame_bgr = bgr
        else:
            decode_fail += 1
    if frame_bgr is None:
        return None, False, None, "没取到彩色帧（解码失败 %d/8）" % decode_fail
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    ok, corners = detect_corners(gray, board)
    if not ok:
        if miss_path:
            try:
                cv2.imwrite(miss_path, frame_bgr)
            except cv2.error:
                pass
        return frame_bgr, False, None, (
            "检测失败，已存取证图 %s" % miss_path if miss_path else "检测失败")
    return frame_bgr, True, corners, ""


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def main(argv=None):
    parser = argparse.ArgumentParser(
        description="标定实时取景调姿器（相机画面+键盘调姿+采样，"
                    "输出与 calibrate_handeye collect 同格式）")
    parser.add_argument("--board", default="9x6", help="棋盘内角点 横x竖 [9x6]")
    parser.add_argument("--width", type=int, default=1280,
                        help="彩色流目标宽度 [1280]；丢检严重可退回 640")
    parser.add_argument("--out", default=DEFAULT_DATA, help="采样数据目录")
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--speed", type=float, default=None,
                        help="点动速度 °/s（默认 config app.jog_speed_joint=15）")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    try:
        board = tuple(int(v) for v in args.board.lower().split("x"))
    except ValueError:
        board = ()
    if len(board) != 2 or min(board) < 2:
        print("❌ --board 格式应为 9x6（横x竖内角点）")
        return 1

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    home = os.environ.get("ELFIN_HOME", cfg.get("elfin_home", "../elfin_jetson"))
    if not os.path.isabs(home):
        home = os.path.normpath(os.path.join(VISION, home))
    if home not in sys.path:
        sys.path.insert(0, home)
    from elfin import ElfinRobot
    from elfin.errors import ElfinError, ElfinTimeout

    print("⚠️  即将上电/使能并用键盘点动机械臂。请确认：① 工作区无人无障碍；"
          "② 现场急停（独立实体按钮）可及；③ 相机与 10003 均单客户端，"
          "勿同时开 GUI / collect / point_controller。")
    if sys.stdin.isatty():
        try:
            if input("输入 yes 继续：").strip().lower() not in ("y", "yes"):
                print("已退出")
                return 1
        except EOFError:
            pass

    robot = ElfinRobot(cfg)
    app_cfg = cfg.get("app", {})
    robot.connect(power_on=app_cfg.get("power_on", True),
                  enable=app_cfg.get("enable", True))
    override = int(cfg.get("motion", {}).get("override_percent", 20))
    robot.set_override(override)
    jog_speed = float(args.speed if args.speed is not None
                      else app_cfg.get("jog_speed_joint", 15.0))
    print("✅ 机器人已连接（override %d%%，点动 %.0f°/s，当前关节 %s）"
          % (override, jog_speed, ["%.1f" % v for v in robot.read_joints()]))

    try:
        pipe, profile = start_camera(target_width=args.width)
    except Exception as exc:                 # noqa: BLE001  OBError 等一并兜住
        print("❌ 相机启动失败：%s" % exc)
        robot.disconnect()
        return 1
    print("✅ 相机已启动（%dx%d@%d）" % (profile.get_width(),
                                       profile.get_height(), profile.get_fps()))

    intr = read_intrinsics(pipe, profile)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "intrinsics.json"), "w", encoding="utf-8") as f:
        json.dump(intr, f, indent=2)
    records = load_records(args.out)
    if records:
        print("📂 续采：已有 %d 组样本（frame_%02d.png 起）"
              % (len(records), len(records) + 1))

    # --- 窗口循环的共享状态 ---
    state = {"axis": 0, "step_idx": 2}
    S = {"joints": robot.read_joints(), "board_ok": False, "bgr": None,
         "msg": "", "msg_exp": 0.0, "armed_exp": 0.0, "in_motion": False,
         "miss_no": 0}

    def flash(text, secs=3.0):
        S["msg"] = text
        S["msg_exp"] = time.monotonic() + secs

    def display_once(status_override=None):
        """抓一帧 → 棋盘叠加 → HUD → imshow。返回 waitKey 键值。"""
        frames = pipe.wait_for_frames(200)
        if frames is not None:
            cf = frames.get_color_frame()
            if cf is not None:
                bgr = _frame_to_bgr(cf)
                if bgr is not None:
                    S["bgr"] = bgr
        if S["bgr"] is None:
            S["bgr"] = np.zeros((480, 640, 3), np.uint8)
        bgr, S["board_ok"] = draw_board_overlay(S["bgr"], board)
        moving = status_override is not None
        msg = status_override if moving else (
            S["msg"] if time.monotonic() < S["msg_exp"] else None)
        draw_hud(bgr, S["joints"], state, S["board_ok"], len(records),
                 jog_speed, msg, moving)
        cv2.imshow(WIN, bgr)
        try:
            if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                raise QuitRequested()
        except cv2.error:
            raise QuitRequested()
        return cv2.waitKey(1)

    def finish_motion():
        """等运动完成，期间画面保持刷新；Esc 软停。返回 False=被中止。"""
        S["in_motion"] = True
        aborted = False
        try:
            while True:
                key = display_once("MOVING ... Esc=soft stop")
                if key == 27 and not aborted:
                    robot.stop()
                    aborted = True
                    flash("SOFT STOPPED")
                try:
                    robot.wait_motion_done(timeout=0.15)
                    return not aborted
                except ElfinTimeout:
                    continue
        finally:
            S["in_motion"] = False
            try:
                S["joints"] = robot.read_joints()
            except ElfinError:
                pass

    def do_jog(delta):
        try:
            target = jog_target(robot.read_joints(), state["axis"], delta)
            robot.move_joint(target, speed=jog_speed, wait=False)
        except ElfinError as exc:
            flash("JOG REJECTED - see terminal")
            print("  ⚠️ 点动被拒：%s" % exc)
            return
        finish_motion()

    def do_sample(auto=False):
        miss_path = os.path.join(args.out, "miss_%02d.png" % (S["miss_no"] + 1))
        frame_bgr, ok, _corners, reason = grab_and_detect(pipe, board, miss_path)
        if not ok:
            if frame_bgr is not None:         # 检测失败已存取证图
                S["miss_no"] += 1
            flash("SAMPLE FAIL: %s"
                  % ("no frame" if frame_bgr is None else "board not found"))
            print("  ⚠️ 采样失败：%s" % reason)
            return None
        try:
            pose = list(robot.read_pose())
        except ElfinError as exc:
            flash("READ POSE FAIL")
            print("  ⚠️ 读位姿失败：%s" % exc)
            return None
        idx = append_record(args.out, records, frame_bgr, pose, board)
        flash("SAMPLE #%d saved" % idx, 5.0)
        print("  ✅ 采样 #%d：位姿 %s" % (idx, ["%.1f" % v for v in pose]))
        return idx

    def settle(seconds):
        """停稳等待（画面继续刷新）。Esc 返回 False。"""
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            if display_once("SETTLING ...") == 27:
                return False
        return True

    def do_sweep():
        seed = robot.read_joints()
        print("  种子关节角: %s（扫完自动回种子位）" % ["%.1f" % v for v in seed])
        ok_count = 0
        aborted = False
        for k, d in enumerate(SWEEP_DELTAS):
            target = [s + dv for s, dv in zip(seed, d)]
            label = "种子" if k == 0 else ("+".join("%d" % v for v in d if v) or "种子")
            print("  [%d/%d] %s → %s" % (k + 1, len(SWEEP_DELTAS), label,
                                         ["%.1f" % v for v in target]))
            try:
                robot.move_joint(target, speed=jog_speed, wait=False)
            except ElfinError as exc:
                print("    ⚠️ 运动被拒，跳过：%s" % exc)
                continue
            try:
                if not finish_motion() or not settle(0.6):
                    aborted = True
                    break
            except QuitRequested:
                aborted = True
                break
            if do_sample(auto=True) is not None:
                ok_count += 1
            else:
                print("    ⏭ 棋盘不可见，跳过")
        if not aborted:
            try:
                robot.move_joint(seed, speed=jog_speed, wait=False)
                finish_motion()
                print("  已回到种子位姿")
            except (ElfinError, QuitRequested) as exc:
                print("  ⚠️ 回种子失败：%s" % exc)
        else:
            print("  ✋ 扫掠被中止，停在当前位（未自动回种子）")
        print("  扫掠结束：本次新增 %d / %d，总计 %d 组"
              % (ok_count, len(SWEEP_DELTAS), len(records)))

    print("\n" + KEY_HELP + "\n")
    cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
    frame_no = 0
    try:
        while True:
            key = display_once()
            frame_no += 1
            if frame_no % 30 == 0:               # 空闲时低频刷新关节角
                try:
                    S["joints"] = robot.read_joints()
                except ElfinError:
                    pass
            if key == -1:
                continue
            action, value = handle_key(state, key)
            if action is None:
                continue
            if action == "quit":
                break
            if action == "jog":
                do_jog(value)
            elif action == "axis":
                state["axis"] = int(value)
            elif action == "step":
                state["step_idx"] = int(value)
                flash("STEP %.0fdeg" % STEPS_DEG[state["step_idx"]])
            elif action == "sample":
                do_sample()
            elif action == "print":
                try:
                    print("  关节角 %s" % ["%.1f" % v for v in robot.read_joints()])
                    print("  位姿   %s" % ["%.1f" % v for v in robot.read_pose()])
                except ElfinError as exc:
                    print("  ⚠️ 读取失败：%s" % exc)
            elif action == "help":
                print(KEY_HELP)
            elif action == "sweep":
                now = time.monotonic()
                if now < S["armed_exp"]:
                    S["armed_exp"] = 0.0
                    print("  🚀 开始自动扫掠（手放急停；Esc=软停并中止）")
                    do_sweep()
                else:
                    S["armed_exp"] = now + 5.0
                    flash("press g AGAIN within 5s to SWEEP", 5.0)
                    print("  再按一次 g（5 秒内）确认开始扫掠")
    except QuitRequested:
        print("\n显示窗口已关闭")
    finally:
        if S["in_motion"]:
            try:
                robot.stop()
            except ElfinError:
                pass
        try:
            pipe.stop()
        except Exception:                        # noqa: BLE001
            pass
        robot.disconnect()
        cv2.destroyAllWindows()

    print("\n共采集 %d 组 → %s" % (len(records), args.out))
    if S["miss_no"]:
        print("（%d 张检测失败取证图 miss_*.png 在同目录——板太小/太斜/反光/"
              "板型参数不符，看图即知）" % S["miss_no"])
    if len(records) >= 8:
        print("下一步：python3 tools/calibrate_handeye.py solve"
              " --board %s --size <方格边长mm>（合格后加 --apply）" % args.board)
    else:
        print("样本不足 8 组——继续用 空格/g 补采，或换个种子朝向再扫一次")
    return 0


if __name__ == "__main__":
    sys.exit(main())
