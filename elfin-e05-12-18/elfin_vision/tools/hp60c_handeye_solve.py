#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""HP60C 眼在手标定·求解器（板固定桌面，相机随 Elfin 法兰动）。

基于 elfin_vision/tools/calibrate_handeye.py 的求解器改造（原文件未改动，
角点检测/内参自标定/AX=XB 闭式解+高斯牛顿精化 直接 import 复用）。

与 eye-to-hand 的数学差异（仅一处组合方向翻转）::

    eye-to-hand: T_gripper_board(i) = inv(T_bg(i))·X·T_cb(i) 恒定, X=相机→基座
    eye-in-hand: T_base_board(i)    =  T_bg(i)·X·T_cb(i)   恒定, X=法兰→相机

    由 T_bg(i)·X·T_cb(i) = T_bg(j)·X·T_cb(j) 得
        [inv(T_bg(j))·T_bg(i)]·X = X·[T_cb(j)·inv(T_cb(i))]
    即 A = inv(T_bg(j))·T_bg(i)（eye-to-hand 里 A 是正序 T_bg(j)·inv(T_bg(i))）,
    B 与 eye-to-hand 相同。散布验收改为「板在基座系下恒定」。

X 的语义（重要）: T_gripper_cam, 其中 gripper = 控制器 read_pose 报告的
TCP/工具坐标系（config_elfin.json 的 tcp_name）。运行时使用::

    P_base = T_base_tcp(read_pose) @ T_tcp_cam(本文件输出) @ P_cam

三步用法（数据来自 hp60c_calib_live.py 采集的 calib_data/）::

    python3 hp60c_handeye_solve.py --board 9x6 --size 25.0          # 只算+报告
    python3 hp60c_handeye_solve.py --board 9x6 --size 25.0 --apply  # 写 eye_in_hand.json
    python3 hp60c_handeye_solve.py probe                             # 不确定板型时先试

验收口径（与 eye-to-hand 版一致）: 板原点散布 <3mm 优秀 / <5mm 可用。
内参优先级: --fx 等 CLI 覆盖 > 自标定(过重投影校验) > intrinsics.json
(HP60C 内参来自 ascamera camera_info 出厂值，通常可直接用)。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
VISION = os.path.dirname(HERE)
TOOLS = HERE
if TOOLS not in sys.path:
    sys.path.insert(0, TOOLS)

from calibrate_handeye import (          # noqa: E402  复用, 不修改源文件
    _imread_gray, _refine_gn, _solve_ax_xb, detect_corners, inv_T,
    pose_to_matrix, probe_patterns, self_calibrate,
)

DEFAULT_DATA = os.path.join(VISION, "calib_data", "hp60c_eih")
DEFAULT_OUT = os.path.join(VISION, "eye_in_hand.json")


# ---------------------------------------------------------------------------
# eye-in-hand 求解
# ---------------------------------------------------------------------------
def solve_eye_in_hand(T_bg_list, T_cb_list):
    """解 eye-in-hand AX=XB。返回 (X, scatter_mm, board_in_base_mean)。

    X = T_gripper_cam；恒定量 = T_base_board = T_bg(i)·X·T_cb(i)。
    """
    n = len(T_bg_list)
    A_list, B_list = [], []
    for i in range(n):
        for j in range(i + 1, n):
            # inv(T_bg(j))·T_bg(i)·X = X·T_cb(j)·inv(T_cb(i))
            A_list.append(inv_T(T_bg_list[j]) @ T_bg_list[i])
            B_list.append(T_cb_list[j] @ inv_T(T_cb_list[i]))
    X = _solve_ax_xb(A_list, B_list)
    X = _refine_gn(A_list, B_list, X)

    origins, rots = [], []
    for Tbg, Tcb in zip(T_bg_list, T_cb_list):
        Tb = Tbg @ X @ Tcb                     # 板在基座系
        origins.append(Tb[:3, 3])
        rots.append(Tb[:3, :3])
    origins = np.array(origins)
    scatter_mm = float(np.linalg.norm(origins.std(axis=0)) * 1000.0)

    # 姿态散布：各帧板姿态与均值姿态的夹角（度）
    R_mean = np.mean(rots, axis=0)
    U, _, Vt = np.linalg.svd(R_mean)
    R_mean = U @ Vt
    rot_spread_deg = 0.0
    if len(rots) >= 2:
        angs = []
        for R in rots:
            dR = R @ R_mean.T
            angs.append(math.degrees(math.acos(
                max(-1.0, min(1.0, (np.trace(dR) - 1.0) / 2.0)))))
        rot_spread_deg = float(max(angs))
    return X, scatter_mm, rot_spread_deg, origins.mean(axis=0)


def load_and_solve(data_dir, board, size_mm, verbose=True, k_overrides=None):
    """读采集数据 → 定内参 → 逐约定求解 → 返回 [(约定, X, scatter, ...)] 升序。

    结构对照 calibrate_handeye.solve_from_data（板型防呆/内参优先级/兜底
    逻辑一致），仅求解组合翻转为 eye-in-hand。
    """
    with open(os.path.join(data_dir, "poses.json"), "r", encoding="utf-8") as f:
        records = json.load(f)
    rec_board = records[0].get("board") if records else None
    if rec_board and tuple(int(v) for v in rec_board) != tuple(board):
        raise RuntimeError(
            "板型参数与采集不一致：采集 %sx%s，solve %sx%s——必须相同。"
            "不确定真实板型先跑 probe 子命令，然后重新采集"
            % (rec_board[0], rec_board[1], board[0], board[1]))
    with open(os.path.join(data_dir, "intrinsics.json"), "r",
              encoding="utf-8") as f:
        intr = json.load(f)
    K0 = np.array([[intr["fx"], 0, intr["cx"]],
                   [0, intr["fy"], intr["cy"]],
                   [0, 0, 1]], dtype=np.float64)
    dist0 = np.array(intr.get("distortion", [0, 0, 0, 0, 0]), dtype=np.float64)

    nx, ny = board
    objp = np.zeros((nx * ny, 3), np.float32)
    objp[:, :2] = np.mgrid[0:nx, 0:ny].T.reshape(-1, 2) * (size_mm / 1000.0)

    # 第一遍：找角点
    corners_all, used, size = [], [], None
    for rec in records:
        path = rec["image"]
        if not os.path.exists(path):
            alt = os.path.join(data_dir, os.path.basename(path))
            if os.path.exists(alt):
                path = alt
        img = _imread_gray(path)
        if img is None:
            print("  ⚠️ 读不到图像，跳过 %s" % os.path.basename(rec["image"]))
            continue
        ok, corners = detect_corners(img, (nx, ny))
        if not ok:
            print("  ⚠️ 角点检测失败，跳过 %s" % os.path.basename(rec["image"]))
            continue
        corners_all.append(corners)
        used.append(rec["pose"])
        size = (img.shape[1], img.shape[0])
    if len(used) < 6:
        raise RuntimeError("可用样本仅 %d 组（需 ≥6，建议 10+）——请补采" % len(used))

    # 内参：CLI 覆盖 > 自标定（过校验）> intrinsics.json
    if k_overrides and k_overrides.get("fx") is not None:
        vals = {"fx": float(K0[0][0]), "fy": float(K0[1][1]),
                "cx": float(K0[0][2]), "cy": float(K0[1][2])}
        for k in ("fx", "fy", "cx", "cy"):
            if k_overrides.get(k) is not None:
                vals[k] = float(k_overrides[k])
        if k_overrides.get("fy") is None:
            vals["fy"] = vals["fx"]
        K = np.array([[vals["fx"], 0, vals["cx"]],
                      [0, vals["fy"], vals["cy"]], [0, 0, 1]])
        dist = dist0
        k_src = "CLI 覆盖"
    else:
        K_sc, dist_sc, _rms = self_calibrate(objp, corners_all, size,
                                             K0, dist0, verbose)
        if K_sc is not None:
            K, dist, k_src = K_sc, dist_sc, "自标定（已过重投影校验）"
        else:
            K, dist, k_src = K0, dist0, "intrinsics.json（自标定不可用回退）"
    if verbose:
        print("  内参来源：%s → fx=%.1f fy=%.1f cx=%.1f cy=%.1f"
              % (k_src, K[0][0], K[1][1], K[0][2], K[1][2]))

    # 第二遍：逐帧 PnP → T_cam_board
    T_cb, poses_used = [], []
    for corners, pose in zip(corners_all, used):
        ok, rvec, tvec = cv2.solvePnP(objp, corners, K, dist)
        if not ok:
            continue
        T = np.eye(4)
        T[:3, :3] = cv2.Rodrigues(rvec)[0]
        T[:3, 3] = tvec.flatten()
        T_cb.append(T)
        poses_used.append(pose)

    results = []
    for conv in ("ZYX", "XYZ"):
        T_bg = [pose_to_matrix(p, conv) for p in poses_used]
        X, scatter, rot_deg, board_in_base = solve_eye_in_hand(T_bg, T_cb)
        results.append({"convention": conv, "X": X,
                        "scatter_mm": scatter, "rot_spread_deg": rot_deg,
                        "board_in_base": board_in_base, "n": len(poses_used)})
        if verbose:
            print("  约定 %-3s → 板在基座系散布 %6.2f mm (姿态离散 %.2f°)"
                  % (conv, scatter, rot_deg))
    results.sort(key=lambda r: r["scatter_mm"])
    return results


def write_eye_in_hand(path, best, parent_tcp_mm_deg=None):
    """写入法兰父系外参。parent 默认全 0，与示教器法兰 TCP 一致。"""
    if parent_tcp_mm_deg is None:
        parent_tcp_mm_deg = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    X = best["X"]
    out = {
        "_说明": ("Elfin E05 法兰TCP→HP60C 眼在手外参 (T_tcp_cam)。"
                  "由 hp60c_handeye_app 采集，父系为法兰零偏置 TCP。"
                  "运行时: P_base = T_base_法兰 @ T_parent_tcp @ T_tcp_cam @ P_cam。"
                  "parent_tcp 全 0 时 hp60c_grasp_app.HISTORICAL_TCP 须为 [0,0,0,0,0,0]。"),
        "convention": best["convention"],
        "scatter_mm": round(float(best["scatter_mm"]), 3),
        "parent_tcp_mm_deg": [float(v) for v in parent_tcp_mm_deg],
        "rotation": X[:3, :3].tolist(),
        "translation": X[:3, 3].tolist(),
    }
    directory = os.path.dirname(os.path.abspath(path))
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    return out


def set_historical_tcp(app_path, values):
    """把抓取页 HISTORICAL_TCP 改成与手眼父系一致。"""
    with open(app_path, "r", encoding="utf-8") as f:
        text = f.read()
    parts = []
    for v in values:
        fv = float(v)
        parts.append(str(int(fv)) if fv == int(fv) else repr(fv))
    repl = "HISTORICAL_TCP=[%s]" % ",".join(parts)
    import re
    new, n = re.subn(r"HISTORICAL_TCP=\[[^\]]+\]", repl, text, count=1)
    if n != 1:
        raise ValueError("未在 %s 中找到唯一的 HISTORICAL_TCP" % app_path)
    with open(app_path, "w", encoding="utf-8") as f:
        f.write(new)
    return repl


# ---------------------------------------------------------------------------
# 子命令
# ---------------------------------------------------------------------------
def cmd_solve(args):
    board = tuple(int(v) for v in args.board.lower().split("x"))
    k_overrides = {"fx": args.fx, "fy": args.fy, "cx": args.cx, "cy": args.cy}
    print("📂 数据目录：%s" % args.data)
    results = load_and_solve(args.data, board, args.size,
                             verbose=True, k_overrides=k_overrides)
    best = results[0]
    X = best["X"]

    print()
    print("=" * 58)
    print("=== eye-in-hand 求解结果（约定 %s, %d 组样本）==="
          % (best["convention"], best["n"]))
    print("=" * 58)
    t_mm = X[:3, 3] * 1000.0
    print("X = T_tcp_cam（TCP→HP60C 相机）:")
    print("  平移: [%.2f, %.2f, %.2f] mm" % tuple(t_mm))
    print("  旋转矩阵:")
    for row in X[:3, :3]:
        print("    [%s]" % ", ".join("%9.6f" % v for v in row))
    print("  板在基座系均值位置: [%.1f, %.1f, %.1f] mm"
          % tuple(best["board_in_base"] * 1000.0))
    print("  板原点散布: %.2f mm%s" % (
        best["scatter_mm"],
        "   ✅ 优秀" if best["scatter_mm"] < 3 else (
            "   ✅ 可用" if best["scatter_mm"] < 5 else "   ❌ 不合格")))

    if best["scatter_mm"] >= 5:
        print()
        print("❌ 散布不合格，--apply 被拒绝。排查建议：")
        print("   1. 采样时机械臂没停稳/棋盘被碰动过 → 重新采集")
        print("   2. 内参可疑 → 用 --fx 手动覆盖试试（自标定旁路）")
        print("   3. 样本姿态差异不足（扫掠太保守）→ 换差异更大的种子再扫")
        return 2

    if not args.apply:
        print()
        print("🔍 Dry-run（未写入）。散布合格，加 --apply 写入 %s" % args.out)
        return 0

    write_eye_in_hand(args.out, best)
    app_py = os.path.join(VISION, "hp60c_grasp_app.py")
    if os.path.isfile(app_py):
        set_historical_tcp(app_py, [0, 0, 0, 0, 0, 0])
    print()
    print("✅ 已写入 %s" % args.out)
    print("   HISTORICAL_TCP 已改为法兰全 0。抓取页须重启。")
    print("   验证建议：示教器手动走一个位姿，用该位姿 read_pose + 本外参"
          "换算棋盘角点，与实际摆放位置比对。")
    return 0


def cmd_probe(args):
    found, total = probe_patterns(args.data)
    print("候选板型检出数（真实板型 = 能全检出的最大规格）：")
    for (nx, ny), cnt in sorted(found.items(), key=lambda kv: -kv[1]):
        print("  %sx%s: %d/%d" % (nx, ny, cnt, total))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="HP60C 眼在手标定求解器（Elfin E05 + ascamera，"
                    "数据来自 hp60c_calib_live.py）")
    sub = parser.add_subparsers(dest="cmd")

    p_solve = sub.add_parser("solve", help="求解并验收（--apply 写入）")
    p_solve.add_argument("--data", default=DEFAULT_DATA, help="采集数据目录")
    p_solve.add_argument("--board", default="9x6", help="棋盘内角点 横x竖 [9x6]")
    p_solve.add_argument("--size", type=float, required=True,
                         help="方格边长 mm（必填）")
    p_solve.add_argument("--fx", type=float, default=None,
                         help="手动覆盖内参 fx（fy 不给则=fx）")
    p_solve.add_argument("--fy", type=float, default=None)
    p_solve.add_argument("--cx", type=float, default=None)
    p_solve.add_argument("--cy", type=float, default=None)
    p_solve.add_argument("--out", default=DEFAULT_OUT,
                         help="输出 eye_in_hand.json 路径")
    p_solve.add_argument("--apply", action="store_true", help="散布合格才写入")
    p_solve.set_defaults(func=cmd_solve)

    p_probe = sub.add_parser("probe", help="试探棋盘规格（不确定板型时）")
    p_probe.add_argument("--data", default=DEFAULT_DATA)
    p_probe.set_defaults(func=cmd_probe)

    args = parser.parse_args(argv)
    if not getattr(args, "cmd", None):
        parser.print_help()
        return 1
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
