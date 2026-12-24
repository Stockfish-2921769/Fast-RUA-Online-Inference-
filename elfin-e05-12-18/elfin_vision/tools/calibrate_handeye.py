#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""手眼标定工具（eye-to-hand：Gemini 335 固定，棋盘格贴在机械臂法兰侧）。

三步用法::

    # 1) 采集：棋盘格固定到法兰/末端工具上，示教器摆 10~15 个姿态差异
    #    明显的位姿，每个位姿回车一次（自动检测棋盘格 + 记录机器人位姿）
    python3 tools/calibrate_handeye.py collect --board 9x6 --size 24.0

    # 2) 求解（只算不写）：自动尝试多种 RPY 约定，按"板在法兰系下恒定"
    #    的散布选最优，并给出精度报告
    python3 tools/calibrate_handeye.py solve

    # 3) 散布合格（平移 std < 3mm 优秀 / <5mm 可用）后写入
    python3 tools/calibrate_handeye.py solve --apply

原理：固定相机 + 板在动（随臂）= eye-to-hand。用 cv2.calibrateHandEye
解 AX=XB（喂"基座→法兰"的逆位姿，返回的即 相机→基座 变换 X）。
板与法兰刚性连接 ⇒ 对每帧 i：T_gripper_board(i) = inv(T_base_gripper(i))
· X · T_cam_board(i) 应恒定；其平移散布就是标定质量的直接度量，也是
判别 Elfin RPY 约定（ZYX/XYZ…）的依据——约定错了散布会爆炸。

棋盘格：打印内角点数 --board（横向x竖向，如 9x6），方格边长 --size（mm），
A4 贴硬板（亚克力/纸箱板）后固定到法兰侧面，别遮挡法兰孔。
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
VISION = os.path.dirname(HERE)
ROOT = os.path.dirname(VISION)

DEFAULT_DATA = os.path.join(VISION, "calib_data")
DEFAULT_CONFIG = os.path.join(VISION, "config_elfin.json")
CALIB_OUT = os.path.join(VISION, "eye_to_hand.json")

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# 机器人位姿：RPY(°) → 旋转矩阵，多约定候选
# ---------------------------------------------------------------------------
def rot_axis(deg, axis):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    if axis == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def rpy_to_matrix(rx, ry, rz, convention):
    """convention: 'ZYX' = Rz·Ry·Rx（外参 xyz / RPY 常见），'XYZ' = Rx·Ry·Rz。"""
    Rx, Ry, Rz = rot_axis(rx, "x"), rot_axis(ry, "y"), rot_axis(rz, "z")
    return Rz @ Ry @ Rx if convention == "ZYX" else Rx @ Ry @ Rz


def pose_to_matrix(pose_mm_deg, convention):
    """Elfin read_pose [X,Y,Z,RX,RY,RZ]（mm/°）→ 4x4（米）。"""
    x, y, z, rx, ry, rz = [float(v) for v in pose_mm_deg]
    T = np.eye(4)
    T[:3, :3] = rpy_to_matrix(rx, ry, rz, convention)
    T[:3, 3] = [x / 1000.0, y / 1000.0, z / 1000.0]
    return T


def inv_T(T):
    R, t = T[:3, :3], T[:3, 3]
    Ti = np.eye(4)
    Ti[:3, :3] = R.T
    Ti[:3, 3] = -R.T @ t
    return Ti


# ---------------------------------------------------------------------------
# 求解（纯 numpy 实现，Tsai 式轴角法：AX=XB）+ 散布验收
# ---------------------------------------------------------------------------
def _rotvec(R):
    """旋转矩阵 → 轴×tan(θ/2)（modified Rodrigues）与旋转角 θ。"""
    theta = math.acos(max(-1.0, min(1.0, (np.trace(R) - 1.0) / 2.0)))
    if theta < 1e-9:
        return np.zeros(3), 0.0
    axis = np.array([R[2][1] - R[1][2], R[0][2] - R[2][0], R[1][0] - R[0][1]])
    axis = axis / (2.0 * math.sin(theta))
    return axis, theta


def _solve_ax_xb(A_list, B_list):
    """解 A·X = X·B（旋转用轴对应 Procrustes，平移最小二乘）。返回 4x4 X。"""
    M = np.zeros((3, 3))
    rows, rhs = [], []
    for A, B in zip(A_list, B_list):
        a_axis, a_theta = _rotvec(A[:3, :3])
        b_axis, b_theta = _rotvec(B[:3, :3])
        # AX=XB ⇒ RA=RX·RB·RXᵀ：同角、RX 把 B 的轴映到 A 的轴
        if min(a_theta, b_theta) < 1e-7:      # 平移主导的样本对旋转无贡献
            continue
        M += np.outer(a_axis, b_axis)         # RX = argmin Σ‖RX·b − a‖²
    U, _, Vt = np.linalg.svd(M)
    Rx = U @ Vt
    if np.linalg.det(Rx) < 0:            # 保证旋转（排除反射）
        U[:, -1] *= -1
        Rx = U @ Vt
    for A, B in zip(A_list, B_list):
        rows.append(A[:3, :3] - np.eye(3))
        rhs.append(Rx @ B[:3, 3] - A[:3, 3])
    tx, *_ = np.linalg.lstsq(np.vstack(rows), np.hstack(rhs), rcond=None)
    X = np.eye(4)
    X[:3, :3] = Rx
    X[:3, 3] = tx
    return X


def _skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def _rodrigues(w):
    ang = float(np.linalg.norm(w))
    if ang < 1e-12:
        return np.eye(3) + _skew(w)
    k = _skew(w / ang)
    return np.eye(3) + math.sin(ang) * k + (1 - math.cos(ang)) * (k @ k)


def _exp_se3(delta):
    """6 维扰动(ω,v) → 4x4（左乘扰动用，平移取一阶近似）。"""
    w, v = delta[:3], delta[3:]
    T = np.eye(4)
    T[:3, :3] = _rodrigues(w)
    T[:3, 3] = v + 0.5 * _skew(w) @ v
    return T


def _pose_residual(A, B, X):
    """AX 与 XB 的位姿差 6 维残差（平移在前）。"""
    T = inv_T(A @ X) @ (X @ B)
    R = T[:3, :3]
    rv, _ = _rotvec(R)
    th = math.acos(max(-1.0, min(1.0, (np.trace(R) - 1.0) / 2.0)))
    return np.hstack([T[:3, 3], rv * th])


def _refine_gn(A_list, B_list, X, iters=30, step=1e-6):
    """Gauss-Newton 精炼：min Σ‖inv(AX)(XB)‖，抗观测噪声。"""
    for _ in range(iters):
        base = np.hstack([_pose_residual(A, B, X) for A, B in zip(A_list, B_list)])
        J = np.zeros((base.size, 6))
        for j in range(6):
            d = np.zeros(6)
            d[j] = step
            Xd = _exp_se3(d) @ X
            J[:, j] = (np.hstack([_pose_residual(A, B, Xd)
                                  for A, B in zip(A_list, B_list)]) - base) / step
        delta, *_ = np.linalg.lstsq(J, -base, rcond=None)
        X = _exp_se3(delta) @ X
        if float(np.linalg.norm(delta)) < 1e-12:
            break
    return X


def solve_handeye(T_base_gripper_list, T_cam_board_list):
    """eye-to-hand。返回 X(4x4, 相机→基座) 与 法兰系板原点散布(mm)。

    关系：T_gripper_board = inv(T_bg(i))·X·T_cb(i) 恒定
    ⇒ 对 (i,j)：[T_bg(j)·inv(T_bg(i))]·X = X·[T_cb(j)·inv(T_cb(i))]
    """
    n = len(T_base_gripper_list)
    A_list, B_list = [], []
    for i in range(n):
        for j in range(i + 1, n):
            A_list.append(T_base_gripper_list[j] @ inv_T(T_base_gripper_list[i]))
            B_list.append(T_cam_board_list[j] @ inv_T(T_cam_board_list[i]))
    X = _solve_ax_xb(A_list, B_list)
    X = _refine_gn(A_list, B_list, X)     # 抗噪精炼（闭式解对噪声敏感）

    origins = []
    for Tbg, Tcb in zip(T_base_gripper_list, T_cam_board_list):
        Tgb = inv_T(Tbg) @ X @ Tcb
        origins.append(Tgb[:3, 3])
    origins = np.array(origins)
    scatter_mm = float(np.linalg.norm(origins.std(axis=0)) * 1000.0)
    return X, scatter_mm, origins.mean(axis=0)


def _imread_gray(path):
    """灰度读图，失败返回 None（中文路径兼容：cv2.imread 在 Windows
    中文路径下失败，改走 np.fromfile + imdecode）。"""
    try:
        data = np.fromfile(path, np.uint8)
    except OSError:
        return None
    return cv2.imdecode(data, cv2.IMREAD_GRAYSCALE) if data.size else None


def _calib_result_sane(K, dist, rvecs, tvecs, obj_points, corners_list, size,
                       max_mean_err=1.5):
    """校验 calibrateCamera 返回值是否可信。

    cv2 5.0 实测（2026-10-23 真机数据）会返回 cx=cy=0 的损坏矩阵——
    自报 rms 正常（0.1px）但用返回参数重投影差 60px，自相矛盾。
    校验：光心在图像内 + 逐帧重投影均值 < max_mean_err px。
    """
    w, h = size
    try:
        if not (0.0 < float(K[0][2]) < float(w) and 0.0 < float(K[1][2]) < float(h)):
            return False
        errs = []
        for o, c, rv, tv in zip(obj_points, corners_list, rvecs, tvecs):
            proj, _ = cv2.projectPoints(o, rv, tv, K, dist)
            errs.append(float(np.linalg.norm(proj - c, axis=2).mean()))
        return bool(errs) and float(np.mean(errs)) < max_mean_err
    except cv2.error:
        return False


def self_calibrate(objp, corners_list, size, K0, dist0, verbose=True):
    """用本次采集的棋盘多视角自标定内参（cv2.calibrateCamera）。

    返回 (K, dist, rms)；返回值未过重投影校验时 K=None，调用方回退
    文件内参/CLI 覆盖（见 _calib_result_sane 注释）。
    """
    obj_points = [np.ascontiguousarray(objp.reshape(-1, 1, 3), np.float32)]
    obj_all = obj_points * len(corners_list)
    try:
        rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(
            obj_all, corners_list, size, K0.copy(), dist0.copy(),
            flags=cv2.CALIB_USE_INTRINSIC_GUESS,
            criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-4))
    except cv2.error as exc:
        if verbose:
            print("  ⚠️ calibrateCamera 异常，弃用自标定：%s" % exc)
        return None, None, None
    if not _calib_result_sane(K, dist, rvecs, tvecs, obj_all, corners_list, size):
        if verbose:
            print("  ⚠️ calibrateCamera 返回值未过重投影校验（cx=%.1f cy=%.1f），"
                  "弃用自标定，回退文件内参/CLI 覆盖" % (K[0][2], K[1][2]))
        return None, None, rms
    if verbose:
        print("  内参自标定 rms=%.3f px：fx=%.1f fy=%.1f cx=%.1f cy=%.1f"
              % (rms, K[0][0], K[1][1], K[2][0], K[2][1]))
    return K, dist, rms


def _subpix_window(corners):
    """cornerSubPix 窗口随角点间距自适应。

    固定 (11,11) 的隐含前提是每格 ≥20px；6mm 小板在画面里每格只有
    ~8-10px 时，11px 窗口跨过相邻格，角点被吸到邻格且逐帧漂移——
    2026-10-23 真机实证：内参自标定直接发散（cx=0）。
    """
    pts = corners.reshape(-1, 2)
    dists = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    dists = dists[dists > 1e-6]
    spacing = float(np.median(dists)) if len(dists) else 20.0
    half = int(max(3, min(11, round(spacing / 2.0))))
    if half % 2 == 0:
        half -= 1
    return (half, half)


def detect_corners(gray, board):
    """找棋盘角点 + 自适应亚像素细化。返回 (ok, corners)。"""
    ok, corners = cv2.findChessboardCorners(
        gray, board,
        cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
    if not ok:
        return False, corners
    corners = cv2.cornerSubPix(
        gray, corners, _subpix_window(corners), (-1, -1),
        (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01))
    return True, corners


def solve_from_data(data_dir, board, size_mm, verbose=True, k_overrides=None):
    """读采集数据 → 定内参 → 逐约定求解 → 返回 [(约定, X, scatter)] 升序。

    内参优先级：CLI 覆盖（--fx 等，k_overrides）> 自标定（过重投影
    校验）> intrinsics.json。cv2 5.0 的 calibrateCamera 可能返回损坏
    矩阵（cx=0），校验不过就用文件值——2026-10-23 真机数据实证文件
    缩放值 fx=933 同样不可信（640 4:3 标定缩到 16:9 不成立，真值
    ≈680-690），当夜靠 --fx 覆盖救回（散布 347→4.6mm）。
    """
    """读采集数据 → 内参自标定 → 逐约定求解 → 返回 [(约定, X, scatter)] 升序。"""
    with open(os.path.join(data_dir, "poses.json"), "r", encoding="utf-8") as f:
        records = json.load(f)
    # 板型一致性防呆：collect 与 solve 的 --board 必须相同。在"更大的板"
    # 上两者抓到不同子格时结果必废（2026-10-23 真机踩坑：9x6 采集、
    # 8x11 求解，散布 347mm、自标定发散 cx=0）
    rec_board = records[0].get("board") if records else None
    if rec_board and tuple(int(v) for v in rec_board) != tuple(board):
        raise RuntimeError(
            "板型参数与采集不一致：采集 %sx%s，solve %sx%s——必须相同。"
            "不确定真实板型先跑 probe 子命令，然后重新 collect"
            % (rec_board[0], rec_board[1], board[0], board[1]))
    with open(os.path.join(data_dir, "intrinsics.json"), "r", encoding="utf-8") as f:
        intr = json.load(f)
    K0 = np.array([[intr["fx"], 0, intr["cx"]],
                   [0, intr["fy"], intr["cy"]],
                   [0, 0, 1]], dtype=np.float64)
    dist0 = np.array(intr.get("distortion", [0, 0, 0, 0, 0]), dtype=np.float64)

    # 棋盘 3D 角点（Z=0 平面）
    nx, ny = board
    objp = np.zeros((nx * ny, 3), np.float32)
    objp[:, :2] = np.mgrid[0:nx, 0:ny].T.reshape(-1, 2) * (size_mm / 1000.0)

    # 第一遍：全部找角点（自适应亚像素细化，窗口随角点间距缩放）
    corners_all, used, size = [], [], None
    for rec in records:
        path = rec["image"]
        if not os.path.exists(path):        # 数据目录跨机拷贝时按文件名兜底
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
            vals["fy"] = vals["fx"]            # 只给 fx 时 fy=fx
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
    T_cam_board = []
    for corners in corners_all:
        ok, rvec, tvec = cv2.solvePnP(objp, corners, K, dist)
        if not ok:
            continue
        T = np.eye(4)
        T[:3, :3] = cv2.Rodrigues(rvec)[0]
        T[:3, 3] = tvec.flatten()
        T_cam_board.append(T)
    if len(T_cam_board) != len(used):
        used = used[:len(T_cam_board)]

    results = []
    for conv in ("ZYX", "XYZ"):
        T_bg = [pose_to_matrix(p, conv) for p in used]
        X, scatter, board_in_gripper = solve_handeye(T_bg, T_cam_board)
        results.append({"convention": conv, "X": X,
                        "scatter_mm": scatter, "n": len(used)})
        if verbose:
            print("  约定 %-3s → 板原点散布 %6.2f mm" % (conv, scatter))
    results.sort(key=lambda r: r["scatter_mm"])
    return results


# ---------------------------------------------------------------------------
# collect：相机 + 机器人联动采样
# ---------------------------------------------------------------------------
_UNSUPPORTED_FMT_LOGGED = set()


def _frame_to_bgr(color_frame):
    """ColorFrame → BGR。格式分支与 GUI 的 _frame_to_bgr_image 一致
    （真机验证过；Gemini 335 部分 profile 会输出 RGBA/I420/NV12 等，
    2026-10-23 补齐，勿再精简）。"""
    from pyorbbecsdk import OBFormat
    w, h = color_frame.get_width(), color_frame.get_height()
    fmt = color_frame.get_format()
    data = np.asanyarray(color_frame.get_data())
    if fmt == OBFormat.RGB:
        return cv2.cvtColor(data.reshape((h, w, 3)), cv2.COLOR_RGB2BGR)
    if fmt == OBFormat.BGR:
        return data.reshape((h, w, 3))
    if fmt == OBFormat.RGBA:
        return cv2.cvtColor(data.reshape((h, w, 4)), cv2.COLOR_RGBA2BGR)
    if fmt == getattr(OBFormat, "BGRA", None):
        return cv2.cvtColor(data.reshape((h, w, 4)), cv2.COLOR_BGRA2BGR)
    if fmt == OBFormat.MJPG:
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    if fmt == OBFormat.YUYV:
        return cv2.cvtColor(data.reshape((h, w, 2)), cv2.COLOR_YUV2BGR_YUYV)
    if fmt == OBFormat.UYVY:
        return cv2.cvtColor(data.reshape((h, w, 2)), cv2.COLOR_YUV2BGR_UYVY)
    if fmt == OBFormat.I420:
        return cv2.cvtColor(data.reshape((h * 3 // 2, w)), cv2.COLOR_YUV2BGR_I420)
    if fmt == OBFormat.NV12:
        return cv2.cvtColor(data.reshape((h * 3 // 2, w)), cv2.COLOR_YUV2BGR_NV12)
    if fmt == OBFormat.NV21:
        return cv2.cvtColor(data.reshape((h * 3 // 2, w)), cv2.COLOR_YUV2BGR_NV21)
    key = str(fmt)
    if key not in _UNSUPPORTED_FMT_LOGGED:
        _UNSUPPORTED_FMT_LOGGED.add(key)
        print("  ⚠️ 不支持的色彩格式: %s（帧被丢弃，请换分辨率/格式）" % fmt)
    return None


def read_intrinsics(pipe, profile):
    """取相机内参并换算到**当前流分辨率**（出厂 + 用户覆盖均线性缩放）。

    现场版 OBCameraDistortion 暴露 k1..k6/p1/p2 属性（无 coeffs，
    2026-10-23 真机实证）；按 OpenCV 5 参数向量 [k1,k2,p1,p2,k3] 取值
    （RGB 出厂畸变近 0，仅兜底）。用户覆盖 camera_intrinsics.json 是
    640x480 基准（20260731 标定），缩放由 scale_intrinsics 统一处理。
    """
    cam_param = pipe.get_camera_param()
    rgb_i = cam_param.rgb_intrinsic
    intr = {"fx": float(rgb_i.fx), "fy": float(rgb_i.fy),
            "cx": float(rgb_i.cx), "cy": float(rgb_i.cy),
            "width": int(rgb_i.width), "height": int(rgb_i.height)}
    dist = cam_param.rgb_distortion
    intr["distortion"] = ([float(getattr(dist, k, 0.0))
                           for k in ("k1", "k2", "p1", "p2", "k3")]
                          if dist else [0.0] * 5)
    factory = dict(intr)
    user = os.path.join(VISION, "camera_intrinsics.json")
    if os.path.exists(user):
        with open(user, "r", encoding="utf-8") as f:
            u = json.load(f)
        uw = int(u["width"]) if u.get("width") else 0
        uh = int(u["height"]) if u.get("height") else 0
        sx = profile.get_width() / float(uw) if uw else 1.0
        sy = profile.get_height() / float(uh) if uh else sx
        # haoran 防呆(2026-12-04): 与 GUI _on_camera_params 同一规则——
        # 640x480 与 1280x720 是传感器不同窗口, 非等比缩放(sx!=sy)会得到
        # fx!=fy 的伪内参(fx=342.5/fy=456.7), 标定数据一旦被污染, 解出的
        # 外参同样失真。非等比时拒绝用户覆盖, 回退出厂内参。
        if abs(sx - sy) > 0.01:
            print("⚠️⚠️ 用户内参与流分辨率非等比不匹配, 拒绝覆盖!")
            print("   流分辨率 %dx%d, camera_intrinsics.json 声明 %dx%d"
                  % (profile.get_width(), profile.get_height(), uw, uh))
            print("   scale_x=%.4f != scale_y=%.4f → fx≠fy 物理不成立,"
                  " 回退 SDK 出厂内参" % (sx, sy))
            print("   处理: ①换标定档位到 %dx%d; ②或提供该档实测内参"
                  " (480p 真值见 camera_intrinsics_640x480.json)" % (uw, uh))
            intr = factory
        else:
            for k in ("fx", "fy", "cx", "cy"):
                if k in u:
                    intr[k] = float(u[k])
            if u.get("width") and u.get("height"):
                intr["width"], intr["height"] = int(u["width"]), int(u["height"])
            print("📐 已应用用户内参覆盖（基准 %sx%s）"
                  % (intr["width"], intr["height"]))
    intr = scale_intrinsics(intr, profile.get_width(), profile.get_height())
    print("📐 内参已换算到流分辨率 %dx%d（fx=%.1f fy=%.1f cx=%.1f cy=%.1f）"
          % (intr["width"], intr["height"], intr["fx"], intr["fy"],
             intr["cx"], intr["cy"]))
    return intr


def pick_color_profile(entries, target_width=1280):
    """打分选彩色流：宽度命中 target_width 优先，其次 RGB 格式，再次 fps。

    entries: [(w, h, fps, is_rgb), ...]，与 SDK profile 列表同序。
    返回最优下标；空表返回 None。标定采集**分辨率优先于格式**——
    2026-10-23 用户定档 1280x720（与 GUI 实际使用档位一致）；
    低分辨率下 findChessboardCorners 对板占画面比例敏感，丢检多。
    """
    best_i, best_score = None, None
    for i, (_w, _h, fps, is_rgb) in enumerate(entries):
        score = (10000 if _w == target_width else -abs(_w - target_width) * 10) \
            + (1000 if is_rgb else 0) + fps
        if best_score is None or score > best_score:
            best_i, best_score = i, score
    return best_i


def scale_intrinsics(intr, width, height):
    """把内参 fx/fy/cx/cy 从其标定分辨率线性缩放到 width x height。

    畸变系数与分辨率无关，原样保留；无 width/height 字段时视为同分辨率
    原样返回副本（离线可测的纯函数）。
    """
    src_w = float(intr.get("width", width))
    src_h = float(intr.get("height", height))
    out = dict(intr)
    if src_w <= 0 or src_h <= 0 or (src_w == width and src_h == height):
        return out
    sx, sy = float(width) / src_w, float(height) / src_h
    out["fx"], out["fy"] = intr["fx"] * sx, intr["fy"] * sy
    out["cx"], out["cy"] = intr["cx"] * sx, intr["cy"] * sy
    out["width"], out["height"] = int(width), int(height)
    return out


def start_camera(target_width=1280):
    """启动彩色流，分辨率优先凑近 target_width（标定档位 1280x720）。

    返回 (pipe, profile)。API 以现场 GUI（335_medicine_box_app_v7.py，
    真机验证过有画面）为准：``Context.query_devices()`` + profile 列表用
    ``len()``/下标遍历——``query_device_list``/``get_default_profile``/
    ``get_profile`` 在现场版 pyorbbecsdk 上不存在（2026-10-23 真机实证）。
    """
    from pyorbbecsdk import Context, Pipeline, OBSensorType, Config, OBLogLevel

    try:
        # ERROR 级：队列溢出丢帧 warning 每秒十几次纯刷屏（丢旧帧对本工具
        # 无害，我们本来只要最新帧）；GlobalTimestampFitter "RTT too large"
        # 为时钟同步噪声，同样无害
        Context.set_logger_to_console(OBLogLevel.ERROR)
    except Exception:                        # noqa: BLE001 旧版无此接口不影响
        pass
    ctx = Context()
    devices = ctx.query_devices()
    if devices.get_count() < 1:
        raise RuntimeError("未发现 Orbbec 相机")
    device = devices.get_device_by_index(0)
    pipe = Pipeline(device)
    profiles = pipe.get_stream_profile_list(OBSensorType.COLOR_SENSOR)
    entries = [(profiles[i].get_width(), profiles[i].get_height(),
                profiles[i].get_fps(), "RGB" in str(profiles[i].get_format()))
               for i in range(len(profiles))]
    idx = pick_color_profile(entries, target_width)
    if idx is None:
        raise RuntimeError("无可用彩色流配置")
    profile = profiles[idx]
    conf = Config()
    conf.enable_stream(profile)
    pipe.start(conf)
    return pipe, profile


def cmd_collect(args):
    # --- 机器人（本工具要点动，需上电使能；无示教器版本同样可用） ---
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    home = os.environ.get("ELFIN_HOME", cfg.get("elfin_home", "../elfin_jetson"))
    if not os.path.isabs(home):
        home = os.path.normpath(os.path.join(VISION, home))
    sys.path.insert(0, home)
    from elfin import ElfinRobot
    robot = ElfinRobot(cfg)
    app_cfg = cfg.get("app", {})
    print("⚠️  即将上电/使能并点动机械臂。请确认：① 工作区无人无障碍；"
          "② 现场急停手段（AGV 急停回路 / 断电）可及。")
    if sys.stdin.isatty():
        try:
            if input("输入 yes 继续：").strip().lower() not in ("y", "yes"):
                print("已退出")
                return 1
        except EOFError:
            pass
    robot.connect(power_on=app_cfg.get("power_on", True),
                  enable=app_cfg.get("enable", True))
    robot.set_override(int(cfg.get("motion", {}).get("override_percent", 20)))
    print("✅ 机器人已连接并限速（当前位姿 %s）"
          % ["%.1f" % v for v in robot.read_pose()])

    # --- 相机（启动逻辑与 calib_live 共用，见 start_camera） ---
    try:
        pipe, profile = start_camera()
    except Exception as exc:                 # noqa: BLE001
        print("❌ 相机启动失败：%s" % exc)
        robot.disconnect()
        return 1
    print("✅ 相机已启动（%dx%d@%d）" % (profile.get_width(), profile.get_height(),
                                      profile.get_fps()))

    # --- 内参（与 calib_live 共用，见 read_intrinsics） ---
    intr = read_intrinsics(pipe, profile)

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "intrinsics.json"), "w", encoding="utf-8") as f:
        json.dump(intr, f, indent=2)
    board = tuple(int(v) for v in args.board.split("x"))
    records = []
    jog_speed = float(cfg.get("app", {}).get("jog_speed_joint", 15.0))

    def try_sample():
        """抓帧 + 检棋盘 + 存记录。成功返回序号，失败返回 None。"""
        frame_bgr = None
        for _ in range(8):                        # 丢几帧热身取最新
            frames = pipe.wait_for_frames(500)
            if frames is None:
                continue
            cf = frames.get_color_frame()
            if cf is not None:
                frame_bgr = _frame_to_bgr(cf)
        if frame_bgr is None:
            print("  ⚠️ 没取到彩色帧")
            return None
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        ok, corners = cv2.findChessboardCorners(
            gray, board,
            cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
        if not ok:
            return None
        pose = list(robot.read_pose())
        idx = len(records) + 1
        img_path = os.path.join(args.out, "frame_%02d.png" % idx)
        cv2.imwrite(img_path, frame_bgr)
        records.append({"image": img_path, "pose": pose,
                        "board": [board[0], board[1]]})
        with open(os.path.join(args.out, "poses.json"), "w", encoding="utf-8") as f:
            json.dump(records, f, ensure_ascii=False, indent=2)
        return idx

    def auto_sweep():
        """以当前位姿为种子，自动扫 13 个邻域姿态：可见即采，扫完回种子。"""
        seed = list(robot.read_joints())
        deltas = [
            [0, 0, 0, 0, 0, 0],                          # 种子本身
            [0, 0, 0, 20, 0, 0], [0, 0, 0, -20, 0, 0],   # 腕转 ±
            [0, 0, 0, 0, 15, 0], [0, 0, 0, 0, -15, 0],   # 腕摆 ±
            [0, 0, 0, 0, 0, 20], [0, 0, 0, 0, 0, -20],   # 法兰转 ±
            [10, 0, -8, 10, 0, 0], [-10, 0, 8, -10, 0, 0],   # 位置+姿态混合
            [0, 10, 0, 0, 10, 0], [0, -10, 0, 0, -10, 0],
            [12, 6, -10, 15, 10, -15], [-12, -6, 10, -15, -10, 15],  # 大差异组
        ]
        print("  种子关节角: %s" % ["%.1f" % v for v in seed])
        ok_count = 0
        for k, d in enumerate(deltas):
            target = [s + dv for s, dv in zip(seed, d)]
            label = "种子" if k == 0 else ("+".join("%d" % v for v in d if v) or "种子")
            print("  [%d/%d] %s → %s" % (k + 1, len(deltas), label,
                                         ["%.1f" % v for v in target]))
            try:
                robot.move_joint(target, speed=jog_speed)
            except Exception as exc:                    # noqa: BLE001
                print("    ⚠️ 运动被拒，跳过：%s" % exc)
                continue
            time.sleep(0.6)                             # 停稳
            idx = try_sample()
            if idx is not None:
                ok_count += 1
                print("    ✅ 采样 #%d" % idx)
            else:
                print("    ⏭ 棋盘不可见，跳过")
        try:                                            # 回种子位
            robot.move_joint(seed, speed=jog_speed)
            print("  已回到种子位姿")
        except Exception as exc:                        # noqa: BLE001
            print("  ⚠️ 回种子失败：%s" % exc)
        print("  自动扫掠完成：可用样本 %d / %d" % (ok_count, len(deltas)))
        return ok_count

    print("""
棋盘格已固定到法兰侧。本机无示教器——键盘命令如下（网页端
http://<控制器IP>/dist 可在浏览器里同步查看状态/报警）：

  j <1-6> <±角度> [速度°/s]   关节点动，如  j 1 10 / j 3 -15
  p                          打印当前关节角与位姿
  s                          手动采样（自动检测棋盘格并记录位姿）
  g                          ★ 自动扫掠：以当前位姿为种子，自动生成并
                             采样 13 个邻域姿态（可见即采），扫完回种子位
  q                          结束退出

推荐流程：先点动到一个棋盘格**清晰完整可见**的位姿（这就是种子），
确认周围无遮挡/碰撞空间，然后按 g —— 若有效样本 <8，换个朝向再当
种子按一次 g 补充。
""")
    while True:
        try:
            line = input("[j/p/s/g/q] ").strip()
        except EOFError:
            break
        if not line:
            continue
        cmd = line.split()[0].lower()
        if cmd == "q":
            break
        if cmd == "h":
            print("  j <1-6> <±deg> [speed] | p | s | g(自动扫掠) | q")
            continue
        if cmd == "p":
            print("  关节角 %s" % ["%.1f" % v for v in robot.read_joints()])
            print("  位姿   %s" % ["%.1f" % v for v in robot.read_pose()])
            continue
        if cmd == "j":
            try:
                axis = int(line.split()[1])
                delta = float(line.split()[2])
                speed = float(line.split()[3]) if len(line.split()) > 3 else jog_speed
            except (IndexError, ValueError):
                print("  ⚠️ 格式：j <1-6> <±角度> [速度]，如 j 1 10")
                continue
            if not 1 <= axis <= 6 or abs(delta) > 30:
                print("  ⚠️ 轴号 1~6，单次点动限 ±30°")
                continue
            joints = list(robot.read_joints())
            joints[axis - 1] += delta
            try:
                robot.move_joint(joints, speed=speed)
            except Exception as exc:                # noqa: BLE001
                print("  ⚠️ 运动被拒：%s" % exc)
            continue
        if cmd == "g":
            if sys.stdin.isatty():
                try:
                    ans = input("  将从当前位姿自动扫掠 13 个邻域姿态（每个≤20°），"
                                "手放急停，回车开始，输 n 取消：").strip().lower()
                except EOFError:
                    ans = ""
                if ans == "n":
                    continue
            auto_sweep()
            continue
        if cmd != "s":
            print("  未知命令（h 看帮助）")
            continue
        idx = try_sample()
        if idx is not None:
            print("  ✅ 采样 %d：位姿 %s"
                  % (idx, ["%.1f" % v for v in records[-1]["pose"]]))
        else:
            print("  ⚠️ 未检测到完整棋盘格（%sx%s）——调整角度/距离/光照后重试"
                  % board)
    pipe.stop()
    robot.disconnect()
    print("\n共采集 %d 组 → %s" % (len(records), args.out))
    return 0 if len(records) >= 8 else 2


PROBE_PATTERNS = [(6, 9), (7, 10), (8, 11), (9, 6), (9, 11), (9, 12),
                  (10, 7), (11, 8), (11, 9), (11, 11), (12, 9), (12, 12)]


def probe_patterns(data_dir, patterns=None):
    """对数据目录的 frame_*.png 试候选棋盘规格，返回 ({(nx,ny): 检出数}, 总数)。

    判读：真实板型 = **能全检出的最大规格**——在更大的板上抓子格也能
    "检出"，但只有完整规格的检出约束最强；全检出集合里取最大即真板。
    """
    paths = sorted(glob.glob(os.path.join(data_dir, "frame_*.png")))
    if not paths:
        raise RuntimeError("数据目录没有 frame_*.png：%s" % data_dir)
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    result = {}
    for nx, ny in (patterns or PROBE_PATTERNS):
        n = 0
        for path in paths:
            gray = _imread_gray(path)
            if gray is None:
                continue
            ok, _c = cv2.findChessboardCorners(gray, (nx, ny), flags)
            n += 1 if ok else 0
        result[(nx, ny)] = n
    return result, len(paths)


def cmd_probe(args):
    print("试检 %s（真实板 = 能全检出的最大规格；开 frame 图数方格-1 可交叉确认）"
          % args.data)
    result, total = probe_patterns(args.data)
    for (nx, ny), n in sorted(result.items(), key=lambda kv: (-kv[1], kv[0])):
        print("  %2dx%-2d  %2d/%d%s"
              % (nx, ny, n, total, "  ← 全检出" if n == total else ""))
    return 0


def cmd_solve(args):
    board = tuple(int(v) for v in args.board.split("x"))
    print("求解中（棋盘 %s，边长 %.1fmm）…" % (args.board, args.size))
    results = solve_from_data(
        args.data, board, args.size, verbose=True,
        k_overrides={"fx": args.fx, "fy": args.fy,
                     "cx": args.cx, "cy": args.cy})
    best = results[0]
    X = best["X"]
    print("\n=== 最优约定: %s（板原点散布 %.2f mm，样本 %d 组）==="
          % (best["convention"], best["scatter_mm"], best["n"]))
    if best["scatter_mm"] < 3:
        print("精度: 优秀（<3mm）")
    elif best["scatter_mm"] < 5:
        print("精度: 可用（<5mm）；要求更高可补采更多姿态")
    else:
        print("精度: 偏差大（≥5mm）——建议检查板是否松动/姿态差异是否足够，"
              "重新 collect")
    print("\n相机→基座 T_base_cam:")
    print("  rotation    =", [[float("%.6f" % v) for v in row] for row in X[:3, :3]])
    print("  translation =", [float("%.6f" % v) for v in X[:3, 3]], "(米)")
    if results[1]["scatter_mm"] / max(best["scatter_mm"], 1e-6) > 3:
        print("\n（另一约定散布 %.2fmm，远劣于最优——RPY 约定判别可信: %s）"
              % (results[1]["scatter_mm"], best["convention"]))
    if not args.apply:
        print("\n dry-run：确认后加 --apply 写入 %s" % CALIB_OUT)
        return 0
    if os.path.exists(CALIB_OUT):
        shutil.copyfile(CALIB_OUT, CALIB_OUT + ".bak")
    payload = {
        "_说明": "Gemini 335 → Elfin E05 基座 eye-to-hand 外参。由 tools/calibrate_handeye.py 生成。",
        "robot": "elfin_e05",
        "rotation": [[float(v) for v in row] for row in X[:3, :3]],
        "translation": [float(v) for v in X[:3, 3]],
        "_meta": {
            "convention": best["convention"],
            "scatter_mm": round(best["scatter_mm"], 3),
            "samples": best["n"],
            "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        },
    }
    with open(CALIB_OUT, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print("✅ 已写入 %s（旧文件备份为 .bak）；publish_target.py 防呆已解锁"
          % CALIB_OUT)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="eye-to-hand 手眼标定（Elfin + Gemini 335）")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("collect", help="采样：示教器摆姿态 + 回车")
    p.add_argument("--board", default="9x6", help="棋盘内角点 横x竖 [9x6]")
    p.add_argument("--size", type=float, default=24.0, help="方格边长 mm [24]")
    p.add_argument("--out", default=DEFAULT_DATA, help="数据目录")
    p.add_argument("--config", default=DEFAULT_CONFIG)

    p = sub.add_parser("solve", help="求解 + 验收（--apply 写入）")
    p.add_argument("--board", default="9x6")
    p.add_argument("--size", type=float, default=24.0)
    p.add_argument("--data", default=DEFAULT_DATA)
    p.add_argument("--apply", action="store_true", help="写入 eye_to_hand.json")
    p.add_argument("--fx", type=float, default=None,
                   help="覆盖内参 fx（给出则跳过自标定；fy 缺省=fx；"
                        "640→16:9 缩放内参不可信时用，如 --fx 685 --cx 650 --cy 360）")
    p.add_argument("--fy", type=float, default=None)
    p.add_argument("--cx", type=float, default=None)
    p.add_argument("--cy", type=float, default=None)

    p = sub.add_parser("probe", help="定板型：对已采图试候选规格，报检出数")
    p.add_argument("--data", default=DEFAULT_DATA)

    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if args.cmd == "collect":
        return cmd_collect(args)
    if args.cmd == "probe":
        return cmd_probe(args)
    return cmd_solve(args)


if __name__ == "__main__":
    sys.exit(main())
