# -*- coding: utf-8 -*-
"""手眼标定求解器的离线验证（合成数据，不需要相机/机器人/cv2）。

用法::

    python tests/test_calibrate_handeye.py
"""

from __future__ import annotations

import math
import os
import random
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
VISION = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(VISION, "tools"))

from calibrate_handeye import (           # noqa: E402
    _rodrigues, inv_T, pose_to_matrix, rpy_to_matrix, solve_handeye,
)

PASSED = []


def check(name, condition, detail=""):
    if not condition:
        raise AssertionError("FAILED: %s %s" % (name, detail))
    PASSED.append(name)
    print("  ok  %s" % name)


def random_rotation(rng, max_deg=70):
    axis = np.array([rng.gauss(0, 1) for _ in range(3)])
    axis /= np.linalg.norm(axis)
    ang = math.radians(rng.uniform(10, max_deg))
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(ang) * k + (1 - math.cos(ang)) * (k @ k)


def matrix_to_rpy_zyx(R):
    pitch = -math.asin(max(-1.0, min(1.0, R[2][0])))
    roll = math.atan2(R[2][1], R[2][2])
    yaw = math.atan2(R[1][0], R[0][0])
    return [math.degrees(roll), math.degrees(pitch), math.degrees(yaw)]


def make_T(R, t):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def synth_dataset(rng, n=12, noise_mm=0.0, noise_deg=0.0):
    """生成 T_base_cam 真值 + n 组 (T_base_gripper, T_cam_board)。"""
    X_true = make_T(random_rotation(rng), np.array([0.30, 0.10, 0.60]))
    T_gb = make_T(random_rotation(rng, 40), np.array([0.02, -0.01, 0.05]))
    T_bg, T_cb = [], []
    for _ in range(n):
        R = random_rotation(rng)
        t = np.array([rng.uniform(0.2, 0.5), rng.uniform(-0.3, 0.3),
                      rng.uniform(0.1, 0.4)])
        T_i = make_T(R, t)
        T_bg.append(T_i)
        M = inv_T(X_true) @ T_i @ T_gb
        if noise_mm or noise_deg:
            # 观测噪声：小角度旋转（0~noise_deg）+ 平移 ±noise_mm
            axis = np.array([rng.gauss(0, 1) for _ in range(3)])
            axis /= np.linalg.norm(axis)
            ang = math.radians(rng.uniform(0, noise_deg))
            Rn = _rodrigues(axis * ang)
            M = make_T(Rn @ M[:3, :3],
                       M[:3, 3] + rng.uniform(-noise_mm, noise_mm) / 1000.0)
        T_cb.append(M)
    return X_true, T_bg, T_cb


def main():
    rng = random.Random(42)
    print("[1] RPY↔矩阵 往返")
    for conv in ("ZYX", "XYZ"):
        rpy = [rng.uniform(-120, 120), rng.uniform(-80, 80), rng.uniform(-150, 150)]
        R = rpy_to_matrix(*rpy, convention=conv)
        back = matrix_to_rpy_zyx(R) if conv == "ZYX" else None
        if conv == "ZYX":
            R2 = rpy_to_matrix(*back, convention="ZYX")
            check("ZYX 往返", np.allclose(R, R2, atol=1e-9))
        else:
            check("XYZ 可构造", abs(np.linalg.det(R) - 1.0) < 1e-9)

    print("[2] 合成数据求解（无噪）")
    X_true, T_bg, T_cb = synth_dataset(rng)
    X, scatter, _ = solve_handeye(T_bg, T_cb)
    check("旋转复原", np.allclose(X[:3, :3], X_true[:3, :3], atol=1e-9))
    check("平移复原", np.allclose(X[:3, 3], X_true[:3, 3], atol=1e-9),
          "err=%r" % (X[:3, 3] - X_true[:3, 3]))
    check("散布≈0", scatter < 1e-6, "scatter=%.3g" % scatter)

    print("[3] 约定判别（模拟 solve 的选优逻辑）")
    poses = []
    for T in T_bg:
        rpy = matrix_to_rpy_zyx(T[:3, :3])
        poses.append(list(T[:3, 3] * 1000.0) + rpy)
    scatters = {}
    for conv in ("ZYX", "XYZ"):
        T_dec = [pose_to_matrix(p, conv) for p in poses]
        _, s, _ = solve_handeye(T_dec, T_cb)
        scatters[conv] = s
    check("正确约定散布≈0", scatters["ZYX"] < 1e-6, repr(scatters))
    check("错误约定散布爆炸", scatters["XYZ"] > 1.0, repr(scatters))

    print("[4] 带噪求解（1mm/0.5° 观测噪声）")
    X_true2, T_bg2, T_cb2 = synth_dataset(rng, noise_mm=1.0, noise_deg=0.5)
    X2, scatter2, _ = solve_handeye(T_bg2, T_cb2)
    check("散布在噪声量级", scatter2 < 5.0, "scatter=%.2fmm" % scatter2)
    check("平移误差 < 3mm",
          np.linalg.norm(X2[:3, 3] - X_true2[:3, 3]) * 1000 < 3.0,
          "err_mm=%.2f" % (np.linalg.norm(X2[:3, 3] - X_true2[:3, 3]) * 1000))
    ang_err = math.degrees(math.acos(max(-1.0, min(1.0,
              (np.trace(X2[:3, :3].T @ X_true2[:3, :3]) - 1) / 2))))
    check("旋转误差 < 0.5°", ang_err < 0.5, "err=%.3f°" % ang_err)

    print("\n共 %d 项检查通过" % len(PASSED))
    print("ALL PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
