#!/usr/bin/env python3
"""
深度值诊断脚本 — 排除标定外的问题
=================================
用法:
    python3 diagnose_depth.py ./results/xxx/result.json

功能:
    1. PLY 点云 Z 值统计（检测 mask 是否被桌面/背景污染）
    2. 深度图统计（检测异常值、格式问题）
    3. 标定变换后工作空间评估
    4. 综合结论输出

输出示例:
    📊 PLY 点云统计 (15234 点)
      Z 均值: 0.342m  中位数: 0.338m  标准差: 0.012m
      偏离中位数>5cm 的点: 23 (0.2%) → 几乎无背景污染

    📊 深度图统计
      非零深度范围: 321 ~ 458 (mm) → 中位数: 338mm
      异常值 (>2m): 0 像素

    🤖 标定变换后
      机器人系: [0.312, 0.089, 0.245]  水平距: 0.325m ✅ 可达
"""

import sys
import os
import json
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from robot_arm_ik import EyeToHandCalib, check_workspace


def read_ply_points(ply_path: str):
    """读取 ASCII PLY 文件中的 XYZ 坐标."""
    points = []
    in_header = True
    num_vertices = 0
    vertex_count = 0

    with open(ply_path, "r") as f:
        for line in f:
            line = line.strip()
            if in_header:
                if line.startswith("element vertex"):
                    num_vertices = int(line.split()[-1])
                elif line == "end_header":
                    in_header = False
                continue

            if vertex_count >= num_vertices:
                break

            parts = line.split()
            if len(parts) >= 3:
                try:
                    x, y, z = float(parts[0]), float(parts[1]), float(parts[2])
                    points.append([x, y, z])
                    vertex_count += 1
                except ValueError:
                    continue

    return np.array(points)


def diagnose(result_json_path: str):
    session_dir = os.path.dirname(os.path.abspath(result_json_path))

    print(f"\n{'='*65}")
    print(f"🔍 深度诊断: {os.path.basename(session_dir)}")
    print(f"{'='*65}")

    # ------------------------------------------------------------------
    # 1. 读取 result.json
    # ------------------------------------------------------------------
    with open(result_json_path, "r") as f:
        data = json.load(f)

    # 优先用 JSON 中存储的点云中心（如果有的话）
    json_center = None
    if "pointcloud_center" in data:
        c = data["pointcloud_center"]
        json_center = np.array([c["x"], c["y"], c["z"]])

    # ------------------------------------------------------------------
    # 2. 读取 PLY 点云并统计
    # ------------------------------------------------------------------
    ply_path = os.path.join(session_dir, "mask_pointcloud.ply")
    if os.path.exists(ply_path):
        points = read_ply_points(ply_path)
        n = len(points)

        if n > 0:
            z_vals = points[:, 2]
            z_min, z_max = z_vals.min(), z_vals.max()
            z_mean = z_vals.mean()
            z_median = np.median(z_vals)
            z_std = z_vals.std()

            print(f"\n📊 PLY 点云统计 ({n} 点)")
            print(f"  X: {points[:,0].min():.3f} ~ {points[:,0].max():.3f}  mean={points[:,0].mean():.3f}")
            print(f"  Y: {points[:,1].min():.3f} ~ {points[:,1].max():.3f}  mean={points[:,1].mean():.3f}")
            print(f"  Z: {z_min:.3f} ~ {z_max:.3f}  mean={z_mean:.3f}  median={z_median:.3f}  std={z_std:.3f}")

            # 判断 mask 是否被污染（离群点检测）
            deviation_threshold = 0.05  # 5cm
            outliers = np.sum(np.abs(z_vals - z_median) > deviation_threshold)
            outlier_pct = outliers / n * 100

            if outlier_pct < 1:
                print(f"  偏离中位数>{deviation_threshold*100:.0f}cm 的点: {outliers} ({outlier_pct:.1f}%) → ✅ 几乎无背景污染")
            elif outlier_pct < 10:
                print(f"  偏离中位数>{deviation_threshold*100:.0f}cm 的点: {outliers} ({outlier_pct:.1f}%) → ⚠️  少量背景混入")
            else:
                print(f"  偏离中位数>{deviation_threshold*100:.0f}cm 的点: {outliers} ({outlier_pct:.1f}%) → ❌ 严重背景污染，深度均值被拉远")

            # 深度值量级评估
            if z_median > 0.6:
                print(f"  ⚠️  Z 中位数 {z_median:.3f}m 偏大，若物体实际距离 <40cm，深度计算有问题")
            elif z_median < 0.15:
                print(f"  ⚠️  Z 中位数 {z_median:.3f}m 偏小，可能深度单位或内参有误")
            else:
                print(f"  ✅ Z 中位数 {z_median:.3f}m 在合理桌面范围 (0.15~0.60m)")

            # 计算点云中心
            cloud_center = points.mean(axis=0)
        else:
            print("\n❌ PLY 点云为空")
            cloud_center = None
    else:
        print(f"\n❌ 未找到 PLY 点云: {ply_path}")
        cloud_center = None

    # ------------------------------------------------------------------
    # 3. 读取深度图统计
    # ------------------------------------------------------------------
    depth_path = os.path.join(session_dir, "depth_raw.png")
    if os.path.exists(depth_path):
        depth = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
        if depth is not None:
            valid = depth[depth > 0]
            print(f"\n📊 深度图统计")
            print(f"  尺寸: {depth.shape}  dtype: {depth.dtype}")
            if len(valid) > 0:
                d_min, d_max = valid.min(), valid.max()
                d_med = np.median(valid)
                print(f"  非零深度范围: {d_min} ~ {d_max} (单位: mm)")
                print(f"  非零深度中位数: {d_med:.0f} mm = {d_med/1000:.3f} m")

                big = np.sum(valid > 2000)
                if big > 0:
                    print(f"  ⚠️  {big} 个像素深度 > 2m，可能包含背景")
                else:
                    print(f"  ✅ 无异常大深度值")

                # 与 PLY Z 值的一致性检查
                if cloud_center is not None:
                    ply_z_mm = cloud_center[2] * 1000
                    diff = abs(ply_z_mm - d_med)
                    if diff < 30:
                        print(f"  ✅ PLY Z ({ply_z_mm:.0f}mm) 与深度图中位数 ({d_med:.0f}mm) 一致，差 {diff:.0f}mm")
                    else:
                        print(f"  ⚠️  PLY Z ({ply_z_mm:.0f}mm) 与深度图中位数 ({d_med:.0f}mm) 差 {diff:.0f}mm，可能 mask 中心 ≠ 深度中心")
            else:
                print("  ❌ 深度图全为零")
        else:
            print(f"\n❌ 无法读取深度图: {depth_path}")
    else:
        print(f"\n⚠️  未找到深度图: {depth_path}")

    # ------------------------------------------------------------------
    # 4. 标定变换与工作空间评估
    # ------------------------------------------------------------------
    calib_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "eye_to_hand.json")
    if os.path.exists(calib_path):
        with open(calib_path) as f:
            calib = EyeToHandCalib.from_dict(json.load(f))
    else:
        print(f"\n❌ 未找到标定文件: {calib_path}")
        return

    # 使用 JSON 中存储的中心，或 PLY 中心
    if json_center is not None:
        xyz_cam = json_center
        source = "result.json pointcloud_center"
    elif cloud_center is not None:
        xyz_cam = cloud_center
        source = "PLY 点云均值"
    else:
        print("\n❌ 无可用 3D 坐标")
        return

    xyz_robot = calib.transform_point(xyz_cam)
    r_hori = np.linalg.norm(xyz_robot[:2])

    print(f"\n🤖 标定变换后 ({source})")
    print(f"  相机系: X={xyz_cam[0]:.3f}  Y={xyz_cam[1]:.3f}  Z={xyz_cam[2]:.3f} m")
    print(f"  机器人系: X={xyz_robot[0]:.3f}  Y={xyz_robot[1]:.3f}  Z={xyz_robot[2]:.3f} m")
    print(f"  水平距离: {r_hori:.3f} m")

    ok, issues = check_workspace(xyz_robot)
    if ok:
        print(f"  ✅ 在工作空间粗略范围内")
    else:
        print(f"  ❌ 超出工作空间:")
        for issue in issues:
            print(f"      • {issue}")

    # ------------------------------------------------------------------
    # 5. 综合结论
    # ------------------------------------------------------------------
    print(f"\n{'='*65}")
    print(f"📋 诊断结论")
    print(f"{'='*65}")

    conclusions = []

    # 深度值本身是否异常
    if cloud_center is not None:
        z = cloud_center[2]
        if z > 0.60:
            conclusions.append("❌ 相机系 Z 值偏大 (>0.60m)，与「物体很近」矛盾。请检查：")
            conclusions.append("   1) 相机深度格式解析是否正确 (Y11/Y12/Y16 掩码)")
            conclusions.append("   2) D2C 对齐是否为 HW_MODE")
            conclusions.append("   3) SAM mask 是否包含桌面/背景")
        elif z < 0.10:
            conclusions.append("❌ 相机系 Z 值偏小 (<0.10m)，检查深度单位是否被错误缩放")
        else:
            conclusions.append("✅ 相机系 Z 值在合理范围内")

    # 工作空间
    if not ok:
        conclusions.append(f"❌ 机器人系目标超出工作空间 (水平距 {r_hori:.3f}m > 0.55m)")
        conclusions.append("   → 即使深度正确，该目标对 CS63 来说也太远了")
        conclusions.append("   → 建议：将药盒/相机向机械臂基座方向挪近至少 20~30cm")
    else:
        conclusions.append("✅ 机器人系目标在工作空间粗略范围内")

    # 背景污染
    if cloud_center is not None and outlier_pct > 10:
        conclusions.append("❌ SAM mask 包含大量背景点，深度均值被拉远")
        conclusions.append("   → 建议：检查 SAM 分割结果，或改用深度图中心像素深度")

    for c in conclusions:
        print(f"  {c}")

    print(f"{'='*65}\n")


def main():
    if len(sys.argv) < 2:
        print("用法: python3 diagnose_depth.py ./results/xxx/result.json")
        sys.exit(1)

    path = sys.argv[1]
    if not os.path.exists(path):
        print(f"❌ 文件不存在: {path}")
        sys.exit(1)

    diagnose(path)


if __name__ == "__main__":
    main()
