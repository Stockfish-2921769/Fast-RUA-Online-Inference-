#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""从 result.json 提取目标 3D 点 → 手眼变换到基座系 → 写 pending_target.json。

路线 A（Elfin 版）：本文件取代艾力特 v7 的同名 ROS2 发布器。
GUI（335_medicine_box_app_v7.py）的「🎯 发送目标」按钮会用
subprocess 调用本文件（15 秒超时），因此本文件**只做计算和落盘，不连
机械臂、不等待运动**——真正的运动由常驻的 elfin_point_controller.py
监听 pending_target.json 异步执行。

用法（与 v7 的 publish_target.py CLI 兼容）::

    python3 publish_target.py <result.json> [--dry-run]
                              [--approach top|keep|x,y,z] [--calib eye_to_hand.json]
    工具长度和悬停高度只读 config_elfin.json；--standoff 仅供单独调试计算。

与 v7 版的差异：
  * 335 RGB-D 测量使用 GUI 环境中的 NumPy、OpenCV；旧 PLY 仍可单独读取
  * 输出 pending_target.json（基座系，米）给 elfin_point_controller.py
  * ★ 示教器输入行输出的是 Elfin 格式（mm / °），v7 是 CS63 格式（米）
  * 标定文件防呆：eye_to_hand.json 若未标记 robot=elfin_e05 会拒绝
    （防止拿 CS63 旧现场外参直接驱动 Elfin）

退出码：0 成功落盘；1 参数/数据错误；2 无 3D 数据；3 标定文件防呆
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PENDING_PATH = os.path.join(HERE, "pending_target.json")
DONE_PATH = os.path.join(HERE, "pending_target.done.json")

import grasp_geometry as geometry_api
from grasp_geometry import (get_default_standoff, get_grasp_geometry,
                            get_tool_z_offset, resolve_target_geometry)

EXPECTED_GEOMETRY_VERSION = "axis-xy-comp-v8"
CALIB_ROBOT_TAG = "elfin_e05"      # 重标定后写入 eye_to_hand.json 的 robot 字段
DEFAULT_CONFIG = os.path.join(HERE, "config_elfin.json")


# ---------------------------------------------------------------------------
# 3D 目标提取（逻辑与 v7 publish_target.load_mask_center_3d 一致，纯标准库实现）
# ---------------------------------------------------------------------------
def load_mask_center_3d(result_json_path):
    """从 result.json 提取相机系 3D 中心（米）。

    优先级：pointcloud_center 字段 → 同目录 mask_pointcloud.ply 均值
    → 2D 中心 + mask_pixel_depth.csv 中位深度 + 内参反投影。
    """
    with open(result_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if "pointcloud_center" in data:
        c = data["pointcloud_center"]
        print("📐 使用 result.json 内 pointcloud_center")
        return [float(c["x"]), float(c["y"]), float(c["z"])]

    session_dir = os.path.dirname(os.path.abspath(result_json_path))
    ply_path = os.path.join(session_dir, "mask_pointcloud.ply")
    if os.path.exists(ply_path):
        points = _read_ply_points(ply_path)
        if points:
            center = [sum(p[i] for p in points) / len(points) for i in range(3)]
            print("📐 从点云计算中心（%d 点）" % len(points))
            return center

    if "mask" in data and "image_size" in data:
        cx, cy = data["mask"]["center"][:2]
        csv_path = os.path.join(session_dir, "mask_pixel_depth.csv")
        depths = []
        if os.path.exists(csv_path):
            with open(csv_path, "r") as f:
                f.readline()  # header
                for line in f:
                    parts = line.strip().split(",")
                    if len(parts) >= 3:
                        try:
                            depths.append(float(parts[2]) / 1000.0)
                        except ValueError:
                            pass
        if depths:
            depths.sort()
            median_depth = depths[len(depths) // 2]
            params_path = os.path.join(session_dir, "camera_params.json")
            if not os.path.exists(params_path):
                raise RuntimeError("缺少 camera_params.json，拒绝把像素坐标当成米发送目标")
            with open(params_path, "r", encoding="utf-8") as f:
                params = json.load(f)
            rgb = params.get("rgb", {})
            try:
                fx = float(rgb["fx"])
                fy = float(rgb["fy"])
                cx_i = float(rgb["cx"])
                cy_i = float(rgb["cy"])
            except (KeyError, TypeError, ValueError) as exc:
                raise RuntimeError("camera_params.json 缺少有效 RGB 内参，拒绝发送目标") from exc
            if not all(math.isfinite(v) for v in (fx, fy, cx_i, cy_i)) or fx <= 0 or fy <= 0:
                raise RuntimeError("RGB 内参必须为有限正焦距和有效光心，拒绝发送目标")

            # camera_params 保存的是相机输出分辨率；若冻结帧被显示缩放，
            # 这里与 GUI 的点云导出保持同一套坐标缩放，不能混用像素和米。
            image_size = data.get("image_size")
            if isinstance(image_size, (list, tuple)) and len(image_size) >= 2:
                frame_w, frame_h = float(image_size[0]), float(image_size[1])
                param_w = float(rgb.get("width", frame_w))
                param_h = float(rgb.get("height", frame_h))
                if frame_w <= 0 or frame_h <= 0 or param_w <= 0 or param_h <= 0:
                    raise RuntimeError("图像或内参分辨率无效，拒绝发送目标")
                scale_x, scale_y = frame_w / param_w, frame_h / param_h
                fx, fy = fx * scale_x, fy * scale_y
                cx_i, cy_i = cx_i * scale_x, cy_i * scale_y
            if abs(fx - fy) / max(fx, fy) > 0.10:
                raise RuntimeError(
                    "RGB 内参 fx/fy 差异超过 10%%（fx=%.3f, fy=%.3f），"
                    "可能是昨日修复前的非等比缩放结果，拒绝发送目标" % (fx, fy))
            print("📐 2D 中心 + 中位深度反投影")
            print("   实际内参: fx=%.3f fy=%.3f cx=%.3f cy=%.3f；来源=%s"
                  % (fx, fy, cx_i, cy_i, rgb.get("intrinsics_source", "未记录")))
            return [(cx - cx_i) * median_depth / fx,
                    (cy - cy_i) * median_depth / fy,
                    median_depth]

    raise RuntimeError(
        "无法从 result.json 获取 3D 坐标。请确保分割后导出了点云"
        "（mask_pointcloud.ply 应与 result.json 同目录）。")


def _read_ply_points(ply_path):
    """读 ASCII PLY 顶点（纯标准库）。"""
    points = []
    in_header = True
    num_vertices = 0
    with open(ply_path, "r") as f:
        for line in f:
            line = line.strip()
            if in_header:
                if line.startswith("element vertex"):
                    num_vertices = int(line.split()[-1])
                elif line == "end_header":
                    in_header = False
                continue
            if len(points) >= num_vertices:
                break
            parts = line.split()
            if len(parts) >= 3:
                try:
                    points.append([float(parts[0]), float(parts[1]),
                                   float(parts[2])])
                except ValueError:
                    continue
    return points


# ---------------------------------------------------------------------------
# 手眼变换（与 v7 robot_arm_ik.EyeToHandCalib 等价，纯标准库）
# ---------------------------------------------------------------------------
class EyeToHandCalib(object):
    """相机系 → 机器人基座系的刚体变换（4x4 齐次矩阵）。"""

    def __init__(self, matrix):
        self.T = [list(map(float, row)) for row in matrix]

    @classmethod
    def from_identity(cls):
        return cls([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])

    @classmethod
    def from_dict(cls, d):
        if "rotation" in d and "translation" in d:
            R, t = d["rotation"], d["translation"]
            T = [[float(R[0][0]), float(R[0][1]), float(R[0][2]), float(t[0])],
                 [float(R[1][0]), float(R[1][1]), float(R[1][2]), float(t[1])],
                 [float(R[2][0]), float(R[2][1]), float(R[2][2]), float(t[2])],
                 [0.0, 0.0, 0.0, 1.0]]
        elif "matrix" in d:
            T = d["matrix"]
        else:
            raise ValueError("标定文件需要 rotation+translation 或 matrix 字段")
        return cls(T)

    def transform_point(self, xyz):
        x, y, z = float(xyz[0]), float(xyz[1]), float(xyz[2])
        T = self.T
        return [T[0][0] * x + T[0][1] * y + T[0][2] * z + T[0][3],
                T[1][0] * x + T[1][1] * y + T[1][2] * z + T[1][3],
                T[2][0] * x + T[2][1] * y + T[2][2] * z + T[2][3]]


def _percentile(sorted_values, fraction):
    """线性插值分位数；输入必须已排序。"""
    if not sorted_values:
        raise ValueError("空点集")
    pos = (len(sorted_values) - 1) * fraction
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_values[lo]
    weight = pos - lo
    return sorted_values[lo] * (1.0 - weight) + sorted_values[hi] * weight


def _estimate_box_grasp_raw(points_cam, calib):
    """点云→基座系 XY 的二维 PCA，返回药盒长宽和短轴闭合方向。

    方向/显示尺寸使用1%~99%投影；抓取XY取投影边界中点，避免可见侧面
    的采样密度把点云均值拉向一侧。开口检查另用0.1%~99.9%的较宽包络。
    """
    points = []
    for point in points_cam:
        try:
            p = calib.transform_point(point)
            if all(math.isfinite(v) for v in p):
                points.append(p)
        except (TypeError, ValueError):
            continue
    if len(points) < 20:
        raise ValueError("有效点云不足 20 点，无法可靠估计药盒长宽和方向")
    mean_x = sum(p[0] for p in points) / len(points)
    mean_y = sum(p[1] for p in points) / len(points)
    xx = sum((p[0] - mean_x) ** 2 for p in points) / len(points)
    yy = sum((p[1] - mean_y) ** 2 for p in points) / len(points)
    xy = sum((p[0] - mean_x) * (p[1] - mean_y) for p in points) / len(points)
    if abs(xy) < 1e-12:
        axis_a = [1.0, 0.0] if xx >= yy else [0.0, 1.0]
    else:
        angle = 0.5 * math.atan2(2.0 * xy, xx - yy)
        axis_a = [math.cos(angle), math.sin(angle)]
    axis_b = [-axis_a[1], axis_a[0]]
    proj_a = sorted((p[0] - mean_x) * axis_a[0]
                    + (p[1] - mean_y) * axis_a[1] for p in points)
    proj_b = sorted((p[0] - mean_x) * axis_b[0]
                    + (p[1] - mean_y) * axis_b[1] for p in points)
    size_a = _percentile(proj_a, 0.99) - _percentile(proj_a, 0.01)
    size_b = _percentile(proj_b, 0.99) - _percentile(proj_b, 0.01)
    if not all(math.isfinite(v) and 0.005 < v < 1.0 for v in (size_a, size_b)):
        raise ValueError("点云估计的药盒尺寸异常：%.4f x %.4f m" % (size_a, size_b))
    if size_a >= size_b:
        long_axis, short_axis = axis_a, axis_b
        long_m, short_m = size_a, size_b
    else:
        long_axis, short_axis = axis_b, axis_a
        long_m, short_m = size_b, size_a
    close_angle = math.degrees(math.atan2(short_axis[1], short_axis[0]))
    close_angle = (close_angle + 90.0) % 180.0 - 90.0
    z_values = sorted(p[2] for p in points)
    bottom_z = _percentile(z_values, 0.01)
    top_z = _percentile(z_values, 0.99)
    height = top_z - bottom_z
    height_valid = math.isfinite(height) and 0.005 <= height <= 0.30
    mid_a = (_percentile(proj_a, 0.01) + _percentile(proj_a, 0.99)) / 2.0
    mid_b = (_percentile(proj_b, 0.01) + _percentile(proj_b, 0.99)) / 2.0
    center_xy = [mean_x + mid_a * axis_a[0] + mid_b * axis_b[0],
                 mean_y + mid_a * axis_a[1] + mid_b * axis_b[1]]
    short_projections, short_mid = ((proj_b, mid_b) if size_a >= size_b
                                    else (proj_a, mid_a))
    # 关于选定中心取较大半径：边缘分布不对称也不能只检查总宽度。
    collision_half_width = max(
        abs(_percentile(short_projections, 0.001) - short_mid),
        abs(_percentile(short_projections, 0.999) - short_mid))
    return {
        "long_m": float(long_m),
        "short_m": float(short_m),
        "long_axis_base_xy": [float(v) for v in long_axis],
        "short_axis_base_xy": [float(v) for v in short_axis],
        "close_angle_base_deg": float(close_angle),
        "center_base_xy_m": center_xy,
        "center_source": "Base XY PCA boundary midpoint 1%~99%",
        "point_mean_base_xy_m": [mean_x, mean_y],
        "collision_width_m": 2.0 * collision_half_width,
        "collision_percentile": [0.1, 99.9],
        "height_m": float(height) if height_valid else None,
        "bottom_m": float(bottom_z) if height_valid else None,
        "top_m": float(top_z) if height_valid else None,
        "height_source": ("pointcloud Base Z 1%~99%" if height_valid else
                          "unavailable: pointcloud has no reliable vertical extent"),
        "point_count": len(points),
        "projection_percentile": [1, 99],
        "source": "mask_pointcloud.ply + eye_to_hand + PCA",
    }


def _cloud_components(points, radius=0.004):
    """按实际3D距离求连通分量；4mm邻域，纯标准库，避免额外部署依赖。"""
    from collections import defaultdict, deque
    buckets = defaultdict(set)
    keys = [tuple(math.floor(v / radius) for v in p) for p in points]
    for i, key in enumerate(keys):
        buckets[key].add(i)
    seen = set()
    components = []
    radius_sq = radius * radius
    for first in range(len(points)):
        if first in seen:
            continue
        seen.add(first)
        buckets[keys[first]].discard(first)
        queue = deque([first])
        component = []
        while queue:
            i = queue.popleft()
            component.append(i)
            kx, ky, kz = keys[i]
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        pool = buckets.get((kx + dx, ky + dy, kz + dz), ())
                        linked = [j for j in pool if sum((a - b) ** 2 for a, b
                                  in zip(points[i], points[j])) <= radius_sq]
                        for j in linked:
                            pool.remove(j)
                            seen.add(j)
                            queue.append(j)
        components.append(component)
    return sorted(components, key=len, reverse=True)


def _separate_depth_outliers(points):
    """沿用原有的 3D 连通性判定，只处理异常开口包络。"""
    components = _cloud_components(points)
    largest = components[0]
    fraction = len(largest) / len(points)
    if fraction < 0.95 or len(largest) == len(points):
        raise ValueError("点云开口包络异常：未找到可可靠分离的少量噪点"
                         "（最大连续主体%.1f%%）；请重新分割/检查深度，禁止自动夹取"
                         % (fraction * 100))
    return largest, {
        "radius_m": 0.004, "raw_point_count": len(points),
        "kept_point_count": len(largest), "removed_point_count": len(points) - len(largest),
        "retained_fraction": fraction, "component_sizes": [len(c) for c in components],
    }


def measure_capture(result_path, calib):
    """335 预演和正式夹取共用。同帧 RGB-D 缺失或损坏时不静默切回 PCA。"""
    directory = os.path.dirname(os.path.abspath(result_path))
    with open(result_path, encoding="utf-8") as f:
        data = json.load(f)
    if not (data.get("box_measurement") or os.path.exists(os.path.join(directory, "mask_binary.png"))
            or os.path.exists(os.path.join(directory, "depth_raw.png"))):
        return None  # 兼容只有 PLY 的旧记录

    import box_measurement as measurement
    xyz, mask, intr = measurement.read_capture(directory)
    if data.get("image_size") and list(mask.shape[::-1]) != data["image_size"]:
        raise ValueError("Mask 尺寸与 result.json 不一致，请核对同帧文件")
    box, base = measurement.measure_box(xyz, mask, calib.T, intr)
    width = measurement.opening_width(box, base)
    if width > box["short_m"] * 1.25:
        largest, stats = _separate_depth_outliers(base.tolist())
        stats["raw_collision_width_m"] = width
        width = measurement.opening_width(box, base[largest])
        if width > box["short_m"] * 1.25:
            raise ValueError("去除分离噪点后开口包络仍异常，请重新取图，禁止自动夹取")
        box["depth_outlier_filter"] = stats
    box["collision_width_m"] = width
    box["collision_percentile"] = [0.1, 99.9]
    return box


def estimate_box_grasp(points_cam, calib):
    """先估计几何；仅在外层包络显著异常时检查少量不连续深度噪点。

    正常点云保持原计算，避免改变已验证的抓取中心和角度。若包络宽度比
    1%~99%短边大25%以上，用3D连通性检查；主体至少占95%才可剔除
    其余分离点。失败时拒绝，绝不直接把包络裁到夹爪开口上限。
    """
    points = []
    for p in points_cam:
        try:
            xyz = [float(p[i]) for i in range(3)]
            if all(math.isfinite(v) for v in xyz):
                points.append(xyz)
        except (TypeError, ValueError, IndexError):
            continue
    raw = _estimate_box_grasp_raw(points, calib)
    if raw["collision_width_m"] <= raw["short_m"] * 1.25:
        return raw
    largest, stats = _separate_depth_outliers(points)
    clean = _estimate_box_grasp_raw([points[i] for i in largest], calib)
    if clean["collision_width_m"] > clean["short_m"] * 1.25:
        raise ValueError("去除分离噪点后开口包络仍异常，请重新取图，禁止自动夹取")
    clean["depth_outlier_filter"] = {
        **stats,
        "raw_long_m": raw["long_m"], "raw_short_m": raw["short_m"],
        "raw_collision_width_m": raw["collision_width_m"],
        "raw_close_angle_base_deg": raw["close_angle_base_deg"],
    }
    clean["source"] += " + disconnected depth outlier check"
    return clean


def parse_approach(text):
    """解析接近方向：top / keep / x,y,z 向量。返回 ('top'|'keep'|'vec', 向量)。"""
    if not text:
        return "top", None
    t = text.strip().lower()
    if t in ("top", "上方", "垂直"):
        return "top", None
    if t in ("keep", "current", "保持"):
        return "keep", None
    vals = []
    try:
        for v in text.replace("，", ",").split(","):
            vals.append(float(v))
    except ValueError:
        raise ValueError("--approach 需为 top/keep 或 x,y,z，收到: %r" % text)
    if len(vals) != 3 or math.sqrt(sum(v * v for v in vals)) < 1e-9:
        raise ValueError("--approach 需要 3 个非零数，收到: %r" % text)
    # GUI 默认的 0,0,1 保持原来的向量模式，不再转换为 top；
    # 因而继续使用原姿态 RX=180、RY=0、RZ=90，避免引入额外姿态变化。
    return "vec", vals


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="计算目标基座系坐标并写入 pending_target.json（Elfin 路线 A）")
    parser.add_argument("result_json", help="result.json 文件路径")
    parser.add_argument("--dry-run", action="store_true",
                        help="仅计算和显示，不写 pending_target.json")
    parser.add_argument("--standoff", type=float, default=None,
                        help="调试用：法兰 TCP 距目标距离（米）；正常运行不传，"
                             "工具长度和悬停高度均读 config_elfin.json")
    parser.add_argument("--config", default=DEFAULT_CONFIG,
                        help="机械臂配置文件 [默认同目录 config_elfin.json]")
    parser.add_argument("--approach", default=None,
                        help="接近方向: top（默认，正上方）/ keep（保持当前姿态）/ x,y,z 向量")
    parser.add_argument("--calib", default=os.path.join(HERE, "eye_to_hand.json"),
                        help="手眼标定文件 [默认 eye_to_hand.json]")
    parser.add_argument("--pending", default=PENDING_PATH,
                        help="pending_target.json 输出路径")
    parser.add_argument("--action", choices=["hover", "grasp"], default="hover",
                        help="hover=仅到悬停点；grasp=由常驻控制器执行夹取/悬停核对")
    parser.add_argument("--confirm-descent", action="store_true",
                        help="仅GUI在悬停方向核对成功后传入：本次任务放行下降，不改写配置")
    parser.add_argument("--t0", type=float, default=None,
                        help="链路计时起点（epoch 秒，GUI 的'开始搜索'时刻）")
    args = parser.parse_args(argv)
    t_proc_start = time.time()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if args.confirm_descent and args.action != "grasp":
        print("❌ --confirm-descent 只允许用于 action=grasp")
        return 1

    actual_version = getattr(geometry_api, "GEOMETRY_VERSION", "legacy-tip-clearance")
    if actual_version != EXPECTED_GEOMETRY_VERSION:
        print("❌ 抓取代码版本混用：grasp_geometry.py 是旧版(%s)，当前需要 %s"
              % (actual_version, EXPECTED_GEOMETRY_VERSION))
        print("   实际加载文件: %s" % os.path.abspath(geometry_api.__file__))
        print("   请同步 haoranv1 的 grasp_geometry.py，并重启 GUI 和常驻控制器")
        return 1

    calib_path = os.path.join(HERE, args.calib)
    if not os.path.exists(args.calib) and os.path.exists(calib_path):
        args.calib = calib_path
    if not os.path.exists(args.calib):
        print("❌ 标定文件不存在: %s（重标定后命名为 eye_to_hand.json，"
              "并写入 \"robot\": \"%s\" 字段）" % (args.calib, CALIB_ROBOT_TAG))
        return 3
    if not os.path.exists(args.result_json):
        print("❌ 文件不存在: %s" % args.result_json)
        return 1

    try:
        with open(args.config, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        geometry = get_grasp_geometry(cfg)
        print("[发布] action=%s（%s）；目标文件=%s"
              % (args.action, "完整夹取" if args.action == "grasp" else "仅悬停",
                 os.path.abspath(args.pending)))
        if args.confirm_descent:
            print("[二次确认] 本次任务已请求放行下降；仍须重新计算计划并复核实际悬停姿态，"
                  "不会修改 config_elfin.json")
        tool_z_offset = geometry["tool_z_offset_m"]
        standoff = (geometry["standoff_m"] if args.standoff is None
                    else float(args.standoff))
        hover_m = standoff - tool_z_offset
        if not math.isfinite(standoff) or hover_m <= 0.0:
            raise ValueError("standoff 必须大于工具补偿，且爪尖悬停高度必须为正数")
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
        print("❌ 读取抓取配置或高度参数失败: %s" % exc)
        return 1

    # ---- 标定防呆：必须是 Elfin 现场重标过的外参 ----------------------
    with open(args.calib, "r", encoding="utf-8") as f:
        calib_data = json.load(f)
    calib_robot = str(calib_data.get("robot", "")).lower()
    if calib_robot != CALIB_ROBOT_TAG:
        print("❌ 标定防呆：eye_to_hand.json 的 robot 字段 = %r，"
              "需要 %r（Elfin E05 现场重标定后写入）。" % (calib_robot, CALIB_ROBOT_TAG))
        print("   拿旧现场（如 CS63）的外参直接驱动 Elfin 会指到错误位置。")
        print("   重标定流程见 README；若明确要试跑，可临时在标定文件加 "
              "\"robot\": \"%s\"。" % CALIB_ROBOT_TAG)
        return 3
    calib = EyeToHandCalib.from_dict(calib_data)

    print("📂 读取: %s" % args.result_json)
    ply_path = os.path.join(os.path.dirname(os.path.abspath(args.result_json)),
                            "mask_pointcloud.ply")
    box_grasp = None
    xyz_base = None
    try:
        if args.action == "grasp":
            box_grasp = measure_capture(args.result_json, calib)
        if box_grasp is not None:
            xyz_base = box_grasp["center_base_xy_m"] + [box_grasp["top_m"]]
            # 正交刚体变换的逆变换，确保两套坐标描述的是同一个盒顶中心。
            xyz_cam = [sum(calib.T[j][i] * (xyz_base[j] - calib.T[j][3])
                           for j in range(3)) for i in range(3)]
            print("📐 335 盒顶测量：最大连通域 + 内圈估面 + 四边 RANSAC/Huber；"
                  "开口检查 %.2f mm" % (box_grasp["collision_width_m"] * 1000))
        else:
            xyz_cam = load_mask_center_3d(args.result_json)
            xyz_base = calib.transform_point(xyz_cam)
            if os.path.exists(ply_path):
                box_grasp = estimate_box_grasp(_read_ply_points(ply_path), calib)
        print("🎯 相机系目标: (%.4f, %.4f, %.4f) m" % tuple(xyz_cam))
        print("🤖 基座系表面点: (%.4f, %.4f, %.4f) m" % tuple(xyz_base))
        if box_grasp is not None:
            filtering = box_grasp.get("depth_outlier_filter")
            if filtering:
                print("🧹 深度包络检查：原%d点，保留主体%d点，剔除%d个分离点；开口检查宽度 %.2f→%.2f mm"
                      % (filtering["raw_point_count"], filtering["kept_point_count"],
                         filtering["removed_point_count"],
                         filtering["raw_collision_width_m"] * 1000,
                         box_grasp["collision_width_m"] * 1000))
            print("📦 药盒长边 %.1f mm；短边 %.1f mm；点云 %d 点"
                  % (box_grasp["long_m"] * 1000.0,
                     box_grasp["short_m"] * 1000.0, box_grasp["point_count"]))
            if box_grasp.get("height_m") is not None:
                print("📏 盒高估计 %.1f mm；来源=%s"
                      % (box_grasp["height_m"] * 1000.0, box_grasp["height_source"]))
            print("🧭 短轴闭合方向: Base XY 角度 %.1f°，向量 %s"
                  % (box_grasp["close_angle_base_deg"],
                     ["%.4f" % v for v in box_grasp["short_axis_base_xy"]]))
    except (ImportError, OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
        print("❌ 目标测量失败: %s" % exc)
        if args.action == "grasp" or xyz_base is None:
            return 2
        box_grasp = None
    if args.action == "grasp" and (box_grasp is None or box_grasp.get("height_m") is None):
        print("❌ 缺少完整盒体尺寸，请重新拍摄包含盒体和周围桌面的 RGB-D 图像")
        return 2

    try:
        mode, vec = parse_approach(args.approach)
    except ValueError as exc:
        print("❌ %s" % exc)
        return 1

    # ★ 示教器格式（top 接近方向的悬停点，供断联时手动补输；单位 mm/°）
    hover = [xyz_base[0] * 1000.0, xyz_base[1] * 1000.0,
             (xyz_base[2] + standoff) * 1000.0]
    print("🧰 使用 TCP: %s；工具 Z 补偿 %.3f m；爪尖悬停 %.3f m"
          % (cfg.get("robot", {}).get("tcp_name", "TCP"), tool_z_offset, hover_m))
    print("📏 法兰/工具 standoff: %.3f m" % standoff)
    print()
    print("=== 基座系（Elfin，top 接近方向参考值） ===")
    print("  表面点 mm = %.1f, %.1f, %.1f" % tuple(v * 1000.0 for v in xyz_base))
    print("★ 悬停点 (X, Y, Z, RX, RY, RZ) mm/°:")
    print("    %.1f, %.1f, %.1f, 180, 0, 0" % tuple(hover))

    payload = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "source_result": os.path.abspath(args.result_json),
        "target_cam_m": [round(v, 6) for v in xyz_cam],
        "target_base_m": [round(v, 6) for v in xyz_base],
        "standoff_m": float(standoff),
        "hover_m": float(hover_m),
        "tool_z_offset_m": float(tool_z_offset),
        "tcp_name": str(cfg.get("robot", {}).get("tcp_name", "TCP")),
        "action": args.action,
        "descent_confirmed": bool(args.confirm_descent),
        "box_grasp": box_grasp,
        "approach": {"mode": mode, "vector": vec},
        "calib_file": os.path.abspath(args.calib),
        "config_file": os.path.abspath(args.config),
        "grasp_config_signature": geometry_api.grasp_config_signature(cfg),
    }
    if args.action == "grasp":
        print("\n[预计夹取] 正式目标的完整执行计划（仅计算，尚未运动）:")
        try:
            from grasp_target import prepare_grasp, print_grasp_plan
            expected_plan = prepare_grasp(payload, cfg, require_box=True)
            descend_speed = float(cfg.get("gripper", {}).get("descend_speed_mm_s", 20.0))
            print_grasp_plan(expected_plan, cfg, descend_speed)
        except (ImportError, KeyError, TypeError, ValueError) as exc:
            print("❌ 预计夹取计划校验失败：%s；未写入正式目标" % exc)
            return 2
    if args.dry_run:
        print("🔍 Dry-run 模式，不写 pending_target.json")
        return 0
    t_done = time.time()
    payload["timing"] = {
        "t0_search": args.t0,                       # GUI 搜索开始（无则 None）
        "t_publish_done": t_done,                   # 终点坐标得出时刻
        "publish_elapsed_ms": round((t_done - t_proc_start) * 1000.0, 1),
    }
    tmp = args.pending + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    os.replace(tmp, args.pending)      # 原子写，控制器不会读到半个文件
    print("📤 已写入 %s（等待 elfin_point_controller 执行）" % args.pending)
    print("⏱ publish_target 计算 %.0f ms（终点坐标已得出）"
          % ((t_done - t_proc_start) * 1000.0))
    if args.t0:
        print("⏱ 阶段1 搜索开始→坐标得出: %.2f s" % (t_done - args.t0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
