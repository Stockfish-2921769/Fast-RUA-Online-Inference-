#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""离线复算夹取方向；不导入机器人接口，不发布目标，不改配置。

python3 inspect_grasp_angle.py results/20261208_085004/result.json
可选 --aligned-rz：盒子原位不动、人工转至对齐后的示教器 RZ。
输出的补偿只是该姿态下的残差，不能据此区分安装角和手眼标定偏航。
"""
import argparse
import json
import math
from pathlib import Path

import publish_target as pt


def line_delta(a, b):
    """无向直线的有符号角差，范围 [-90,90)。"""
    return (float(a) - float(b) + 90.0) % 180.0 - 90.0


def minimum_rectangle(points_xy):
    """凸包边逐一求最小面积包围矩形；与 PCA 独立，供交叉检查。

    不是鲁棒真值：离群点和缺失边缘也能影响凸包。
    """
    points = sorted(set((float(p[0]), float(p[1])) for p in points_xy))
    if len(points) < 3:
        raise ValueError("至少需要三个不同的 XY 点")

    def cross(o, a, b):
        return (a[0]-o[0])*(b[1]-o[1]) - (a[1]-o[1])*(b[0]-o[0])

    def half(seq):
        h = []
        for p in seq:
            while len(h) >= 2 and cross(h[-2], h[-1], p) <= 0:
                h.pop()
            h.append(p)
        return h

    hull = half(points)[:-1] + half(reversed(points))[:-1]
    if len(hull) < 3:
        raise ValueError("XY 点共线，无法估计矩形")
    best = None
    for i, p in enumerate(hull):
        q = hull[(i+1) % len(hull)]
        angle = math.atan2(q[1]-p[1], q[0]-p[0])
        c, s = math.cos(angle), math.sin(angle)
        a = [x*c+y*s for x, y in hull]
        b = [-x*s+y*c for x, y in hull]
        da, db = max(a)-min(a), max(b)-min(b)
        candidate = (da*db, angle, da, db)
        if best is None or candidate[0] < best[0]:
            best = candidate
    area, angle, da, db = best
    close = math.degrees(angle) + (90.0 if da >= db else 0.0)
    return {"long_m": max(da, db), "short_m": min(da, db),
            "close_angle_base_deg": line_delta(close, 0), "area_m2": area}


def offset_candidate(close_angle, local_axis, aligned_rz):
    if local_axis not in ("x", "y"):
        raise ValueError("jaw_close_local_axis 必须为 x 或 y")
    if not all(math.isfinite(float(v)) for v in (close_angle, aligned_rz)):
        raise ValueError("角度必须是有限数值")
    return line_delta(aligned_rz, close_angle + (90 if local_axis == "y" else 0))


def inspect(result_path, calib_path, config_path, aligned_rz=None):
    points_cam = pt._read_ply_points(Path(result_path).parent / "mask_pointcloud.ply")
    calib_data = json.loads(Path(calib_path).read_text(encoding="utf-8"))
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    calib = pt.EyeToHandCalib.from_dict(calib_data)
    if not points_cam or not all(math.isfinite(v) for p in points_cam for v in p):
        raise ValueError("点云为空或包含非有限坐标")
    box = pt.estimate_box_grasp(points_cam, calib)
    points = [calib.transform_point(p) for p in points_cam]
    rect = minimum_rectangle(points)
    grip = cfg.get("gripper", {})
    axis = grip.get("jaw_close_local_axis", "x")
    if axis not in ("x", "y"):
        raise ValueError("jaw_close_local_axis 必须为 x 或 y")
    offset = float(grip.get("jaw_rz_offset_deg", 0))
    expected = box["close_angle_base_deg"] + (90 if axis == "y" else 0) + offset
    report = {
        "result_path": str(Path(result_path).resolve()),
        "calib_path": str(Path(calib_path).resolve()),
        "calib_meta": calib_data.get("_meta"),
        "pca": box, "minimum_rectangle": rect,
        "pca_rectangle_difference_deg": abs(line_delta(box["close_angle_base_deg"], rect["close_angle_base_deg"])),
        "jaw_close_local_axis": axis, "configured_offset_deg": offset,
        "expected_rz_mod180_deg": line_delta(expected, 0),
        "upper_cloud_checks": [],
        "interpretation": "两种点云算法一致只能说明内部一致，不能排除手眼偏航、夹爪安装角或相机模型误差。机械臂回读到位误差不等于实物对齐误差。",
    }
    # 分层复算，检查侧面点是否显著改变 PCA；不作为替代抓取算法。
    zs = sorted(p[2] for p in points)
    for percentile in (0.3, 0.5, 0.7):
        cutoff = pt._percentile(zs, percentile)
        subset = [cam for cam, base in zip(points_cam, points) if base[2] >= cutoff]
        item = {"base_z_cutoff_percentile": percentile, "point_count": len(subset)}
        if len(subset) >= 20:
            item["close_angle_base_deg"] = pt.estimate_box_grasp(subset, calib)["close_angle_base_deg"]
        report["upper_cloud_checks"].append(item)
    if aligned_rz is not None:
        candidate = offset_candidate(box["close_angle_base_deg"], axis, aligned_rz)
        report["manual_alignment"] = {
            "aligned_rz_deg": aligned_rz,
            "total_offset_candidate_deg": candidate,
            "change_from_config_deg": line_delta(candidate, offset),
            "note": "仅当盒子未移动、同一TCP/Base且RX=±180、RY=0时有效。至少在三个盒子角度/位置复测；该值尚未写入配置。",
        }
    return report


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_json")
    parser.add_argument("--calib", default=str(here / "eye_to_hand.json"))
    parser.add_argument("--config", default=str(here / "config_elfin.json"))
    parser.add_argument("--aligned-rz", type=float)
    parser.add_argument("--output", help="可选诊断 JSON；不写 pending_target")
    args = parser.parse_args()
    report = inspect(args.result_json, args.calib, args.config, args.aligned_rz)
    content = json.dumps(report, ensure_ascii=False, indent=2)
    print(content)
    if args.output:
        Path(args.output).write_text(content + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
