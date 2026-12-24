# -*- coding: utf-8 -*-
"""路线 A 离线测试：变换单测 + publish_target CLI + mock 控制器全链路。

用法::

    python tests/test_route_a.py

不接真机、不接相机——3D 数据用伪造的 result.json，机械臂用假控制器。
"""

from __future__ import annotations

import ast
import contextlib
import io
import importlib.util
import json
import math
import os
import shutil
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
VISION = os.path.dirname(HERE)
ROOT = os.path.dirname(VISION)
ELFIN_HOME = os.path.join(ROOT, "elfin_jetson")

sys.path.insert(0, VISION)
sys.path.insert(0, os.path.join(ELFIN_HOME, "tools"))
sys.path.insert(0, ELFIN_HOME)

import publish_target as pt                     # noqa: E402
import elfin_point_controller as ctrl           # noqa: E402
import grasp_target as gt                       # noqa: E402
import gripper as pgi                           # noqa: E402
from elfin import ElfinRobot                    # noqa: E402
from mock_controller import MockController      # noqa: E402

PASSED = []


def check(name, condition, detail=""):
    if not condition:
        raise AssertionError("FAILED: %s %s" % (name, detail))
    PASSED.append(name)
    print("  ok  %s" % name)


def approx(a, b, tol=1e-6):
    return all(abs(x - y) <= tol for x, y in zip(a, b))


# ---------------------------------------------------------------------------
def test_calib():
    print("[1] 手眼变换")
    ident = pt.EyeToHandCalib.from_identity()
    check("单位阵不变换", approx(ident.transform_point([0.1, 0.2, 0.3]),
                                 [0.1, 0.2, 0.3]))

    # 绕 Z 转 90° + 平移 (0.5, 0, 0)：x→y, y→-x
    calib = pt.EyeToHandCalib.from_dict({
        "rotation": [[0, -1, 0], [1, 0, 0], [0, 0, 1]],
        "translation": [0.5, 0.0, 0.0],
    })
    check("旋转+平移", approx(calib.transform_point([1.0, 0.0, 0.2]),
                              [0.5, 1.0, 0.2]))

    calib2 = pt.EyeToHandCalib.from_dict({
        "matrix": [[1, 0, 0, 1], [0, 1, 0, 2], [0, 0, 1, 3], [0, 0, 0, 1]]})
    check("matrix 字段", approx(calib2.transform_point([0, 0, 0]), [1, 2, 3]))


def test_approach():
    print("[2] 接近方向解析")
    check("缺省=top", pt.parse_approach(None) == ("top", None))
    check("top", pt.parse_approach("top") == ("top", None))
    check("keep", pt.parse_approach("keep") == ("keep", None))
    check("GUI 默认 0,0,1 保持原向量", pt.parse_approach("0, 0, 1") == ("vec", [0.0, 0.0, 1.0]))
    mode, vec = pt.parse_approach("1, 0, 1")
    check("一般向量", mode == "vec" and approx(vec, [1, 0, 1]))
    for bad in ("abc", "1,2", "0,0,0"):
        try:
            pt.parse_approach(bad)
            raise AssertionError("应拒绝 %r" % bad)
        except ValueError:
            pass
    check("非法输入被拒", True)


def test_hover_pose():
    print("[3] 悬停位姿")
    target = [0.30, -0.10, 0.05]
    hover = ctrl.compute_hover_pose(target, 0.03, {"mode": "top"}, None)
    check("top 按 standoff 在目标上方悬停 30mm",
          approx(hover[:3], [300.0, -100.0, 80.0], 1e-3))
    check("top 姿态 RX=180", approx(hover[3:], [180.0, 0.0, 0.0], 1e-6))

    hover2 = ctrl.compute_hover_pose(
        target, 0.15, {"mode": "keep"}, [400, 0, 400, 170, 5, -10])
    check("keep 保持当前姿态", approx(hover2[3:], [170.0, 5.0, -10.0], 1e-6))

    hover3 = ctrl.compute_hover_pose(target, 0.10,
                                     {"mode": "vec", "vector": [0, 0, 1]}, None)
    check("vec[0,0,1] 位置", approx(hover3[:3], [300.0, -100.0, 150.0], 1e-3))
    check("vec[0,0,1] 姿态=工具朝下(RX=180)",
          approx(hover3[3:], [180.0, 0.0, 90.0], 1e-6))

    # 斜向向量：位置沿向量退 standoff
    v = [0, 1, 1]
    n = math.sqrt(2)
    hover4 = ctrl.compute_hover_pose(target, 0.1, {"mode": "vec", "vector": v}, None)
    check("斜向 vec 位置", approx(hover4[:3],
          [300.0, -100.0 + 100.0 / n, 50.0 + 100.0 / n], 1e-3))


def test_extract_3d(tmp):
    print("[4] 3D 提取三级回退")
    # a) pointcloud_center 字段
    rj = os.path.join(tmp, "result.json")
    with open(rj, "w", encoding="utf-8") as f:
        json.dump({"pointcloud_center": {"x": 0.1, "y": -0.2, "z": 0.6}}, f)
    check("pointcloud_center", approx(pt.load_mask_center_3d(rj), [0.1, -0.2, 0.6]))

    # b) PLY 均值
    with open(rj, "w", encoding="utf-8") as f:
        json.dump({"mask": {"center": [300, 200]}, "image_size": [640, 480]}, f)
    with open(os.path.join(tmp, "mask_pointcloud.ply"), "w") as f:
        f.write("ply\nformat ascii 1.0\nelement vertex 2\n"
                "property float x\nproperty float y\nproperty float z\n"
                "end_header\n0 0 0.5\n0.1 0 0.7\n")
    check("PLY 均值", approx(pt.load_mask_center_3d(rj), [0.05, 0.0, 0.6], 1e-9))

    # c) 2D + CSV 中位深度 + 内参反投影
    os.remove(os.path.join(tmp, "mask_pointcloud.ply"))
    with open(os.path.join(tmp, "mask_pixel_depth.csv"), "w") as f:
        f.write("x,y,depth_mm\n10,20,900\n30,40,700\n50,60,800\n")
    with open(os.path.join(tmp, "camera_params.json"), "w") as f:
        json.dump({"rgb": {"fx": 500.0, "fy": 500.0, "cx": 320.0, "cy": 240.0}}, f)
    got = pt.load_mask_center_3d(rj)
    # 中位深度 0.8m；中心(300,200)
    expect = [(300 - 320) * 0.8 / 500, (200 - 240) * 0.8 / 500, 0.8]
    check("CSV 反投影", approx(got, expect, 1e-9))

    # 昨日 10cm 问题的典型伪内参必须拒绝，不能继续反投影。
    with open(os.path.join(tmp, "camera_params.json"), "w") as f:
        json.dump({"rgb": {"fx": 342.5, "fy": 456.7,
                            "cx": 325.0, "cy": 240.0,
                            "width": 640, "height": 480}}, f)
    try:
        pt.load_mask_center_3d(rj)
        raise AssertionError("伪内参应被拒绝")
    except RuntimeError as exc:
        check("非等比伪内参拒绝", "fx/fy" in str(exc))
    os.remove(os.path.join(tmp, "camera_params.json"))
    try:
        pt.load_mask_center_3d(rj)
        raise AssertionError("缺少内参应被拒绝")
    except RuntimeError as exc:
        check("缺少内参拒绝像素当米", "camera_params.json" in str(exc))


def test_publish_cli(tmp):
    print("[5] publish_target CLI（含防呆）")
    # 伪造 result.json + 有效标定
    rj = os.path.join(tmp, "result.json")
    with open(rj, "w", encoding="utf-8") as f:
        json.dump({"pointcloud_center": {"x": 0.1, "y": 0.0, "z": 0.5}}, f)
    calib = os.path.join(tmp, "calib_ok.json")
    with open(calib, "w", encoding="utf-8") as f:
        json.dump({"robot": "elfin_e05",
                   "rotation": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                   "translation": [0.2, 0.1, 0.0]}, f)
    pending = os.path.join(tmp, "pending_target.json")
    publish_cfg = os.path.join(tmp, "publish_config.json")
    with open(publish_cfg, "w", encoding="utf-8") as f:
        json.dump({"robot": {"tcp_name": "TCP", "flange_to_tip_m": 0.10,
                             "tip_hover_m": 0.03}}, f)
    rc = pt.main([rj, "--calib", calib, "--pending", pending,
                  "--config", publish_cfg])
    check("正常落盘 rc=0", rc == 0)
    with open(pending, "r", encoding="utf-8") as f:
        payload = json.load(f)
    check("基座系=相机系+平移",
          approx(payload["target_base_m"], [0.3, 0.1, 0.5], 1e-6))
    check("standoff/approach 透传（法兰 TCP 默认 0.13 m）",
          payload["standoff_m"] == 0.13 and payload["approach"]["mode"] == "top")
    check("目标记录 TCP 与 3cm 悬停",
          payload["tcp_name"] == "TCP" and payload["hover_m"] == 0.03
          and payload["tool_z_offset_m"] == 0.10)

    # 只改 tcp_name，发布器必须自动切换 TCP_1 高度且忽略法兰补偿。
    with open(publish_cfg, "r", encoding="utf-8") as f:
        tcp1_cfg_data = json.load(f)
    tcp1_cfg_data["robot"]["tcp_name"] = "TCP_1"
    tcp1_cfg = os.path.join(tmp, "publish_config_tcp1.json")
    with open(tcp1_cfg, "w", encoding="utf-8") as f:
        json.dump(tcp1_cfg_data, f)
    pending_tcp1 = os.path.join(tmp, "pending_target_tcp1.json")
    rc = pt.main([rj, "--calib", calib, "--pending", pending_tcp1,
                  "--config", tcp1_cfg])
    with open(pending_tcp1, "r", encoding="utf-8") as f:
        payload_tcp1 = json.load(f)
    check("只改 tcp_name 即正确发布 TCP_1 目标",
          rc == 0 and payload_tcp1["tcp_name"] == "TCP_1"
          and payload_tcp1["tool_z_offset_m"] == 0.0
          and payload_tcp1["standoff_m"] == 0.03
          and payload_tcp1["hover_m"] == 0.03)

    # 防呆：robot 字段不对 → rc=3
    calib_bad = os.path.join(tmp, "calib_bad.json")
    with open(calib_bad, "w", encoding="utf-8") as f:
        json.dump({"robot": "cs63",
                   "rotation": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                   "translation": [0, 0, 0]}, f)
    check("旧标定防呆 rc=3",
          pt.main([rj, "--calib", calib_bad, "--pending", pending]) == 3)


def _test_box(height=0.04, top=0.05):
    return {"long_m": 0.12, "short_m": 0.04, "close_angle_base_deg": 0.0,
            "height_m": height, "bottom_m": top - height, "top_m": top,
            "height_source": "offline test"}


def test_grasp_dry_run(tmp):
    print("[6] 法兰 TCP + 原 0,0,1 + 盒侧中点抓取 dry-run")
    custom = {"robot": {"tcp_name": "TCP", "flange_to_tip_m": 0.173,
                         "tip_hover_m": 0.041}}
    geometry = pt.get_grasp_geometry(custom)
    check("工具长度与悬停可独立配置",
          geometry["standoff_m"] == 0.214 and geometry["hover_m"] == 0.041)
    config_path = os.path.join(tmp, "grasp_config.json")
    cfg = {"robot": {"tcp_name": "TCP", "flange_to_tip_m": 0.10,
                     "tip_hover_m": 0.03},
           "gripper": {"effective_length_m": 0.027, "groove_from_tip_m": 0.054,
                       "safety_margin_max_m": 0.003,
                       "safety_margin_ratio": 0.10}}
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(cfg, f)
    check("配置选取法兰 TCP", cfg["robot"]["tcp_name"] == "TCP")
    check("法兰到爪尖 Z 补偿 0.10m", cfg["robot"]["flange_to_tip_m"] == 0.10)

    pending = os.path.join(tmp, "grasp_pending.json")
    with open(pending, "w", encoding="utf-8") as f:
        json.dump({"target_base_m": [0.30, -0.10, 0.05],
                   "box_grasp": _test_box(),
                   "approach": {"mode": "vec", "vector": [0, 0, 1]}}, f)
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        rc = gt.main(["--config", config_path, "--pending", pending, "--dry-run"])
    text = output.getvalue()
    check("原 0,0,1 可执行盒侧中点 dry-run",
          rc == 0 and "使用 TCP:  TCP" in text)
    check("法兰悬停180mm、实测指面对应抓取116.5mm",
          "悬停点 Z: 180.0" in text and "抓取点 Z: 116.5" in text)
    check("40mm盒高使用完整27mm指面并居中",
          "盒高: 40.0 mm" in text and "本次使用 27.0 mm" in text
          and "盒侧中点 Z: 30.0" in text and "凹面高于盒顶: 20.5 mm" in text)
    check("爪尖预计悬停30mm", "爪尖预计高 0.030 m" in text)
    check("法兰 TCP 盒侧中点抓取下降63.5mm", "下降深度: 63.5 mm" in text)

    # 只改 tip_hover_m：抓取点不变，下降量随悬停高度自动更新。
    custom_cfg = json.loads(json.dumps(cfg))
    custom_cfg["robot"]["tip_hover_m"] = 0.041
    custom_config = os.path.join(tmp, "grasp_config_hover_only.json")
    with open(custom_config, "w", encoding="utf-8") as f:
        json.dump(custom_cfg, f)
    with open(pending, "w", encoding="utf-8") as f:
        json.dump({"target_base_m": [0.30, -0.10, 0.05],
                   "standoff_m": 0.141, "hover_m": 0.041,
                   "tool_z_offset_m": 0.10, "tcp_name": "TCP",
                   "box_grasp": _test_box(),
                   "approach": {"mode": "vec", "vector": [0, 0, 1]}}, f)
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        rc = gt.main(["--config", custom_config, "--pending", pending, "--dry-run"])
    text = output.getvalue()
    check("只改 tip_hover_m 即同步更新悬停和下降量",
          rc == 0 and "悬停点 Z: 191.0" in text
          and "抓取点 Z: 116.5" in text and "下降深度: 74.5 mm" in text
          and "爪尖预计高 0.041 m" in text)

    # 只改 flange_to_tip_m：实际爪尖位置不变，法兰命令 Z 自动重算。
    tool_cfg = json.loads(json.dumps(cfg))
    tool_cfg["robot"]["flange_to_tip_m"] = 0.17
    tool_config = os.path.join(tmp, "grasp_config_tool_only.json")
    with open(tool_config, "w", encoding="utf-8") as f:
        json.dump(tool_cfg, f)
    with open(pending, "w", encoding="utf-8") as f:
        json.dump({"target_base_m": [0.30, -0.10, 0.05],
                   "standoff_m": 0.20, "hover_m": 0.03,
                   "tool_z_offset_m": 0.17, "tcp_name": "TCP",
                   "box_grasp": _test_box(),
                   "approach": {"mode": "vec", "vector": [0, 0, 1]}}, f)
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        rc = gt.main(["--config", tool_config, "--pending", pending, "--dry-run"])
    text = output.getvalue()
    check("只改 flange_to_tip_m 即自动重算工具补偿和法兰抓取Z",
          rc == 0 and "工具 Z 补偿: 0.170 m" in text
          and "悬停点 Z: 250.0" in text and "抓取点 Z: 186.5" in text
          and "爪尖预计高 0.030 m" in text and "下降深度: 63.5 mm" in text)

    # 只改 tcp_name：TCP_1 由控制器补偿，Python 不重复加法兰补偿。
    tcp1_cfg = json.loads(json.dumps(cfg))
    tcp1_cfg["robot"]["tcp_name"] = "TCP_1"
    tcp1_config = os.path.join(tmp, "grasp_config_tcp1.json")
    with open(tcp1_config, "w", encoding="utf-8") as f:
        json.dump(tcp1_cfg, f)
    with open(pending, "w", encoding="utf-8") as f:
        json.dump({"target_base_m": [0.30, -0.10, 0.05],
                   "standoff_m": 0.03, "hover_m": 0.03,
                   "tool_z_offset_m": 0.0, "tcp_name": "TCP_1",
                   "box_grasp": _test_box(),
                   "approach": {"mode": "vec", "vector": [0, 0, 1]}}, f)
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        rc = gt.main(["--config", tcp1_config, "--pending", pending, "--dry-run"])
    text = output.getvalue()
    check("只改 tcp_name 即正确生成 TCP_1 盒侧中点抓取计划",
          rc == 0 and "使用 TCP:  TCP_1" in text
          and "工具 Z 补偿: 0.000 m" in text and "悬停点 Z: 80.0" in text
          and "抓取点 Z: 16.5" in text and "下降深度: 63.5 mm" in text)

    # 旧 tip_clearance 不得静默沿用旧的“爪尖离盒面1cm”逻辑。
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        rc = gt.main(["--config", tcp1_config, "--pending", pending,
                      "--tip-clearance", "0.01", "--dry-run"])
    check("旧 tip_clearance 参数明确拒绝",
          rc == 1 and "已弃用" in output.getvalue())

    # 旧目标只有 standoff，没有 hover_m，不能继续按旧高度执行。
    with open(pending, "w", encoding="utf-8") as f:
        json.dump({"target_base_m": [0.30, -0.10, 0.05],
                   "standoff_m": 0.15,
                   "approach": {"mode": "vec", "vector": [0, 0, 1]}}, f)
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        rc = gt.main(["--config", config_path, "--pending", pending, "--dry-run"])
    check("旧目标格式拒绝执行", rc == 1 and "旧格式" in output.getvalue())


def _grasp_fixture(close_angle=-60.0):
    """生成完整的新格式目标；仅用于离线计算和假机械臂测试。"""
    cfg = {
        "robot": {"tcp_name": "TCP_1", "flange_to_tip_m": 0.17,
                  "tip_hover_m": 0.03},
        "motion": {"override_percent": 20},
        "app": {"speed_line": 40.0},
        "gripper": {"max_opening_m": 0.08, "jaw_close_local_axis": "y",
                    "effective_length_m": 0.027, "groove_from_tip_m": 0.054,
                    "safety_margin_max_m": 0.003, "safety_margin_ratio": 0.10,
                    "force": 40, "speed": 50, "grasp_check_min_pos": 50,
                    "open_min_pos": 900, "home_before_grasp": False,
                    "jaw_rz_offset_deg": 0.0, "alignment_tolerance_deg": 2.0,
                    "alignment_check_only": False},
    }
    payload = {
        "target_base_m": [0.30, -0.10, 0.05],
        "standoff_m": 0.03, "hover_m": 0.03, "tool_z_offset_m": 0.0,
        "tcp_name": "TCP_1", "action": "grasp",
        "approach": {"mode": "vec", "vector": [0, 0, 1]},
        "box_grasp": {
            "long_m": 0.12, "short_m": 0.04,
            "long_axis_base_xy": [0.5, 0.8660254],
            "short_axis_base_xy": [0.8660254, -0.5],
            "close_angle_base_deg": close_angle, "point_count": 697,
            "height_m": 0.04, "bottom_m": 0.01, "top_m": 0.05,
            "height_source": "offline fixture",
        },
    }
    return payload, cfg


def test_box_grasp_geometry(tmp):
    print("[7] 点云 PCA、短边开口与夹爪 RZ")
    angle = math.radians(30.0)
    points = []
    for i in range(-20, 21):
        for j in range(-8, 9):
            u, v = i * 0.003, j * 0.0025
            points.append([0.3 + u * math.cos(angle) - v * math.sin(angle),
                           -0.1 + u * math.sin(angle) + v * math.cos(angle),
                           0.05 - (v + 0.02)])
    box = pt.estimate_box_grasp(points, pt.EyeToHandCalib.from_identity())
    check("旋转点云估计 120x40mm 长宽",
          abs(box["long_m"] - 0.12) < 0.003
          and abs(box["short_m"] - 0.04) < 0.003,
          "实际 %r" % box)
    check("点云短轴闭合角与理论方向一致",
          abs(box["close_angle_base_deg"] - (-60.0)) < 0.1,
          "实际 %.6f" % box["close_angle_base_deg"])

    payload, cfg = _grasp_fixture(box["close_angle_base_deg"])
    payload["box_grasp"].update(box)
    plan = gt.prepare_grasp(payload, cfg)
    check("本地Y闭合轴自动计算 RZ=短轴角+90",
          abs(plan["hover"][5] - 30.0) < 0.1
          and approx(plan["grasp"][:3], [300.0, -100.0, 16.5], 1.0))
    cfg_x = json.loads(json.dumps(cfg))
    cfg_x["gripper"]["jaw_close_local_axis"] = "x"
    plan_x = gt.prepare_grasp(payload, cfg_x)
    check("本地X闭合轴自动计算 RZ=短轴角",
          abs(plan_x["hover"][5] - (-60.0)) < 0.1)
    cfg_offset = json.loads(json.dumps(cfg_x))
    cfg_offset["gripper"]["jaw_rz_offset_deg"] = 12.5
    plan_offset = gt.prepare_grasp(payload, cfg_offset)
    check("连续安装角补偿独立于初始姿态并叠加到目标RZ",
          abs(plan_offset["hover"][5] - (-47.5)) < 0.1)
    check("夹爪180度等效角按当前初始RZ选择较短旋转",
          abs(gt.nearest_equivalent_yaw(-35.0, 90.0) - 145.0) < 1e-9
          and abs(gt.nearest_equivalent_yaw(55.0, 90.0) - 55.0) < 1e-9)
    bad_confirm = json.loads(json.dumps(payload))
    bad_confirm["descent_confirmed"] = "true"
    try:
        gt.prepare_grasp(bad_confirm, cfg)
        raise AssertionError("字符串true不应被当成二次确认")
    except ValueError as exc:
        check("二次确认标记拒绝字符串等模糊真值", "布尔值" in str(exc))

    # 盒高小于27mm有效指面时，自动缩短使用指面并保留上下安全冗余。
    short_payload = json.loads(json.dumps(payload))
    short_payload["box_grasp"].update({
        "height_m": 0.02, "bottom_m": 0.03, "top_m": 0.05,
        "height_source": "20mm short-box test"})
    short_plan = gt.prepare_grasp(short_payload, cfg)
    short_contact = short_plan["contact"]
    check("20mm短盒使用16mm指面并保留2mm上下冗余",
          abs(short_contact["used_length_m"] - 0.016) < 1e-9
          and abs(short_contact["safety_margin_m"] - 0.002) < 1e-9
          and abs(short_contact["bottom_clearance_m"] - 0.002) < 1e-9
          and abs(short_contact["top_clearance_m"] - 0.002) < 1e-9)
    check("短盒爪尖高于盒底且盒侧中心仍为高度中点",
          abs(short_contact["tip_grasp_m"] - 0.032) < 1e-9
          and abs(short_contact["box_side_center_m"] - 0.04) < 1e-9
          and abs(short_plan["grasp"][2] - 32.0) < 1e-6)
    check("短盒同时满足凹面高于盒顶的安全冗余",
          short_contact["groove_clearance_m"] >= short_contact["safety_margin_m"])

    medium_payload = json.loads(json.dumps(payload))
    medium_payload["box_grasp"].update({
        "height_m": 0.06, "bottom_m": -0.01, "top_m": 0.05,
        "height_source": "60mm measured-groove test"})
    medium_contact = gt.prepare_grasp(medium_payload, cfg)["contact"]
    check("60mm盒高在实测54mm凹面位置下可安全使用27mm指面",
          abs(medium_contact["used_length_m"] - 0.027) < 1e-9
          and abs(medium_contact["groove_clearance_m"] - 0.0105) < 1e-9)

    tall_payload = json.loads(json.dumps(payload))
    tall_payload["box_grasp"].update({
        "height_m": 0.11, "bottom_m": -0.06, "top_m": 0.05,
        "height_source": "110mm groove-collision test"})
    tall_contact = gt.prepare_grasp(tall_payload, cfg)["contact"]
    check("110mm高盒为避让凹面上移17.5mm且保留27mm接触段",
          tall_contact["contact_strategy"] == "raised_for_groove"
          and abs(tall_contact["contact_center_shift_m"] - 0.0175) < 1e-9
          and abs(tall_contact["used_length_m"] - 0.027) < 1e-9
          and abs(tall_contact["groove_clearance_m"] - 0.003) < 1e-9)

    missing_height = json.loads(json.dumps(payload))
    missing_height["box_grasp"]["height_m"] = None
    missing_height["box_grasp"]["bottom_m"] = None
    try:
        gt.prepare_grasp(missing_height, cfg)
        raise AssertionError("缺少盒高应被拒绝")
    except ValueError as exc:
        check("缺盒高时运动前拒绝", "盒高" in str(exc))

    bad_margin_cfg = json.loads(json.dumps(cfg))
    bad_margin_cfg["gripper"]["safety_margin_ratio"] = 0.5
    try:
        gt.prepare_grasp(payload, bad_margin_cfg)
        raise AssertionError("安全冗余比例达到50%应被拒绝")
    except ValueError as exc:
        check("安全冗余比例限制小于盒高一半", "0.5" in str(exc))

    zero_margin_cfg = json.loads(json.dumps(cfg))
    zero_margin_cfg["gripper"]["safety_margin_ratio"] = 0.0
    try:
        gt.prepare_grasp(payload, zero_margin_cfg)
        raise AssertionError("零安全冗余应被拒绝")
    except ValueError as exc:
        check("安全冗余不允许配置为零", "大于 0" in str(exc))

    too_wide = json.loads(json.dumps(payload))
    too_wide["box_grasp"]["short_m"] = 0.081
    try:
        gt.prepare_grasp(too_wide, cfg)
        raise AssertionError("81mm 短边应被拒绝")
    except ValueError as exc:
        check("短边超过 80mm 开口在运动前拒绝",
              "81.0 mm" in str(exc) and "80.0 mm" in str(exc))
    try:
        pt.estimate_box_grasp(points[:19], pt.EyeToHandCalib.from_identity())
        raise AssertionError("少于20点应被拒绝")
    except ValueError as exc:
        check("点云不足时拒绝估计方向", "20" in str(exc))

    # 与 GUI 预演/开始夹取相同：从 result.json 同名目录读取 PLY 并发布 grasp。
    session = os.path.join(tmp, "grasp_publish")
    os.makedirs(session, exist_ok=True)
    result_path = os.path.join(session, "result.json")
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump({"pointcloud_center": {"x": 0.3, "y": -0.1, "z": 0.05}}, f)
    with open(os.path.join(session, "mask_pointcloud.ply"), "w", encoding="utf-8") as f:
        f.write("ply\nformat ascii 1.0\nelement vertex %d\n" % len(points))
        f.write("property float x\nproperty float y\nproperty float z\nend_header\n")
        for point in points:
            f.write("%.9f %.9f %.9f\n" % tuple(point))
    calib_path = os.path.join(session, "calib.json")
    with open(calib_path, "w", encoding="utf-8") as f:
        json.dump({"robot": "elfin_e05", "rotation": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                   "translation": [0, 0, 0]}, f)
    config_path = os.path.join(session, "config.json")
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump({"robot": cfg["robot"],
                   "gripper": dict(cfg["gripper"], alignment_check_only=True)}, f)
    pending_path = os.path.join(session, "pending.json")
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        rc = pt.main([result_path, "--calib", calib_path, "--config", config_path,
                      "--pending", pending_path, "--approach", "0,0,1",
                      "--action", "grasp"])
    publish_log = output.getvalue()
    check("正式夹取发布日志包含预计计划和松紧参数",
          "[预计夹取]" in publish_log and "抓取点 Z" in publish_log
          and "force=40%" in publish_log and "凹面高于盒顶" in publish_log)
    with open(pending_path, "r", encoding="utf-8") as f:
        published = json.load(f)
    check("GUI 同款发布链路携带 action、点云短轴和盒高数据",
          rc == 0 and published["action"] == "grasp"
          and published["box_grasp"]["point_count"] == len(points)
          and abs(published["box_grasp"]["short_m"] - 0.04) < 0.003
          and abs(published["box_grasp"]["height_m"] - 0.04) < 0.003
          and published["descent_confirmed"] is False
          and "pointcloud" in published["box_grasp"]["height_source"])

    with open(config_path, "r", encoding="utf-8") as f:
        config_before_confirm = f.read()
    confirmed_pending = os.path.join(session, "pending_confirmed.json")
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        confirmed_rc = pt.main([
            result_path, "--calib", calib_path, "--config", config_path,
            "--pending", confirmed_pending, "--approach", "0,0,1",
            "--action", "grasp", "--confirm-descent"])
    with open(confirmed_pending, "r", encoding="utf-8") as f:
        confirmed = json.load(f)
    with open(config_path, "r", encoding="utf-8") as f:
        config_after_confirm = f.read()
    check("GUI二次确认只给同次任务单次放行标记且不改写保护配置",
          confirmed_rc == 0 and confirmed["descent_confirmed"] is True
          and "[二次确认]" in output.getvalue()
          and config_before_confirm == config_after_confirm
          and json.loads(config_after_confirm)["gripper"]["alignment_check_only"] is True)

    # 点云只看到顶面时，人工盒高可覆盖；真实夹取不得继续使用空盒高。
    flat_box = pt.estimate_box_grasp([[p[0], p[1], 0.05] for p in points],
                                    pt.EyeToHandCalib.from_identity())
    check("纯顶面点云不伪造盒高", flat_box["height_m"] is None)
    pt.apply_box_height_override(flat_box, {"app": {"box_height_m": 0.02}}, 0.05)
    check("人工盒高覆盖并明确来源",
          flat_box["height_m"] == 0.02
          and abs(flat_box["bottom_m"] - 0.03) < 1e-9
          and "app.box_height_m" in flat_box["height_source"])


def test_result_paths_and_version():
    print("[8] 结果路径统一与新旧几何模块诊断")
    gui_path = os.path.join(VISION, "335_medicine_box_app_v7.py")
    with open(gui_path, "r", encoding="utf-8") as f:
        tree = ast.parse(f.read(), filename=gui_path)
    main_window = next(node for node in tree.body
                       if isinstance(node, ast.ClassDef) and node.name == "MainWindow")
    method = next(node for node in main_window.body
                  if isinstance(node, ast.FunctionDef) and node.name == "_output_base_dir")
    namespace = {"os": os, "SCRIPT_DIR": VISION,
                 "DEFAULT_OUTPUT_DIR": os.path.join(VISION, "results")}
    exec(compile(ast.Module(body=[method], type_ignores=[]), gui_path, "exec"), namespace)

    class _Input:
        def __init__(self, text):
            self._text = text

        def text(self):
            return self._text

    class _Window:
        pass

    window = _Window()
    window._output_dir_input = _Input("./results")
    resolved = namespace["_output_base_dir"](window)
    check("GUI相对results固定解析到自身elfin_vision目录而非启动目录",
          resolved == os.path.join(VISION, "results"), "实际 %s" % resolved)
    external = os.path.join(tempfile.gettempdir(), "haoran_absolute_results")
    window._output_dir_input = _Input(external)
    check("GUI人工选择的绝对输出目录保持不变且可直接用于读取",
          namespace["_output_base_dir"](window) == os.path.abspath(external))

    # 不加载相机/PyQt，仅执行GUI顶部两个纯自检函数。
    helper_nodes = [node for node in tree.body
                    if isinstance(node, ast.FunctionDef)
                    and node.name in ("inspect_grasp_runtime", "grasp_input_signature")]
    helper_ns = {"os": os, "json": json, "importlib": importlib,
                 "__file__": gui_path, "GUI_GRASP_VERSION": "test-r4",
                 "EXPECTED_GEOMETRY_VERSION": "axis-xy-comp-v8"}
    exec(compile(ast.Module(body=helper_nodes, type_ignores=[]), gui_path, "exec"), helper_ns)
    errors, details = helper_ns["inspect_grasp_runtime"](VISION)
    check("新版GUI启动自检识别当前配置和几何模块",
          not errors and any("axis-xy-comp-v8" in line for line in details)
          and any("GUI版本=test-r4" in line for line in details), str(errors))

    with tempfile.TemporaryDirectory() as legacy_dir:
        shutil.copy2(os.path.join(VISION, "config_elfin.json"),
                     os.path.join(legacy_dir, "config_elfin.json"))
        with open(os.path.join(VISION, "grasp_geometry.py"), "r", encoding="utf-8") as f:
            geometry_source = f.read()
        legacy_source = geometry_source.replace(
            'GEOMETRY_VERSION = "axis-xy-comp-v8"',
            'GEOMETRY_VERSION = "legacy-tip-clearance"', 1)
        with open(os.path.join(legacy_dir, "grasp_geometry.py"), "w", encoding="utf-8") as f:
            f.write(legacy_source)
        legacy_errors, _legacy_details = helper_ns["inspect_grasp_runtime"](legacy_dir)
        check("GUI在真实夹取确认前识别旧tip_clearance几何模块",
              any("旧版" in error and "grasp_geometry.py" in error
                  and "重启" in error for error in legacy_errors), str(legacy_errors))

        result_path = os.path.join(legacy_dir, "result.json")
        ply_path = os.path.join(legacy_dir, "mask_pointcloud.ply")
        config_path = os.path.join(legacy_dir, "config_elfin.json")
        for path, text in ((result_path, "{}"), (ply_path, "ply")):
            with open(path, "w", encoding="utf-8") as f:
                f.write(text)
        signature = helper_ns["grasp_input_signature"](result_path, config_path, "0,0,1")
        check("预演通过状态绑定同次结果点云配置和接近方向",
              signature == helper_ns["grasp_input_signature"](
                  result_path, config_path, "0,0,1")
              and signature != helper_ns["grasp_input_signature"](
                  result_path, config_path, "1,0,0"))

    with open(gui_path, "r", encoding="utf-8") as f:
        gui_source = f.read()
    check("真实夹取必须先成功预演且旧1cm确认文字已移除",
          "current_signature != self._grasp_dry_run_valid_signature" in gui_source
          and "请先成功预演" in gui_source and "1cm 抓取留高" not in gui_source)
    check("GUI悬停后二次确认单次放行且输入变化会使旧确认失效",
          "二次确认：继续下降夹取" in gui_source
          and '"--confirm-descent"' in gui_source
          and "current_signature != getattr(self, \"_hover_aligned_signature\", None)" in gui_source
          and "haoranv1-2026-12-09-r11" in gui_source)

    payload, cfg = _grasp_fixture()
    original = gt.geometry_api.GEOMETRY_VERSION
    gt.geometry_api.GEOMETRY_VERSION = "legacy-tip-clearance"
    try:
        try:
            gt.prepare_grasp(payload, cfg)
            raise AssertionError("旧几何模块应明确拒绝")
        except ValueError as exc:
            message = str(exc)
            check("新配置混用旧grasp_geometry时显示版本和实际文件路径",
                  "版本混用" in message and "grasp_geometry.py" in message
                  and "tip-clearance" in message)
    finally:
        gt.geometry_api.GEOMETRY_VERSION = original


def test_pgi_registers_and_states():
    print("[9] PGI 寄存器与掉落状态")

    class FakeModbus:
        def __init__(self, grip=2):
            self.grip = grip
            self.reads = []
            self.writes = []
            self.force = 100

        def read_end_modbus(self, slave, func, addr, count):
            self.reads.append((slave, func, addr, count))
            return {pgi.REG_FEED: [456], pgi.REG_GRIP: [self.grip], 0x0101: [self.force]}[addr]

        def write_end_modbus(self, slave, func, addr, values):
            self.writes.append((slave, func, addr, values))
            if addr == 0x0101:
                self.force = values[0]

    robot = FakeModbus()
    check("PGI 位置和状态分寄存器读取", pgi.read_feed(robot) == (456, 2)
          and robot.reads == [(1, 3, 0x0202, 1), (1, 3, 0x0201, 1)])
    pgi.home(robot)
    pgi.set_force(robot, 40)
    pgi.open_gripper(robot)
    pgi.set_speed(robot, 50)
    check("初始化/力/位置/速度使用 PGI 地址",
          [item[2] for item in robot.writes] == [0x0100, 0x0101, 0x0103, 0x0104]
          and robot.writes[2][3] == [1000])

    dropped = FakeModbus(grip=3)
    pos, grip, grabbed = pgi.grab(dropped, timeout=0.1)
    check("状态3物体掉落绝不判为夹住",
          (pos, grip, grabbed) == (456, 3, False)
          and dropped.writes[-1][2:] == (0x0103, [0]))

    # 闭爪命令刚下发时可能读到上一次开爪的状态1，不能立即判为夹空。
    original_read, original_sleep = pgi.read_feed, pgi.time.sleep
    sequence = iter([(1000, 1), (900, 0), (420, 2), (420, 2), (420, 2)])
    reads = []
    try:
        def fake_read(_robot, _slave_id=1):
            value = next(sequence)
            reads.append(value)
            return value

        pgi.read_feed = fake_read
        pgi.time.sleep = lambda _seconds: None
        final = pgi.wait_done(object(), timeout=1.0)
    finally:
        pgi.read_feed, pgi.time.sleep = original_read, original_sleep
    check("旧开爪状态不会让本次闭爪提前结束",
          final == (420, 2) and len(reads) == 5)

    check("当前 ElfinRobot 控制库包含末端 Modbus 读写接口",
          callable(getattr(ElfinRobot, "read_end_modbus", None))
          and callable(getattr(ElfinRobot, "write_end_modbus", None)))

    class LegacyRobot:
        pass

    try:
        pgi.open_gripper(LegacyRobot())
        raise AssertionError("旧控制库缺少接口时必须拒绝")
    except pgi.GripperError as exc:
        check("旧控制库在动作前提示实际文件和同步方法",
              "write_end_modbus" in str(exc) and "robot.py" in str(exc)
              and "ELFIN_HOME" in str(exc))


class _FakeRobot:
    def __init__(self):
        self.connected = True
        self.moves = []
        self.pose = [400.0, 0.0, 400.0, 180.0, 0.0, 90.0]

    def set_override(self, _value):
        pass

    def read_end_modbus(self, _slave, _func, _addr, _count):
        return [0]

    def write_end_modbus(self, _slave, _func, _addr, _values):
        pass

    def move_line(self, pose, speed, wait=False):
        self.moves.append((list(pose), speed, wait))
        self.pose = list(pose)

    def wait_motion_done(self):
        pass

    def read_pose(self):
        return list(self.pose)


class _FakeGripper:
    GRIP_TEXT = pgi.GRIP_TEXT
    GripperError = pgi.GripperError

    def __init__(self, open_result, grab_result, lift_result):
        self.open_result = open_result
        self.grab_result = grab_result
        self.lift_result = lift_result
        self.wait_timeouts = []
        self.grab_timeouts = []

    def set_force(self, _robot, _force):
        return _force

    def check_modbus_api(self, robot):
        return pgi.check_modbus_api(robot)

    def set_speed(self, _robot, _speed):
        pass

    def open_gripper(self, _robot):
        pass

    def wait_done(self, _robot, _timeout):
        self.wait_timeouts.append(_timeout)
        return self.open_result

    def grab(self, _robot, _timeout, min_pos=50):
        self.grab_timeouts.append(_timeout)
        return self.grab_result

    def read_feed(self, _robot):
        return self.lift_result


def test_grasp_execution():
    print("[9] 开爪失败、夹空、掉落、滑脱与成功流程")
    payload, cfg = _grasp_fixture()
    plan = gt.prepare_grasp(payload, cfg)
    original_gripper = gt.gripper
    try:
        gt.gripper = _FakeGripper((1000, 1), (420, 2, True), (420, 2))
        robot = _FakeRobot()
        result = gt.execute_grasp(robot, payload, cfg, plan)
        check("成功流程为保持姿态平移→原地旋转→下降→抬回复查",
              result["ok"] and result["stage"] == "done" and len(robot.moves) == 4
              and robot.moves[0][0][3:6] == [180.0, 0.0, 90.0]
              and robot.moves[1][0] == robot.moves[3][0]
              and robot.moves[0][0][:3] == robot.moves[1][0][:3])

        gt.gripper = _FakeGripper((1000, 1), (420, 2, True), (420, 2))
        robot = _FakeRobot()
        robot.pose = [400.0, 0.0, 400.0, 173.0, 7.0, -137.0]
        arbitrary_plan = gt.prepare_grasp(payload, cfg)
        result = gt.execute_grasp(robot, payload, cfg, arbitrary_plan)
        check("非零且非水平初始姿态先完整保持再按等效角原地对齐",
              result["ok"] and robot.moves[0][0][3:6] == [173.0, 7.0, -137.0]
              and robot.moves[1][0][3:6] == [180.0, 0.0, -150.0]
              and result["initial_rz_deg"] == -137.0)

        gt.gripper = _FakeGripper((500, 1), (0, 1, False), (0, 1))
        robot = _FakeRobot()
        result = gt.execute_grasp(robot, payload, cfg, plan)
        check("开爪位置不足时机械臂保持原位",
              not result["ok"] and result["stage"] == "open" and len(robot.moves) == 0)

        check_cfg = json.loads(json.dumps(cfg))
        check_cfg["gripper"]["alignment_check_only"] = True
        check_plan = gt.prepare_grasp(payload, check_cfg)
        fake_gripper = _FakeGripper((1000, 1), (420, 2, True), (420, 2))
        gt.gripper = fake_gripper
        robot = _FakeRobot()
        result = gt.execute_grasp(robot, payload, check_cfg, check_plan)
        check("仅悬停核对模式旋转复核后不下降也不闭爪",
              result["ok"] and result["stage"] == "hover_aligned"
              and len(robot.moves) == 2 and fake_gripper.grab_timeouts == [])

        confirmed_payload = json.loads(json.dumps(payload))
        confirmed_payload["descent_confirmed"] = True
        confirmed_plan = gt.prepare_grasp(confirmed_payload, check_cfg)
        fake_gripper = _FakeGripper((1000, 1), (420, 2, True), (420, 2))
        gt.gripper = fake_gripper
        robot = _FakeRobot()
        result = gt.execute_grasp(robot, confirmed_payload, check_cfg, confirmed_plan)
        check("二次确认单次放行后仍重新悬停复核再下降且配置保持true",
              result["ok"] and result["stage"] == "done" and len(robot.moves) == 4
              and robot.moves[1][0] == robot.moves[3][0]
              and fake_gripper.grab_timeouts
              and check_cfg["gripper"]["alignment_check_only"] is True
              and result["descent_confirmed"] is True)

        class MisalignedRobot(_FakeRobot):
            def move_line(self, pose, speed, wait=False):
                super().move_line(pose, speed, wait)
                if len(self.moves) == 2:
                    self.pose[5] += 8.0

        gt.gripper = _FakeGripper((1000, 1), (420, 2, True), (420, 2))
        robot = MisalignedRobot()
        result = gt.execute_grasp(robot, confirmed_payload, check_cfg,
                                  gt.prepare_grasp(confirmed_payload, check_cfg))
        check("二次确认也不能绕过旋转后实际姿态超差禁降",
              not result["ok"] and result["stage"] == "align"
              and len(robot.moves) == 2 and result["alignment_error_deg"] >= 8.0)

        gt.gripper = _FakeGripper((1000, 1), (0, 1, False), (0, 1))
        robot = _FakeRobot()
        result = gt.execute_grasp(robot, payload, cfg, plan)
        check("夹空时保持抓取点且不抬升",
              not result["ok"] and result["stage"] == "grip" and len(robot.moves) == 3)

        gt.gripper = _FakeGripper((1000, 1), (120, 3, False), (120, 3))
        robot = _FakeRobot()
        result = gt.execute_grasp(robot, payload, cfg, plan)
        check("闭合时状态3明确报告物体掉落",
              not result["ok"] and result["stage"] == "grip"
              and "物体掉落" in result["message"] and len(robot.moves) == 3)

        gt.gripper = _FakeGripper((1000, 1), (420, 2, True), (0, 1))
        robot = _FakeRobot()
        result = gt.execute_grasp(robot, payload, cfg, plan)
        check("抬升后失去夹持判为滑脱",
              not result["ok"] and result["stage"] == "lift_verify"
              and len(robot.moves) == 4)

        gt.gripper = _FakeGripper((1000, 1), (420, 2, True), (120, 3))
        robot = _FakeRobot()
        result = gt.execute_grasp(robot, payload, cfg, plan)
        check("抬升后状态3明确报告物体掉落",
              not result["ok"] and result["stage"] == "lift_verify"
              and "物体掉落" in result["message"])

        custom_cfg = json.loads(json.dumps(cfg))
        custom_cfg["gripper"]["descend_speed_mm_s"] = 12.5
        custom_cfg["gripper"]["grip_timeout_s"] = 7.5
        custom_plan = gt.prepare_grasp(payload, custom_cfg)
        fake_gripper = _FakeGripper((1000, 1), (420, 2, True), (420, 2))
        gt.gripper = fake_gripper
        robot = _FakeRobot()
        result = gt.execute_grasp(robot, payload, custom_cfg, custom_plan)
        check("下降速度和夹爪超时只需修改集中配置",
              result["ok"] and robot.moves[2][1] == 12.5
              and robot.moves[3][1] == 12.5
              and fake_gripper.wait_timeouts == [7.5]
              and fake_gripper.grab_timeouts == [7.5])
    finally:
        gt.gripper = original_gripper


def test_controller_failure_reporting():
    print("[10] 控制器早期失败回传（不连接真机）")
    payload, cfg = _grasp_fixture()

    bad_geometry = json.loads(json.dumps(payload))
    bad_geometry["hover_m"] = 0.04
    robot = _FakeRobot()
    ok = ctrl.process_target(robot, bad_geometry, cfg, no_confirm=True)
    check("目标高度不一致立即回传validate且不动作",
          not ok and bad_geometry["grasp_result"]["stage"] == "validate"
          and not robot.moves)

    dry_payload = json.loads(json.dumps(payload))
    robot = _FakeRobot()
    ok = ctrl.process_target(robot, dry_payload, cfg, dry_run=True, no_confirm=True)
    check("控制器dry-run明确回传未运动原因",
          ok and dry_payload["grasp_result"]["stage"] == "dry_run"
          and not robot.moves)

    class ConnectFailRobot:
        connected = False

        def connect(self, **_kwargs):
            raise RuntimeError("offline connect failure")

    connect_payload = json.loads(json.dumps(payload))
    ok = ctrl.process_target(ConnectFailRobot(), connect_payload, cfg, no_confirm=True)
    check("机械臂连接失败立即回传connect",
          not ok and connect_payload["grasp_result"]["stage"] == "connect"
          and "未动作" in connect_payload["grasp_result"]["message"])


def test_controller_chain(tmp):
    print("[11] 控制器全链路（mock 机械臂）")
    with MockController(motion_time=0.05) as mock:
        cfg = {
            "elfin_home": ELFIN_HOME,
            "network": {"host": "127.0.0.1", "port": mock.port,
                        "connect_timeout_s": 3.0, "command_timeout_s": 5.0,
                        "heartbeat": True},
            "robot": {"tcp_name": "TCP", "ucs_name": "Base",
                      "flange_to_tip_m": 0.10, "tip_hover_m": 0.03,
                      "box_id": 0, "robot_id": 0},
            "gripper": {"effective_length_m": 0.027, "groove_from_tip_m": 0.054,
                        "safety_margin_max_m": 0.003,
                        "safety_margin_ratio": 0.10},
            "motion": {"speed_joint": 30.0, "accel_joint": 80.0,
                       "speed_line": 60.0, "accel_line": 150.0,
                       "max_speed_joint": 90.0, "max_speed_line": 200.0,
                       "override_percent": 20, "wait_timeout_s": 30.0,
                       "max_step_deg": 120.0, "max_step_mm": 600.0},
            "limits": {"joint_min": [-175.0] * 6, "joint_max": [175.0] * 6},
            "app": {"watch_interval_s": 0.05, "confirm_when_tty": False,
                    "power_on": True, "enable": True, "speed_line": 50.0},
        }
        cfg_path = os.path.join(tmp, "config_test.json")
        with open(cfg_path, "w", encoding="utf-8") as f:
            json.dump(cfg, f)

        pending = os.path.join(VISION, "pending_target.json")
        done = os.path.join(VISION, "pending_target.done.json")
        for p in (pending, done,
                  os.path.join(VISION, "pending_target.working.json")):
            if os.path.exists(p):
                os.remove(p)
        with open(pending, "w", encoding="utf-8") as f:
            json.dump({"created": "test", "target_base_m": [0.30, -0.10, 0.05],
                       "standoff_m": 0.13, "hover_m": 0.03,
                       "tool_z_offset_m": 0.10, "tcp_name": "TCP",
                       "approach": {"mode": "vec", "vector": [0, 0, 1]}}, f)

        # --once --no-confirm：处理一个目标即退出
        rc = ctrl.main(["--config", cfg_path, "--once", "--no-confirm"])
        check("控制器 rc=0", rc == 0)
        check("pending 已接管", not os.path.exists(pending))
        check("done 已留档", os.path.exists(done))

        # 用新连接复核 mock 上的末端位姿 ≈ 悬停点
        robot = ElfinRobot(cfg)
        robot.connect(power_on=False, enable=False)
        # read_pose 需要已连接即可
        pose = robot.read_pose()
        robot.disconnect()
        check("法兰到达悬停点 (300,-100,180)",
              approx(pose[:3], [300.0, -100.0, 180.0], 0.5),
              "实际 %r" % (pose,))
        check("原 0,0,1 姿态保持不变", approx(pose[3:], [180.0, 0.0, 90.0], 0.5),
              "实际 %r" % (pose,))

        # 夹取结果必须随 done 文件回传，GUI 才能显示夹空/滑脱/成功。
        grasp_payload, _unused_cfg = _grasp_fixture()
        runtime_session = os.path.join(tmp, "runtime_log_session")
        os.makedirs(runtime_session, exist_ok=True)
        grasp_payload["source_result"] = os.path.join(runtime_session, "result.json")
        grasp_payload.update({"standoff_m": 0.13, "tool_z_offset_m": 0.10,
                              "tcp_name": "TCP", "created": "grasp-result-test"})
        with open(pending, "w", encoding="utf-8") as f:
            json.dump(grasp_payload, f)
        original_execute = gt.execute_grasp

        def fake_execute(_robot, _payload, _cfg, _plan):
            return {"ok": True, "stage": "done", "message": "离线回传测试",
                    "position_per_mille": 420, "grip_state": 2}

        gt.execute_grasp = fake_execute
        try:
            rc = ctrl.main(["--config", cfg_path, "--once", "--no-confirm"])
        finally:
            gt.execute_grasp = original_execute
        with open(done, "r", encoding="utf-8") as f:
            grasp_done = json.load(f)
        check("控制器把判抓结果写入 done 文件供 GUI 轮询",
              rc == 0 and grasp_done.get("action") == "grasp"
              and grasp_done.get("grasp_result", {}).get("message") == "离线回传测试"
              and grasp_done["grasp_result"]["grip_state"] == 2)
        with open(os.path.join(runtime_session, "grasp_runtime.log"),
                  "r", encoding="utf-8") as f:
            runtime_log = f.read()
        check("接管执行和回传详细日志实时镜像到GUI读取文件",
              "[接管]" in runtime_log and "[GUI日志]" in runtime_log
              and "[回传]" in runtime_log
              and grasp_done.get("runtime_log", "").endswith("grasp_runtime.log"))

    # 清理现场产物
    for p in (os.path.join(VISION, "pending_target.done.json"),):
        if os.path.exists(p):
            os.remove(p)


def main():
    started = time.time()
    tmp = tempfile.mkdtemp(prefix="route_a_")
    try:
        test_calib()
        test_approach()
        test_hover_pose()
        test_extract_3d(tmp)
        test_publish_cli(tmp)
        test_grasp_dry_run(tmp)
        test_box_grasp_geometry(tmp)
        test_result_paths_and_version()
        test_pgi_registers_and_states()
        test_grasp_execution()
        test_controller_failure_reporting()
        test_controller_chain(tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("\n共 %d 项检查通过，用时 %.2fs" % (len(PASSED), time.time() - started))
    print("ALL PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
