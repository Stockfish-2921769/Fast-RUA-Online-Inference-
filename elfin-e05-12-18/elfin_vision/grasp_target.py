#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""grasp_target.py — 短边优先的药盒抓取执行器。

流程：点云长宽/方向/盒高校验 → 原位初始化并开爪 → 到 3cm 悬停点
并旋转对齐 → 下降到自适应侧面接触高度（凹面避让优先）→ 闭合并判抓 → 抬回复查。

正常数值只读 config_elfin.json：
  * robot.flange_to_tip_m / tip_hover_m
  * gripper.effective_length_m / safety_margin_max_m / safety_margin_ratio
  * gripper.max_opening_m / jaw_close_local_axis / force / speed

GUI 预演可直接指定 result.json；真实夹取建议由 elfin_point_controller
接收 action=grasp 后调用 execute_grasp，复用同一个机械臂连接。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import gripper  # noqa: E402
import grasp_geometry as geometry_api  # noqa: E402
from elfin_point_controller import (  # noqa: E402
    DEFAULT_CONFIG, PENDING, compute_hover_pose, load_elfin)

EXPECTED_GEOMETRY_VERSION = "axis-xy-comp-v8"


def require_current_geometry():
    """在新配置/新执行器中明确拒绝旧几何模块，不能含糊报缺字段。"""
    actual = getattr(geometry_api, "GEOMETRY_VERSION", "legacy-tip-clearance")
    if actual != EXPECTED_GEOMETRY_VERSION:
        raise ValueError(
            "抓取代码版本混用：grasp_geometry.py 是旧版(%s)，当前需要 %s；"
            "实际加载文件=%s。请同步 haoranv1 的 grasp_geometry.py 后重启 GUI 和常驻控制器"
            % (actual, EXPECTED_GEOMETRY_VERSION,
               os.path.abspath(geometry_api.__file__)))


def wait_move(robot):
    robot.wait_motion_done()


def normalize_yaw(angle):
    return (float(angle) + 180.0) % 360.0 - 180.0


def nearest_equivalent_yaw(target, reference, period=180.0):
    """夹爪方向无正反，选择离当前姿态最近的等效角，避免多余旋转。"""
    target = normalize_yaw(target)
    reference = float(reference)
    candidates = [target + k * period for k in range(-3, 4)]
    return min(candidates, key=lambda value: abs(value - reference))


def orientation_errors_deg(actual, target):
    """RX=180/-180 等等效姿态按最短角差比较。"""
    if actual is None or len(actual) < 6:
        raise ValueError("无法读取完整的实际末端姿态")
    return [abs(normalize_yaw(float(actual[i]) - float(target[i])))
            for i in (3, 4, 5)]


def _vertical_approach(approach):
    mode = approach.get("mode", "top")
    vector = approach.get("vector")
    original_001 = (mode == "vec" and vector is not None and len(vector) == 3
                    and all(abs(float(a) - b) < 1e-9
                            for a, b in zip(vector, [0.0, 0.0, 1.0])))
    return mode == "top" or original_001




def prepare_grasp(payload, cfg, tip_clearance=None, require_box=True):
    """只计算不运动；超开口、缺盒高/方向或非垂直接近时拒绝。"""
    require_current_geometry()
    signature = payload.get("grasp_config_signature")
    if signature is not None and signature != geometry_api.grasp_config_signature(cfg):
        raise ValueError("发布与执行配置不一致：常驻控制器可能仍使用旧参数；"
                         "重启执行端并重新预演/发布，禁止使用旧目标")
    if tip_clearance is not None:
        raise ValueError("tip_clearance 已弃用：现在按侧面中点优先、凹面避让和安全冗余计算")
    approach = payload.get("approach", {})
    if not _vertical_approach(approach):
        raise ValueError("夹取只支持 top 或原来的 0,0,1 垂直接近，请重新识别发送")
    descent_confirmed = payload.get("descent_confirmed", False)
    if type(descent_confirmed) is not bool:
        raise ValueError("descent_confirmed 必须是布尔值；请由GUI二次确认后重新发布")
    target_m = [float(v) for v in payload["target_base_m"]]
    geometry = geometry_api.get_grasp_geometry(cfg)
    standoff, tool_z_offset, physical_hover = geometry_api.resolve_target_geometry(payload, cfg)

    hover = compute_hover_pose(target_m, standoff, approach, None)
    box = payload.get("box_grasp")
    raw_target_m = list(target_m)
    if box is not None and "center_base_xy_m" in box:
        center = box["center_base_xy_m"]
        if len(center) != 2 or not all(math.isfinite(float(v)) for v in center):
            raise ValueError("盒子边界中心无效")
        target_m[:2] = [float(v) for v in center]
        if box.get("top_m") is not None:
            top = float(box["top_m"])
            if not math.isfinite(top):
                raise ValueError("盒顶高度无效")
            # 均值包含侧面点，会使“高于盒面30mm”实际只有约20mm。
            target_m[2] = top
    hover = compute_hover_pose(target_m, standoff, approach, None)
    gripper_cfg = cfg.get("gripper", {})
    removed = {"center_offset_base_m", "center_offset_frame", "center_offset_reference_rz_deg",
               "center_offset_profiles"}.intersection(gripper_cfg)
    if removed:
        raise ValueError("旧补偿参数已撤除，请移除旧配置字段并使用xy_compensation后重启：" + ", ".join(sorted(removed)))
    max_opening = float(gripper_cfg.get("max_opening_m", 0.08))
    close_local_axis = str(gripper_cfg.get("jaw_close_local_axis", "x")).lower()
    if close_local_axis not in ("x", "y"):
        raise ValueError("gripper.jaw_close_local_axis 只能是 x 或 y")
    rz_offset = float(gripper_cfg.get("jaw_rz_offset_deg", 0.0))
    if not math.isfinite(rz_offset):
        raise ValueError("gripper.jaw_rz_offset_deg 必须是有限角度")
    if not math.isfinite(max_opening) or not 0.0 < max_opening <= 0.08:
        raise ValueError("PGI-140-80 的 max_opening_m 必须在 0~0.08 m 之间")
    min_pos = int(gripper_cfg.get("grasp_check_min_pos", 50))
    open_min = int(gripper_cfg.get("open_min_pos", 900))
    if not 0 <= min_pos < open_min <= 1000:
        raise ValueError("夹爪位置阈值需满足 0 <= grasp_check_min_pos < open_min_pos <= 1000")
    force = int(gripper_cfg.get("force", 40))
    speed = int(gripper_cfg.get("speed", 50))
    if not 20 <= force <= 100 or not 1 <= speed <= 100:
        raise ValueError("夹爪 force 需 20~100，speed 需 1~100")
    if box is None:
        opening_clearance = None
        if require_box:
            raise ValueError("缺少 box_grasp：先导出点云并重新发布，无法确认短边和夹爪方向")
        print("[警告] 旧目标没有药盒长宽/方向，仅限兼容 dry-run，禁止真实夹取")
    else:
        long_m = float(box["long_m"])
        short_m = float(box["short_m"])
        if not (0.005 < short_m <= long_m < 1.0):
            raise ValueError("药盒长宽数据异常：长 %.1f mm，短 %.1f mm"
                             % (long_m * 1000.0, short_m * 1000.0))
        if short_m > max_opening + 1e-9:
            raise ValueError("药盒短边 %.1f mm > 夹爪最大开口 %.1f mm，禁止夹取"
                             % (short_m * 1000.0, max_opening * 1000.0))
        opening_clearance = geometry_api.get_opening_clearance(
            cfg, box, allow_uncertain_hover=(
                bool(gripper_cfg.get("alignment_check_only", False)) and not descent_confirmed))
        if abs(hover[3] - 180.0) > 1e-6 or abs(hover[4]) > 1e-6:
            raise ValueError("自动方向对齐要求 RX=180、RY=0")
        close_angle = float(box["close_angle_base_deg"])
        # R=Rz(yaw)*Rx(180)：本地 X 的基座方位角=yaw；本地 Y=yaw-90°。
        # 盒子方向与机械臂初始姿态无关；安装补偿只描述夹爪相对 TCP 的固定偏差。
        axis_offset = 90.0 if close_local_axis == "y" else 0.0
        hover[5] = normalize_yaw(close_angle + axis_offset + rz_offset)
        if short_m > 0.90 * max_opening:
            print("[警告] 短边已超过最大开口的 90%，请核对点云边缘和夹爪余量")

    # 先由盒子决定轴向，再确定补偿侧。执行时可选180度等效姿态，
    # 但不得重新按那根物理夹指的正负方向旋转位置补偿。
    compensation = geometry_api.get_xy_compensation(cfg, hover[5])
    if box is None and compensation["distance_m"]:
        raise ValueError("缺少盒体方向，无法计算XY补偿；请重新识别并导出点云")
    uncompensated_target_m = list(target_m)
    for index, offset in enumerate(compensation["offset_base_m"]):
        target_m[index] += offset
        hover[index] = target_m[index] * 1000.0

    grasp = None
    contact = None
    if box is not None:
        contact = geometry_api.get_contact_geometry(cfg, box, target_m[2])
        grasp = list(hover)
        grasp[2] = (contact["tip_grasp_m"] + tool_z_offset) * 1000.0
    plan = {
        "target_m": target_m,
        "raw_target_m": raw_target_m,
        "uncompensated_target_m": uncompensated_target_m,
        "xy_compensation": compensation,
        "opening_clearance": opening_clearance,
        "geometry": geometry,
        "standoff": standoff,
        "tool_z_offset": tool_z_offset,
        "physical_hover": physical_hover,
        "contact": contact,
        "hover": hover,
        "grasp": grasp,
        "box": box,
        "max_opening": max_opening,
        "close_local_axis": close_local_axis,
        "rz_offset_deg": rz_offset,
        "descent_confirmed": descent_confirmed,
    }
    return plan



def print_grasp_plan(plan, cfg, descend_speed):
    hover, grasp, box = plan["hover"], plan["grasp"], plan["box"]
    print("─" * 60)
    print("抓取计划（基座系，mm）")
    print("   使用 TCP:  %s" % cfg.get("robot", {}).get("tcp_name", "?"))
    print("   抓取中心/盒顶: %.1f, %.1f, %.1f"
          % tuple(v * 1000.0 for v in plan["target_m"]))
    if box and "center_base_xy_m" in box:
        print("   原视觉点XY: %.1f, %.1f；边界中心XY: %.1f, %.1f mm（补偿前）"
              % tuple(v * 1000 for v in (plan["raw_target_m"][:2] + box["center_base_xy_m"])))
    compensation = plan["xy_compensation"]
    print("   XY位置补偿: %.2f mm；参考RZ=%.3f°；补偿轴RZ=%.3f°；Base位移=(%+.3f, %+.3f) mm"
          % (compensation["distance_m"] * 1000, compensation["reference_rz_deg"],
             compensation["axis_rz_deg"],
             compensation["offset_base_m"][0] * 1000,
             compensation["offset_base_m"][1] * 1000))
    print("   补偿侧按固定参考确定，不随180°等效执行角翻转；这不是TCP标定结果")
    clearance = plan.get("opening_clearance")
    if clearance:
        print("   横向开口: 检查宽度%.2f mm；上限%.2f mm；最坏每侧间隙%.2f mm；要求%.2f mm"
              % tuple(clearance[k] * 1000 for k in (
                  "checked_width_m", "max_grasp_width_m", "worst_side_clearance_m", "jaw_side_clearance_m")))
        if not clearance["can_descend"]:
            print("   [仅可悬停检查] %s；本次不会允许二次确认下降" % clearance["refusal_reason"])
    if box:
        print("   盒尺寸: 长 %.1f mm，宽/短边 %.1f mm；最大开口 %.1f mm"
              % (box["long_m"] * 1000.0, box["short_m"] * 1000.0,
                 plan["max_opening"] * 1000.0))
        print("   盒长轴角: %.1f°；短轴闭合角: %.1f°"
              % (normalize_yaw(box["close_angle_base_deg"] + 90.0),
                 box["close_angle_base_deg"]))
        print("   夹爪本地 %s 轴闭合；安装RZ补偿=%.1f°；基础目标RZ=%.1f°"
              % (plan["close_local_axis"].upper(), plan["rz_offset_deg"], hover[5]))
    print("   工具 Z 补偿: %.3f m" % plan["tool_z_offset"])
    print("   悬停点 Z: %.1f  (standoff %.3f m，爪尖预计高 %.3f m)"
          % (hover[2], plan["standoff"], plan["physical_hover"]))
    grip_cfg = cfg.get("gripper", {})
    if bool(grip_cfg.get("alignment_check_only", False)):
        print("   仅悬停保护: 开启；GUI二次确认单次放行下降=%s（不改写配置）"
              % ("是" if plan.get("descent_confirmed") else "否"))
    print("   夹爪命令: 全开%d‰→全闭%d‰；实际闭合位置由盒宽/夹持力/反馈决定"
          % (gripper.POS_OPEN, gripper.POS_CLOSED))
    print("   松紧与速度: force=%d%%；gripper speed=%d；机械臂下降=%.1fmm/s；反馈超时=%.1fs"
          % (int(grip_cfg.get("force", 40)), int(grip_cfg.get("speed", 50)),
             descend_speed, float(grip_cfg.get("grip_timeout_s", 15.0))))
    print("   反馈阈值: 开爪位置≥%d‰且状态1/2；夹住需状态2且位置>%d‰"
          % (int(grip_cfg.get("open_min_pos", 900)),
             int(grip_cfg.get("grasp_check_min_pos", 50))))
    if grasp is None:
        print("   旧目标无盒高/方向：仅兼容显示悬停点，禁止真实夹取")
        return
    contact = plan["contact"]
    print("   盒高: %.1f mm；来源: %s"
          % (contact["box_height_m"] * 1000.0, contact["height_source"]))
    print("   有效指面: 标称 %.1f mm，本次使用 %.1f mm；安全冗余 %.1f mm"
          % (contact["effective_length_m"] * 1000.0,
             contact["used_length_m"] * 1000.0,
             contact["safety_margin_m"] * 1000.0))
    print("   盒侧中点 Z: %.1f；使用指面上下余量: %.1f / %.1f mm"
          % (contact["box_side_center_m"] * 1000.0,
             contact["bottom_clearance_m"] * 1000.0,
             contact["top_clearance_m"] * 1000.0))
    print("   高度策略: %s；实际接触中心 Z: %.1f mm；比盒侧中点上移 %.1f mm"
          % (contact["contact_strategy_text"], contact["contact_center_m"] * 1000.0,
             contact["contact_center_shift_m"] * 1000.0))
    print("   实际接触段 Z: %.1f ~ %.1f mm"
          % (contact["contact_bottom_m"] * 1000.0, contact["contact_top_m"] * 1000.0))
    print("   凹面距爪尖: %.1f mm；凹面高于盒顶: %.1f mm"
          % (contact["groove_from_tip_m"] * 1000.0,
             contact["groove_clearance_m"] * 1000.0))
    print("   抓取点 Z: %.1f  (爪尖 Base Z %.1f，含工具补偿 %.3f m)"
          % (grasp[2], contact["tip_grasp_m"] * 1000.0, plan["tool_z_offset"]))
    print("   下降深度: %.1f mm" % (contact["descent_m"] * 1000.0))
    if (bool(grip_cfg.get("alignment_check_only", False))
            and not plan.get("descent_confirmed")):
        print("   动作序列: 原位初始化/开爪 → 保持初始姿态到悬停点 → 原地旋转对齐并回读复核 "
              "→ 停在3cm悬停点，等待GUI二次确认（不下降、不闭爪）")
    else:
        print("   动作序列: 原位初始化/开爪 → 保持初始姿态到悬停点 → 原地旋转对齐并回读复核 "
              "→ 下降(%.0fmm/s) → 闭合判抓 → 抬回并复查滑脱" % descend_speed)


def _result(ok, stage, message, plan, pos=None, grip=None):
    return {
        "ok": bool(ok),
        "stage": stage,
        "message": message,
        "position_per_mille": pos,
        "grip_state": grip,
        "box_grasp": plan.get("box"),
        "grasp_target_base_m": plan.get("target_m"),
        "uncompensated_target_base_m": plan.get("uncompensated_target_m"),
        "xy_compensation": plan.get("xy_compensation"),
        "geometry_version": EXPECTED_GEOMETRY_VERSION,
        "gripper_force_setting_percent": plan.get("gripper_force_setting_percent"),
        "opening_clearance": plan.get("opening_clearance"),
        "contact_geometry": plan.get("contact"),
        "target_rz_deg": plan["hover"][5],
        "initial_rz_deg": plan.get("initial_rz_deg"),
        "actual_hover_pose": plan.get("actual_hover_pose"),
        "alignment_error_deg": plan.get("alignment_error_deg"),
        "alignment_error_scope": "robot_command_pose_readback",
        "visual_alignment_error_deg": None,  # 当前没有实物夹角测量，不能以0代替。
        "descent_confirmed": bool(plan.get("descent_confirmed", False)),
    }


def execute_grasp(robot, payload, cfg, plan=None, descend_speed=None,
                  grip_timeout=None):
    """在已连接 robot 上执行；不 connect/disconnect，供 GUI 控制器复用。"""
    plan = plan or prepare_grasp(payload, cfg, require_box=True)
    hover, grasp = plan["hover"], plan["grasp"]
    grip_cfg = cfg.get("gripper", {})
    app_cfg = cfg.get("app", {})
    min_pos = int(grip_cfg.get("grasp_check_min_pos", 50))
    open_min = int(grip_cfg.get("open_min_pos", 900))
    if descend_speed is None:
        descend_speed = float(grip_cfg.get("descend_speed_mm_s", 20.0))
    if grip_timeout is None:
        grip_timeout = float(grip_cfg.get("grip_timeout_s", 15.0))
    if not math.isfinite(descend_speed) or descend_speed <= 0.0:
        raise ValueError("descend_speed 必须为正数")
    if not math.isfinite(grip_timeout) or grip_timeout <= 0.0:
        raise ValueError("grip_timeout 必须为正数")
    api_path = gripper.check_modbus_api(robot)
    print("[夹爪接口] 实际加载: %s" % api_path)
    print("[夹爪接口] read_end_modbus/write_end_modbus: OK")
    robot.set_override(int(cfg.get("motion", {}).get("override_percent", 20)))
    initial_pose = [float(v) for v in robot.read_pose()]
    if len(initial_pose) < 6 or not all(math.isfinite(v) for v in initial_pose[:6]):
        raise ValueError("当前末端姿态无效，禁止在不知道初始角度时夹取")
    alignment_tolerance = float(grip_cfg.get("alignment_tolerance_deg", 2.0))
    if not math.isfinite(alignment_tolerance) or not 0.0 < alignment_tolerance <= 30.0:
        raise ValueError("alignment_tolerance_deg 必须在 0~30 度之间")
    base_target_rz = float(hover[5])
    execution_rz = nearest_equivalent_yaw(base_target_rz, initial_pose[5], period=180.0)
    hover = list(hover)
    grasp = list(grasp)
    hover[5] = execution_rz
    grasp[5] = execution_rz
    plan["hover"] = list(hover)
    plan["grasp"] = list(grasp)
    plan["initial_rz_deg"] = initial_pose[5]
    print("[方向] 初始实际姿态: %s" % ", ".join("%.1f" % v for v in initial_pose))
    print("[方向] 盒子决定的基础RZ=%.1f°；按当前RZ=%.1f°选择等效执行RZ=%.1f°"
          % (base_target_rz, initial_pose[5], execution_rz))
    print("[方向] 初始角度只用于减少旋转，不参与盒子长轴/短轴目标角计算")
    print("\n[1/7] 机械臂保持原位，初始化并张开夹爪 ...")
    if bool(grip_cfg.get("home_before_grasp", True)):
        print("      [夹爪Modbus] 写 0x0100=1 初始化，等待位置/状态反馈 ...")
        gripper.home(robot)
        time.sleep(1.0)
        home_pos, home_grip = gripper.wait_done(robot, grip_timeout)
        print("      初始化反馈：位置 %d‰，状态 %s"
              % (home_pos, gripper.GRIP_TEXT.get(home_grip, "?")))
        if home_grip == 3:
            return _result(False, "home", "初始化时夹爪报告物体掉落，机械臂未运动",
                           plan, home_pos, home_grip)
    else:
        print("      [夹爪Modbus] 配置 home_before_grasp=false，跳过初始化")
    force = int(grip_cfg.get("force", 40))
    speed = int(grip_cfg.get("speed", 50))
    try:
        confirmed_force = gripper.set_force(robot, force)
    except gripper.GripperError as exc:
        return _result(False, "force", "夹持力设定或回读失败，机械臂未运动：%s" % exc, plan)
    plan["gripper_force_setting_percent"] = confirmed_force
    print("      [夹爪Modbus] 力设定0x0101请求=%d%%，回读=%d%%；速度=%d；写 0x0103=1000 全开 ..."
          % (force, confirmed_force, speed))
    gripper.set_speed(robot, speed)
    gripper.open_gripper(robot)
    pos, grip = gripper.wait_done(robot, grip_timeout)
    print("      开爪反馈：位置 %d‰，状态 %s；要求位置>=%d‰、状态1/2"
          % (pos, gripper.GRIP_TEXT.get(grip, "?"), open_min))
    if pos < open_min or grip not in (1, 2):
        message = ("夹爪报告物体掉落，机械臂未运动" if grip == 3 else
                   "夹爪未可靠张开（位置%d‰，状态%d；要求位置>=%d‰且状态1/2），机械臂未运动"
                   % (pos, grip, open_min))
        return _result(False, "open", message, plan, pos, grip)
    try:
        # 千分比反馈按额定行程估算；900‰并不等于已经有80mm开口。
        opening = float(grip_cfg.get("max_opening_m", 0.08)) * min(pos / 1000.0, 1.0)
        plan["opening_clearance"] = geometry_api.get_opening_clearance(
            cfg, plan["box"], actual_opening_m=opening,
            allow_uncertain_hover=(bool(grip_cfg.get("alignment_check_only", False))
                                   and not plan.get("descent_confirmed")))
    except ValueError as exc:
        return _result(False, "open_clearance", str(exc) + "；机械臂未运动",
                       plan, pos, grip)

    print("[2/7] 开爪到位，保持初始姿态平移到安全悬停位置 ...")
    travel_hover = list(hover)
    travel_hover[3:6] = initial_pose[3:6]
    print("      平移目标: %s（不主动旋转）" % ", ".join("%.1f" % v for v in travel_hover))
    robot.move_line(travel_hover, speed=float(app_cfg.get("speed_line", 40.0)), wait=False)
    wait_move(robot)
    print("      平移到位: %s" % ", ".join("%.1f" % v for v in robot.read_pose()))

    print("[3/7] 保持悬停XYZ不变，原地旋转对齐盒子短轴 RZ=%.1f ..." % hover[5])
    robot.move_line(hover, speed=float(app_cfg.get("speed_line", 40.0)), wait=False)
    wait_move(robot)
    actual_hover = [float(v) for v in robot.read_pose()]
    errors = orientation_errors_deg(actual_hover, hover)
    plan["actual_hover_pose"] = actual_hover
    plan["alignment_error_deg"] = max(errors)
    print("      旋转到位: %s（爪尖距盒面约 %.0f mm）"
          % (", ".join("%.1f" % v for v in actual_hover),
             plan["physical_hover"] * 1000.0))
    print("      指令到位误差 RX/RY/RZ: %.2f / %.2f / %.2f°；允许最大 %.2f°"
          % (errors[0], errors[1], errors[2], alignment_tolerance))
    print("      此处仅核对机器人回读与指令一致；未测量夹爪与实物盒边的夹角。")
    if max(errors) > alignment_tolerance:
        return _result(False, "align",
                       "悬停旋转后实际姿态与目标不一致，已禁止下降；请核对实际RZ和控制库姿态约定",
                       plan, pos, grip)
    if not plan["opening_clearance"]["can_descend"]:
        return _result(False, "hover_clearance_blocked",
                       "已完成仅悬停居中试调；" + plan["opening_clearance"]["refusal_reason"]
                       + "。未下降、未闭爪；本次不可二次确认放行。", plan, pos, grip)
    if bool(grip_cfg.get("alignment_check_only", False)):
        if not plan.get("descent_confirmed"):
            return _result(True, "hover_aligned",
                           "已到悬停点并通过指令姿态回读检查，实物方向仍待核对；alignment_check_only=true，未下降。"
                           "请在GUI实物核对后二次确认；确认仅对下一次同点云任务放行，不改写配置",
                           plan, pos, grip)
        print("[二次确认] GUI已对本份点云单次放行下降；配置文件仍保持 alignment_check_only=true")

    print("[4/7] 方向复核通过，下降到自适应侧面夹取位姿 Z=%.1f（%.0f mm/s）..."
          % (grasp[2], descend_speed))
    robot.move_line(grasp, speed=descend_speed, wait=False)
    wait_move(robot)
    print("      到位: %s" % ", ".join("%.1f" % v for v in robot.read_pose()))

    print("[5/7] 写 0x0103=0 全闭命令，等待夹持力/位置/状态反馈 ...")
    pos, grip, grabbed = gripper.grab(robot, grip_timeout, min_pos=min_pos)
    print("      位置 %d‰，夹持状态 %s" % (pos, gripper.GRIP_TEXT.get(grip, "?")))
    if not grabbed:
        message = ("夹爪报告物体掉落；保持当前位置，未抬升" if grip == 3 else
                   "未夹住：需要状态2且位置>%d‰；保持原位，未抬升" % min_pos)
        return _result(False, "grip", message, plan, pos, grip)

    print("[6/7] 已夹住，抬回悬停点 ...")
    robot.move_line(hover, speed=descend_speed, wait=False)
    wait_move(robot)

    print("[7/7] 抬升后复查是否滑脱 ...")
    pos, grip = gripper.read_feed(robot)
    if grip != 2 or pos <= min_pos:
        message = ("抬升后夹爪报告物体掉落" if grip == 3 else
                   "抬升后未保持夹持，可能滑脱")
        return _result(False, "lift_verify", message, plan, pos, grip)
    print("      保持夹持：位置 %d‰，状态 %s" % (pos, gripper.GRIP_TEXT.get(grip, "?")))
    return _result(True, "done", "抓取完成，抬升后仍保持夹持", plan, pos, grip)


def _publish_result_payload(args):
    """预演的发布结果只在私有临时目录流转，绝不接触执行端监听文件。"""
    import publish_target

    def publish_and_read(path):
        rc = publish_target.main([args.result_json, "--config", args.config,
                                  "--pending", str(path), "--approach", args.approach,
                                  "--action", "grasp"])
        if rc != 0:
            return None, rc
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f), 0

    if args.dry_run:
        with tempfile.TemporaryDirectory(prefix="elfin_grasp_preview_") as directory:
            return publish_and_read(os.path.join(directory, "preview.json"))
    return publish_and_read(args.pending)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Elfin 短边优先抓取（预演/ standalone 真跑）")
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--pending", default=PENDING)
    ap.add_argument("--result-json", default=None,
                    help="先由此文件发布到 --pending，再预演/抓取；GUI 预演使用")
    ap.add_argument("--approach", default="0,0,1")
    ap.add_argument("--tip-clearance", type=float, default=None,
                    help="已弃用：新版按侧面中点优先与凹面避让计算；传入会拒绝执行")
    ap.add_argument("--descend-speed", type=float, default=None,
                    help="机械臂下降速度mm/s；默认读 gripper.descend_speed_mm_s")
    ap.add_argument("--grip-timeout", type=float, default=None,
                    help="夹爪反馈等待秒数；默认读 gripper.grip_timeout_s")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-confirm", action="store_true")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    if args.result_json:
        payload, rc = _publish_result_payload(args)
        if rc != 0:
            return rc
    else:
        if not os.path.exists(args.pending):
            print("目标文件不存在: %s（先识别、导出点云并发送目标）" % args.pending)
            return 1
        with open(args.pending, "r", encoding="utf-8") as f:
            payload = json.load(f)
    try:
        plan = prepare_grasp(payload, cfg, args.tip_clearance,
                             require_box=bool(args.result_json) or not args.dry_run)
    except (KeyError, TypeError, ValueError) as exc:
        print("抓取参数校验失败: %s" % exc)
        return 1
    descend_speed = (float(args.descend_speed) if args.descend_speed is not None
                     else float(cfg.get("gripper", {}).get("descend_speed_mm_s", 20.0)))
    print_grasp_plan(plan, cfg, descend_speed)
    if args.dry_run:
        print("Dry-run：只计算，不运动")
        return 0

    if not args.no_confirm and sys.stdin.isatty():
        print("\n即将真实接触药盒。确认识别点、夹爪方向、急停和 Modbus 均已检查。")
        try:
            ans = input("确认执行抓取？[yes/N] ").strip().lower()
        except EOFError:
            ans = ""
        if ans != "yes":
            print("已取消")
            return 0

    ElfinRobot, _ElfinError = load_elfin(cfg)
    robot = ElfinRobot(cfg)
    try:
        app_cfg = cfg.get("app", {})
        robot.connect(power_on=app_cfg.get("power_on", True),
                      enable=app_cfg.get("enable", True))
        result = execute_grasp(robot, payload, cfg, plan, args.descend_speed,
                               args.grip_timeout)
        print("%s %s" % ("成功:" if result["ok"] else "失败:", result["message"]))
        return 0 if result["ok"] else 2
    except KeyboardInterrupt:
        print("\n用户中断")
        return 130
    except Exception as exc:  # noqa: BLE001 - 顶层守护
        print("\n抓取失败: %s" % exc)
        print("机械臂/夹爪可能停在中间姿态，请人工确认现场后处置。")
        return 3
    finally:
        try:
            robot.disconnect()
        except Exception:  # noqa: BLE001
            pass


if __name__ == "__main__":
    sys.exit(main())
