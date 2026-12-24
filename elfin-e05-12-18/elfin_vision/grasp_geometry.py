#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""抓取高度、开口保护与经验XY补偿；数值在 config_elfin.json 中维护。"""

import math
import hashlib
import json

# 调用方据此识别新旧文件混用；旧版仍读取 robot.tip_clearance_m。
GEOMETRY_VERSION = "axis-xy-comp-v8"


def _flange_xy_to_base(tx_m, ty_m, yaw_deg):
    """法兰系 XY 转到 Base 水平面。抓取姿态约定 RX=180、RY=0、R=Rz(yaw)*Rx(180)。"""
    yaw = math.radians(float(yaw_deg))
    cos_y, sin_y = math.cos(yaw), math.sin(yaw)
    return [tx_m * cos_y + ty_m * sin_y, tx_m * sin_y - ty_m * cos_y]


def get_xy_compensation(cfg, target_rz_deg):
    """法兰系标定 XY（优先）加上可选的经验一维补偿。

    2026-12-17 四点标定给出针尖相对法兰的 X/Y；经验 distance_m 默认改为 0。
    旧的半平面 12 mm 补偿仍可按配置打开，但不能和控制器 TCP_2 叠加。
    """
    settings = cfg.get("gripper", {}).get("xy_compensation", {})
    distance = float(settings.get("distance_m", 0.0))
    reference = float(settings.get("reference_rz_deg", 5.328598062578095))
    guard = float(settings.get("boundary_guard_deg", 5.0))
    yaw = float(target_rz_deg)
    flange_xy = settings.get("flange_xy_m") or [0.0, 0.0]
    if not isinstance(flange_xy, (list, tuple)) or len(flange_xy) != 2:
        raise ValueError("xy_compensation.flange_xy_m 须为两个数，单位米")
    tx, ty = float(flange_xy[0]), float(flange_xy[1])
    if (not all(math.isfinite(v) for v in (distance, reference, guard, yaw, tx, ty))
            or abs(distance) > 0.05 or not 0.0 < guard < 90.0
            or abs(tx) > 0.05 or abs(ty) > 0.05):
        raise ValueError("XY补偿设置无效：distance/flange_xy须在±0.05m内，方向分界保护须在0~90度内")
    tcp_name = str(cfg.get("robot", {}).get("tcp_name", "TCP"))
    if (distance or tx or ty) and tcp_name != "TCP":
        raise ValueError("代码XY补偿只允许使用法兰零偏置TCP；请切回TCP，禁止叠加控制器TCP偏移")
    delta = (yaw - reference + 90.0) % 180.0 - 90.0
    if distance and abs(delta) >= 90.0 - guard:
        raise ValueError("XY补偿方向接近分界（距参考轴%.2f°）；两组实测不足以确定该侧，未运动"
                         % abs(delta))
    axis = reference + delta
    radians = math.radians(axis)
    empirical = [distance * math.cos(radians), distance * math.sin(radians)]
    flange_base = _flange_xy_to_base(tx, ty, yaw)
    return {
        "mode": "flange_xy" if (tx or ty) else "reference_half_plane",
        "distance_m": distance,
        "reference_rz_deg": reference,
        "axis_rz_deg": axis,
        "boundary_guard_deg": guard,
        "flange_xy_m": [tx, ty],
        "offset_base_m": [empirical[0] + flange_base[0], empirical[1] + flange_base[1]],
    }


def grasp_config_signature(cfg):
    """发布/执行使用同一配置，阻止常驻执行器继续使用内存中的旧参数。"""
    data = {key: cfg.get(key, {}) for key in ("robot", "gripper", "app", "motion")}
    return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=True,
                                    allow_nan=False).encode("utf-8")).hexdigest()








def get_opening_clearance(cfg, box, actual_opening_m=None, allow_uncertain_hover=False):
    """检查盒宽、每侧间隙与尚未验证的居中误差；与Z方向冗余独立。"""
    grip = cfg.get("gripper", {})
    opening = float(grip.get("max_opening_m", 0.08))
    limit = float(grip.get("max_grasp_width_m", 0.0785))
    gap = float(grip.get("jaw_side_clearance_m", 0.00075))
    uncertainty = float(grip.get("center_uncertainty_m", 0.0))
    if (not all(math.isfinite(v) for v in (opening, limit, gap, uncertainty))
            or not 0 < opening <= 0.08 or not 0 < limit <= opening
            or gap <= 0 or uncertainty < 0
            or limit + 2 * gap > opening + 1e-9):
        raise ValueError("横向开口设置无效：抓取宽度上限+两侧间隙不得超过物理开口")
    width = max(float(box["short_m"]), float(box.get("collision_width_m", box["short_m"])))
    if not math.isfinite(width) or width <= 0:
        raise ValueError("开口检查宽度无效")
    if width > limit + 1e-9:
        raise ValueError("盒子开口检查宽度 %.2f mm > 抓取上限 %.2f mm，禁止夹取"
                         % (width * 1000, limit * 1000))
    available_opening = opening if actual_opening_m is None else float(actual_opening_m)
    if (not math.isfinite(available_opening)
            or not 0 < available_opening <= opening + 1e-9):
        raise ValueError("实际开口估计无效")
    remaining = (available_opening - width) / 2.0 - uncertainty
    refusal = None
    if remaining + 1e-9 < gap:
        refusal = ("横向余量不足：检查宽度%.2f mm，居中未验证误差%.2f mm，"
                   "最坏每侧间隙%.2f mm < 要求%.2f mm，禁止夹取"
                   % (width * 1000, uncertainty * 1000, remaining * 1000, gap * 1000))
        if not allow_uncertain_hover:
            raise ValueError(refusal)
    return {"checked_width_m": width, "max_grasp_width_m": limit,
            "available_opening_m": available_opening,
            "jaw_side_clearance_m": gap, "center_uncertainty_m": uncertainty,
            "worst_side_clearance_m": remaining,
            "can_descend": refusal is None, "refusal_reason": refusal}


def _number(mapping, key, minimum=None, group="robot"):
    if key not in mapping:
        raise ValueError("config_elfin.json 缺少 %s.%s" % (group, key))
    value = float(mapping[key])
    if not math.isfinite(value):
        raise ValueError("%s.%s 必须是有限数值" % (group, key))
    if minimum is not None and value < minimum:
        raise ValueError("%s.%s 必须 >= %s" % (group, key, minimum))
    return value


def get_grasp_geometry(cfg):
    """从配置读取 TCP、工具长度和爪尖悬停高度。"""
    robot = cfg.get("robot", {})
    tcp_name = str(robot.get("tcp_name", "TCP"))
    # 法兰 TCP 才需要程序补偿；爪尖 TCP 的偏移已由控制器计算。
    tool_z_offset = (_number(robot, "flange_to_tip_m", 0.0)
                     if tcp_name == "TCP" else 0.0)
    hover_m = _number(robot, "tip_hover_m", 0.0)
    if hover_m <= 0.0:
        raise ValueError("robot.tip_hover_m 必须大于 0")
    return {
        "tcp_name": tcp_name,
        "tool_z_offset_m": tool_z_offset,
        "hover_m": hover_m,
        "standoff_m": tool_z_offset + hover_m,
    }


def get_contact_geometry(cfg, box, target_top_m):
    """优先侧面中点；凹面会碰盒顶时，整体上移到安全的侧面接触高度。

    小盒缩短实际接触段，爪尖离盒底保留min(固定上限,盒高*比例)。
    接触段必须在盒侧上下余量内，凹面必须高于盒顶加余量；高度中点是
    首选位置而非硬约束。名义有效指面与爪尖到凹面的距离均来自实测配置。
    """
    gripper = cfg.get("gripper", {})
    effective = _number(gripper, "effective_length_m", 0.0, "gripper")
    groove_from_tip = _number(gripper, "groove_from_tip_m", 0.0, "gripper")
    margin_max = _number(gripper, "safety_margin_max_m", 0.0, "gripper")
    margin_ratio = _number(gripper, "safety_margin_ratio", 0.0, "gripper")
    if effective <= 0.0:
        raise ValueError("gripper.effective_length_m 必须大于 0")
    if groove_from_tip <= 0.0:
        raise ValueError("gripper.groove_from_tip_m 必须大于 0")
    if margin_max <= 0.0:
        raise ValueError("gripper.safety_margin_max_m 必须大于 0")
    if not 0.0 < margin_ratio < 0.5:
        raise ValueError("gripper.safety_margin_ratio 必须大于 0 且小于 0.5")

    try:
        height = float(box["height_m"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("缺少有效盒高：请检查本次盒顶和支撑面的深度测量") from exc
    if not math.isfinite(height) or not 0.005 <= height <= 0.30:
        raise ValueError("盒高必须在 5~300 mm；请核对本次深度测量")

    top = float(target_top_m)
    if not math.isfinite(top):
        raise ValueError("盒面 Base Z 必须是有限数值")
    if box.get("bottom_m") is not None:
        bottom = float(box["bottom_m"])
        if not math.isfinite(bottom):
            raise ValueError("点云盒底 Base Z 无效")
        # 点云盒顶与中位深度目标可略有差异；超过 30 mm 则拒绝自动高度。
        if abs((top - bottom) - height) > 0.03:
            raise ValueError("盒高与视觉盒面不一致，请重新测量盒顶和支撑面")
        center = bottom + height / 2.0
    else:
        bottom = top - height
        center = top - height / 2.0

    margin = min(margin_max, height * margin_ratio)
    physical_top = bottom + height
    # 先确定可用接触长度。凹面和指面间必须能同时留出上下余量；
    # 与盒高无关的工具约束为 used <= groove_from_tip - 2*margin。
    used_by_edges = height - 2.0 * margin
    used_by_groove = groove_from_tip - 2.0 * margin
    used_length = min(effective, used_by_edges, used_by_groove)
    if used_length <= 0.0:
        raise ValueError("盒高或凹面距爪尖不足以容纳有效接触段和上下安全余量，禁止下降")

    preferred_tip_z = center - used_length / 2.0
    # tip+groove >= top+margin；tip >= bottom+margin。
    min_tip_z = max(bottom + margin, physical_top + margin - groove_from_tip)
    # 接触段上端也必须在盒顶以下，保持正的侧面接触长度。
    max_tip_z = physical_top - margin - used_length
    if min_tip_z > max_tip_z + 1e-9:
        raise ValueError("凹面避让后无可用侧面接触高度，禁止下降")
    tip_z = min(max(preferred_tip_z, min_tip_z), max_tip_z)
    contact_center = tip_z + used_length / 2.0
    center_shift = contact_center - center
    if center_shift > 1e-9:
        strategy = "raised_for_groove"
        strategy_text = "高盒：为避让凹面上移接触段"
    elif used_by_edges < effective - 1e-9:
        strategy = "short_box_clearance"
        strategy_text = "短盒：缩短接触段并保留盒底/盒顶余量"
    else:
        strategy = "box_midpoint"
        strategy_text = "侧面中点：当前凹面余量足够"
    bottom_clearance = tip_z - bottom
    top_clearance = physical_top - (tip_z + used_length)
    groove_clearance = tip_z + groove_from_tip - physical_top
    if min(bottom_clearance, top_clearance, groove_clearance) + 1e-9 < margin:
        raise ValueError("内部高度校验失败：夹持段或凹面超出安全范围")
    if used_length < 0.01:
        print("[警告] 受盒高/工具几何限制，本次使用指面不足 10 mm，请核对是否适合夹取")

    hover_tip_z = top + get_grasp_geometry(cfg)["hover_m"]
    descent = hover_tip_z - tip_z
    if descent <= 0.0:
        raise ValueError("抓取点不低于悬停点，请检查盒高和点云")
    return {
        "box_height_m": height,
        "box_bottom_m": bottom,
        "box_top_m": physical_top,
        "box_side_center_m": center,
        "contact_center_m": contact_center,
        "contact_center_shift_m": center_shift,
        "contact_bottom_m": tip_z,
        "contact_top_m": tip_z + used_length,
        "preferred_tip_m": preferred_tip_z,
        "contact_strategy": strategy,
        "contact_strategy_text": strategy_text,
        "effective_length_m": effective,
        "groove_from_tip_m": groove_from_tip,
        "used_length_m": used_length,
        "safety_margin_m": margin,
        "bottom_clearance_m": bottom_clearance,
        "top_clearance_m": top_clearance,
        "groove_clearance_m": groove_clearance,
        "tip_grasp_m": tip_z,
        "descent_m": descent,
        "height_source": str(box.get("height_source", "unknown")),
    }


def get_tool_z_offset(cfg):
    return get_grasp_geometry(cfg)["tool_z_offset_m"]


def get_default_standoff(cfg):
    return get_grasp_geometry(cfg)["standoff_m"]


def resolve_target_geometry(payload, cfg):
    """校验发布目标和当前配置，避免修改配置后误用旧目标。"""
    geometry = get_grasp_geometry(cfg)
    payload_tcp = payload.get("tcp_name")
    if payload_tcp is not None and str(payload_tcp) != geometry["tcp_name"]:
        raise ValueError("目标 TCP=%s，但当前配置 TCP=%s；请重新发布目标"
                         % (payload_tcp, geometry["tcp_name"]))
    if "hover_m" in payload:
        hover_m = float(payload["hover_m"])
        standoff = float(payload.get("standoff_m",
                                    geometry["tool_z_offset_m"] + hover_m))
    elif "standoff_m" in payload:
        raise ValueError("目标文件是旧格式，缺少 hover_m；请重新发送目标")
    else:
        # 保留手工构造目标文件的兼容路径，但高度仍来自同一配置。
        return (geometry["standoff_m"], geometry["tool_z_offset_m"],
                geometry["hover_m"])
    expected = geometry["tool_z_offset_m"] + geometry["hover_m"]
    if (not math.isfinite(standoff) or not math.isfinite(hover_m)
            or abs(standoff - expected) > 1e-6
            or abs(hover_m - geometry["hover_m"]) > 1e-6):
        raise ValueError("目标高度与当前配置不一致：目标 standoff=%.4f、hover=%.4f，"
                         "当前配置 standoff=%.4f、hover=%.4f；请重新发布"
                         % (standoff, hover_m, expected, geometry["hover_m"]))
    return standoff, geometry["tool_z_offset_m"], hover_m
