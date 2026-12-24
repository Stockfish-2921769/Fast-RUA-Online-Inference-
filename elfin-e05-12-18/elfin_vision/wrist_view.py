"""V3 单次换视角。只处理 RGB 光心与法兰的几何关系，不发送运动。"""
import math

import cv2
import numpy as np

from wrist_geometry import (
    base_camera, base_from_flange, camera_k, flange_pose_in_base, matrix_to_pose,
    project_mask_to_top, box_from_mask_and_depth,
)


def project_pixels(points_base, camera, intrinsics):
    points = (np.asarray(points_base) - camera[:3, 3]) @ camera[:3, :3]
    if not np.isfinite(points).all() or np.any(points[:, 2] <= 0):
        raise ValueError('目标位于相机视野后方')
    uv, _ = cv2.projectPoints(points, np.zeros(3), np.zeros(3), camera_k(intrinsics),
                              np.asarray(intrinsics.get('distortion', []), float))
    pixels = uv.reshape(-1, 2)
    size = np.array([intrinsics['width'], intrinsics['height']])
    if not np.isfinite(pixels).all() or np.any(pixels < 2) or np.any(pixels >= size - 2):
        raise ValueError('目标超出预计画面，请增大拍摄距离或重新取景')
    return pixels


def view_distance(long_mm, short_mm, factor):
    """球心在盒顶中心，基准长度为拟合矩形的半对角线。"""
    if not all(math.isfinite(x) and x > 0 for x in (long_mm, short_mm, factor)):
        raise ValueError('盒长、盒宽和半径倍数须为正数')
    corner = math.hypot(long_mm, short_mm) / 2
    requested = corner * factor
    return corner, requested, min(600., max(300., requested))


def plan_view(snapshot, mask, calibration, historical_tcp, cfg, distance_mm, tilt_deg, azimuth_deg,
              *, fixed_box=None, radius_factor=None):
    """以盒顶为球心，方位相对长轴。四个对称方向只选一个，不执行搜索。"""
    if not (0 <= tilt_deg <= 45 and 0 <= azimuth_deg <= 90):
        raise ValueError('拍摄参数超出范围')
    act = snapshot['act_pos']
    intr = snapshot['intrinsics']
    current = base_from_flange(act)
    camera = base_camera(calibration, act, historical_tcp)
    # T_Camera_Flange = inv(T_Base_Camera) @ T_Base_Flange，已包含历史 TCP 换系。
    flange_to_camera = np.linalg.inv(camera) @ current
    # 首帧 335 给出 Base 下目标；HP60C 只提供自己的内参、时间基准及当前法兰位姿。
    details = {'source_camera': 'Gemini335' if fixed_box is not None else 'HP60C'}
    box = fixed_box
    if box is None and radius_factor is not None:
        box = box_from_mask_and_depth(snapshot['xyz'], mask, camera, intr)
    if box is not None:
        target = np.array([*box['center_base_xy_m'], box['top_m']], float)
        axis = np.asarray(box['long_axis_base_xy'], float)
        yaw = math.atan2(axis[1], axis[0])
        corners = np.asarray(box['rectangle_fit']['corners_base_xy_m'] if fixed_box is not None
                             else box['rectangle_corners_base_xy_m'])
        rim = np.c_[corners, np.full(4, target[2])]
        if box.get('bottom_m') is not None:
            rim = np.vstack((rim, np.c_[corners, np.full(4, box['bottom_m'])]))
        length, width = box['long_m'] * 1000, box['short_m'] * 1000
        details.update(box_long_mm=length, box_short_mm=width, long_axis_base_xy=axis.tolist())
        if radius_factor is not None:
            corner, requested, distance_mm = view_distance(length, width, radius_factor)
            details.update(radius_factor=radius_factor, corner_mm=corner, requested_mm=requested)
    else:
        # 保留单独用 HP60C 手填距离时的粗定位逻辑。
        rim, _, _, _ = project_mask_to_top(snapshot['xyz'], mask, camera, intr)
        rect = cv2.minAreaRect(rim[:, :2].astype(np.float32))
        if min(rect[1]) <= 0:
            raise ValueError('初始轮廓无法确定盒体方向')
        target = np.r_[rect[0], np.median(rim[:, 2])]
        yaw = math.radians(rect[2] + (90 if rect[1][0] < rect[1][1] else 0))
    if not 300 <= distance_mm <= 600:
        raise ValueError('拍摄距离须在 300～600 mm 内')
    tilt, azimuth = np.radians([tilt_deg, azimuth_deg])
    radius = distance_mm / 1000
    # 直线段的法兰最低点在端点。按工具长度和半开口预留转动空间。
    tool_radius = cfg['robot']['flange_to_tip_m'] + cfg['gripper']['max_opening_m'] / 2
    min_z = target[2] + tool_radius + cfg['robot']['tip_hover_m']
    motion = cfg['motion']
    candidates = []
    for phi in (yaw + azimuth, yaw - azimuth, yaw + math.pi + azimuth, yaw + math.pi - azimuth):
        # RGB 光学系 +Z 对准盒顶。保留原图横轴在新像平面上的投影，减少手腕翻转。
        forward = -np.array([math.sin(tilt)*math.cos(phi), math.sin(tilt)*math.sin(phi), math.cos(tilt)])
        down = np.cross(forward, camera[:3, 0])
        if np.linalg.norm(down) < 1e-6:
            continue
        down /= np.linalg.norm(down)
        desired = np.eye(4)
        desired[:3, :3] = np.column_stack((np.cross(down, forward), down, forward))
        desired[:3, 3] = target - radius * forward
        flange = desired @ flange_to_camera
        travel = float(np.linalg.norm(flange[:3, 3] - current[:3, 3]))
        turn = math.acos(np.clip((np.trace(current[:3, :3].T @ flange[:3, :3]) - 1) / 2, -1, 1))
        if min(current[2, 3], flange[2, 3]) < min_z or flange[2, 2] > -.7:
            continue
        if travel * 1000 > motion['max_step_mm'] or math.degrees(turn) > motion['max_step_deg']:
            continue
        limits = cfg.get('limits', {})
        xyz_mm = flange[:3, 3] * 1000
        if limits.get('cartesian_min') and np.any(xyz_mm < limits['cartesian_min'][:3]):
            continue
        if limits.get('cartesian_max') and np.any(xyz_mm > limits['cartesian_max'][:3]):
            continue
        try:
            project_pixels(rim, desired, intr)
        except ValueError:
            continue
        candidates.append((travel + tool_radius * turn, flange, desired, travel, turn))
    if not candidates:
        raise ValueError('没有满足取景、工具净空和单步范围的拍摄位姿，请从更高的俯视位置拍照或调整参数')
    _, flange, desired, travel, turn = min(candidates, key=lambda item: item[0])
    return {
        **details, 'target_base_m': target.tolist(), 'camera_base_m': desired[:3, 3].tolist(),
        'start_pose': flange_pose_in_base(act), 'flange_pose': matrix_to_pose(flange),
        'distance_mm': distance_mm, 'tilt_deg': tilt_deg, 'azimuth_deg': azimuth_deg,
        'travel_mm': travel * 1000, 'turn_deg': math.degrees(turn),
        'rgb_stamp': snapshot['rgb_stamp'], 'depth_stamp': snapshot['depth_stamp'],
    }
