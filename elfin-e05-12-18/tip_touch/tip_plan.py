"""尖点触碰：像素点 → 机座 → 法兰指令。控制器 TCP 全 0，工具用 TCP_4。"""
import json
import math
from pathlib import Path

import numpy as np

from wrist_geometry import (
    base_camera, camera_k, flange_pose_in_base, matrix_to_pose, pose_matrix, validate_transform,
)
import rod_tip as rod_tip_mod

HERE = Path(__file__).resolve().parent
VISION = HERE.parent / 'elfin_vision'
HISTORICAL_TCP = [0, 0, 0, 0, 0, 0]
TOOL_TCP_MM = [1.645, -2.243, 190.078, 0.0, 0.0, 0.0]


def camera_from_eye_to_hand(path=None):
    path = Path(path or VISION / 'eye_to_hand.json')
    data = json.loads(path.read_text(encoding='utf8'))
    if str(data.get('robot', '')).lower() not in ('', 'elfin_e05'):
        raise ValueError('eye_to_hand.json 不是 Elfin E05 外参')
    t = np.eye(4)
    t[:3, :3] = np.asarray(data['rotation'], float)
    t[:3, 3] = np.asarray(data['translation'], float)
    return validate_transform(t)


def load_tool_tcp(path=None):
    data = json.loads(Path(path or HERE / 'tool_tcp4.json').read_text(encoding='utf8'))
    tcp = [float(v) for v in data['tcp_4_tip_mm_deg']]
    if len(tcp) != 6:
        raise ValueError('tool_tcp4.json 的 tcp_4_tip_mm_deg 须为 6 个数')
    return tcp


def _valid_depth(xyz):
    return np.isfinite(xyz).all(axis=2) & (xyz[:, :, 2] > 0.05) & (xyz[:, :, 2] < 2.5)


def points_in_base(xyz, camera, take):
    t = validate_transform(camera)
    pts = np.asarray(xyz, float)[take] @ t[:3, :3].T + t[:3, 3]
    return pts, t


def table_z_m(xyz, camera):
    """整幅有效点里偏低的一层，当作桌面高度（米）。"""
    take = _valid_depth(xyz)
    if take.sum() < 80:
        raise ValueError('整幅有效深度太少，无法估计桌面，请换角度重拍')
    pts, _ = points_in_base(xyz, camera, take)
    z = np.sort(pts[:, 2])
    lo = int(0.05 * len(z))
    hi = int(0.40 * len(z))
    band = z[lo:max(hi, lo + 20)]
    return float(np.median(band))


def _erode_mask(mask, pixels=1):
    mask = np.asarray(mask, bool)
    if pixels <= 0 or mask.sum() < 400:
        return mask
    import cv2
    k = 2 * int(pixels) + 1
    return cv2.erode(mask.astype(np.uint8), np.ones((k, k), np.uint8), iterations=1).astype(bool)


def _dilate_mask(mask, pixels):
    mask = np.asarray(mask, bool)
    if pixels <= 0:
        return mask
    import cv2
    k = 2 * int(pixels) + 1
    return cv2.dilate(mask.astype(np.uint8), np.ones((k, k), np.uint8), iterations=1).astype(bool)


def object_window(shape, mask=None, pixel=None, margin=24, min_size=64):
    """含点击/分割的局部窗口。桌面高度仍用整幅图估，物体深度只在窗口里找。"""
    h, w = int(shape[0]), int(shape[1])
    if mask is not None and np.asarray(mask, bool).any():
        ys, xs = np.where(np.asarray(mask, bool))
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
    elif pixel is not None:
        u, v = int(round(pixel[0])), int(round(pixel[1]))
        x0, x1, y0, y1 = u, u + 1, v, v + 1
    else:
        return 0, 0, w, h
    x0 -= margin
    y0 -= margin
    x1 += margin
    y1 += margin
    if x1 - x0 < min_size:
        extra = min_size - (x1 - x0)
        x0 -= extra // 2
        x1 = x0 + min_size
    if y1 - y0 < min_size:
        extra = min_size - (y1 - y0)
        y0 -= extra // 2
        y1 = y0 + min_size
    x0 = max(0, x0)
    y0 = max(0, y0)
    x1 = min(w, max(x0 + 1, x1))
    y1 = min(h, max(y0 + 1, y1))
    return x0, y0, x1, y1


def _mask_uv(mask, pixel=None):
    if pixel is not None:
        return float(pixel[0]), float(pixel[1])
    ys, xs = np.where(np.asarray(mask, bool))
    if len(xs) < 1:
        raise ValueError('分割为空')
    return float(np.median(xs)), float(np.median(ys))


def _tip_on_table_ray(xyz, camera, intr, mask, pixel=None):
    table = table_z_m(xyz, camera)
    u, v = _mask_uv(mask, pixel)
    origin, direction = pixel_ray_base(u, v, camera, intr)
    hit = intersect_z_plane(origin, direction, table)
    return hit, origin, 'wrist_depth_table_ray'


def tip_from_mask(xyz, mask, camera, top_mm=5.0):
    """分割后去掉桌面混合深度，取机座 Z 最高的一簇当尖点。深度全在桌面则拒绝。"""
    xyz = np.asarray(xyz, float)
    mask = _erode_mask(mask, 1)
    if xyz.shape[:2] != mask.shape:
        raise ValueError('分割图与深度尺寸不一致')
    valid = mask & _valid_depth(xyz)
    if valid.sum() < 12:
        raise ValueError('分割里有效深度太少。侧视请点在物体上再分割，不要点桌面。')
    table = table_z_m(xyz, camera)
    pts, _ = points_in_base(xyz, camera, valid)
    cam_pts = xyz[valid]
    z = pts[:, 2]
    raised = z >= table + 0.008
    rows = np.where(mask)[0]
    tall_in_image = (rows.max() - rows.min()) > 0.18 * mask.shape[0] if len(rows) else False
    if raised.sum() < 12:
        if tall_in_image:
            raise ValueError(
                '分割是立着的物体，但深度几乎全在桌面（桌面约 %.0f mm），无法识别顶端，禁止运动。请换俯视或靠近再分割。'
                % (table * 1000.0))
        keep = np.ones(len(z), bool)
    else:
        keep = raised
        zmax = float(z[keep].max())
        fly = z[keep] > zmax - 0.04
        if fly.sum() >= 5:
            idx = np.where(keep)[0][fly]
            inner = np.zeros(len(z), bool)
            inner[idx] = True
            keep = inner
    z = pts[keep, 2]
    top = float(np.percentile(z, 95))
    peak = z >= top - max(0.002, float(top_mm) / 1000.0)
    if peak.sum() < 5:
        peak = z >= np.percentile(z, 90)
    cluster = pts[keep][peak]
    target = np.median(cluster, axis=0)
    cam = cam_pts[keep][peak].mean(axis=0)
    if not np.isfinite(target).all():
        raise ValueError('顶端坐标无效')
    return target, cam


def _wrist_prior_z(xyz, camera, intr, mask, pixel, prior_tip, table):
    """立着的尖点俯视常常没有深度：高度用第一段 335，XY 用腕部点击射线交该高度。"""
    prior = np.asarray(prior_tip, float).reshape(3)
    if not np.isfinite(prior).all() or float(prior[2]) < table + 0.012:
        return None
    u, v = _mask_uv(mask, pixel)
    origin, direction = pixel_ray_base(u, v, camera, intr)
    hit = intersect_z_plane(origin, direction, float(prior[2]))
    return hit, origin, 'wrist_xy_prior_z'


def _mask_elongated(mask):
    ys, xs = np.where(np.asarray(mask, bool))
    if len(xs) < 20:
        return False
    hh = int(ys.max() - ys.min()) + 1
    ww = int(xs.max() - xs.min()) + 1
    return max(hh, ww) > 1.4 * min(hh, ww)


def wrist_xy_keep_335_z(mask, camera, pixel, intr, prior_tip):
    """腕部只用点击/分割射线修 XY，高度锁在外部相机算出的 Z。"""
    if prior_tip is None:
        raise ValueError('没有外部相机高度。请先用 335 完成第一段再点腕部。')
    if intr is None:
        raise ValueError('腕部缺少内参，无法只用 XY 射线')
    prior = np.asarray(prior_tip, float).reshape(3)
    if not np.isfinite(prior).all():
        raise ValueError('外部相机高度无效')
    u, v = _mask_uv(mask, pixel)
    origin, direction = pixel_ray_base(u, v, camera, intr)
    hit = intersect_z_plane(origin, direction, float(prior[2]))
    return hit, origin, 'wrist_xy_335_z'


def tip_from_wrist_depth(xyz, mask, camera, pixel=None, top_mm=5.0, intr=None, prior_tip=None,
                         cfg=None):
    """有 335 高度时腕部只修 XY。无先验时才用腕部深度（单独腕部试验）。"""
    xyz = np.asarray(xyz, float)
    mask = np.asarray(mask, bool)
    if xyz.shape[:2] != mask.shape:
        raise ValueError('分割图与腕部深度尺寸不一致')
    if prior_tip is not None:
        return wrist_xy_keep_335_z(mask, camera, pixel, intr, prior_tip)
    if intr is not None:
        try:
            tu, tv, _ = rod_tip_mod.rgb_tip_pixel(mask, pixel)
            valid = rod_tip_mod._valid_xyz(xyz)

            def _bad(u, v):
                iu, iv = int(round(u)), int(round(v))
                if not (0 <= iv < valid.shape[0] and 0 <= iu < valid.shape[1]):
                    return True
                return not bool(valid[iv, iu])

            tip_missing = _bad(tu, tv) or (pixel is not None and _bad(pixel[0], pixel[1]))
        except ValueError:
            tip_missing = True
        if tip_missing:
            try:
                tip_cam, _ = rod_tip_mod.estimate_rod_tip(
                    xyz, mask, intr, click=pixel, params=rod_tip_mod.rod_cfg(cfg))
                target = rod_tip_mod.tip_cam_to_base(tip_cam, camera)
                if not np.isfinite(target).all():
                    raise ValueError('轴线尖点无效')
                return target, tip_cam, 'rod_axis_ray'
            except ValueError as exc:
                if _mask_elongated(mask):
                    raise
                rod_tip_mod.LAST_DEBUG = {
                    'fallback': str(exc),
                    'tip_pixel_u': float(pixel[0]) if pixel is not None else 0.0,
                    'tip_pixel_v': float(pixel[1]) if pixel is not None else 0.0,
                }
    table = table_z_m(xyz, camera)
    x0, y0, x1, y1 = object_window(xyz.shape, mask, pixel)
    sub_xyz = xyz[y0:y1, x0:x1]
    sub_mask = mask[y0:y1, x0:x1]
    interior = sub_mask & _valid_depth(sub_xyz)
    if interior.sum() >= 12:
        pts, _ = points_in_base(sub_xyz, camera, interior)
        cam_pts = sub_xyz[interior]
        z = pts[:, 2]
        raised = z >= table + 0.005
        if raised.sum() >= 8:
            keep = raised
            top = float(np.percentile(z[keep], 92))
            peak = z[keep] >= top - max(0.002, float(top_mm) / 1000.0)
            if peak.sum() < 5:
                peak = z[keep] >= np.percentile(z[keep], 85)
            cluster = pts[keep][peak]
            cam = cam_pts[keep][peak].mean(axis=0)
            target = np.median(cluster, axis=0)
            source = 'wrist_depth_top_roi'
            if pixel is not None and intr is not None:
                target = refine_xy_on_z(target, pixel[0], pixel[1], camera, intr)
                source = source + '_xy_ray'
            elif pixel is not None:
                try:
                    click, _ = pixel_to_base(xyz, pixel[0], pixel[1], camera, radius=5)
                    target = np.array([click[0], click[1], max(float(click[2]), float(target[2]))])
                    source = source + '_click_xy'
                except ValueError:
                    pass
            if not np.isfinite(target).all():
                raise ValueError('腕部深度得到的尖点无效')
            return target, cam, source
    if prior_tip is not None and intr is not None:
        used = _wrist_prior_z(xyz, camera, intr, mask, pixel, prior_tip, table)
        if used is not None:
            return used
    if interior.sum() < 12:
        for px in (6, 12, 24, 40):
            ring = _dilate_mask(sub_mask, px) & _valid_depth(sub_xyz)
            if ring.sum() >= 12:
                break
        else:
            ring = None
        if ring is not None and prior_tip is None:
            if intr is not None:
                return _tip_on_table_ray(xyz, camera, intr, mask, pixel)
    if intr is not None:
        return _tip_on_table_ray(xyz, camera, intr, mask, pixel)
    raise ValueError(
        '立着的尖点在俯视深度图上是空洞。请先用 335 点顶端分割（保留高度），再在腕部点尖端修 XY。')


def snapshot_intrinsics(snapshot):
    for key in ('intrinsics', 'rgb'):
        item = snapshot.get(key) if snapshot else None
        if isinstance(item, dict) and item.get('fx'):
            return item
    return None


def pixel_ray_base(u, v, camera, intr):
    import cv2
    k = camera_k(intr)
    dist = np.asarray(intr.get('distortion', []), float)
    uv = np.array([[[float(u), float(v)]]], np.float64)
    xy = cv2.undistortPoints(uv, k, dist if dist.size else None).reshape(2)
    d_cam = np.array([xy[0], xy[1], 1.0], float)
    d_cam = d_cam / np.linalg.norm(d_cam)
    t = validate_transform(camera)
    return t[:3, 3].copy(), t[:3, :3] @ d_cam


def intersect_z_plane(origin, direction, z0):
    origin = np.asarray(origin, float)
    direction = np.asarray(direction, float)
    if abs(direction[2]) < 1e-8:
        raise ValueError('射线与桌面平行，换角度')
    t = (float(z0) - origin[2]) / direction[2]
    if t <= 0.02:
        raise ValueError('射线与桌面不相交')
    return origin + t * direction


def refine_xy_on_z(target, u, v, camera, intr):
    """点击像素的射线交到目标高度平面，XY 不再用金属件上的深度。"""
    origin, direction = pixel_ray_base(u, v, camera, intr)
    hit = intersect_z_plane(origin, direction, target[2])
    return np.array([hit[0], hit[1], float(target[2])])


def tip_from_silhouette(xyz, mask, camera, intr, pixel=None):
    """物体上没有可用深度时：桌面交点给根部 XY，轮廓顶端射线交竖直线给尖点。"""
    mask = np.asarray(mask, bool)
    table = table_z_m(xyz, camera)
    ys, xs = np.where(mask)
    if len(ys) < 20:
        raise ValueError('轮廓像素太少，无法用轮廓推三维')
    tall = (ys.max() - ys.min()) > 0.18 * mask.shape[0]

    def median_uv(lo, hi):
        q0, q1 = np.percentile(ys, [lo, hi])
        sel = (ys >= q0) & (ys <= q1)
        return float(np.median(xs[sel])), float(np.median(ys[sel]))

    if not tall:
        if pixel is None:
            u, v = float(np.median(xs)), float(np.median(ys))
        else:
            u, v = float(pixel[0]), float(pixel[1])
        origin, direction = pixel_ray_base(u, v, camera, intr)
        hit = intersect_z_plane(origin, direction, table)
        return hit, origin

    u_f, v_f = median_uv(82, 98)
    origin_f, dir_f = pixel_ray_base(u_f, v_f, camera, intr)
    foot = intersect_z_plane(origin_f, dir_f, table)
    if pixel is not None and pixel[1] <= np.median(ys):
        u_t, v_t = float(pixel[0]), float(pixel[1])
    else:
        u_t, v_t = median_uv(2, 12)
    origin, direction = pixel_ray_base(u_t, v_t, camera, intr)
    horiz = direction[:2]
    if np.linalg.norm(horiz) < 1e-6:
        hit = intersect_z_plane(origin, direction, table)
        return np.array([hit[0], hit[1], foot[2]]), origin
    t = np.dot(foot[:2] - origin[:2], horiz) / np.dot(horiz, horiz)
    if t <= 0.02:
        raise ValueError('轮廓顶端射线交不到物体轴线，请点在顶端再分割')
    tip = origin + t * direction
    if not np.isfinite(tip).all() or tip[2] < table + 0.008:
        raise ValueError('轮廓推算的顶端仍在桌面，请点顶端并保证分割贴合轮廓')
    if tip[2] > table + 0.85:
        raise ValueError('轮廓推算高度过大，请检查分割是否包进背景')
    return tip, origin


def resolve_tip(xyz, mask, camera, intr=None, pixel=None):
    """先用物体深度；没有则用轮廓+桌面，不用金属飞点。"""
    try:
        target, cam = tip_from_mask(xyz, mask, camera)
        source = 'depth_top'
    except ValueError:
        if intr is None:
            raise
        target, cam = tip_from_silhouette(xyz, mask, camera, intr, pixel)
        source = 'silhouette'
    if intr is not None and pixel is not None:
        target = refine_xy_on_z(target, pixel[0], pixel[1], camera, intr)
        if source == 'depth_top':
            source = 'depth_top_xy_ray'
    return np.asarray(target, float), cam, source


def pixel_to_base(xyz, u, v, camera, radius=3):
    """点击像素邻域有效深度中位数，变换到机座。"""
    xyz = np.asarray(xyz, float)
    if xyz.ndim != 3 or xyz.shape[2] != 3:
        raise ValueError('xyz 须为 HxWx3')
    h, w = xyz.shape[:2]
    u, v = int(round(u)), int(round(v))
    if not (0 <= u < w and 0 <= v < h):
        raise ValueError('点击在画面外')
    y0, y1 = max(0, v - radius), min(h, v + radius + 1)
    x0, x1 = max(0, u - radius), min(w, u + radius + 1)
    patch = xyz[y0:y1, x0:x1].reshape(-1, 3)
    ok = np.isfinite(patch).all(axis=1) & (patch[:, 2] > 0.05) & (patch[:, 2] < 2.5)
    if ok.sum() < 3:
        raise ValueError('该点附近没有有效深度，请换角度或点在标记中心')
    cam = np.median(patch[ok], axis=0)
    t = validate_transform(camera)
    base = t[:3, :3] @ cam + t[:3, 3]
    if not np.isfinite(base).all():
        raise ValueError('机座坐标无效')
    return base, cam


def flange_pose_for_tip(tip_base_m, tool_tcp_mm=None, rz_deg=0.0):
    """尖点在机座、工具朝下 RX=180 时的法兰位姿（mm/°）。"""
    x, y, z = [float(v) for v in tip_base_m]
    if not all(math.isfinite(v) for v in (x, y, z)):
        raise ValueError('尖点坐标无效')
    tip_pose = [x * 1000.0, y * 1000.0, z * 1000.0, 180.0, 0.0, float(rz_deg)]
    t_tip = pose_matrix(tip_pose)
    t_tool = pose_matrix(list(tool_tcp_mm if tool_tcp_mm is not None else TOOL_TCP_MM))
    return matrix_to_pose(t_tip @ np.linalg.inv(t_tool))


def tip_from_flange_pose(flange_pose_mm, tool_tcp_mm=None):
    t = pose_matrix(flange_pose_mm) @ pose_matrix(list(tool_tcp_mm if tool_tcp_mm is not None else TOOL_TCP_MM))
    return t[:3, 3].copy()


def tcp_cam_matrix(calib):
    x = np.eye(4)
    x[:3, :3] = np.asarray(calib['rotation'], float)
    x[:3, 3] = np.asarray(calib['translation'], float)
    return validate_transform(x)


def coarse_stage1_target(xyz, mask, camera, intr=None, pixel=None):
    """第一段只给腕部相机一个粗瞄点：XY 来自点击/分割，Z 永远是桌面，不测物体高度。"""
    table = table_z_m(xyz, camera)
    mask = np.asarray(mask, bool)
    if pixel is not None and intr is not None:
        try:
            origin, direction = pixel_ray_base(pixel[0], pixel[1], camera, intr)
            hit = intersect_z_plane(origin, direction, table)
            return hit, origin, 'stage1_click_table', table
        except ValueError:
            pass
    ys, xs = np.where(mask)
    if len(xs) < 8:
        raise ValueError('335 分割太小，无法粗定位')
    u, v = float(np.median(xs)), float(np.median(ys))
    if intr is not None:
        origin, direction = pixel_ray_base(u, v, camera, intr)
        hit = intersect_z_plane(origin, direction, table)
        return hit, origin, 'stage1_mask_table', table
    valid = mask & _valid_depth(xyz)
    if valid.sum() >= 12:
        pts, _ = points_in_base(xyz, camera, valid)
        xy = np.median(pts[:, :2], axis=0)
        origin = xyz[valid].mean(axis=0)
        return np.array([float(xy[0]), float(xy[1]), table]), origin, 'stage1_mask_xy_table', table
    raise ValueError('335 无法粗定位到桌面，请点在物体上再分割')


def look_target_from_mask(xyz, mask, camera, intr=None, pixel=None):
    """335 测物体三维。多方法里取机座 Z 最高的，禁止用桌面高度冒充尖点。"""
    table = table_z_m(xyz, camera)
    found = []
    try:
        target, cam, source = resolve_tip(xyz, mask, camera, intr, pixel)
        found.append((np.asarray(target, float), cam, source))
    except ValueError:
        pass
    if intr is not None:
        try:
            target, cam = tip_from_silhouette(xyz, mask, camera, intr, pixel)
            if pixel is not None:
                target = refine_xy_on_z(target, pixel[0], pixel[1], camera, intr)
            found.append((np.asarray(target, float), cam, 'silhouette'))
        except ValueError:
            pass
        try:
            tip_cam, _ = rod_tip_mod.estimate_rod_tip(xyz, mask, intr, click=pixel)
            target = rod_tip_mod.tip_cam_to_base(tip_cam, camera)
            found.append((np.asarray(target, float), tip_cam, 'rod_axis_ray'))
        except ValueError:
            pass
    raised = [item for item in found if np.isfinite(item[0]).all() and item[0][2] >= table + 0.012]
    if not raised:
        raise ValueError(
            '335 没有测到高出桌面的尖点（桌面约 %.0f mm）。分割里不要带桌面，点在顶端再分割。'
            % (table * 1000.0))
    target, cam, source = max(raised, key=lambda item: float(item[0][2]))
    return target, cam, source


def plan_wrist_shot(target, act, calib, cfg, distance_m=None):
    """腕部相机光心到目标正上方，光学 +Z 朝下，工件大约在画面中部。精度要求不高。"""
    distance_m = float(distance_m if distance_m is not None else cfg['robot'].get(
        'wrist_look_m', cfg['robot'].get('first_hover_m', 0.30)))
    if not 0.15 <= distance_m <= 0.55:
        raise ValueError('腕部拍摄高度须在 150～550 mm')
    current_cam = base_camera(calib, act, HISTORICAL_TCP)
    target = np.asarray(target, float)
    forward = np.array([0.0, 0.0, -1.0])
    x_ref = current_cam[:3, 0]
    down = np.cross(forward, x_ref)
    if np.linalg.norm(down) < 1e-6:
        down = np.array([0.0, 1.0, 0.0])
    down = down / np.linalg.norm(down)
    cam_x = np.cross(down, forward)
    cam_x = cam_x / np.linalg.norm(cam_x)
    down = np.cross(forward, cam_x)
    desired = np.eye(4)
    desired[:3, :3] = np.column_stack((cam_x, down, forward))
    desired[:3, 3] = target - distance_m * forward
    t_flange_cam = pose_matrix(HISTORICAL_TCP) @ tcp_cam_matrix(calib)
    flange = desired @ np.linalg.inv(t_flange_cam)
    pose = matrix_to_pose(flange)
    start = flange_pose_in_base(act)
    travel = math.dist(start[:3], pose[:3])
    max_step = float(cfg['motion']['max_step_mm'])
    if travel > max_step:
        raise ValueError('到腕部拍摄位直线 %.1f mm，超过 max_step_mm %.1f' % (travel, max_step))
    return pose, travel, distance_m, desired


def make_touch_plan(snapshot, pixel_uv, calib, cfg, tool_tcp_mm=None, rz_deg=None, mask=None,
                    camera=None, hover_m=None):
    tool = list(tool_tcp_mm if tool_tcp_mm is not None else load_tool_tcp())
    act = snapshot.get('act_pos')
    if act is None:
        raise ValueError('还没有机械臂位姿。请先连接再冻结。')
    source_cam = snapshot.get('source') or 'HP60C'
    if camera is None:
        if source_cam == '335':
            camera = camera_from_eye_to_hand()
        else:
            camera = base_camera(calib, act, HISTORICAL_TCP)
    if source_cam == '335':
        if mask is None:
            raise ValueError('335 请先分割物体，再转到腕部拍摄')
        intr = snapshot_intrinsics(snapshot)
        measured, cam_pt, source = look_target_from_mask(
            snapshot['xyz'], mask, camera, intr, pixel_uv)
        table = table_z_m(snapshot['xyz'], camera)
        look = np.array([float(measured[0]), float(measured[1]), table])
        look_m = float(hover_m if hover_m is not None else cfg['robot'].get(
            'wrist_look_m', cfg['robot'].get('first_hover_m', 0.30)))
        shot, travel, look_m, _ = plan_wrist_shot(look, act, calib, cfg, look_m)
        needle = tip_from_flange_pose(shot, tool)
        return {
            'target_base_m': np.asarray(measured, float).tolist(),
            'look_target_base_m': look.tolist(),
            'camera_point_m': np.asarray(cam_pt, float).tolist(),
            'pixel_uv': [int(pixel_uv[0]), int(pixel_uv[1])],
            'target_source': source,
            'source_camera': '335',
            'stage': 'first',
            'tool_tcp_mm_deg': tool,
            'historical_tcp_mm_deg': list(HISTORICAL_TCP),
            'hover_tip_m': needle.tolist(),
            'touch_tip_m': needle.tolist(),
            'hover_flange': shot,
            'touch_flange': shot,
            'start_flange': flange_pose_in_base(act),
            'travel_mm': travel,
            'hover_m': look_m,
            'touch_clearance_m': 0.0,
            'rz_deg': float(shot[5]),
            'rod_debug': rod_tip_mod.LAST_DEBUG,
        }
    prior = snapshot.get('prior_tip_m')
    if prior is not None:
        if mask is None:
            raise ValueError('请先在腕部画面点尖端并分割，高度用 335，不要用腕部深度。')
        target, cam_pt, source = wrist_xy_keep_335_z(
            mask, camera, pixel_uv, snapshot_intrinsics(snapshot), prior)
    elif mask is not None:
        target, cam_pt, source = tip_from_wrist_depth(
            snapshot['xyz'], mask, camera, pixel_uv,
            intr=snapshot_intrinsics(snapshot),
            prior_tip=None,
            cfg=cfg)
    else:
        target, cam_pt = pixel_to_base(snapshot['xyz'], pixel_uv[0], pixel_uv[1], camera, radius=5)
        source = 'wrist_click_depth'
    if hover_m is None:
        hover_m = float(cfg['robot']['tip_hover_m'])
    hover_m = float(hover_m)
    clear_m = float(cfg['robot'].get('touch_clearance_m', 0.0))
    if hover_m <= 0:
        raise ValueError('tip_hover_m 必须大于 0')
    if rz_deg is None:
        rz_deg = float(flange_pose_in_base(act)[5])
    hover_tip = [target[0], target[1], target[2] + hover_m]
    touch_tip = [target[0], target[1], target[2] + clear_m]
    hover = flange_pose_for_tip(hover_tip, tool, rz_deg)
    touch = flange_pose_for_tip(touch_tip, tool, rz_deg)
    start = flange_pose_in_base(act)
    travel = math.dist(start[:3], hover[:3])
    max_step = float(cfg['motion']['max_step_mm'])
    if travel > max_step:
        raise ValueError('到悬停点直线 %.1f mm，超过 max_step_mm %.1f' % (travel, max_step))
    return {
        'target_base_m': target.tolist(),
        'camera_point_m': cam_pt.tolist(),
        'pixel_uv': [int(pixel_uv[0]), int(pixel_uv[1])],
        'target_source': source,
        'source_camera': source_cam,
        'stage': 'second',
        'tool_tcp_mm_deg': tool,
        'historical_tcp_mm_deg': list(HISTORICAL_TCP),
        'hover_tip_m': hover_tip,
        'touch_tip_m': touch_tip,
        'hover_flange': hover,
        'touch_flange': touch,
        'start_flange': start,
        'travel_mm': travel,
        'hover_m': hover_m,
        'touch_clearance_m': clear_m,
        'rz_deg': rz_deg,
        'rod_debug': rod_tip_mod.LAST_DEBUG,
    }


def tip_error_mm(actual_flange, planned_tip_m, tool_tcp_mm=None):
    actual = tip_from_flange_pose(actual_flange, tool_tcp_mm)
    planned = np.asarray(planned_tip_m, float)
    delta = (actual - planned) * 1000.0
    return {
        'actual_tip_m': actual.tolist(),
        'delta_mm': delta.tolist(),
        'norm_mm': float(np.linalg.norm(delta)),
        'xy_mm': float(np.linalg.norm(delta[:2])),
        'z_mm': float(delta[2]),
    }
