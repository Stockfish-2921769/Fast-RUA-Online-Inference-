"""RGB 尖端像素 + 杆体有效点云轴线，射线与轴线最近点求三维尖点。

不读取尖端中心像素深度。无效深度（NaN/非有限/过近过远）不参与平均。
不沿 Z 加减固定值。几何不足则失败，不伪造坐标。
"""
import math

import cv2
import numpy as np

from wrist_geometry import camera_k, validate_transform

DEFAULTS = {
    'min_valid_points': 40,
    'min_valid_fraction': 0.08,
    'max_ray_axis_gap_mm': 12.0,
    'skip_tip_pixels': 4,
    'shaft_length_frac': 0.40,
    'roi_width_scale': 2.2,
    'parallel_dot_max': 0.97,
    'max_pca_rms_mm': 6.0,
    'oblique_hint_deg': 25.0,
    'table_raise_m': 0.008,
}


LAST_DEBUG = None


def rod_cfg(cfg=None):
    out = dict(DEFAULTS)
    if not isinstance(cfg, dict):
        return out
    block = cfg['rod_tip'] if isinstance(cfg.get('rod_tip'), dict) else cfg
    for key in DEFAULTS:
        if key in block:
            out[key] = block[key]
    return out


def _valid_xyz(xyz):
    z = np.asarray(xyz)[..., 2]
    return np.isfinite(xyz).all(axis=2) & (z > 0.05) & (z < 2.5)


def rgb_tip_pixel(mask, click=None):
    """分割轮廓两端里，靠点击或图像上方的一端，作为尖端像素。不用外接框中心。"""
    mask = np.asarray(mask, bool)
    ys, xs = np.where(mask)
    if len(xs) < 12:
        raise ValueError('分割太小，无法定位细杆顶端')
    pts = np.stack([xs.astype(np.float64), ys.astype(np.float64)], axis=1)
    mean = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - mean, full_matrices=False)
    axis = vt[0]
    proj = (pts - mean) @ axis
    p0 = pts[int(np.argmin(proj))]
    p1 = pts[int(np.argmax(proj))]
    if click is not None:
        c = np.array([float(click[0]), float(click[1])])
        tip = p0 if np.linalg.norm(p0 - c) <= np.linalg.norm(p1 - c) else p1
    else:
        tip = p0 if p0[1] <= p1[1] else p1
    body = p1 if np.allclose(tip, p0) else p0
    toward = body - tip
    n = np.linalg.norm(toward)
    if n < 1e-6:
        raise ValueError('无法从分割区分顶端与杆身')
    return float(tip[0]), float(tip[1]), toward / n


def shaft_roi(mask, tip_uv, toward, params):
    """尖端下方细杆条带：跳过尖端空洞，宽度随杆像素粗细变化。"""
    mask = np.asarray(mask, bool)
    h, w = mask.shape
    dt = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    half = float(np.median(dt[mask])) if mask.any() else 2.0
    half = max(2.0, min(half, 40.0))
    ys, xs = np.where(mask)
    span = max(float(ys.max() - ys.min()), float(xs.max() - xs.min()), 8.0)
    skip = int(params['skip_tip_pixels'])
    length = max(12.0, span * float(params['shaft_length_frac']))
    width = max(3.0, half * float(params['roi_width_scale']))
    tu, tv = float(tip_uv[0]), float(tip_uv[1])
    dx, dy = float(toward[0]), float(toward[1])
    yy, xx = np.mgrid[0:h, 0:w]
    vx, vy = xx - tu, yy - tv
    along = vx * dx + vy * dy
    across = np.abs(vx * (-dy) + vy * dx)
    roi = mask & (along >= skip) & (along <= skip + length) & (across <= width)
    return roi, {
        'half_width_px': half,
        'roi_width_px': width,
        'roi_length_px': length,
        'skip_px': skip,
        'roi_pixels': int(roi.sum()),
    }


def camera_points(xyz, take):
    pts = np.asarray(xyz, float)[take]
    ok = np.isfinite(pts).all(axis=1) & (pts[:, 2] > 0.05) & (pts[:, 2] < 2.5)
    return pts[ok]


def reject_table_cam(pts, table_cam_z, raise_m):
    """俯视时桌面相机 Z 更大；只留高出桌面的点。不用 0 填充。"""
    if len(pts) < 3:
        return pts
    keep = pts[:, 2] < (float(table_cam_z) - float(raise_m))
    if keep.sum() >= 8:
        return pts[keep]
    return pts


def fit_axis_pca(pts, max_rms_m):
    if len(pts) < 8:
        raise ValueError('杆体有效三维点不足，无法拟合轴线')
    p0 = np.median(pts, axis=0)
    centered = pts - p0
    _, s, vt = np.linalg.svd(centered, full_matrices=False)
    direction = vt[0]
    direction = direction / np.linalg.norm(direction)
    resid = centered - np.outer(centered @ direction, direction)
    rms = float(np.sqrt(np.mean(np.sum(resid ** 2, axis=1))))
    if rms > max_rms_m:
        raise ValueError('轴线拟合残差 %.1f mm，不能当作直杆' % (rms * 1000.0))
    return p0, direction, rms, float(s[0] / max(s[1], 1e-9))


def pixel_ray_cam(u, v, intr):
    k = camera_k(intr)
    dist = np.asarray(intr.get('distortion', []), float)
    uv = np.array([[[float(u), float(v)]]], np.float64)
    xy = cv2.undistortPoints(uv, k, dist if dist.size else None).reshape(2)
    d = np.array([xy[0], xy[1], 1.0], float)
    n = np.linalg.norm(d)
    if n < 1e-12:
        raise ValueError('尖端像素射线无效')
    return np.zeros(3), d / n


def closest_points_skew(origin, ray, p0, axis):
    d = np.asarray(ray, float)
    a = np.asarray(axis, float)
    d = d / np.linalg.norm(d)
    a = a / np.linalg.norm(a)
    w0 = np.asarray(origin, float) - np.asarray(p0, float)
    b = float(np.dot(d, a))
    den = 1.0 - b * b
    if abs(den) < 1e-8:
        raise ValueError('射线与轴线平行，无法唯一确定尖端高度，请改斜视')
    s = (b * float(np.dot(w0, a)) - float(np.dot(w0, d))) / den
    t = (float(np.dot(w0, a)) - b * float(np.dot(w0, d))) / den
    if s <= 0.02:
        raise ValueError('尖端射线不在相机前方')
    q_ray = origin + s * d
    q_axis = p0 + t * a
    gap = float(np.linalg.norm(q_ray - q_axis))
    return q_ray, q_axis, gap, s, t, abs(b)


def table_cam_z(xyz):
    take = _valid_xyz(xyz)
    if take.sum() < 80:
        raise ValueError('整幅有效深度太少')
    z = np.sort(np.asarray(xyz, float)[take][:, 2])
    lo = int(0.55 * len(z))
    hi = int(0.90 * len(z))
    band = z[lo:max(hi, lo + 20)]
    return float(np.median(band))


def estimate_rod_tip(xyz, mask, intr, click=None, params=None):
    """相机光学系下的尖点。返回 cam_xyz, debug。失败抛 ValueError。"""
    global LAST_DEBUG
    params = rod_cfg(params)
    xyz = np.asarray(xyz, float)
    mask = np.asarray(mask, bool)
    if xyz.shape[:2] != mask.shape:
        raise ValueError('分割与点云尺寸不一致，禁止用 resize 硬拉齐')
    u, v, toward = rgb_tip_pixel(mask, click)
    roi, roi_meta = shaft_roi(mask, (u, v), toward, params)
    valid = roi & _valid_xyz(xyz)
    n_roi = int(roi.sum())
    n_valid = int(valid.sum())
    frac = n_valid / max(1, n_roi)
    debug = {
        'tip_pixel_u': u,
        'tip_pixel_v': v,
        'roi_meta': roi_meta,
        'valid_in_roi': n_valid,
        'roi_pixels': n_roi,
        'valid_fraction': frac,
        'roi': roi,
        'valid_map': valid,
    }
    if n_valid < int(params['min_valid_points']) or frac < float(params['min_valid_fraction']):
        raise ValueError(
            '尖端下方细杆有效深度不足（%d 点，占比 %.0f%%）。俯视杆顶常是空洞，请改斜视约 %.0f° 再冻结，不要用无效深度凑数。'
            % (n_valid, 100 * frac, params['oblique_hint_deg']))
    table_z = table_cam_z(xyz)
    pts = camera_points(xyz, valid)
    pts = reject_table_cam(pts, table_z, params['table_raise_m'])
    debug['after_table_filter'] = int(len(pts))
    debug['table_cam_z_m'] = table_z
    if len(pts) < int(params['min_valid_points']):
        raise ValueError('去掉桌面后细杆三维点不足 %d，定位失败' % params['min_valid_points'])
    p0, axis, rms, ratio = fit_axis_pca(pts, float(params['max_pca_rms_mm']) / 1000.0)
    origin, ray = pixel_ray_cam(u, v, intr)
    if abs(float(np.dot(ray, axis))) >= float(params['parallel_dot_max']):
        raise ValueError(
            '观察方向几乎与杆轴线平行，高度无法唯一确定。请把相机偏斜约 %.0f° 再拍侧面细杆。'
            % params['oblique_hint_deg'])
    q_ray, q_axis, gap, s, t, adot = closest_points_skew(origin, ray, p0, axis)
    if gap > float(params['max_ray_axis_gap_mm']) / 1000.0:
        raise ValueError('尖端射线与轴线最近距离 %.1f mm，超过阈值，定位失败' % (gap * 1000.0))
    tip_cam = q_axis
    debug.update({
        'axis_point_cam_m': p0.tolist(),
        'axis_dir_cam': axis.tolist(),
        'fit_rms_mm': rms * 1000.0,
        'axis_ratio': ratio,
        'ray_axis_gap_mm': gap * 1000.0,
        'ray_axis_dot': adot,
        'q_ray_cam_m': q_ray.tolist(),
        'tip_cam_m': tip_cam.tolist(),
        'confidence': float(max(0.0, min(1.0, 1.0 - gap / 0.012) * min(1.0, n_valid / 80.0))),
    })
    LAST_DEBUG = debug
    return tip_cam, debug


def tip_cam_to_base(tip_cam, camera):
    t = validate_transform(camera)
    p = np.asarray(tip_cam, float)
    return t[:3, :3] @ p + t[:3, 3]


def debug_mosaic(bgr, xyz, mask, debug):
    """调试图：RGB、深度、无效区、分割、尖端、ROI、有效点。"""
    bgr = np.asarray(bgr)
    h, w = bgr.shape[:2]
    z = np.asarray(xyz)[..., 2].astype(np.float32)
    valid = _valid_xyz(xyz)
    vis_d = np.zeros((h, w, 3), np.uint8)
    if valid.any():
        lo, hi = np.percentile(z[valid], [5, 95])
        hi = max(float(hi), float(lo) + 0.01)
        n = np.clip((z - lo) / (hi - lo), 0, 1)
        vis_d = cv2.applyColorMap((n * 255).astype(np.uint8), cv2.COLORMAP_JET)
        vis_d[~valid] = 0
    invalid = np.zeros((h, w, 3), np.uint8)
    invalid[:] = (40, 40, 40)
    invalid[~valid] = (0, 0, 255)
    seg = bgr.copy()
    m = np.asarray(mask, bool)
    if m.shape[:2] == (h, w):
        seg[m] = (seg[m] * 0.5 + np.array([0, 160, 0])).clip(0, 255)
    u = int(round(debug['tip_pixel_u']))
    v = int(round(debug['tip_pixel_v']))
    cv2.drawMarker(seg, (u, v), (0, 255, 255), cv2.MARKER_CROSS, 24, 2)
    roi_img = bgr.copy()
    roi = debug.get('roi')
    if roi is not None and np.asarray(roi).shape[:2] == (h, w):
        roi_img[roi] = (roi_img[roi] * 0.45 + np.array([0, 128, 255])).clip(0, 255)
    valid_img = np.zeros((h, w, 3), np.uint8)
    vm = debug.get('valid_map')
    if vm is not None:
        valid_img[vm] = (0, 255, 0)
    panels = [bgr, vis_d, invalid, seg, roi_img, valid_img]
    labels = ['RGB', 'Depth', '无效=红', '分割+尖端', '细杆ROI', '有效深度点']
    row = []
    for im, lab in zip(panels, labels):
        p = cv2.resize(im, (320, 240))
        cv2.putText(p, lab, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        row.append(p)
    top = np.hstack(row[:3])
    bot = np.hstack(row[3:])
    return np.vstack([top, bot])
