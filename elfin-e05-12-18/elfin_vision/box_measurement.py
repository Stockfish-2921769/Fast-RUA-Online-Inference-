"""Gemini 335 外置相机。输入为 D2C 深度和 RGB 掩膜，输出为 Base 系的米和度。

内圈估面、桌面测高和正交矩形拟合与 HP60C 的 wrist_geometry 一致。
这里直接使用固定的 eye_to_hand 外参，不引入腕部位姿或 TCP。
"""

import json
import math
from pathlib import Path

import cv2
import numpy as np

PLANE_TOLERANCE_M = 0.003


def validate_transform(t):
    t = np.asarray(t, dtype=float)
    if (
        t.shape != (4, 4)
        or not np.isfinite(t).all()
        or not np.allclose(t[3], [0, 0, 0, 1])
        or not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-5)
        or not np.isclose(np.linalg.det(t[:3, :3]), 1, atol=1e-5)
    ):
        raise ValueError("无效刚体变换")
    return t


def _mad_inliers(residual):
    """按主导深度层的中位绝对偏差收紧范围，容差为 1～3 mm。"""
    local = residual[np.abs(residual) <= PLANE_TOLERANCE_M + 1e-12]
    center = np.median(local)
    mad = float(np.median(np.abs(local - center)))
    tolerance = float(np.clip(3 * 1.4826 * mad, 0.001, PLANE_TOLERANCE_M))
    selected = np.abs(residual - center) <= tolerance + 1e-12
    return selected, {
        "mad_mm": mad * 1000,
        "tolerance_mm": tolerance * 1000,
        "inlier_fraction": float(selected.mean()),
    }


def _horizontal_plane(points, name):
    """用主导深度层和中位数/MAD估计桌面或水平盒顶。"""
    points = np.asarray(points, float)
    if not len(points):
        raise ValueError(name + "没有可计算的深度数据")
    z = np.sort(points[:, 2])
    left = 0
    best = (0, 1)
    # 选取最密集的深度层，减少邻近其他物体、混合边缘的干扰。
    for right in range(len(z)):
        while z[right] - z[left] > 2 * PLANE_TOLERANCE_M:
            left += 1
        if right - left + 1 > best[1] - best[0]:
            best = (left, right + 1)
    level = float(np.median(z[best[0] : best[1]]))
    selected, quality = _mad_inliers(points[:, 2] - level)
    level = float(np.median(points[selected, 2]))
    coef = np.array([0.0, 0.0, level])
    residual = np.abs(points[:, 2] - level)
    return (
        coef,
        points[selected],
        {
            "samples": len(points),
            "used_points": int(selected.sum()),
            **quality,
            "coefficients_z_ax_by_c": coef.tolist(),
            "method": "dominant depth layer + median/MAD",
            "residual_p90_mm": float(np.percentile(residual[selected], 90) * 1000),
            "residual_median_mm": float(np.median(residual) * 1000),
        },
    )


def largest_mask_component(mask):
    """保留面积最大的八连通主体及其原始边界。"""
    binary = np.ascontiguousarray(mask, dtype=np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if count < 2:
        raise ValueError("没有盒体Mask")
    component = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return labels == component


def _huber_weights(residual, delta):
    return delta / np.maximum(delta, np.abs(residual))


def _fit_top_plane(points, horizontal, horizontal_quality):
    """三点 RANSAC 找盒顶，随后在同一深度层内用 Huber 细化。"""
    if len(points) < 3:
        return horizontal, horizontal_quality

    rng = np.random.default_rng(0)
    sample = points if len(points) <= 1600 else points[rng.choice(len(points), 1600, replace=False)]
    origin = np.median(sample[:, :2], axis=0)
    design = np.c_[sample[:, :2] - origin, np.ones(len(sample))]
    z = sample[:, 2]
    tolerance = PLANE_TOLERANCE_M
    # 抓取沿 Base Z 接近。排除侧壁模型，保留小幅局部斜率用于射线投影。
    max_slope = math.tan(math.radians(20))
    best = np.array([0.0, 0.0, horizontal[2]])

    def score(coef):
        residual = np.abs(np.einsum("ij,j->i", design, coef) - z)
        return int(np.count_nonzero(residual <= tolerance)), -float(
            np.minimum(residual, tolerance).sum()
        )

    best_score = score(best)
    for rows in rng.integers(len(sample), size=(160, 3)):
        a, b, c = sample[rows]
        normal = np.cross(b - a, c - a)
        if abs(normal[2]) <= 1e-10 or np.linalg.norm(normal[:2]) > abs(normal[2]) * max_slope:
            continue
        slope = -normal[:2] / normal[2]
        coef = np.r_[slope, a[2] - slope @ (a[:2] - origin)]
        candidate_score = score(coef)
        if candidate_score > best_score:
            best, best_score = coef, candidate_score

    # 没有形成有面积的平面内点时，沿用实测深度层。
    if not np.any(best[:2]):
        return horizontal, horizontal_quality
    design = np.c_[points[:, :2] - origin, np.ones(len(points))]
    z = points[:, 2]
    # 倾斜盒面按点到拟合面的 Z 残差筛选，避免把真实坡度当成飞点。
    inliers, quality = _mad_inliers(z - np.einsum("ij,j->i", design, best))
    design, z = design[inliers], z[inliers]
    for _ in range(6):
        residual = np.einsum("ij,j->i", design, best) - z
        weight = np.sqrt(_huber_weights(residual, tolerance / 2))
        refined, _, rank, _ = np.linalg.lstsq(design * weight[:, None], z * weight, rcond=None)
        if rank < 3 or np.linalg.norm(refined[:2]) > max_slope:
            return horizontal, horizontal_quality
        best = refined
    best[2] -= best[:2] @ origin
    residual = np.abs(points[:, 2] - (points[:, :2] @ best[:2] + best[2]))
    return best, {
        **quality,
        "method": "three-point RANSAC + median/MAD + Huber",
        "samples": len(points),
        "used_points": int(inliers.sum()),
        "coefficients_z_ax_by_c": best.tolist(),
        "residual_median_mm": float(np.median(residual) * 1000),
        "residual_p90_mm": float(np.percentile(residual[inliers], 90) * 1000),
    }


def _top_surface(xyz, mask, transform):
    valid = mask & np.isfinite(xyz).all(axis=2) & (xyz[:, :, 2] > 0.05)
    if not np.any(valid):
        raise ValueError("目标内没有任何有效深度，无法计算空间位置")

    padded = np.pad(mask.astype(np.uint8), 1)
    distance = cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1]
    margin = float(np.clip(distance.max() * 0.12, 2, 8))
    interior = valid & (distance >= margin)
    base = xyz[valid].astype(float) @ transform[:3, :3].T + transform[:3, 3]
    has_interior = np.any(interior)
    samples = base[interior[valid]] if has_interior else base
    coef, _, quality = _horizontal_plane(samples, "盒顶")
    if has_interior:
        selection = "eroded mask interior"
        coef, quality = _fit_top_plane(samples, coef, quality)
    else:
        # 窄条深度可以估计实测高度，沿窄条拟合的斜率会放大外推误差。
        selection = "available mask depth without interior samples"
    return coef, base, valid, dict(quality, sample_source=selection, interior_margin_px=margin)


def _box_height(xyz, mask, t, center_xy, cleaned_mask, top_coef):
    """同一帧分别拟合盒顶及周围桌面，高度是二者在盒中心处的 Z 差。"""
    valid = np.isfinite(xyz).all(axis=2) & (xyz[:, :, 2] > 0.05)
    y, x = np.where(cleaned_mask)
    radius = max(30, min(160, int(max(np.ptp(x), np.ptp(y)) * 0.6)))
    outer = (
        cv2.dilate(
            cleaned_mask.astype(np.uint8), np.ones((radius * 2 + 1, radius * 2 + 1), np.uint8)
        )
        > 0
    )
    exclusion = cv2.dilate(mask.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
    ring = outer & ~exclusion

    def base_points(selection):
        p = xyz[selection & valid].astype(float)
        return p @ t[:3, :3].T + t[:3, 3]

    table_data = base_points(ring)
    if not len(table_data):
        table_data = base_points(~mask)
    table_coef, _, table_quality = _horizontal_plane(table_data, "周围桌面")
    xy = np.asarray(center_xy, float)
    center = np.r_[xy, 1.0]
    top = float(center @ top_coef)
    bottom = float(center @ table_coef)
    height = top - bottom
    if not 0.005 <= height <= 0.30:
        raise ValueError("自动测得盒高 %.1fmm 不合理，不能使用这次桌面/盒顶平面" % (height * 1000))
    return {
        "height_m": height,
        "top_m": top,
        "bottom_m": bottom,
        "height_source": "同帧 RGB-D 盒顶与周围桌面的高度差",
        "height_measurement": {
            "table_plane": table_quality,
            "center_base_xy_m": xy.tolist(),
            "scope": "水平俯抓模型下的当前深度估计，不代表手眼绝对定位精度",
        },
    }


def _axes(angle):
    cosine, sine = math.cos(angle), math.sin(angle)
    return np.array([[cosine, -sine], [sine, cosine]])


def _supported_offset(values, tolerance):
    """在平行直线假设中选择支持点最多的偏移量。"""
    values = np.sort(values)
    end = np.searchsorted(values, values + 2 * tolerance, side="right")
    start = int(np.argmax(end - np.arange(len(values))))
    return float(np.median(values[start : end[start]]))


def _edge_residuals(points, offsets, angle):
    coordinates = points @ _axes(angle)
    distances = coordinates[:, [0, 0, 1, 1]] - offsets
    sides = np.argmin(np.abs(distances), axis=1)
    return coordinates, sides, distances[np.arange(len(points)), sides]


def _fit_rectangle(points):
    """轮廓点对提出方向，四边共同投票，Huber 联合细化一个矩形。"""
    origin = np.median(points, axis=0)
    points = points - origin
    scale = float(np.max(np.ptp(np.percentile(points, [5, 95], axis=0), axis=0)))
    tolerance = float(np.clip(scale * 0.015, 0.001, 0.004))
    rng = np.random.default_rng(0)
    pairs = rng.integers(len(points), size=(160, 2))
    differences = points[pairs[:, 1]] - points[pairs[:, 0]]
    differences = differences[np.linalg.norm(differences, axis=1) > scale * 0.12]
    directions = np.arctan2(differences[:, 1], differences[:, 0]) % (math.pi / 2)
    # 等间距初值也参与投票，避免小轮廓的随机点对遗漏某个方向。
    directions = np.unique(np.r_[directions, np.linspace(0, math.pi / 2, 45, endpoint=False)])
    best_score = (-np.inf, -np.inf)
    best = None
    for angle in directions:
        coordinates = points @ _axes(angle)
        middle = np.percentile(coordinates, [10, 90], axis=0).mean(axis=0)
        lower = coordinates < middle
        halves = [coordinates[flag, i] for i in range(2) for flag in (lower[:, i], ~lower[:, i])]
        if not all(len(half) for half in halves):
            continue
        offsets = np.array([_supported_offset(half, tolerance) for half in halves])
        if offsets[0] >= offsets[1] or offsets[2] >= offsets[3]:
            continue
        _, sides, residual = _edge_residuals(points, offsets, angle)
        counts = np.bincount(sides[np.abs(residual) <= tolerance], minlength=4)
        if not np.all(counts >= 2):
            continue
        # 对四边的支持数开方，让只贴住两条长边的候选无法垄断评分。
        score = float(np.sqrt(counts).sum()), -float(np.minimum(np.abs(residual), tolerance).sum())
        if score > best_score:
            best, best_score = (angle, offsets), score

    if best is None:
        raise ValueError("主体轮廓无法形成四条有效盒边")

    angle, offsets = best
    _, _, residual = _edge_residuals(points, offsets, angle)
    support = points[np.abs(residual) <= 2 * tolerance]
    for _ in range(12):
        coordinates, sides, residual = _edge_residuals(support, offsets, angle)
        jacobian = np.zeros((len(support), 5))
        jacobian[:, 0] = np.where(sides < 2, coordinates[:, 1], -coordinates[:, 0])
        jacobian[np.arange(len(support)), sides + 1] = -1
        weight = np.sqrt(_huber_weights(residual, tolerance / 2))
        step, _, rank, _ = np.linalg.lstsq(
            jacobian * weight[:, None], -residual * weight, rcond=None
        )
        new_offsets = offsets + step[1:]
        if rank < 5 or new_offsets[0] >= new_offsets[1] or new_offsets[2] >= new_offsets[3]:
            break
        angle += step[0]
        offsets = new_offsets
        if np.max(np.abs(step)) < 1e-7:
            break

    left, right, bottom, top = offsets
    intersections = np.array([[left, bottom], [right, bottom], [right, top], [left, top]])
    corners = intersections @ _axes(angle).T + origin
    _, sides, residual = _edge_residuals(points, offsets, angle)
    inliers = np.abs(residual) <= tolerance
    return corners, {
        "method": "paired-point RANSAC + joint Huber orthogonal rectangle",
        "inlier_tolerance_mm": tolerance * 1000,
        "edge_inlier_counts": np.bincount(sides[inliers], minlength=4).tolist(),
        "contour_points": len(points),
        "median_absolute_residual_mm": float(np.median(np.abs(residual)) * 1000),
        "corners_base_xy_m": corners.tolist(),
    }


def _top_outline(mask, valid, base, coef):
    """分离斜视时的侧壁，避免把整块侧壁沿相机射线投到顶面。"""
    residual = base[:, 2] - (base[:, :2] @ coef[:2] + coef[2])
    below = np.zeros_like(mask)
    below[valid] = residual < -2 * PLANE_TOLERANCE_M
    count, labels = cv2.connectedComponents(below.astype(np.uint8), connectivity=8)
    # 侧壁沿高度连续展开。仅一条深度相近的混合像素或无深度边界仍参与拟合。
    low = np.full(count, np.inf)
    high = np.full(count, -np.inf)
    region = labels[valid]
    np.minimum.at(low, region, residual)
    np.maximum.at(high, region, residual)
    wall = high - low >= 4 * PLANE_TOLERANCE_M
    wall[0] = False
    return largest_mask_component(mask & ~wall[labels])


def measure_box(xyz, mask, base_from_camera, intrinsics, *, locate_only=False):
    """投影盒顶轮廓，在 Base XY 中拟合矩形，另返回含侧面的点云用于开口检查。"""
    mask = np.asarray(mask, bool)
    xyz = np.asarray(xyz)
    t = validate_transform(base_from_camera)
    if xyz.shape != mask.shape + (3,):
        raise ValueError("分割图与RGB点阵尺寸不匹配")
    cleaned_mask = largest_mask_component(mask)
    top_coef, base, valid, quality = _top_surface(xyz, cleaned_mask, t)
    footprint = _top_outline(cleaned_mask, valid, base, top_coef)
    contours, _ = cv2.findContours(
        footprint.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    uv = max(contours, key=cv2.contourArea).reshape(-1, 2).astype(np.float64)
    # 与反投影使用同一套已缩放的 RGB 内参。
    k = camera_k(intrinsics)
    rays2 = (uv - k[:2, 2]) / np.diag(k)[:2]
    rays = np.c_[rays2, np.ones(len(uv))] @ t[:3, :3].T
    normal = np.array([-top_coef[0], -top_coef[1], 1.0])
    den = rays @ normal
    distance = (top_coef[2] - t[:3, 3] @ normal) / np.where(np.abs(den) > 1e-10, den, np.nan)
    projected = t[:3, 3] + rays * distance[:, None]
    projected = projected[np.isfinite(projected).all(axis=1) & (distance > 0)]
    if len(projected) < 3:
        raise ValueError("相机射线不能与当前估计盒面形成有效轮廓")
    corners, fit = _fit_rectangle(projected[:, :2])
    edges = np.roll(corners, -1, axis=0) - corners
    lengths = np.linalg.norm(edges, axis=1)
    li = int(np.argmax(lengths))
    si = (li + 1) % 4
    long_m, short_m = float(lengths[li]), float(lengths[si])
    if not np.isfinite(long_m + short_m) or short_m <= 0:
        raise ValueError("轮廓无法形成非零长宽")
    long_axis = edges[li] / long_m
    short_axis = edges[si] / short_m
    angle = (math.degrees(math.atan2(short_axis[1], short_axis[0])) + 90) % 180 - 90
    center = corners.mean(axis=0)
    box = {
        "long_m": long_m,
        "short_m": short_m,
        "long_axis_base_xy": long_axis.tolist(),
        "short_axis_base_xy": short_axis.tolist(),
        "close_angle_base_deg": angle,
        "center_base_xy_m": center.tolist(),
        "center_source": "center of fitted four-edge rectangle on Base XY",
        "point_mean_base_xy_m": base[:, :2].mean(axis=0).tolist(),
        "point_count": len(base),
        "source": "Gemini 335 + largest mask component + interior depth plane + robust four-edge fit",
        "mask_cleanup": {
            "raw_pixels": int(mask.sum()),
            "retained_pixels": int(cleaned_mask.sum()),
            "removed_pixels": int(np.count_nonzero(mask & ~cleaned_mask)),
            "top_contour_mask_pixels": int(footprint.sum()),
        },
        "surface_estimation": quality,
        "rectangle_fit": fit,
    }
    # 335 引导腕部取景只用盒顶，最终高度仍由腕部到位后重测。
    if locate_only:
        box["top_m"] = float(center @ top_coef[:2] + top_coef[2])
    else:
        box.update(_box_height(xyz, mask, t, center, cleaned_mask, top_coef))
    return box, base


def opening_width(box, base):
    """沿拟合短轴检查两侧实际点云，包含侧面，偏心时取较大半宽的两倍。"""
    offsets = (base[:, :2] - box["center_base_xy_m"]) @ box["short_axis_base_xy"]
    bounds = np.percentile(offsets, [0.1, 99.9])
    return max(box["short_m"], 2 * float(np.max(np.abs(bounds))))


def camera_k(intr):
    k = np.array([[intr["fx"], 0, intr["cx"]], [0, intr["fy"], intr["cy"]], [0, 0, 1]], float)
    if not np.isfinite(k).all() or k[0, 0] <= 0 or k[1, 1] <= 0:
        raise ValueError("相机内参无效")
    return k


def read_capture(directory):
    """按 GUI 导出 PLY 的 RGB 针孔模型反投影整帧，保留盒外桌面。"""
    directory = Path(directory)

    def read_png(name):
        raw = np.fromfile(directory / name, dtype=np.uint8)
        image = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED) if raw.size else None
        if image is None or image.ndim != 2:
            raise ValueError(f"{name} 不是有效的单通道图像")
        return image

    mask = read_png("mask_binary.png") > 0
    depth = read_png("depth_raw.png")
    rgb = json.loads((directory / "camera_params.json").read_text(encoding="utf-8"))["rgb"]
    xyz, intr = deproject_depth(depth, mask.shape, rgb)
    return xyz, mask, intr


def deproject_depth(depth, shape, rgb):
    """335 已对齐深度，实时取景与历史回放共用缩放和反投影。"""
    if depth.dtype != np.uint16:
        raise ValueError("需要原始 16 位毫米深度图")
    h, w = shape
    if depth.shape != shape:
        depth = cv2.resize(depth, (w, h), interpolation=cv2.INTER_NEAREST)
    if rgb["width"] <= 0 or rgb["height"] <= 0:
        raise ValueError("RGB 内参分辨率无效")
    sx, sy = w / rgb["width"], h / rgb["height"]
    intr = {k: float(rgb[k]) * s for k, s in [("fx", sx), ("cx", sx), ("fy", sy), ("cy", sy)]}
    camera_k(intr)
    if abs(intr["fx"] - intr["fy"]) > 0.1 * max(intr["fx"], intr["fy"]):
        raise ValueError("缩放后 fx/fy 相差超过 10%，请核对实际 RGB 分辨率与内参")
    v, u = np.ogrid[:h, :w]
    z = depth.astype(float) * 0.001
    z[z >= 20] = 0
    xyz = np.stack(
        ((u - intr["cx"]) * z / intr["fx"], (v - intr["cy"]) * z / intr["fy"], z), axis=-1
    )
    return xyz, intr
