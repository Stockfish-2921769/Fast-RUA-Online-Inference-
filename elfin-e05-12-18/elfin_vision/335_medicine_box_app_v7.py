#!/usr/bin/env python3
"""
药盒检测系统 - Medicine Box Detector  (Gemini335 / Gemini336 版本 V4)
基于 PaddleOCR + FastSAM/MobileSAM 的药盒区域分割工具
相机源: Orbbec Gemini335 / Gemini336 (via pyorbbecsdk2)

V3 新增: RGB-D 深度配准 + Mask → 3D 点云
  - 同时启用 COLOR + DEPTH 流，硬件对齐 (HW_MODE)
  - 读取出厂标定参数 (RGB/Depth 内参 + 外参)
  - SAM 分割后自动导出 mask 区域 3D 点云 (.ply)
  - 深度伪彩色预览
  - 无需手动标定 — Gemini330 系列出厂已标定，SDK 直接读取

V4 新增: SAM mask 紧密度筛选策略
  - 解决「选中文本后 SAM 误分割桌面/托盘」的问题
  - 规则: 在包含 prompt 点的 mask 中，排除面积 ≤ OCR文字框2倍 的
         从剩余候选取面积最小的，即最贴合物体的 mask

功能:
  1. Gemini335/336 相机实时预览 + PaddleOCR文字检测叠加
  2. 功能1: 预设文本自动搜索 → 找到后冻结 → 自动SAM分割
  3. 功能2: 手动冻结画面 → 点击文字框选择 → 手动触发SAM分割
  4. 输出: mask二值图、mask叠加图、JSON坐标数据、裁剪区域图
  5. V3: mask区域3D点云(.ply)、相机标定参数(JSON)
  6. V4: 紧密度 mask 筛选，避免误分割大背景
"""

import sys
import os
import copy
import importlib.util
import json
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton,
    QVBoxLayout, QHBoxLayout, QGridLayout, QGroupBox, QComboBox,
    QLineEdit, QTextEdit, QFileDialog, QMessageBox, QCheckBox,
    QScrollArea,
)
from PyQt5.QtCore import (
    Qt, QThread, pyqtSignal, QTimer, QRect, QPoint, QMutex, QWaitCondition
)
from PyQt5.QtGui import (
    QImage, QPixmap, QPainter, QPen, QColor, QFont, QPolygon,
    QMouseEvent
)

# ---------------------------------------------------------------------------
# Orbbec SDK imports
# ---------------------------------------------------------------------------
from pyorbbecsdk import (  # type: ignore
    Context,
    Config,
    Pipeline,
    OBFormat,
    OBSensorType,
    OBLogLevel,
    OBAlignMode,
    FormatConvertFilter,
    OBConvertFormat,
    OBError,
    OBCameraParam,
    OBCameraIntrinsic,
    OBCameraDistortion,
)

# ---------------------------------------------------------------------------
# 常量 / 默认配置
# ---------------------------------------------------------------------------
DEFAULT_DEVICE_INDEX = 0
OCR_INTERVAL_MS = 1500
CAMERA_FPS_TARGET = 30
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
# 不随终端启动目录漂移：Jetson 上固定为 ~/Desktop/haoran/elfin_vision/results。
DEFAULT_OUTPUT_DIR = os.path.join(SCRIPT_DIR, "results")
GUI_GRASP_VERSION = "haoranV3-335-2026-12-15-r12"
EXPECTED_GEOMETRY_VERSION = "axis-xy-comp-v8"
FASTSAM_MODEL = "FastSAM-s.pt"
FASTSAM_X_MODEL = "FastSAM-x.pt"
MOBILESAM_MODEL = "mobile_sam.pt"
envpath = '/home/nvidia/miniconda3/envs/zhuzhou/lib/python3.10/site-packages/cv2/qt/plugins/platform'
if __name__ == "__main__":
    os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = envpath


def inspect_grasp_runtime(script_dir):
    """启动/点击时核对实际文件，禁止新旧几何与配置混用后进入真实夹取。"""
    errors, details = [], []
    config_path = os.path.join(script_dir, "config_elfin.json")
    geometry_path = os.path.join(script_dir, "grasp_geometry.py")
    details.append("GUI版本=%s；文件=%s" % (GUI_GRASP_VERSION, os.path.abspath(__file__)))
    details.append("配置=" + config_path)
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        robot = cfg.get("robot", {})
        gripper = cfg.get("gripper", {})
        if "tip_clearance_m" in robot:
            errors.append("配置仍含旧 robot.tip_clearance_m，请使用 V3 的 config_elfin.json")
        required = [("robot", robot, "flange_to_tip_m"),
                    ("robot", robot, "tip_hover_m"),
                    ("gripper", gripper, "effective_length_m"),
                    ("gripper", gripper, "groove_from_tip_m"),
                    ("gripper", gripper, "alignment_check_only")]
        missing = ["%s.%s" % (group, key) for group, mapping, key in required
                   if key not in mapping]
        if missing:
            errors.append("配置缺少新版字段: " + ", ".join(missing))
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
        errors.append("配置读取失败: %s" % exc)

    try:
        spec = importlib.util.spec_from_file_location("_haoran_geometry_selfcheck", geometry_path)
        geometry = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(geometry)
        actual = getattr(geometry, "GEOMETRY_VERSION", "legacy-tip-clearance")
        details.append("几何版本=%s；文件=%s" % (actual, os.path.abspath(geometry.__file__)))
        if actual != EXPECTED_GEOMETRY_VERSION:
            errors.append(
                "grasp_geometry.py 是旧版(%s)，需要 %s；请同步该文件并完全重启 GUI/常驻控制器"
                % (actual, EXPECTED_GEOMETRY_VERSION))
    except Exception as exc:  # 启动自检必须给出路径，不进入任何运动
        errors.append("几何模块加载失败(%s): %s" % (geometry_path, exc))
    return errors, details


def grasp_input_signature(result_path, config_path, approach):
    """图像、内外参或抓取配置变化后都需要重新预演。"""
    session = os.path.dirname(os.path.abspath(result_path))
    paths = [result_path, config_path,
             os.path.join(os.path.dirname(config_path), "eye_to_hand.json")]
    paths.extend(os.path.join(session, name) for name in
                 ("mask_pointcloud.ply", "mask_binary.png", "depth_raw.png", "camera_params.json"))

    def signature(path):
        try:
            info = os.stat(path)
            return os.path.realpath(path), info.st_size, info.st_mtime_ns
        except FileNotFoundError:
            if path in (result_path, config_path) or path.endswith("mask_pointcloud.ply"):
                raise
            return os.path.realpath(path), None

    return tuple(signature(path) for path in paths), str(approach)

# ===========================================================================
#                            工具函数
# ===========================================================================
def point_in_polygon(pt, poly):
    """射线法判断点是否在多边形内。poly: [[x1,y1],[x2,y2],...]"""
    x, y = pt
    n = len(poly)
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi) + xi):
            inside = not inside
        j = i
    return inside


def poly_center(poly):
    """多边形中心点"""
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    return [sum(xs) / len(xs), sum(ys) / len(ys)]


def numpy_to_qimage(frame):
    """OpenCV BGR numpy array → QImage (RGB)

    使用 .copy() 确保 QImage 持有独立数据缓冲区，避免局部 numpy 变量
    被回收后 QImage 引用悬空。
    """
    if frame is None:
        return QImage()
    h, w, ch = frame.shape
    if ch == 3:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return QImage(rgb.data, w, h, w * 3, QImage.Format_RGB888).copy()
    elif ch == 1:
        return QImage(frame.data, w, h, w, QImage.Format_Grayscale8).copy()
    return QImage()


def make_overlay_image(original, mask, color=(0, 255, 0), alpha=0.4):
    """将mask以半透明彩色叠加到原图上"""
    overlay = original.copy()
    if len(mask.shape) == 2:
        mask_3ch = np.stack([mask.astype(np.uint8) * c for c in color], axis=-1)
        overlay = cv2.addWeighted(overlay, 1.0, mask_3ch, alpha, 0)
    return overlay


def find_model_file(filename):
    """在多个候选目录中查找模型文件,返回绝对路径或原值。"""
    if not filename:
        return filename
    if os.path.isabs(filename) and os.path.exists(filename):
        return filename

    home = os.path.expanduser("~")
    candidates = [
        os.path.dirname(os.path.abspath(__file__)),
        home,
        os.path.join(home, "Downloads"),
        os.path.join(os.getcwd(), "models"),
        os.getcwd(),
    ]
    for d in candidates:
        p = os.path.join(d, filename)
        if os.path.exists(p):
            return p
    return filename


# ===========================================================================
#                     V3 新增: 深度帧 & 点云工具函数
# ===========================================================================
def depth_frame_to_numpy(depth_frame):
    """将 DepthFrame 转换为 numpy uint16 数组 (单位: mm)。

    Gemini335/336 深度格式通常为 Y11/Y12/Y14/Y16/Z16，
    统一处理为 uint16 2D array。
    """
    if depth_frame is None:
        return None

    width = depth_frame.get_width()
    height = depth_frame.get_height()
    fmt = depth_frame.get_format()
    data = np.asanyarray(depth_frame.get_data())

    # 深度帧通常是 16-bit，每个像素 1 或 2 字节
    if fmt in (OBFormat.Y16, OBFormat.Z16):
        return data.view(np.uint16).reshape((height, width))
    elif fmt == OBFormat.Y11:
        # Y11: 11-bit packed, 每 2 个字节存一个像素但只有低 11-bit 有效
        # reshape to (height, width) and mask
        arr = data.view(np.uint16).reshape((height, width))
        arr = arr & 0x07FF  # 低 11 位
        return arr
    elif fmt == OBFormat.Y12:
        arr = data.view(np.uint16).reshape((height, width))
        arr = arr & 0x0FFF
        return arr
    elif fmt == OBFormat.Y14:
        arr = data.view(np.uint16).reshape((height, width))
        arr = arr & 0x3FFF
        return arr
    elif fmt == OBFormat.Y8:
        return data.reshape((height, width)).astype(np.uint16)
    elif fmt == OBFormat.YUYV:
        # 如果深度意外地以 YUYV 格式出现（不太可能，但做防御）
        image = data.reshape((height, width, 2))
        # 取Y通道
        return image[:, :, 0].astype(np.uint16)
    else:
        # 兜底: 尝试按 uint16 解析
        try:
            return data.view(np.uint16).reshape((height, width))
        except Exception:
            print(f"[Depth] 不支持的深度格式: {fmt}")
            return None


def depth_to_colormap(depth_mm, max_depth_mm=3000):
    """将深度图 (uint16 mm) 转为伪彩色 BGR 图像，用于可视化。

    有效深度: 浅蓝→绿→黄→红 (由近到远)
    无效深度 (0): 黑色
    """
    depth_clip = np.clip(depth_mm.astype(np.float32), 0, max_depth_mm)
    normalized = depth_clip / max_depth_mm
    colormap = cv2.applyColorMap(
        (normalized * 255).astype(np.uint8), cv2.COLORMAP_JET
    )
    # 深度=0 的区域显示为黑色
    colormap[depth_mm == 0] = [0, 0, 0]
    return colormap


def mask_to_pointcloud(mask, depth_mm, intrinsics_dict):
    """将 mask 区域内的深度像素反投影为 3D 点云。

    Args:
        mask: 二值 mask (H, W), True/1 = 前景
        depth_mm: 对齐后的深度图 (H, W), uint16, 单位 mm
        intrinsics_dict: {'fx', 'fy', 'cx', 'cy'}

    Returns:
        points: (N, 3) float32 numpy array in METERS
        colors: (N, 3) uint8 numpy array in BGR order (or None if no color frame)
    """
    h, w = mask.shape[:2]
    ys, xs = np.where(mask > 0)

    if len(xs) == 0:
        return np.empty((0, 3), dtype=np.float32), None

    # 深度值 mm → m
    Z = depth_mm[ys, xs].astype(np.float32) / 1000.0

    # 过滤无效深度 (0 或太大)
    valid = (Z > 0.01) & (Z < 20.0)  # 1cm ~ 20m 合理范围
    xs, ys, Z = xs[valid], ys[valid], Z[valid]

    if len(xs) == 0:
        return np.empty((0, 3), dtype=np.float32), None

    fx = intrinsics_dict['fx']
    fy = intrinsics_dict['fy']
    cx = intrinsics_dict['cx']
    cy = intrinsics_dict['cy']

    X = (xs - cx) * Z / fx
    Y = (ys - cy) * Z / fy

    points = np.stack([X, Y, Z], axis=1).astype(np.float32)
    return points, (xs, ys)


def save_points_to_ply(filepath, points, colors_bgr=None):
    """将点云保存为 PLY 文件 (ASCII 格式)。

    Args:
        filepath: 输出 .ply 文件路径
        points: (N, 3) float32 XYZ 坐标 (米)
        colors_bgr: (N, 3) uint8 BGR 颜色 (可选)
    """
    n = len(points)
    has_color = colors_bgr is not None and len(colors_bgr) == n

    with open(filepath, 'w') as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {n}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        if has_color:
            f.write("property uchar red\n")
            f.write("property uchar green\n")
            f.write("property uchar blue\n")
        f.write("end_header\n")

        for i in range(n):
            x, y, z = points[i]
            if has_color:
                b, g, r = colors_bgr[i]  # BGR → RGB for PLY
                f.write(f"{x:.6f} {y:.6f} {z:.6f} {r} {g} {b}\n")
            else:
                f.write(f"{x:.6f} {y:.6f} {z:.6f}\n")


def intrinsics_to_dict(intrinsic: OBCameraIntrinsic, distortion: OBCameraDistortion = None):
    """OBCameraIntrinsic → dict"""
    d = {
        'width': intrinsic.width,
        'height': intrinsic.height,
        'fx': intrinsic.fx,
        'fy': intrinsic.fy,
        'cx': intrinsic.cx,
        'cy': intrinsic.cy,
    }
    if distortion is not None:
        d['distortion'] = {
            'model': 'kannala_brandt4',  # Gemini330 默认畸变模型
            'k1': distortion.k1, 'k2': distortion.k2,
            'k3': distortion.k3, 'k4': distortion.k4,
            'k5': distortion.k5, 'k6': distortion.k6,
            'p1': distortion.p1, 'p2': distortion.p2,
        }
    return d


# ===========================================================================
#                    Orbbec 帧格式转换工具
# ===========================================================================
# 已按格式提示过一次的集合 (避免不支持格式时日志刷屏)
_UNSUPPORTED_FMT_LOGGED = set()


def _frame_to_bgr_image(color_frame):
    """将 pyorbbecsdk 的 ColorFrame 转换为 OpenCV BGR numpy array。"""
    width = color_frame.get_width()
    height = color_frame.get_height()
    color_format = color_frame.get_format()
    data = np.asanyarray(color_frame.get_data())

    if color_format == OBFormat.RGB:
        image = data.reshape((height, width, 3))
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    elif color_format == OBFormat.BGR:
        image = data.reshape((height, width, 3))
    elif color_format == OBFormat.RGBA:
        # v6.2: Gemini335 部分 640x480 profile 输出 RGBA, 旧代码不支持导致
        # 切换分辨率后彩色帧被静默丢弃 (预览/OCR 一直用残留旧帧)
        image = data.reshape((height, width, 4))
        image = cv2.cvtColor(image, cv2.COLOR_RGBA2BGR)
    elif color_format == getattr(OBFormat, "BGRA", None):
        image = data.reshape((height, width, 4))
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    elif color_format == OBFormat.YUYV:
        image = data.reshape((height, width, 2))
        image = cv2.cvtColor(image, cv2.COLOR_YUV2BGR_YUYV)
    elif color_format == OBFormat.MJPG:
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    elif color_format == OBFormat.I420:
        # v7.1 修复(#5): data 是 1D 字节数组, 原代码 data[0:height, :] 必 IndexError;
        # OpenCV YUV 转换要求 (height*3/2, width) 单通道布局
        yuv = data.reshape((height * 3 // 2, width))
        image = cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_I420)
    elif color_format == OBFormat.NV12:
        yuv = data.reshape((height * 3 // 2, width))
        image = cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_NV12)
    elif color_format == OBFormat.NV21:
        yuv = data.reshape((height * 3 // 2, width))
        image = cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_NV21)
    elif color_format == OBFormat.UYVY:
        image = data.reshape((height, width, 2))
        image = cv2.cvtColor(image, cv2.COLOR_YUV2BGR_UYVY)
    else:
        key = str(color_format)
        if key not in _UNSUPPORTED_FMT_LOGGED:
            _UNSUPPORTED_FMT_LOGGED.add(key)
            print(f"[Orbbec] 不支持的色彩格式: {color_format} "
                  f"(该格式帧将被丢弃, 后续相同提示省略; 请换其他分辨率/格式)")
        return None
    return image


# ===========================================================================
#    V3: OrbbecCameraThread — 同时支持 Color + Depth (硬件对齐)
# ===========================================================================
def _load_user_intrinsics(log):
    """加载用户标定内参, 覆盖出厂值"""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(script_dir, "camera_intrinsics.json")
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        log(f"📐 已加载用户相机内参 (fx={d['fx']:.1f})")
        return d
    return None

def calibrated_params(params_dict, log=print):
    """V3: 接收出厂标定参数, 用户内参覆盖"""
    # v7.1 修复(#2): 深拷贝后再修改, 避免污染相机线程共享的出厂参数缓存
    params_dict = copy.deepcopy(params_dict)

    # 用户标定内参覆盖出厂值
    user = _load_user_intrinsics(log)
    rgb_src = "sdk_factory"
    if user:
        # v7.1 修复(#1): 缩放方向 = 出厂分辨率 / 用户标定分辨率
        # (原代码方向相反); 内参换算到出厂输出分辨率后,
        # width/height 保持出厂值即为"已同步", _export_pointcloud 的
        # 二次缩放自然退化为恒等, 不再叠加错误
        orig_w = params_dict['rgb']['width']
        orig_h = params_dict['rgb']['height']
        user_w = user.get('width', orig_w)
        user_h = user.get('height', orig_h)
        scale_x = orig_w / user_w if user_w else 1.0
        scale_y = orig_h / user_h if user_h else scale_x
        # haoran 修复(2026-12-04): 非等比缩放防呆。
        # 640x480 与 1280x720 不是同一传感器窗口的缩样, (0.5, 0.667)
        # 非等比缩放得到 fx!=fy 的伪内参(实测 fx=342.5/fy=456.7,
        # 而 480p 真值 fx≈466.6), X 反投影放大约36%, 产生约10cm
        # 指向误差(详见 results/20261110_111526/camera_params.json)。
        # 只允许"分辨率一致(scale=1)"或"等比缩放(sx==sy)"时覆盖;
        # 否则回退 SDK 出厂内参并醒目告警, 拒绝带病运行。
        if abs(scale_x - scale_y) > 0.01:
            log("⚠️⚠️ 用户内参与运行分辨率非等比不匹配, 已拒绝缩放覆盖!")
            log(f"   运行分辨率 {orig_w}x{orig_h}, "
                      f"camera_intrinsics.json 声明 {user_w}x{user_h}")
            log(f"   scale_x={scale_x:.4f} != scale_y={scale_y:.4f}"
                      f" → fx≠fy 物理不成立, 回退 SDK 出厂内参")
            log(f"   处理: ①GUI 分辨率切到 {user_w}x{user_h}; "
                      f"②或提供当前分辨率实测内参"
                      f"(480p 真值见 camera_intrinsics_640x480.json)")
        else:
            params_dict['rgb']['fx'] = user['fx'] * scale_x
            params_dict['rgb']['fy'] = user['fy'] * scale_y
            params_dict['rgb']['cx'] = user['cx'] * scale_x
            params_dict['rgb']['cy'] = user['cy'] * scale_y
            rgb_src = ("user_camera_intrinsics.json(scale=1.0)"
                       if abs(scale_x - 1.0) < 1e-6 else
                       f"user_camera_intrinsics.json(scaled x{scale_x:.4f})")
            log(f"   已覆盖为用户内参 (scale={scale_x:.4f})")
    # 记录内参来源, 随每次 camera_params.json 落盘(事后可追溯)
    params_dict['rgb']['intrinsics_source'] = rgb_src

    rgb = params_dict['rgb']
    log(f"📐 RGB 内参: {rgb['width']}x{rgb['height']} "
              f"fx={rgb['fx']:.1f} fy={rgb['fy']:.1f} "
              f"cx={rgb['cx']:.1f} cy={rgb['cy']:.1f}")
    if 'distortion' in rgb:
        dist = rgb['distortion']
        log(f"   RGB 畸变: k1={dist['k1']:.4f} k2={dist['k2']:.4f} "
                  f"p1={dist['p1']:.4f} p2={dist['p2']:.4f}")
    if params_dict.get('transform'):
        t = params_dict['transform']['translation']
        log(f"   Depth→RGB 外参平移: [{t[0]:.4f}, {t[1]:.4f}, {t[2]:.4f}]")
    return params_dict


class OrbbecCameraThread(QThread):
    """Gemini335/336 相机帧捕获线程。

    V3 新增:
      - 同时启用 COLOR + DEPTH 流
      - 硬件对齐: Config.set_align_mode(OBAlignMode.HW_MODE)
      - 读取出厂标定参数 (RGB/Depth 内参 + 外参)
      - 信号: depth_ready, camera_params_ready
    """
    frame_ready = pyqtSignal(np.ndarray)             # RGB 帧 (BGR numpy)
    depth_ready = pyqtSignal(np.ndarray)             # 深度帧 (uint16 numpy, mm)
    depth_status_changed = pyqtSignal(str)           # V3: D2C 对齐状态 "HW_MODE" / "SW_MODE" / "DISABLED"
    camera_error = pyqtSignal(str)
    profiles_ready = pyqtSignal(list)                # [(w, h, fps, fmt_name, idx), ...]
    depth_profiles_ready = pyqtSignal(list)          # V3: [(w, h, fps, fmt_name, idx), ...]
    resolution_changed = pyqtSignal(int, int, int)   # (width, height, fps)
    camera_params_ready = pyqtSignal(dict)           # V3: 标定参数 dict

    def __init__(self, device_index=0, parent=None):
        super().__init__(parent)
        self.device_index = device_index
        self._running = False
        self._pipeline = None
        self._device = None
        self._mutex = QMutex()
        self._latest_frame = None
        self._latest_depth = None
        self._rgbd_pair = None
        self._device_name = ""
        self._available_profiles = []
        self._available_depth_profiles = []
        self._pending_profile_idx = None
        self._current_profile_idx = -1
        self._depth_enabled = True          # V3: 是否启用深度流
        self._camera_params = None          # V3: 缓存标定参数

    # ------------------------------------------------------------------
    # 公开接口
    # ------------------------------------------------------------------
    def stop(self):
        self._running = False

    def latest_pair(self):
        """仅返回来自同一组对齐帧的彩色图和毫米深度，供双相机页面冻结。"""
        self._mutex.lock()
        try:
            pair = self._rgbd_pair
        finally:
            self._mutex.unlock()
        if pair is None or time.monotonic() - pair[0] > 1.0:
            raise ValueError("等待 335 新的对齐 RGB-D 帧，请核对深度流")
        _, bgr, depth, params = pair
        return bgr.copy(), depth.copy(), calibrated_params(params)['rgb']

    def get_latest_frame(self):
        self._mutex.lock()
        f = self._latest_frame.copy() if self._latest_frame is not None else None
        self._mutex.unlock()
        return f

    def get_latest_depth(self):
        """V3: 线程安全获取最新深度帧"""
        self._mutex.lock()
        f = self._latest_depth.copy() if self._latest_depth is not None else None
        self._mutex.unlock()
        return f

    def get_device_name(self):
        return self._device_name

    def get_camera_params(self):
        """V3: 获取已缓存的标定参数"""
        return self._camera_params

    def request_resolution(self, profile_idx):
        if 0 <= profile_idx < len(self._available_profiles):
            self._pending_profile_idx = profile_idx

    def get_available_profiles(self):
        return list(self._available_profiles)

    def get_available_depth_profiles(self):
        """V3: 获取深度流可用配置"""
        return list(self._available_depth_profiles)

    # ==================================================================
    # 主循环
    # ==================================================================
    def run(self):
        Context.set_logger_to_console(OBLogLevel.WARNING)

        # --- 设备发现 ---
        ctx = Context()
        device_list = ctx.query_devices()
        count = device_list.get_count()
        if count == 0:
            self.camera_error.emit(
                "未检测到 Orbbec 相机。\n"
                "请确认: 1) 相机已通过 USB 连接\n"
                "         2) 相机未被其他程序占用"
            )
            return

        if self.device_index >= count:
            self.camera_error.emit(
                f"设备索引 {self.device_index} 超出范围 (共 {count} 台设备)"
            )
            return

        try:
            self._device = device_list.get_device_by_index(self.device_index)
            info = self._device.get_device_info()
            self._device_name = info.get_name()
        except OBError as e:
            self.camera_error.emit(f"打开设备失败: {e}")
            return

        print(f"[Orbbec] 设备已连接: {self._device_name}  (索引={self.device_index}, "
              f"共 {count} 台)")

        # --- 创建 Pipeline ---
        try:
            self._pipeline = Pipeline(self._device)
        except OBError as e:
            self.camera_error.emit(f"创建 Pipeline 失败: {e}")
            return

        # --- 枚举 Color 流配置 ---
        try:
            color_profile_list = self._pipeline.get_stream_profile_list(OBSensorType.COLOR_SENSOR)
            self._available_profiles = []
            for i in range(len(color_profile_list)):
                p = color_profile_list[i]
                fmt_raw = str(p.get_format())
                fmt_name = fmt_raw.split('.')[-1] if '.' in fmt_raw else fmt_raw
                self._available_profiles.append((
                    p.get_width(), p.get_height(), p.get_fps(), fmt_name, i
                ))
            self.profiles_ready.emit(self._available_profiles)
            print(f"[Orbbec] 枚举到 {len(self._available_profiles)} 个 Color 流配置")
        except OBError as e:
            self.camera_error.emit(f"枚举彩色流配置失败: {e}")
            return

        # --- V3: 枚举 Depth 流配置 ---
        if self._depth_enabled:
            try:
                depth_profile_list = self._pipeline.get_stream_profile_list(
                    OBSensorType.DEPTH_SENSOR
                )
                self._available_depth_profiles = []
                for i in range(len(depth_profile_list)):
                    p = depth_profile_list[i]
                    fmt_raw = str(p.get_format())
                    fmt_name = fmt_raw.split('.')[-1] if '.' in fmt_raw else fmt_raw
                    self._available_depth_profiles.append((
                        p.get_width(), p.get_height(), p.get_fps(), fmt_name, i
                    ))
                self.depth_profiles_ready.emit(self._available_depth_profiles)
                print(f"[Orbbec] 枚举到 {len(self._available_depth_profiles)} 个 Depth 流配置")
            except OBError as e:
                print(f"[Orbbec] 枚举深度流配置失败 (非致命): {e}")
                self._depth_enabled = False

        # --- 启动 Color + Depth 流 ---
        if not self._start_stream_with_best_profile(color_profile_list):
            return

        # --- V3: 读取出厂标定参数 ---
        self._read_camera_params()

        # --- 帧循环 ---
        self._running = True
        while self._running and not self.isInterruptionRequested():
            # 分辨率切换请求
            if self._pending_profile_idx is not None:
                self._apply_resolution_change()
                continue

            try:
                frames = self._pipeline.wait_for_frames(500)
                if frames is None:
                    continue

                # -- Color 帧 --
                frame = None
                color_frame = frames.get_color_frame()
                if color_frame is not None:
                    frame = _frame_to_bgr_image(color_frame)
                    if frame is not None:
                        # 统一缩放到720p以内
                        h, w = frame.shape[:2]
                        if h > 720:
                            scale = 720 / h
                            frame = cv2.resize(frame, (int(w * scale), 720))

                        self._mutex.lock()
                        self._latest_frame = frame.copy()
                        self._mutex.unlock()
                        self.frame_ready.emit(frame)

                # -- V3: Depth 帧 --
                if self._depth_enabled:
                    depth_frame = frames.get_depth_frame()
                    if depth_frame is not None:
                        depth_np = depth_frame_to_numpy(depth_frame)
                        if depth_np is not None:
                            # 如果深度图和彩色图尺寸不一致（硬件对齐后应一致），
                            # resize 到彩色图尺寸
                            if self._latest_frame is not None:
                                color_h, color_w = self._latest_frame.shape[:2]
                                dh, dw = depth_np.shape[:2]
                                if dh != color_h or dw != color_w:
                                    depth_np = cv2.resize(
                                        depth_np, (color_w, color_h),
                                        interpolation=cv2.INTER_NEAREST
                                    )

                            self._mutex.lock()
                            self._latest_depth = depth_np.copy()
                            if frame is not None and self._camera_params is not None:
                                self._rgbd_pair = (time.monotonic(), self._latest_frame,
                                                   self._latest_depth, self._camera_params)
                            self._mutex.unlock()
                            self.depth_ready.emit(depth_np)

                self.msleep(int(1000 / CAMERA_FPS_TARGET))

            except OBError as e:
                # Elfin 迁移补丁 2026-10-27（对 v7.2 的第二处改动）：
                # 原版首次 OBError 即 break——SAM 推理时内存/USB 瞬时紧张，
                # 一次错误就把相机线程永久杀死（现象：分割后画面不再刷新，
                # "恢复画面"也无效）。改为连续错误计数 + 重试，仅连续 10 次
                # 才放弃；瞬时错误自动恢复。
                self._frame_errors = getattr(self, "_frame_errors", 0) + 1
                if self._frame_errors >= 10:
                    self.camera_error.emit(
                        f"相机连续读取失败 x{self._frame_errors}: {e}")
                    break
                self.msleep(150)
            except Exception as e:                     # noqa: BLE001
                # 同上：未知异常同样计数重试，不杀线程
                self._frame_errors = getattr(self, "_frame_errors", 0) + 1
                if self._frame_errors >= 10:
                    self.camera_error.emit(
                        f"相机线程未知异常 x{self._frame_errors}: {e}")
                    break
                self.msleep(150)
            else:
                self._frame_errors = 0

        # Cleanup
        if self._pipeline:
            try:
                self._pipeline.stop()
            except Exception:
                pass

    # ------------------------------------------------------------------
    # 选择最佳 Color 流 + 匹配的 Depth 流，启动 Pipeline
    # ------------------------------------------------------------------
    def _start_stream_with_best_profile(self, color_profile_list):
        """优先选 1280x720 RGB，同时启用 D2C 对齐的深度流。

        D2C (Depth-to-Color) 对齐策略:
          1. 调用 get_d2c_depth_profile_list(color_profile, HW_MODE) 查硬件兼容深度配置
          2. 若不存在 HW 兼容配置 → 降级 SW_MODE
          3. 若 SW 也不存在 → 关闭深度流
        """
        try:
            # --- 选择最佳 Color profile ---
            color_profile = None
            best_score = -1
            for i in range(len(color_profile_list)):
                p = color_profile_list[i]
                fmt_raw = str(p.get_format())
                is_rgb = 'RGB' in fmt_raw
                w = p.get_width()
                fps = p.get_fps()
                score = (1000 if is_rgb else 0) - abs(w - 1280) + fps * 2
                if score > best_score:
                    best_score = score
                    color_profile = p
                    self._current_profile_idx = i

            if color_profile is None:
                color_profile = color_profile_list.get_default_video_stream_profile()
                self._current_profile_idx = 0

            # --- 创建 Config + 启用 Color 流 ---
            config = Config()
            config.enable_stream(color_profile)

            # --- V3: D2C 深度对齐（优先 HW → 降级 SW → 关闭） ---
            mode_name = "DISABLED"
            if self._depth_enabled:
                align_mode, depth_profile = self._select_d2c_profile(color_profile)
                if align_mode is not None and depth_profile is not None:
                    config.set_align_mode(align_mode)
                    config.enable_stream(depth_profile)
                    mode_name = "HW_MODE" if align_mode == OBAlignMode.HW_MODE else "SW_MODE"
                    print(f"[Orbbec] D2C 对齐模式: {mode_name}")
                    print(
                        f"[Orbbec] Depth 流: {depth_profile.get_width()}x{depth_profile.get_height()} "
                        f"@ {depth_profile.get_fps()} fps, format={depth_profile.get_format()}"
                    )
                else:
                    print("[Orbbec] 当前 Color 配置不支持 D2C 对齐，深度流已关闭")
                    self._depth_enabled = False

            self._pipeline.start(config)
            self.resolution_changed.emit(
                color_profile.get_width(), color_profile.get_height(), color_profile.get_fps()
            )
            # V3: 通知 UI 当前 D2C 对齐状态
            self.depth_status_changed.emit(mode_name)
            return True

        except OBError as e:
            self.camera_error.emit(f"启动视频流失败: {e}")
            return False

    # ------------------------------------------------------------------
    # V3: 根据 Color Profile 选择 D2C 对齐模式与深度配置
    # ------------------------------------------------------------------
    def _select_d2c_profile(self, color_profile):
        """返回 (align_mode, depth_profile) 或 (None, None)。

        调用 get_d2c_depth_profile_list() 检查当前 Color 配置支持哪种 D2C 对齐:
          - HW_MODE 可用 → 返回硬件对齐
          - SW_MODE 可用 → 降级为软件对齐
          - 都不可用 → 返回 None
        """
        # 优先尝试硬件对齐
        for mode in (OBAlignMode.HW_MODE, OBAlignMode.SW_MODE):
            try:
                d2c_list = self._pipeline.get_d2c_depth_profile_list(color_profile, mode)
                if d2c_list is not None and len(d2c_list) > 0:
                    # 选深度配置: 分辨率与 Color 最接近, 且优先低帧率 (≤30fps).
                    # 90fps 深度流会导致帧队列溢出 + 抢占带宽/CPU, 易引发后续卡死/崩溃.
                    color_w = color_profile.get_width()
                    color_h = color_profile.get_height()
                    best_depth = None
                    best_key = None
                    fallback = None
                    fallback_key = None
                    for i in range(len(d2c_list)):
                        dp = d2c_list[i]
                        dist = abs(dp.get_width() - color_w) + abs(dp.get_height() - color_h)
                        fps = dp.get_fps()
                        # 始终记录"分辨率最近+fps最低"作为兜底
                        fb_key = (dist, fps)
                        if fallback is None or fb_key < fallback_key:
                            fallback = dp
                            fallback_key = fb_key
                        # 首选: fps <= 30 且分辨率最近
                        if fps <= 30:
                            key = (dist, fps)
                            if best_depth is None or key < best_key:
                                best_depth = dp
                                best_key = key
                    if best_depth is None:
                        best_depth = fallback
                    return mode, best_depth
            except OBError:
                continue

        return None, None

    # ------------------------------------------------------------------
    # V3: 读取出厂标定参数
    # ------------------------------------------------------------------
    def _read_camera_params(self):
        """从 Pipeline 读取 OBCameraParam 并缓存 + emit。"""
        try:
            cam_param = self._pipeline.get_camera_param()
            self._camera_params = {
                'rgb': intrinsics_to_dict(cam_param.rgb_intrinsic, cam_param.rgb_distortion),
                'depth': intrinsics_to_dict(cam_param.depth_intrinsic, cam_param.depth_distortion),
                'transform': {
                    'rotation': cam_param.transform.rot.tolist(),
                    'translation': cam_param.transform.transform.tolist(),
                } if cam_param.transform else None,
            }
            print(
                f"[Orbbec] 标定参数已读取: "
                f"RGB={cam_param.rgb_intrinsic.width}x{cam_param.rgb_intrinsic.height} "
                f"(fx={cam_param.rgb_intrinsic.fx:.1f}, fy={cam_param.rgb_intrinsic.fy:.1f}), "
                f"Depth={cam_param.depth_intrinsic.width}x{cam_param.depth_intrinsic.height} "
                f"(fx={cam_param.depth_intrinsic.fx:.1f}, fy={cam_param.depth_intrinsic.fy:.1f})"
            )
            self.camera_params_ready.emit(self._camera_params)
        except OBError as e:
            print(f"[Orbbec] 读取标定参数失败: {e}")
            self._camera_params = None

    # ------------------------------------------------------------------
    # 分辨率切换
    # ------------------------------------------------------------------
    def _apply_resolution_change(self):
        target_idx = self._pending_profile_idx
        self._pending_profile_idx = None

        if target_idx < 0 or target_idx >= len(self._available_profiles):
            return

        if self._pipeline:
            try:
                self._pipeline.stop()
            except Exception:
                pass
            time.sleep(0.15)

        try:
            color_profile_list = self._pipeline.get_stream_profile_list(OBSensorType.COLOR_SENSOR)
            new_profile = color_profile_list[target_idx]
            config = Config()
            config.enable_stream(new_profile)

            # V3: 使用与启动时相同的 D2C 对齐选择逻辑
            mode_name = "DISABLED"
            if self._depth_enabled:
                align_mode, depth_profile = self._select_d2c_profile(new_profile)
                if align_mode is not None and depth_profile is not None:
                    config.set_align_mode(align_mode)
                    config.enable_stream(depth_profile)
                    mode_name = "HW_MODE" if align_mode == OBAlignMode.HW_MODE else "SW_MODE"
                else:
                    print("[Orbbec] 新分辨率不支持 D2C 对齐，深度流已关闭")
                    self._depth_enabled = False

            self._pipeline.start(config)
            self._current_profile_idx = target_idx
            nw, nh, nfps = new_profile.get_width(), new_profile.get_height(), new_profile.get_fps()
            print(f"[Orbbec] 分辨率已切换: {nw}x{nh} @ {nfps} fps")
            self.resolution_changed.emit(nw, nh, nfps)
            self.depth_status_changed.emit(mode_name)

            # 重新读取标定参数（不同分辨率下内参可能不同）
            self._read_camera_params()
        except OBError as e:
            msg = f"分辨率切换失败: {e}"
            print(f"[Orbbec] {msg}")
            self.camera_error.emit(msg)


# ===========================================================================
#                           OCRWorker  (不变)
# ===========================================================================
class OCRWorker(QThread):
    ocr_done = pyqtSignal(list)
    ocr_error = pyqtSignal(str)

    def __init__(self, device="gpu:0", parent=None):
        super().__init__(parent)
        self.device = device
        self._ocr = None
        self._init_done = False
        self._frame_to_process = None
        self._mutex = QMutex()
        self._cond = QWaitCondition()
        self._running = False
        self._poly_debug_done = False

    def init_ocr(self):
        try:
            from paddleocr import PaddleOCR
            self._ocr = PaddleOCR(
                device=self.device,
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=False,
            )
            dummy = np.zeros((100, 100, 3), dtype=np.uint8)
            print("[OCR] 正在预热...")
            self._ocr.predict(dummy)
            print("[OCR] PaddleOCR 初始化完成（含预热，已关闭 doc_ori/UVDoc/textline_ori）")
            self._init_done = True
            return True
        except Exception as e:
            self.ocr_error.emit(f"OCR初始化失败: {e}")
            return False

    def run(self):
        if not self._init_done:
            if not self.init_ocr():
                return

        self._running = True
        while self._running:
            self._mutex.lock()
            if self._frame_to_process is None:
                self._cond.wait(self._mutex)
            frame = self._frame_to_process
            self._frame_to_process = None
            self._mutex.unlock()

            if frame is None or not self._running:
                continue

            try:
                results = self._ocr.predict(frame)
                parsed = []

                for res in results:
                    def _get_val(obj, *names):
                        for n in names:
                            try:
                                v = obj[n]
                                if v is not None:
                                    return v
                            except (KeyError, TypeError, IndexError):
                                pass
                            v = getattr(obj, n, None)
                            if v is not None:
                                return v
                        return None

                    texts = _get_val(res, 'rec_texts', 'texts', 'text')
                    scores = _get_val(res, 'rec_scores', 'scores', 'score')
                    polys = _get_val(res, 'dt_polys', 'boxes', 'polys', 'poly')

                    if not self._poly_debug_done:
                        self._poly_debug_done = True
                        h_img, w_img = frame.shape[:2]
                        print(f"[OCR] 图像尺寸: {w_img}×{h_img}")
                        if polys and len(polys) > 0:
                            p0 = polys[0]
                            print(f"[OCR] dt_polys 类型: {type(p0)}, shape: {getattr(p0, 'shape', 'N/A')}")
                            print(f"[OCR] 首个 poly: {p0}")
                            if hasattr(p0, 'max'):
                                print(f"[OCR] poly 值范围: min={p0.min():.1f} max={p0.max():.1f}")
                        else:
                            print(f"[OCR] polys 为空或格式异常: {type(polys)}")

                    if texts is None and polys is None:
                        continue
                    texts = texts or []
                    scores = scores or []
                    polys = polys or []

                    n = max(len(texts), len(polys))
                    for i in range(n):
                        text = texts[i] if i < len(texts) else ""
                        score = float(scores[i]) if i < len(scores) and scores[i] is not None else 1.0
                        poly = polys[i] if i < len(polys) else None

                        if not text or poly is None:
                            continue
                        if score < 0.3:
                            continue

                        if hasattr(poly, 'tolist'):
                            poly = poly.tolist()
                        elif isinstance(poly, (list, tuple)):
                            poly = list(poly)
                        else:
                            continue

                        parsed.append((text, score, poly))

                self.ocr_done.emit(parsed)
            except Exception as e:
                import traceback
                traceback.print_exc()
                self.ocr_error.emit(f"OCR推理失败: {e}")

    def process_frame(self, frame):
        self._mutex.lock()
        self._frame_to_process = frame.copy() if frame is not None else None
        self._cond.wakeAll()
        self._mutex.unlock()

    def stop(self):
        self._running = False
        self._mutex.lock()
        self._cond.wakeAll()
        self._mutex.unlock()


# ===========================================================================
#                       SAMWorker  V4: 紧密度 mask 筛选
# ===========================================================================
class SAMWorker(QThread):
    sam_done = pyqtSignal(dict)
    sam_error = pyqtSignal(str)

    def __init__(self, model_path=FASTSAM_MODEL, model_type="fastsam", device="cuda:0", parent=None):
        super().__init__(parent)
        self.model_path = model_path
        self.model_type = model_type
        self.device = device
        self._frame = None
        self._point = None
        self._text_box_area = 0        # V4: OCR文字框面积
        self._model = None
        self._model_backend = None

    def setup(self, frame, point, text_box_area=0):
        self._frame = frame.copy() if frame is not None else None
        self._point = list(point) if point else None
        self._text_box_area = text_box_area    # V4

    def _init_fastsam(self):
        try:
            from ultralytics import FastSAM
            path = find_model_file(self.model_path)
            if not os.path.exists(path):
                raise FileNotFoundError(
                    f"找不到模型文件 {self.model_path}(已在脚本目录/家目录/Downloads 搜索)"
                )
            self._model = FastSAM(path)
            self._model_backend = "fastsam"
            return True
        except Exception as e:
            self.sam_error.emit(f"FastSAM加载失败: {e}")
            return False

    def _init_mobilesam(self):
        try:
            from ultralytics import SAM
            path = find_model_file(self.model_path)
            if not os.path.exists(path):
                raise FileNotFoundError(
                    f"找不到模型文件 {self.model_path}(已在脚本目录/家目录/Downloads 搜索)"
                )
            self._model = SAM(path)
            self._model_backend = "mobilesam"
            return True
        except Exception as e:
            self.sam_error.emit(f"MobileSAM加载失败: {e}")
            return False

    def run(self):
        if self._frame is None or self._point is None:
            self.sam_error.emit("未设置分割图像或prompt点")
            return

        if self._model is None:
            if self.model_type == "mobilesam":
                if not self._init_mobilesam():
                    return
            else:
                if not self._init_fastsam():
                    return

        try:
            h, w = self._frame.shape[:2]
            px, py = self._point
            px = max(0, min(w - 1, px))
            py = max(0, min(h - 1, py))

            if self._model_backend in ("fastsam", "mobilesam"):
                common_kwargs = dict(
                    device=self.device,
                    retina_masks=True,
                    imgsz=1024,
                    conf=0.3,
                    iou=0.7,
                    points=[[px, py]],
                    labels=[1],
                    verbose=False,
                )
                if self._model_backend == "mobilesam":
                    margin = max(50, int(min(w, h) * 0.05))
                    common_kwargs["bboxes"] = [[margin, margin, w - margin, h - margin]]

                results = self._model(self._frame, **common_kwargs)
                masks_data = None
                if results and len(results) > 0:
                    masks = results[0].masks
                    if masks is not None:
                        masks_data = masks.data

                if masks_data is None or len(masks_data) == 0:
                    self.sam_error.emit("SAM未找到任何mask，请调整相机角度或光照")
                    return

                # --- V4: 紧密度筛选 ---
                # 收集所有包含 prompt 点的 mask
                candidates = []  # [(idx, area), ...]
                for i, m in enumerate(masks_data):
                    m_np = m.cpu().numpy().astype(np.uint8)
                    m_resized = cv2.resize(m_np, (w, h), interpolation=cv2.INTER_NEAREST)
                    if m_resized[int(py), int(px)] > 0:
                        area = int(m_resized.sum())
                        candidates.append((i, area))

                if not candidates:
                    # 没有 mask 包含 prompt 点 → 回退用第一个
                    best_idx = 0
                elif self._text_box_area > 0:
                    # V4 核心: 找紧贴文字的物体级 mask
                    # 1) 过滤掉面积 ≤ 文字框 2x 的 (排除纯文字层级的 mask)
                    # 2) 从剩余中选面积最小的 (最紧贴文字的物体)
                    min_obj_area = self._text_box_area * 2
                    obj_candidates = [(idx, area) for idx, area in candidates if area > min_obj_area]

                    if obj_candidates:
                        # 有物体级候选 → 取最小 = 最紧凑
                        best_idx = min(obj_candidates, key=lambda x: x[1])[0]
                    else:
                        # 所有候选都太小 (可能文字占满了整个物体表面)
                        # → 降级为从所有候选取最大
                        best_idx = max(candidates, key=lambda x: x[1])[0]
                else:
                    # 无文字框面积信息 (如兼容旧调用) → 取最大面积
                    best_idx = max(candidates, key=lambda x: x[1])[0]

                mask = masks_data[best_idx].cpu().numpy().astype(np.uint8)
                mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)

            else:
                self.sam_error.emit(f"未知后端: {self._model_backend}")
                return

            # --- 后处理 ---
            from box_measurement import largest_mask_component

            # 保留主体原始边界，不再把附近的独立区域并回药盒。
            mask_bool = largest_mask_component(mask > 0)
            contours, _ = cv2.findContours(mask_bool.astype(np.uint8),
                                           cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            largest = max(contours, key=cv2.contourArea)
            area = int(mask_bool.sum())
            bx, by, bw, bh = cv2.boundingRect(largest)
            M = cv2.moments(largest)
            if M["m00"] > 0:
                cx, cy = M["m10"] / M["m00"], M["m01"] / M["m00"]
            else:
                cx, cy = bx + bw / 2, by + bh / 2

            epsilon = 0.005 * cv2.arcLength(largest, True)
            approx = cv2.approxPolyDP(largest, epsilon, True)
            contour_points = approx.squeeze(1).tolist()
            if not contour_points:
                self.sam_error.emit("mask轮廓简化后为空")
                return
            if isinstance(contour_points[0], int):
                contour_points = [contour_points]

            result = {
                "mask": mask_bool,
                "bbox": [int(bx), int(by), int(bw), int(bh)],
                "center": [float(cx), float(cy)],
                "area": area,
                "contour": contour_points,
                "model_type": self.model_type,
                "model_path": self.model_path,
                "text_box_area": self._text_box_area,       # V4
            }
            self.sam_done.emit(result)

        except Exception as e:
            import traceback
            traceback.print_exc()
            self.sam_error.emit(f"SAM分割异常: {e}")


# ===========================================================================
#   SendWorker  (Elfin 迁移补丁 2026-10-27，对 v7.2 的第三处改动)
#   原版在按钮回调里同步 subprocess.run 最多阻塞 15s——Qt 事件循环冻结，
#   相机预览不刷新（现象：点"发送目标"后画面卡住）。改为后台线程执行，
#   完成后经信号回主线程更新 UI。
# ===========================================================================
class SendWorker(QThread):
    send_done = pyqtSignal(int, str, str)      # returncode, stdout, stderr
    send_fail = pyqtSignal(str)                # 超时/异常描述

    def __init__(self, cmd, cwd, timeout=15, parent=None):
        super().__init__(parent)
        self._cmd = cmd
        self._cwd = cwd
        self._timeout = timeout

    def run(self):
        import subprocess
        try:
            proc = subprocess.run(self._cmd, capture_output=True, text=True,
                                  timeout=self._timeout, cwd=self._cwd)
            self.send_done.emit(proc.returncode, proc.stdout or "",
                                proc.stderr or "")
        except subprocess.TimeoutExpired:
            self.send_fail.emit("publish_target.py 执行超时 (>%ds)" % self._timeout)
        except Exception as e:                 # noqa: BLE001
            self.send_fail.emit(str(e))


# ===========================================================================
#                    ClickableImageLabel  (不变)
# ===========================================================================
class ClickableImageLabel(QLabel):
    text_hovered = pyqtSignal(int)
    text_selected = pyqtSignal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setMinimumSize(640, 480)
        self.setAlignment(Qt.AlignCenter)
        self.setStyleSheet("background-color: #1a1a1a;")

        self._original_frame = None
        self._display_pixmap = None
        self._ocr_results = []
        self._hovered_idx = -1
        self._selected_idx = -1
        self._interactive = False
        self._image_rect = QRect()
        self._scale = 1.0
        self._offset_x = 0
        self._offset_y = 0

    def set_frame(self, frame, ocr_results=None, interactive=False):
        self._original_frame = frame.copy() if frame is not None else None
        self._ocr_results = ocr_results or []
        self._interactive = interactive
        if not interactive:
            self._selected_idx = -1
        self._rebuild_pixmap()

    def set_selected(self, idx):
        if not self._ocr_results:
            return
        if 0 <= idx < len(self._ocr_results):
            self._selected_idx = idx
            self._hovered_idx = idx
            self.text_selected.emit(idx)
            self._rebuild_pixmap()

    def _rebuild_pixmap(self):
        if self._original_frame is None:
            self.clear()
            return

        h, w = self._original_frame.shape[:2]
        qimg = numpy_to_qimage(self._original_frame)
        pixmap = QPixmap.fromImage(qimg)

        label_w = self.width()
        label_h = self.height()
        if label_w < 10 or label_h < 10:
            label_w, label_h = 640, 480

        scaled = pixmap.scaled(label_w, label_h, Qt.KeepAspectRatio, Qt.SmoothTransformation)

        self._scale = scaled.width() / w
        self._offset_x = (label_w - scaled.width()) // 2
        self._offset_y = (label_h - scaled.height()) // 2
        self._image_rect = QRect(self._offset_x, self._offset_y, scaled.width(), scaled.height())

        if self._ocr_results:
            painter = QPainter(scaled)
            painter.setRenderHint(QPainter.Antialiasing)

            for i, (text, conf, poly) in enumerate(self._ocr_results):
                spoly = [QPoint(int(p[0] * self._scale), int(p[1] * self._scale)) for p in poly]

                if i == self._selected_idx:
                    pen = QPen(QColor(255, 50, 50), 3)
                    brush = QColor(255, 50, 50, 60)
                elif i == self._hovered_idx and self._interactive:
                    pen = QPen(QColor(255, 255, 50), 2.5)
                    brush = QColor(255, 255, 50, 40)
                else:
                    pen = QPen(QColor(50, 255, 50), 2)
                    brush = QColor(50, 255, 50, 25)

                painter.setPen(pen)
                painter.setBrush(brush)
                if len(spoly) >= 4:
                    painter.drawPolygon(QPolygon(spoly))
                elif len(spoly) >= 2:
                    painter.drawRect(QRect(spoly[0], spoly[-1]))

                font = QFont("Microsoft YaHei", 10)
                font.setBold(i == self._selected_idx)
                painter.setFont(font)
                painter.setPen(QColor(255, 255, 255))
                label_text = f"{text} ({conf:.0%})"[:25]
                painter.drawText(spoly[0].x(), spoly[0].y() - 5, label_text)

            painter.end()

        final = QPixmap(label_w, label_h)
        final.fill(QColor(26, 26, 26))
        painter = QPainter(final)
        painter.drawPixmap(self._offset_x, self._offset_y, scaled)
        painter.end()

        self._display_pixmap = final
        self.setPixmap(final)

    def _label_to_image(self, lx, ly):
        ix = (lx - self._offset_x) / self._scale
        iy = (ly - self._offset_y) / self._scale
        return ix, iy

    def mouseMoveEvent(self, ev: QMouseEvent):
        if not self._interactive or not self._ocr_results:
            super().mouseMoveEvent(ev)
            return

        ix, iy = self._label_to_image(ev.x(), ev.y())
        found = -1
        for i, (text, conf, poly) in enumerate(reversed(self._ocr_results)):
            idx = len(self._ocr_results) - 1 - i
            if point_in_polygon((ix, iy), poly):
                found = idx
                break

        if found != self._hovered_idx:
            self._hovered_idx = found
            self.text_hovered.emit(found)
            self._rebuild_pixmap()

        super().mouseMoveEvent(ev)

    def mousePressEvent(self, ev: QMouseEvent):
        if ev.button() == Qt.LeftButton and self._interactive and self._ocr_results:
            ix, iy = self._label_to_image(ev.x(), ev.y())
            found = -1
            for i, (text, conf, poly) in enumerate(reversed(self._ocr_results)):
                idx = len(self._ocr_results) - 1 - i
                if point_in_polygon((ix, iy), poly):
                    found = idx
                    break

            if found >= 0:
                self.set_selected(found)
        super().mousePressEvent(ev)

    def leaveEvent(self, ev):
        if self._hovered_idx != -1:
            self._hovered_idx = -1
            self.text_hovered.emit(-1)
            self._rebuild_pixmap()
        super().leaveEvent(ev)

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        self._rebuild_pixmap()

    def get_selected_text_info(self):
        if 0 <= self._selected_idx < len(self._ocr_results):
            return self._ocr_results[self._selected_idx]
        return None

    def clear_selection(self):
        self._selected_idx = -1
        self._hovered_idx = -1
        self._ocr_results = []
        self._rebuild_pixmap()


# ===========================================================================
#               V3: MainWindow — 集成深度 & 点云
# ===========================================================================
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("药盒检测系统 — %s" % GUI_GRASP_VERSION)
        self.setMinimumSize(1100, 900)
        self.resize(1280, 1040)

        # ----- 状态变量 -----
        self._frozen = False
        self._frozen_frame = None
        self._frozen_depth = None                         # V3
        self._frozen_ocr = []
        self._searching = False
        self._preset_text = ""
        self._sam_result = None
        self._ocr_ready = False
        self._ocr_busy = False
        self._waiting_frozen_ocr = False
        self._auto_search_pending = False
        self._source_mode = "camera"
        self._loaded_image_path = ""
        self._latest_ocr = []
        self._latest_depth = None                         # V3
        self._camera_params = None                        # V3
        self._show_depth_preview = False                  # V3
        self._last_session_dir = None                     # V4: 最近一次保存目录
        self._send_action = "hover"
        self._grasp_worker = None
        self._grasp_runtime_errors = []
        self._grasp_dry_run_pending_signature = None
        self._grasp_dry_run_valid_signature = None
        self._hover_aligned_signature = None
        self._send_confirm_descent = False
        self._grasp_wait_source = None
        self._grasp_wait_min_time = 0.0
        self._grasp_wait_started = 0.0
        self._grasp_wait_deadline = 0.0
        self._grasp_runtime_log_path = None
        self._grasp_runtime_log_offset = 0
        self._grasp_runtime_log_partial = ""
        self._grasp_result_timer = QTimer(self)
        self._grasp_result_timer.timeout.connect(self._poll_grasp_result)

        # ----- Orbbec 设备发现 -----
        self._orbbec_devices = []
        self._discover_orbbec_devices()

        # ----- 相机线程 -----
        device_idx = 0
        if self._orbbec_devices:
            device_idx = self._orbbec_devices[0][2]
        self._camera = OrbbecCameraThread(device_idx)
        self._camera.frame_ready.connect(self._on_frame)
        self._camera.depth_ready.connect(self._on_depth_frame)         # V3
        self._camera.camera_error.connect(self._on_camera_error)
        self._camera.profiles_ready.connect(self._on_profiles_ready)
        self._camera.depth_profiles_ready.connect(self._on_depth_profiles_ready)  # V3
        self._camera.resolution_changed.connect(self._on_resolution_changed)
        self._camera.camera_params_ready.connect(self._on_camera_params)  # V3
        self._camera.depth_status_changed.connect(self._on_depth_status_changed)  # V3

        # ----- OCR线程 -----
        self._ocr_worker = OCRWorker(device="gpu:0")
        self._ocr_worker.ocr_done.connect(self._on_ocr_done)
        self._ocr_worker.ocr_error.connect(self._on_ocr_error)
        self._ocr_worker.start()

        # ----- 实时OCR定时器 -----
        self._ocr_timer = QTimer(self)
        self._ocr_timer.timeout.connect(self._trigger_ocr)
        self._ocr_timer.start(OCR_INTERVAL_MS)

        # ----- SAM Worker -----
        self._sam_worker = None

        # ----- 构建UI -----
        self._build_ui()
        self._report_grasp_runtime()

        # ----- 自动打开相机 -----
        QTimer.singleShot(500, self._start_camera)

    # ------------------------------------------------------------------
    # Orbbec 设备发现
    # ------------------------------------------------------------------
    def _discover_orbbec_devices(self):
        self._orbbec_devices = []
        try:
            Context.set_logger_to_console(OBLogLevel.ERROR)
            ctx = Context()
            device_list = ctx.query_devices()
            count = device_list.get_count()
            for i in range(count):
                try:
                    dev = device_list.get_device_by_index(i)
                    info = dev.get_device_info()
                    name = info.get_name()
                    serial = info.get_serial_number()
                    self._orbbec_devices.append((name, serial, i))
                except OBError:
                    continue
            print(f"[Orbbec] 发现 {len(self._orbbec_devices)} 台设备")
        except Exception as e:
            print(f"[Orbbec] 设备发现失败: {e}")

    # ------------------------------------------------------------------
    # UI构建
    # ------------------------------------------------------------------
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)
        main_layout.setContentsMargins(8, 8, 8, 8)
        main_layout.setSpacing(8)

        # --- 左侧：图像显示 ---
        self._image_label = ClickableImageLabel()
        self._image_label.text_hovered.connect(self._on_text_hovered)
        self._image_label.text_selected.connect(self._on_text_selected)
        main_layout.addWidget(self._image_label, 3)

        # --- 右侧：控制面板 ---
        right_panel = QWidget()
        right_panel.setMaximumWidth(380)
        right_layout = QVBoxLayout(right_panel)
        right_layout.setSpacing(10)

        # -- 数据源选择 --
        src_group = QGroupBox("📂 数据源")
        src_layout = QGridLayout(src_group)
        self._src_combo = QComboBox()
        self._src_combo.addItem("Gemini335/336 相机", "camera")
        self._src_combo.addItem("图片文件", "image")
        self._src_combo.currentIndexChanged.connect(self._on_source_changed)
        src_layout.addWidget(QLabel("来源:"), 0, 0)
        src_layout.addWidget(self._src_combo, 0, 1)
        self._btn_load_image = QPushButton("📁 加载图片")
        self._btn_load_image.clicked.connect(self._load_image_file)
        self._btn_load_image.setVisible(False)
        src_layout.addWidget(self._btn_load_image, 1, 0, 1, 2)
        self._image_path_label = QLabel("")
        self._image_path_label.setStyleSheet("color: #888; font-size: 10px;")
        self._image_path_label.setWordWrap(True)
        self._image_path_label.setVisible(False)
        src_layout.addWidget(self._image_path_label, 2, 0, 1, 2)
        right_layout.addWidget(src_group)

        # -- 相机控制 --
        cam_group = QGroupBox("📷 相机设置")
        cam_layout = QGridLayout(cam_group)
        cam_layout.addWidget(QLabel("设备:"), 0, 0)
        self._cam_combo = QComboBox()
        cam_layout.addWidget(self._cam_combo, 0, 1)
        self._btn_open_cam = QPushButton("打开相机")
        self._btn_open_cam.clicked.connect(self._start_camera)
        cam_layout.addWidget(self._btn_open_cam, 1, 0)
        self._btn_close_cam = QPushButton("关闭相机")
        self._btn_close_cam.clicked.connect(self._stop_camera)
        self._btn_close_cam.setEnabled(False)
        cam_layout.addWidget(self._btn_close_cam, 1, 1)
        self._cam_info_label = QLabel("")
        self._populate_camera_combo()
        self._cam_info_label.setStyleSheet("color: #888; font-size: 10px;")
        self._cam_info_label.setWordWrap(True)
        cam_layout.addWidget(self._cam_info_label, 2, 0, 1, 2)
        cam_layout.addWidget(QLabel("分辨率:"), 3, 0)
        self._resolution_combo = QComboBox()
        self._resolution_combo.setEnabled(False)
        self._resolution_combo.setToolTip("打开相机后可切换分辨率")
        self._resolution_combo.currentIndexChanged.connect(self._on_resolution_selected)
        cam_layout.addWidget(self._resolution_combo, 3, 1)
        right_layout.addWidget(cam_group)

        # -- V3: 深度与点云 --
        depth_group = QGroupBox("📐 深度与点云")
        depth_layout = QVBoxLayout(depth_group)
        self._depth_checkbox = QCheckBox("显示深度伪彩色")
        self._depth_checkbox.setToolTip("开启后将实时帧替换为深度伪彩色图像，便于观察深度数据是否正常对齐。")
        self._depth_checkbox.stateChanged.connect(self._on_depth_toggle)
        depth_layout.addWidget(self._depth_checkbox)
        self._depth_status_label = QLabel("D2C 对齐: ⏳ 等待...")
        self._depth_status_label.setStyleSheet("color: #888; font-size: 11px;")
        depth_layout.addWidget(self._depth_status_label)
        self._btn_export_pcd = QPushButton("📦 导出 Mask 区域点云 (PLY)")
        self._btn_export_pcd.clicked.connect(self._export_pointcloud)
        self._btn_export_pcd.setEnabled(False)
        self._btn_export_pcd.setStyleSheet(
            "QPushButton { background-color: #1565C0; color: white; font-weight: bold; padding: 6px; }"
            "QPushButton:hover { background-color: #1976D2; }"
            "QPushButton:disabled { background-color: #555; color: #888; }"
        )
        depth_layout.addWidget(self._btn_export_pcd)
        right_layout.addWidget(depth_group)

        # -- 功能1：预设文本搜索 --
        search_group = QGroupBox("🔍 功能1: 预设文本自动搜索")
        search_layout = QGridLayout(search_group)
        search_layout.addWidget(QLabel("目标文本:"), 0, 0)
        self._preset_input = QLineEdit()
        self._preset_input.setPlaceholderText("输入药盒上的药品名称...")
        search_layout.addWidget(self._preset_input, 0, 1)
        self._btn_start_search = QPushButton("▶ 开始搜索")
        self._btn_start_search.clicked.connect(self._start_search)
        search_layout.addWidget(self._btn_start_search, 1, 0)
        self._btn_stop_search = QPushButton("⏹ 停止搜索")
        self._btn_stop_search.clicked.connect(self._stop_search)
        self._btn_stop_search.setEnabled(False)
        search_layout.addWidget(self._btn_stop_search, 1, 1)
        # Elfin 补丁：自动模式（找到→分割→点云→发送 全自动，计时链路无人工间隙）
        self._auto_chain_cb = QCheckBox("⛓ 自动模式：找到后自动分割+点云+发送")
        search_layout.addWidget(self._auto_chain_cb, 2, 0, 1, 2)
        right_layout.addWidget(search_group)

        # -- 功能2：冻结画面 --
        freeze_group = QGroupBox("⏸️ 功能2: 冻结画面选择")
        freeze_layout = QGridLayout(freeze_group)
        self._btn_freeze = QPushButton("❄️ 冻结画面")
        self._btn_freeze.clicked.connect(self._freeze_frame)
        freeze_layout.addWidget(self._btn_freeze, 0, 0)
        self._btn_unfreeze = QPushButton("🔄 恢复画面")
        self._btn_unfreeze.clicked.connect(self._unfreeze_frame)
        self._btn_unfreeze.setEnabled(False)
        freeze_layout.addWidget(self._btn_unfreeze, 0, 1)
        self._selected_text_label = QLabel("选中文本: —")
        self._selected_text_label.setStyleSheet("font-weight: bold; color: #4CAF50;")
        freeze_layout.addWidget(self._selected_text_label, 1, 0, 1, 2)
        right_layout.addWidget(freeze_group)

        # -- SAM分割控制 --
        sam_group = QGroupBox("🎯 SAM分割")
        sam_layout = QGridLayout(sam_group)
        sam_layout.addWidget(QLabel("模型:"), 0, 0)
        self._sam_model_combo = QComboBox()
        self._sam_model_combo.addItem("FastSAM-s.pt", "fastsam")
        self._sam_model_combo.addItem("FastSAM-x.pt", "fastsam_x")
        self._sam_model_combo.addItem("MobileSAM (mobile_sam.pt)", "mobilesam")
        self._sam_model_combo.addItem("自定义模型路径...", "custom")
        sam_layout.addWidget(self._sam_model_combo, 0, 1)
        self._sam_model_path = QLineEdit(FASTSAM_MODEL)
        self._sam_model_path.setPlaceholderText("模型文件路径")
        sam_layout.addWidget(self._sam_model_path, 1, 0, 1, 2)
        sam_layout.addWidget(QLabel("设备:"), 2, 0)
        self._device_combo = QComboBox()
        self._device_combo.addItem("GPU (cuda:0)", "cuda:0")
        self._device_combo.addItem("CPU", "cpu")
        sam_layout.addWidget(self._device_combo, 2, 1)

        self._btn_sam_run = QPushButton("🚀 执行分割")
        self._btn_sam_run.clicked.connect(self._run_sam)
        self._btn_sam_run.setEnabled(False)
        self._btn_sam_run.setStyleSheet(
            "QPushButton { background-color: #FF6F00; color: white; font-weight: bold; padding: 8px; }"
            "QPushButton:hover { background-color: #FF8F00; }"
            "QPushButton:disabled { background-color: #555; color: #888; }"
        )
        sam_layout.addWidget(self._btn_sam_run, 3, 0, 1, 2)
        right_layout.addWidget(sam_group)

        # -- 机械臂控制 --
        robot_group = QGroupBox("🤖 机械臂控制 (CS63)")
        robot_layout = QVBoxLayout(robot_group)
        self._btn_send_to_robot = QPushButton("🎯 发送目标 → 机械臂指向药盒")
        self._btn_send_to_robot.clicked.connect(self._send_to_robot)
        self._btn_send_to_robot.setEnabled(False)
        self._btn_send_to_robot.setToolTip(
            "将当前 SAM 分割 mask 的 3D 中心坐标发送给 robot_point_controller,\n"
            "控制机械臂末端指向药盒。\n"
            "需要 robot_point_controller 正在运行。"
        )
        self._btn_send_to_robot.setStyleSheet(
            "QPushButton { background-color: #2E7D32; color: white; font-weight: bold; padding: 8px; }"
            "QPushButton:hover { background-color: #388E3C; }"
            "QPushButton:disabled { background-color: #555; color: #888; }"
        )
        robot_layout.addWidget(self._btn_send_to_robot)

        # -- v6: 接近方向输入 (基座系) --
        # 默认 0,0,1 表示从正上方接近(兼容旧行为); 可改如 1,0,0 (从右侧)、0,1,0.3 (斜向)
        approach_row = QHBoxLayout()
        approach_row.addWidget(QLabel("接近方向 X,Y,Z:"))
        self._approach_dir_input = QLineEdit("0,0,1")
        self._approach_dir_input.setToolTip(
            "机械臂末端从哪个方向接近目标(基座坐标系).\n"
            "格式: x,y,z  例如:\n"
            "  0,0,1  → 从正上方 (默认)\n"
            "  1,0,0  → 从右侧\n"
            "  0,1,0  → 从前方\n"
            "  0,1,0.3 → 斜向前上方 30°\n"
            "留空则不发送, 使用控制器参数 approach_dir 的默认值"
        )
        approach_row.addWidget(self._approach_dir_input)
        robot_layout.addLayout(approach_row)

        self._robot_status_label = QLabel("状态: 等待分割结果...")
        self._robot_status_label.setStyleSheet("color: #888; font-size: 11px;")
        robot_layout.addWidget(self._robot_status_label)
        right_layout.addWidget(robot_group)

        # -- 夹取：复用常驻控制器，短边优先并在运动前检查开口和方向 --
        grasp_group = QGroupBox("夹取")
        grasp_layout = QVBoxLayout(grasp_group)
        self._grasp_info_label = QLabel("等待点云：将计算长宽、短轴方向和夹爪 RZ")
        self._grasp_info_label.setWordWrap(True)
        self._grasp_info_label.setStyleSheet("color: #888; font-size: 11px;")
        grasp_layout.addWidget(self._grasp_info_label)
        grasp_buttons = QHBoxLayout()
        self._btn_grasp_dry = QPushButton("夹取预演")
        self._btn_grasp_dry.setEnabled(False)
        self._btn_grasp_dry.clicked.connect(self._start_grasp_dry_run)
        self._btn_grasp_dry.setToolTip("只计算长宽、开口、方向和高度，不发布真机目标")
        grasp_buttons.addWidget(self._btn_grasp_dry)
        self._btn_grasp_start = QPushButton("开始夹取")
        self._btn_grasp_start.setEnabled(False)
        self._btn_grasp_start.clicked.connect(self._start_grasp_from_button)
        self._btn_grasp_start.setToolTip(
            "保护开启时先只悬停核对；到位后二次确认才单次放行下降。不要同时运行 standalone grasp_target")
        grasp_buttons.addWidget(self._btn_grasp_start)
        grasp_layout.addLayout(grasp_buttons)
        right_layout.addWidget(grasp_group)

        # -- 输出设置 --
        output_group = QGroupBox("📁 保存设置")
        output_layout = QHBoxLayout(output_group)
        self._output_dir_input = QLineEdit(DEFAULT_OUTPUT_DIR)
        output_layout.addWidget(QLabel("输出目录:"))
        output_layout.addWidget(self._output_dir_input)
        self._btn_browse = QPushButton("...")
        self._btn_browse.clicked.connect(self._browse_output)
        self._btn_browse.setFixedWidth(40)
        output_layout.addWidget(self._btn_browse)
        right_layout.addWidget(output_group)

        # -- 日志/状态 --
        log_group = QGroupBox("📋 状态日志")
        log_layout = QVBoxLayout(log_group)
        self._log_text = QTextEdit()
        self._log_text.setReadOnly(True)
        self._log_text.setMaximumHeight(150)
        self._log_text.setStyleSheet("background-color: #0d0d0d; color: #ccc; font-size: 11px;")
        log_layout.addWidget(self._log_text)
        right_layout.addWidget(log_group)

        right_layout.addStretch()

        # -- 状态栏 --
        self._status_bar = self.statusBar()
        self._status_label = QLabel("就绪 — 请打开相机")
        self._status_bar.addWidget(self._status_label)

        # SAM模型选择联动
        self._sam_model_combo.currentIndexChanged.connect(self._on_sam_model_changed)
        self._on_sam_model_changed(0)

        right_scroll = QScrollArea()
        right_scroll.setWidgetResizable(True)
        right_scroll.setMaximumWidth(410)
        right_scroll.setWidget(right_panel)
        main_layout.addWidget(right_scroll)

        self._log("[路径] 程序目录: " + SCRIPT_DIR)
        self._log("[路径] 识别结果根目录: " + self._output_base_dir())
        self._log("[路径] 配置文件: " + os.path.join(SCRIPT_DIR, "config_elfin.json"))
        self._log("[路径] 目标交换文件: " + os.path.join(SCRIPT_DIR, "pending_target.json"))

    def _output_base_dir(self):
        """结果目录相对程序目录解析；返回供保存和后续读取共用的绝对路径。"""
        path = os.path.expanduser(
            self._output_dir_input.text().strip() or DEFAULT_OUTPUT_DIR)
        if not os.path.isabs(path):
            path = os.path.join(SCRIPT_DIR, path)
        return os.path.abspath(path)

    # ------------------------------------------------------------------
    # 相机设备选择
    # ------------------------------------------------------------------
    def _populate_camera_combo(self):
        self._cam_combo.clear()
        if not self._orbbec_devices:
            self._cam_combo.addItem("(未检测到设备)", -1)
            self._cam_info_label.setText("⚠ 未检测到 Orbbec 相机，请检查 USB 连接")
        else:
            for name, serial, idx in self._orbbec_devices:
                label = f"{name} (S/N: {serial})" if serial else f"{name} [#{idx}]"
                self._cam_combo.addItem(label, idx)
            self._update_camera_info()

        self._cam_combo.currentIndexChanged.connect(self._on_device_changed)

    def _on_device_changed(self, combo_idx):
        self._update_camera_info()

    def _update_camera_info(self):
        idx = self._cam_combo.currentData()
        if idx is not None and idx >= 0 and idx < len(self._orbbec_devices):
            name, serial, _ = self._orbbec_devices[idx]
            self._cam_info_label.setText(f"型号: {name}\n序列号: {serial}")
        else:
            self._cam_info_label.setText("")

    # ------------------------------------------------------------------
    # 分辨率管理
    # ------------------------------------------------------------------
    def _on_profiles_ready(self, profiles):
        self._resolution_combo.blockSignals(True)
        self._resolution_combo.clear()
        for w, h, fps, fmt_name, idx in profiles:
            label = f"{w}x{h}  @{fps}fps  ({fmt_name})"
            self._resolution_combo.addItem(label, idx)
        self._resolution_combo.setEnabled(True)
        self._resolution_combo.blockSignals(False)
        self._log(f"发现 {len(profiles)} 个可用 Color 分辨率")

    def _on_depth_profiles_ready(self, profiles):
        """V3: 深度流配置就绪"""
        for w, h, fps, fmt_name, idx in profiles:
            self._log(f"  深度流配置: {w}x{h} @{fps}fps ({fmt_name})")

    def _on_resolution_changed(self, w, h, fps):
        profiles = self._camera.get_available_profiles()
        self._resolution_combo.blockSignals(True)
        for i, (pw, ph, pfps, pfmt, pidx) in enumerate(profiles):
            if pw == w and ph == h and pfps == fps:
                self._resolution_combo.setCurrentIndex(i)
                self._log(f"当前分辨率: {w}x{h} @{fps}fps")
                break
        self._resolution_combo.blockSignals(False)

    def _on_resolution_selected(self, combo_idx):
        if not self._camera.isRunning():
            return
        profile_idx = self._resolution_combo.currentData()
        if profile_idx is not None and profile_idx >= 0:
            profiles = self._camera.get_available_profiles()
            if profile_idx < len(profiles):
                w, h, fps, fmt, _ = profiles[profile_idx]
                self._camera.request_resolution(profile_idx)
                self._log(f"正在切换分辨率 → {w}x{h} @{fps}fps ...")

    # ------------------------------------------------------------------
    # V3: 深度预览 & 标定参数
    # ------------------------------------------------------------------
    def _on_depth_frame(self, depth_np):
        """V3: 接收深度帧 (uint16 mm)"""
        self._latest_depth = depth_np
        if self._frozen:
            return

        # 如果开启了深度预览模式，显示深度伪彩色
        if self._show_depth_preview:
            colormap = depth_to_colormap(depth_np)
            ocr = self._latest_ocr
            self._image_label.set_frame(colormap, ocr, interactive=False)
            self._status_label.setText("🔬 深度伪彩色预览 | 蓝=近 红=远")

    def _on_depth_toggle(self, state):
        """V3: 深度预览开关"""
        self._show_depth_preview = (state == Qt.Checked)
        if not self._show_depth_preview and not self._frozen:
            # 恢复到彩色预览
            frame = self._camera.get_latest_frame()
            if frame is not None:
                self._on_frame(frame)

    def _on_camera_params(self, params_dict):
        self._camera_params = calibrated_params(params_dict, self._log)

    def _on_depth_status_changed(self, status):
        """V3: D2C 对齐状态变化 → 更新 UI 标签"""
        styles = {
            "HW_MODE":   ("✅ 硬件对齐 (HW_MODE)",  "#4CAF50"),
            "SW_MODE":   ("⚠️ 软件对齐 (SW_MODE)",  "#FF9800"),
            "DISABLED":  ("❌ 深度流未启用",         "#F44336"),
        }
        text, color = styles.get(status, (f"❓ {status}", "#888"))
        self._depth_status_label.setText(f"D2C 对齐: {text}")
        self._depth_status_label.setStyleSheet(
            f"color: {color}; font-weight: bold; font-size: 11px;"
        )
        self._log(f"🔬 D2C 状态: {text}")

    # ------------------------------------------------------------------
    # 数据源切换
    # ------------------------------------------------------------------
    def _on_source_changed(self, idx):
        mode = self._src_combo.currentData()
        if mode == "image":
            self._source_mode = "image"
            if self._camera.isRunning():
                self._stop_camera()
            self._btn_load_image.setVisible(True)
            self._image_path_label.setVisible(True)
            self._btn_open_cam.setEnabled(False)
            self._btn_close_cam.setEnabled(False)
            self._btn_freeze.setEnabled(False)
            self._btn_unfreeze.setEnabled(False)
            self._btn_start_search.setEnabled(False)
            self._btn_stop_search.setEnabled(False)
            self._image_label.clear()
            self._resolution_combo.setEnabled(False)
            self._depth_checkbox.setEnabled(False)
            self._btn_export_pcd.setEnabled(False)
            self._status_label.setText("图片模式 — 请加载图片文件")
        else:
            self._source_mode = "camera"
            self._btn_load_image.setVisible(False)
            self._image_path_label.setVisible(False)
            self._btn_open_cam.setEnabled(True)
            self._btn_freeze.setEnabled(True)
            self._btn_start_search.setEnabled(True)
            self._image_label.clear()
            self._loaded_image_path = ""
            self._depth_checkbox.setEnabled(True)
            self._status_label.setText("相机模式 — 请打开相机")

    def _load_image_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择药盒图片",
            "",
            "图片文件 (*.png *.jpg *.jpeg *.bmp *.tiff);;所有文件 (*.*)"
        )
        if not path:
            return

        frame = cv2.imread(path)
        if frame is None:
            QMessageBox.warning(self, "加载失败", f"无法读取图片:\n{path}")
            return

        self._loaded_image_path = path
        self._image_path_label.setText(f"📄 {os.path.basename(path)}")
        self._log(f"已加载图片: {os.path.basename(path)}")

        self._frozen = True
        self._frozen_frame = frame
        self._frozen_depth = None            # 图片模式无深度
        self._btn_freeze.setEnabled(False)
        self._btn_unfreeze.setEnabled(True)
        self._btn_sam_run.setEnabled(False)
        self._btn_export_pcd.setEnabled(False)
        self._image_label.clear_selection()
        self._selected_text_label.setText("选中文本: (请点击文字框)")

        self._waiting_frozen_ocr = True
        self._ocr_busy = True
        self._ocr_worker.process_frame(frame)
        self._status_label.setText("图片已加载 — OCR识别中...")
        self._log("正在对图片进行OCR识别...")

    # ------------------------------------------------------------------
    # 相机控制
    # ------------------------------------------------------------------
    def _start_camera(self):
        if not self._orbbec_devices:
            QMessageBox.warning(self, "无设备",
                "未检测到 Orbbec 相机。\n"
                "请确认:\n"
                "  - 相机已通过 USB 连接\n"
                "  - 相机未被其他程序占用\n"
                "  - Orbbec 驱动已正确安装")
            return

        cam_idx = self._cam_combo.currentData()
        if cam_idx is None or cam_idx < 0:
            QMessageBox.warning(self, "提示", "请先选择一个设备")
            return

        if self._camera.isRunning():
            self._camera.stop()
            self._camera.wait(2000)

        self._resolution_combo.blockSignals(True)
        self._resolution_combo.clear()
        self._resolution_combo.setEnabled(False)
        self._resolution_combo.blockSignals(False)

        self._camera.device_index = cam_idx
        try:
            self._camera.start()
            self._btn_open_cam.setEnabled(False)
            self._btn_close_cam.setEnabled(True)
            name, serial, _ = self._orbbec_devices[cam_idx]
            self._status_label.setText(f"相机 {name} 已打开  (S/N: {serial})")
            self._log(f"相机 {name} (S/N: {serial}) 已启动 — 深度流 + 硬件对齐")
        except Exception as e:
            self._log(f"相机启动失败: {e}")

    def _stop_camera(self):
        self._camera.stop()
        self._camera.wait(2000)
        self._btn_open_cam.setEnabled(True)
        self._btn_close_cam.setEnabled(False)
        self._image_label.clear()
        self._resolution_combo.setEnabled(False)
        self._depth_checkbox.setChecked(False)
        self._btn_export_pcd.setEnabled(False)
        self._camera_params = None
        self._status_label.setText("相机已关闭")
        self._log("相机已关闭")
        if self._frozen:
            self._unfreeze_frame()

    # ------------------------------------------------------------------
    # 帧处理
    # ------------------------------------------------------------------
    def _on_frame(self, frame):
        """相机新帧回调"""
        if self._frozen or self._show_depth_preview:
            return

        ocr = self._latest_ocr
        self._image_label.set_frame(frame, ocr, interactive=False)
        depth_str = " | 深度: ✓" if self._latest_depth is not None else ""
        self._status_label.setText(
            f"实时预览 | 检测到 {len(ocr)} 个文本"
            + (f" | 搜索中: '{self._preset_text}'" if self._searching else "")
            + depth_str
        )

    def _trigger_ocr(self):
        if self._frozen or self._ocr_busy:
            return
        frame = self._camera.get_latest_frame()
        if frame is not None:
            self._ocr_busy = True
            self._ocr_worker.process_frame(frame)

    def _on_ocr_done(self, results):
        self._ocr_busy = False
        self._latest_ocr = results
        self._ocr_ready = True

        if self._waiting_frozen_ocr:
            self._waiting_frozen_ocr = False
            self._frozen_ocr = results
            self._update_frozen_display()

            if self._auto_search_pending:
                self._auto_search_pending = False
                target = self._preset_text
                matched = self._select_matched_text(results, target)
                if matched:
                    self._stop_search()
                    QTimer.singleShot(200, self._run_sam)
                else:
                    self._log(f"⚠️ 冻结帧中未找到目标文本: '{target}'")
                    self._stop_search()
            return

        if self._searching and self._preset_text and not self._frozen:
            for text, conf, poly in results:
                if self._preset_text in text:
                    self._log(f"✅ 找到目标文本: '{text}' (置信度: {conf:.0%})")
                    self._auto_search_pending = True
                    self._freeze_frame(auto_triggered=True)
                    return

    def _on_ocr_error(self, msg):
        self._log(f"OCR错误: {msg}")

    def _on_camera_error(self, msg):
        self._log(f"相机错误: {msg}")
        self._status_label.setText(f"错误: {msg}")

    # ------------------------------------------------------------------
    # 功能1：预设文本搜索
    # ------------------------------------------------------------------
    def _start_search(self):
        text = self._preset_input.text().strip()
        if not text:
            QMessageBox.warning(self, "提示", "请输入要搜索的目标文本")
            return
        self._preset_text = text
        self._searching = True
        self._t0_search = time.time()          # Elfin 补丁：链路计时起点
        self._btn_start_search.setEnabled(False)
        self._btn_stop_search.setEnabled(True)
        self._log(f"开始搜索: '{text}' (计时起点)")
        self._status_label.setText(f"🔍 搜索中: '{text}' ...")

    def _log_ts(self, msg):
        """Elfin 补丁：带链路耗时的日志（相对"开始搜索"时刻）。"""
        t0 = getattr(self, "_t0_search", None)
        if t0:
            self._log("%s  [链路 +%.2fs]" % (msg, time.time() - t0))
        else:
            self._log(msg)

    def _auto_chain_step2(self):
        """Elfin 补丁：自动模式第二步——导出点云，成功则自动发送。"""
        self._export_pointcloud()
        session_dir = getattr(self, "_last_session_dir", None)
        if session_dir and os.path.exists(os.path.join(session_dir, "result.json")):
            self._log_ts("自动模式：点云导出完成，自动发送目标")
            QTimer.singleShot(150, self._send_to_robot)
        else:
            self._log("⚠️ 自动链路中止：点云导出未成功（见上方日志）")

    def _auto_chain_resume(self):
        """Elfin 补丁：自动模式收尾——恢复实时画面，链路闭环。"""
        if self._frozen:
            self._unfreeze_frame()
        self._log_ts("⛓ 自动模式：本轮链路完成，已恢复实时预览")

    def _stop_search(self):
        self._searching = False
        self._preset_text = ""
        self._btn_start_search.setEnabled(True)
        self._btn_stop_search.setEnabled(False)
        self._log("搜索已停止")
        if not self._frozen:
            self._status_label.setText("实时预览")

    def _select_matched_text(self, ocr_results, target_text):
        for i, (text, conf, poly) in enumerate(ocr_results):
            if target_text in text:
                self._image_label.set_selected(i)
                return True
        return False

    # ------------------------------------------------------------------
    # 功能2：冻结/恢复画面
    # ------------------------------------------------------------------
    def _freeze_frame(self, auto_triggered=False):
        if self._frozen:
            return
        self._frozen = True
        self._frozen_frame = self._camera.get_latest_frame()
        self._frozen_depth = self._camera.get_latest_depth()    # V3
        if self._frozen_frame is None:
            self._frozen = False
            self._log("无法获取当前帧")
            return

        self._btn_freeze.setEnabled(False)
        self._btn_unfreeze.setEnabled(True)

        depth_info = " (含深度)" if self._frozen_depth is not None else " (无深度)"
        self._log(f"画面已冻结{depth_info}，正在OCR识别...")
        self._status_label.setText("⏸️ 冻结中 — OCR识别中...")
        QTimer.singleShot(100, self._run_ocr_on_frozen)

        if not auto_triggered:
            self._log("请在图像上点击文字框来选择目标")

    def _run_ocr_on_frozen(self):
        if self._frozen_frame is None:
            return
        self._waiting_frozen_ocr = True
        self._ocr_busy = True
        self._ocr_worker.process_frame(self._frozen_frame)

    def _update_frozen_display(self):
        self._image_label.set_frame(self._frozen_frame, self._frozen_ocr, interactive=True)
        depth_info = " | 深度: ✓" if self._frozen_depth is not None else ""
        self._status_label.setText(
            f"⏸️ 画面已冻结 | 检测到 {len(self._frozen_ocr)} 个文本{depth_info} | 请点击文字框选择目标"
        )
        self._log(f"OCR完成，检测到 {len(self._frozen_ocr)} 个文本")
        self._selected_text_label.setText("选中文本: (请点击文字框)")
        self._btn_sam_run.setEnabled(False)
        self._btn_export_pcd.setEnabled(False)

    def _unfreeze_frame(self):
        if self._source_mode == "image":
            self._frozen = False
            self._frozen_frame = None
            self._frozen_depth = None
            self._frozen_ocr = []
            self._btn_unfreeze.setEnabled(False)
            self._btn_sam_run.setEnabled(False)
            self._btn_export_pcd.setEnabled(False)
            self._image_label.clear_selection()
            self._image_label.clear()
            self._selected_text_label.setText("选中文本: —")
            self._sam_result = None
            self._loaded_image_path = ""
            self._image_path_label.setText("")
            self._btn_send_to_robot.setEnabled(False)
            self._robot_status_label.setText("状态: 等待分割结果...")
            self._robot_status_label.setStyleSheet("color: #888; font-size: 11px;")
            self._status_label.setText("图片模式 — 请加载图片文件")
            self._log("图片已清除，可重新加载")
        else:
            self._frozen = False
            self._frozen_frame = None
            self._frozen_depth = None
            self._frozen_ocr = []
            self._btn_freeze.setEnabled(True)
            self._btn_unfreeze.setEnabled(False)
            self._btn_sam_run.setEnabled(False)
            self._btn_export_pcd.setEnabled(False)
            self._btn_send_to_robot.setEnabled(False)
            self._image_label.clear_selection()
            self._selected_text_label.setText("选中文本: —")
            self._sam_result = None
            self._depth_checkbox.setEnabled(True)
            self._robot_status_label.setText("状态: 等待分割结果...")
            self._robot_status_label.setStyleSheet("color: #888; font-size: 11px;")
            self._status_label.setText("实时预览")
            self._log("画面已恢复")

    # ------------------------------------------------------------------
    # 文字选择交互
    # ------------------------------------------------------------------
    def _on_text_hovered(self, idx):
        if 0 <= idx < len(self._frozen_ocr):
            text, conf, _ = self._frozen_ocr[idx]
            self._status_label.setText(f"鼠标悬停: '{text}' ({conf:.0%})")

    def _on_text_selected(self, idx):
        if 0 <= idx < len(self._frozen_ocr):
            text, conf, poly = self._frozen_ocr[idx]
            self._update_selected_text_display(text, conf)
            self._btn_sam_run.setEnabled(True)
            self._log(f"已选择文本: '{text}' (置信度: {conf:.0%})")

    def _update_selected_text_display(self, text, conf):
        self._selected_text_label.setText(
            f"选中文本: '{text}' (置信度: {conf:.0%})"
        )

    # ------------------------------------------------------------------
    # SAM分割
    # ------------------------------------------------------------------
    def _get_sam_model_path(self):
        model_type = self._sam_model_combo.currentData()
        if model_type == "custom":
            return self._sam_model_path.text().strip()
        elif model_type == "mobilesam":
            return MOBILESAM_MODEL
        elif model_type == "fastsam_x":
            return FASTSAM_X_MODEL
        else:
            return FASTSAM_MODEL

    def _on_sam_model_changed(self, idx):
        model_type = self._sam_model_combo.currentData()
        if model_type == "custom":
            self._sam_model_path.setEnabled(True)
            self._sam_model_path.setPlaceholderText("输入模型文件完整路径...")
        elif model_type == "mobilesam":
            self._sam_model_path.setText(MOBILESAM_MODEL)
            self._sam_model_path.setEnabled(False)
        elif model_type == "fastsam_x":
            self._sam_model_path.setText(FASTSAM_X_MODEL)
            self._sam_model_path.setEnabled(False)
        else:
            self._sam_model_path.setText(FASTSAM_MODEL)
            self._sam_model_path.setEnabled(False)

    def _run_sam(self):
        text_info = self._image_label.get_selected_text_info()
        if text_info is None:
            QMessageBox.warning(self, "提示", "请先在冻结画面上点击选择一个文字框")
            return

        text, conf, poly = text_info
        frame = self._frozen_frame
        if frame is None:
            frame = self._camera.get_latest_frame()
            if frame is None:
                QMessageBox.warning(self, "提示", "无法获取图像帧")
                return

        center = poly_center(poly)

        # V4: 计算 OCR 文字框面积，用于 SAM 紧密度筛选
        pts = np.array(poly, dtype=np.float32).reshape((-1, 1, 2))
        text_box_area = float(cv2.contourArea(pts))
        self._log(f"开始SAM分割 | 文字: '{text}' | 提示点: ({center[0]:.0f}, {center[1]:.0f})"
                  f" | 文字框面积: {text_box_area:.0f}px")
        self._status_label.setText("🎯 SAM分割中...")
        self._btn_sam_run.setEnabled(False)

        model_path = self._get_sam_model_path()
        model_type = self._sam_model_combo.currentData()
        if model_type in ("custom", "fastsam_x"):
            model_type = "fastsam"

        device = self._device_combo.currentData()
        model_path = find_model_file(model_path)

        if not os.path.exists(model_path):
            QMessageBox.warning(self, "模型未找到",
                f"模型文件不存在:\n{model_path}\n\n"
                f"已搜索: 脚本目录 / 家目录 / Downloads / cwd/models\n"
                f"请把 {os.path.basename(model_path)} 放到上述任一目录,"
                f"或在模型选择中改用'自定义模型路径'输入完整路径。")
            self._btn_sam_run.setEnabled(True)
            return

        self._sam_worker = SAMWorker(model_path, model_type, device)
        self._sam_worker.setup(frame, center, text_box_area)     # V4
        self._sam_worker.sam_done.connect(self._on_sam_done)
        self._sam_worker.sam_error.connect(self._on_sam_error)
        self._sam_worker.finished.connect(self._on_sam_worker_finished)
        self._sam_worker.start()

    def _on_sam_worker_finished(self):
        self._sam_worker = None

    def _on_sam_done(self, result):
        self._sam_result = result
        self._btn_sam_run.setEnabled(True)
        mask = result["mask"]
        bbox = result["bbox"]
        area = result["area"]

        self._log_ts(f"✅ SAM分割完成 | Mask面积: {area} px | 边界框: {bbox}")
        self._status_label.setText(
            f"✅ 分割完成 | BBox: {bbox} | 面积: {area}px"
        )

        frame = self._frozen_frame
        if frame is not None:
            overlay = make_overlay_image(frame, mask)
            self._image_label.set_frame(overlay, self._frozen_ocr, interactive=False)
            depth_info = " | 深度: ✓" if self._frozen_depth is not None else ""
            self._status_label.setText(
                f"✅ 分割完成 (绿色=Mask) | BBox: {bbox} | 面积: {area}px{depth_info} | 准备保存..."
            )

        # V3: 如果有深度，启用点云导出按钮
        if self._frozen_depth is not None:
            self._btn_export_pcd.setEnabled(True)

        # 机械臂控制按钮
        self._btn_send_to_robot.setEnabled(True)
        self._btn_grasp_dry.setEnabled(True)
        self._btn_grasp_start.setEnabled(True)
        self._grasp_info_label.setText("点云导出后可预演：短边优先，超开口会拒绝")
        self._robot_status_label.setText(
            "状态: ✅ 就绪 — 点击发送目标给机械臂"
        )
        self._robot_status_label.setStyleSheet(
            "color: #4CAF50; font-weight: bold; font-size: 11px;"
        )

        self._save_results(result)

        # Elfin 补丁：自动模式——分割+保存完成后自动导出点云并发送
        if (getattr(self, "_auto_chain_cb", None) is not None
                and self._auto_chain_cb.isChecked()
                and self._frozen_depth is not None
                and self._source_mode != "image"):
            self._log_ts("自动模式：开始自动导出点云")
            QTimer.singleShot(150, self._auto_chain_step2)
        elif getattr(self, "_auto_chain_cb", None) is not None                 and self._auto_chain_cb.isChecked()                 and self._frozen_depth is None:
            self._log("⚠️ 自动模式：无深度数据，链路中止（请手动处理）")

    def _on_sam_error(self, msg):
        self._btn_sam_run.setEnabled(True)
        self._log(f"SAM错误: {msg}")
        self._status_label.setText(f"SAM错误: {msg}")
        QMessageBox.warning(self, "SAM分割失败", msg)

    # ------------------------------------------------------------------
    # V3: 点云导出
    # ------------------------------------------------------------------
    def _export_pointcloud(self):
        """将当前 SAM mask + 深度帧导出为 3D 点云 (PLY)"""
        if self._sam_result is None:
            QMessageBox.warning(self, "提示", "请先执行 SAM 分割")
            return

        depth_np = self._frozen_depth
        if depth_np is None:
            QMessageBox.warning(self, "无深度数据",
                "当前帧没有深度数据。\n"
                "可能原因: 深度流未启用、相机模式不匹配、或使用的是图片模式。")
            return

        if self._camera_params is None:
            QMessageBox.warning(self, "无标定参数", "相机标定参数尚未就绪，请稍后重试")
            return

        mask = self._sam_result["mask"]
        h, w = mask.shape[:2]
        dh, dw = depth_np.shape[:2]

        # 如果深度尺寸和 mask 不一致，resize 深度
        if dh != h or dw != w:
            depth_np = cv2.resize(depth_np, (w, h), interpolation=cv2.INTER_NEAREST)

        # 使用 RGB 内参做反投影（硬件对齐后深度图与 RGB 逐像素对应）
        rgb_intrinsic = self._camera_params['rgb']
        intrinsics_dict = {
            'fx': rgb_intrinsic['fx'],
            'fy': rgb_intrinsic['fy'],
            'cx': rgb_intrinsic['cx'],
            'cy': rgb_intrinsic['cy'],
        }

        # 注意: 如果 RGB 被缩放到了 720p，需要调整内参
        frame = self._frozen_frame
        if frame is not None:
            frame_h, frame_w = frame.shape[:2]
            if frame_w != rgb_intrinsic['width'] or frame_h != rgb_intrinsic['height']:
                scale_x = frame_w / rgb_intrinsic['width']
                scale_y = frame_h / rgb_intrinsic['height']
                intrinsics_dict['fx'] *= scale_x
                intrinsics_dict['fy'] *= scale_y
                intrinsics_dict['cx'] *= scale_x
                intrinsics_dict['cy'] *= scale_y
                self._log(f"内参已按缩放比调整 ({scale_x:.3f}, {scale_y:.3f})")

        # Mask → 点云
        result = mask_to_pointcloud(mask, depth_np, intrinsics_dict)
        if isinstance(result, tuple) and len(result) == 2:
            points, pixel_indices = result
        else:
            points, pixel_indices = result

        if points is None or len(points) == 0:
            QMessageBox.warning(self, "点云为空",
                "Mask 区域内没有有效的深度数据。\n"
                "可能原因: 目标距离太远/太近、遮挡、或深度传感器盲区。")
            return

        # 从彩色帧中取对应像素颜色
        colors_bgr = None
        if frame is not None and pixel_indices is not None:
            xs, ys = pixel_indices
            colors_bgr = frame[ys, xs]  # BGR

        # 保存 PLY — 复用 _save_results 创建的同一个 session 目录
        session_dir = getattr(self, '_last_session_dir', None)
        if not session_dir or not os.path.isdir(session_dir):
            # 兼容: 如果 _save_results 还没被调用过, 自己创建
            output_base = self._output_base_dir()
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            text_info = self._image_label.get_selected_text_info()
            text_name = ""
            if text_info:
                text_name = "".join(
                    c if c.isalnum() or c in ('_', '-') else '_' for c in text_info[0]
                )[:30]
            session_dir = os.path.join(
                output_base, f"{timestamp}_{text_name}" if text_name else timestamp
            )
            os.makedirs(session_dir, exist_ok=True)

        ply_path = os.path.join(session_dir, "mask_pointcloud.ply")
        save_points_to_ply(ply_path, points, colors_bgr)

        # 统计信息
        z_vals = points[:, 2]
        self._log(f"☁️ 点云已导出: {ply_path}")
        self._log(f"   点数: {len(points)}")
        self._log(f"   XYZ 范围: X[{points[:,0].min():.3f}, {points[:,0].max():.3f}] "
                  f"Y[{points[:,1].min():.3f}, {points[:,1].max():.3f}] "
                  f"Z[{z_vals.min():.3f}, {z_vals.max():.3f}] m")
        self._log(f"   中心距离: {float(np.median(z_vals)):.3f} m")
        self._status_label.setText(
            f"✅ 点云已导出 | {len(points)} 点 | 中心距离: {np.median(z_vals):.2f}m"
        )

        QMessageBox.information(self, "点云导出成功",
            f"PLY 文件已保存:\n{ply_path}\n\n"
            f"点数: {len(points)}\n"
            f"中心距离: {np.median(points[:, 2]):.3f} m\n\n"
            f"可用 MeshLab / CloudCompare 等工具查看。")

    # ------------------------------------------------------------------
    # 机械臂控制: 发送目标
    # ------------------------------------------------------------------
    def _report_grasp_runtime(self):
        """在状态日志框明确显示当前代码身份，旧版组合不得进入真实夹取。"""
        errors, details = inspect_grasp_runtime(SCRIPT_DIR)
        self._grasp_runtime_errors = errors
        for line in details:
            self._log("[版本自检] " + line)
        if errors:
            for error in errors:
                self._log("[版本自检失败] " + error)
            self._grasp_info_label.setText("版本自检未通过：禁止真实夹取，请先查看状态日志")
            self._grasp_info_label.setStyleSheet("color: #F44336; font-size: 11px;")
        else:
            self._log("[版本自检] 通过；真实夹取仍须先通过同次识别的夹取预演")
        return not errors

    def _ensure_grasp_data(self):
        """返回当前 result.json；没有点云时先复用现有导出功能。"""
        if self._sam_result is None:
            QMessageBox.warning(self, "提示", "请先执行 SAM 分割")
            return None
        session_dir = getattr(self, "_last_session_dir", None)
        if not session_dir or not os.path.isdir(session_dir):
            QMessageBox.warning(self, "无数据", "没有可用的分割结果目录")
            return None
        result_path = os.path.join(session_dir, "result.json")
        ply_path = os.path.join(session_dir, "mask_pointcloud.ply")
        if not os.path.exists(ply_path):
            self._export_pointcloud()
        if not os.path.exists(result_path) or not os.path.exists(ply_path):
            QMessageBox.warning(self, "无点云", "夹取需要点云计算长宽和短轴方向")
            return None
        return result_path

    def _start_grasp_dry_run(self):
        self._hover_aligned_signature = None
        self._send_confirm_descent = False
        self._btn_grasp_start.setText("开始夹取")
        result_path = self._ensure_grasp_data()
        if not result_path:
            return
        script_dir = os.path.dirname(os.path.abspath(__file__))
        grasp_script = os.path.join(script_dir, "grasp_target.py")
        pending = os.path.join(script_dir, "pending_target.grasp_dryrun.json")
        config_path = os.path.join(script_dir, "config_elfin.json")
        approach = self._approach_dir_input.text().strip() or "0,0,1"
        try:
            self._grasp_dry_run_pending_signature = grasp_input_signature(
                result_path, config_path, approach)
        except OSError as exc:
            QMessageBox.warning(self, "预演输入无效", str(exc))
            return
        self._grasp_dry_run_valid_signature = None
        self._log("[预演路径] 读取结果: " + os.path.abspath(result_path))
        self._log("[预演路径] 读取配置: " + config_path)
        self._log("[预演路径] 临时目标: " + pending)
        cmd = [sys.executable, grasp_script, "--result-json", result_path,
               "--config", config_path, "--pending", pending,
               "--approach", approach, "--dry-run"]
        self._btn_grasp_dry.setEnabled(False)
        self._btn_grasp_start.setEnabled(False)
        self._grasp_info_label.setText("正在计算长宽、短轴方向、开口和高度...")
        self._grasp_worker = SendWorker(cmd, script_dir, timeout=25)
        self._grasp_worker.send_done.connect(self._on_grasp_dry_done)
        self._grasp_worker.send_fail.connect(self._on_grasp_worker_fail)
        self._grasp_worker.start()

    def _on_grasp_dry_done(self, returncode, stdout, stderr):
        self._btn_grasp_dry.setEnabled(True)
        self._btn_grasp_start.setEnabled(True)
        for line in (stdout or "").strip().splitlines():
            self._log("  " + line)
        if stderr:
            self._log(stderr.strip())
        keys = ("盒尺寸", "盒高", "有效指面", "盒侧中点", "高度策略", "实际接触段", "凹面距爪尖", "短轴闭合角",
                "悬停点 Z", "抓取点 Z", "下降深度")
        summary = [line.strip() for line in (stdout or "").splitlines()
                   if any(key in line for key in keys)]
        if returncode == 0:
            self._grasp_dry_run_valid_signature = self._grasp_dry_run_pending_signature
            self._grasp_info_label.setText("\n".join(summary) or "预演通过，可开始夹取")
            self._grasp_info_label.setStyleSheet("color: #4CAF50; font-size: 11px;")
            self._log("[预演通过] 仅本帧图像、点云、标定、配置和接近方向允许进入夹取确认")
        else:
            self._grasp_dry_run_valid_signature = None
            message = (stdout or "").strip().splitlines()
            detail = message[-1] if message else (stderr or "预演失败")
            self._grasp_info_label.setText("预演拒绝: " + detail)
            self._grasp_info_label.setStyleSheet("color: #F44336; font-size: 11px;")

    def _on_grasp_worker_fail(self, message):
        self._grasp_dry_run_valid_signature = None
        self._btn_grasp_dry.setEnabled(True)
        self._btn_grasp_start.setEnabled(True)
        self._grasp_info_label.setText("预演异常: " + message)
        self._grasp_info_label.setStyleSheet("color: #F44336; font-size: 11px;")

    def _poll_grasp_runtime_log(self, final=False):
        """把常驻控制器镜像的详细执行日志增量显示到本页面状态日志框。"""
        path = self._grasp_runtime_log_path
        if not path:
            return
        try:
            stat = os.stat(path)
            # 避免把上一次同目录识别的旧日志当成本次执行内容。
            if stat.st_mtime < self._grasp_wait_min_time - 0.01:
                return
            if stat.st_size < self._grasp_runtime_log_offset:
                self._grasp_runtime_log_offset = 0
                self._grasp_runtime_log_partial = ""
            with open(path, "rb") as f:
                f.seek(self._grasp_runtime_log_offset)
                data = f.read()
                self._grasp_runtime_log_offset = f.tell()
            if not data and not (final and self._grasp_runtime_log_partial):
                return
            text = self._grasp_runtime_log_partial + data.decode("utf-8", errors="replace")
            lines = text.split("\n")
            self._grasp_runtime_log_partial = lines.pop()
            if final and self._grasp_runtime_log_partial:
                lines.append(self._grasp_runtime_log_partial)
                self._grasp_runtime_log_partial = ""
            for line in lines:
                line = line.rstrip("\r")
                if line.strip():
                    self._log("[执行] " + line)
        except OSError:
            return

    def _poll_grasp_result(self):
        """区分未接管、无结果回传和真实判抓结果，避免页面盲目等待。"""
        self._poll_grasp_runtime_log()
        script_dir = os.path.dirname(os.path.abspath(__file__))
        done_path = os.path.join(script_dir, "pending_target.done.json")
        pending_path = os.path.join(script_dir, "pending_target.json")

        def fail(message):
            self._grasp_result_timer.stop()
            self._btn_grasp_dry.setEnabled(True)
            self._btn_grasp_start.setEnabled(True)
            self._grasp_info_label.setText(message)
            self._grasp_info_label.setStyleSheet("color: #F44336; font-size: 11px;")
            self._robot_status_label.setText("状态: 夹取未执行/未完成")
            self._log("夹取等待失败: " + message)
            QMessageBox.warning(self, "夹取诊断", message)

        def matches_wait_target(payload):
            same_source = (os.path.realpath(payload.get("source_result", ""))
                           == os.path.realpath(self._grasp_wait_source or ""))
            published = float(payload.get("timing", {}).get("t_publish_done") or 0.0)
            return same_source and published >= self._grasp_wait_min_time

        result = None
        try:
            if os.path.exists(done_path):
                with open(done_path, "r", encoding="utf-8") as f:
                    done_payload = json.load(f)
                if matches_wait_target(done_payload):
                    result = done_payload.get("grasp_result")
                    if result is None:
                        fail("常驻控制器已处理目标，但 done 文件没有 grasp_result；"
                             "请同步新版 elfin_point_controller.py，并查看控制器终端")
                        return
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            result = None

        if result is None:
            try:
                if (time.time() - self._grasp_wait_started >= 3.0
                        and os.path.exists(pending_path)):
                    with open(pending_path, "r", encoding="utf-8") as f:
                        pending_payload = json.load(f)
                    if matches_wait_target(pending_payload):
                        fail("夹取目标已发布3秒仍未被常驻控制器接管，机械臂和夹爪都不会动作；"
                             "请运行 python3 elfin_point_controller.py，或检查它是否已退出/正忙")
                        return
            except (OSError, ValueError, TypeError, json.JSONDecodeError):
                pass
            if time.time() < self._grasp_wait_deadline:
                return
            fail("等待夹取结果超时：请检查常驻控制器日志、Modbus和机械臂现场")
            return

        self._poll_grasp_runtime_log(final=True)
        self._grasp_result_timer.stop()
        self._btn_grasp_dry.setEnabled(True)
        self._btn_grasp_start.setEnabled(True)
        message = result.get("message", "未知结果")
        pos = result.get("position_per_mille")
        state = result.get("grip_state")
        self._grasp_info_label.setText("%s\n位置 %s‰，状态 %s" % (message, pos, state))
        stage = result.get("stage")
        color = "#4CAF50" if result.get("ok") else "#F44336"
        if stage == "hover_aligned":
            color = "#FF9800"
        self._grasp_info_label.setStyleSheet("color: %s; font-size: 11px;" % color)
        self._log("夹取结果: " + message)
        self._log("   阶段=%s | ok=%s | 位置=%s‰ | 状态=%s"
                  % (stage, result.get("ok"), pos, state))
        self._log("   方向复核: 初始RZ=%s° | 执行目标RZ=%s° | 最大姿态误差=%s°"
                  % (result.get("initial_rz_deg"), result.get("target_rz_deg"),
                     result.get("alignment_error_deg")))
        contact = result.get("contact_geometry") or {}
        if contact:
            self._log("   实际计划复核: 盒高=%.1fmm | 使用指面=%.1fmm | 爪尖抓取Z=%.1fmm | 凹面余量=%.1fmm"
                      % (float(contact.get("box_height_m", 0.0)) * 1000.0,
                         float(contact.get("used_length_m", 0.0)) * 1000.0,
                         float(contact.get("tip_grasp_m", 0.0)) * 1000.0,
                         float(contact.get("groove_clearance_m", 0.0)) * 1000.0))
        if stage == "hover_aligned":
            self._hover_aligned_signature = self._grasp_dry_run_valid_signature
            self._btn_grasp_start.setText("继续下降夹取")
            self._log("[二次确认] 悬停核对有效；确认后仅放行同次点云的一次下降，不修改配置文件")
            self._send_to_robot("grasp", confirm_descent=True)
        elif result.get("ok"):
            self._hover_aligned_signature = None
            self._btn_grasp_start.setText("开始夹取")
            QMessageBox.information(self, "夹取完成", message)
        else:
            if self._send_confirm_descent:
                # 第二次执行若失败，必须重新悬停核对，不能沿用旧确认反复下降。
                self._hover_aligned_signature = None
                self._btn_grasp_start.setText("开始夹取")
            QMessageBox.warning(self, "夹取未完成", message + "\n请人工确认机械臂和夹爪现场。")

    def _start_grasp_from_button(self):
        """悬停核对成功后按钮变为继续下降；输入变化时仍会拦截旧确认。"""
        resume = getattr(self, "_hover_aligned_signature", None) is not None
        self._send_to_robot("grasp", confirm_descent=resume)

    def _send_to_robot(self, action="hover", confirm_descent=False):
        """将当前 mask 3D 中心坐标发送给 robot_point_controller。

        通过 subprocess 调用 publish_target.py, 传入 result.json 路径.
        robot_point_controller 需要已在另一个终端中运行.
        """
        if action not in ("hover", "grasp"):
            action = "hover"  # 兼容普通按钮 clicked(bool)
        confirm_descent = bool(confirm_descent) and action == "grasp"
        self._send_action = action
        self._send_confirm_descent = confirm_descent
        if action == "grasp":
            grasp_result_path = self._ensure_grasp_data()
            if not grasp_result_path:
                return
            if not self._report_grasp_runtime():
                QMessageBox.warning(
                    self, "禁止真实夹取",
                    "GUI、配置或几何模块版本不一致。尚未发布目标，机械臂不会转动；"
                    "请按状态日志中的实际路径同步新版文件并完全重启程序。")
                return
            config_path = os.path.join(SCRIPT_DIR, "config_elfin.json")
            approach = self._approach_dir_input.text().strip() or "0,0,1"
            try:
                current_signature = grasp_input_signature(
                    grasp_result_path, config_path, approach)
            except OSError as exc:
                QMessageBox.warning(self, "禁止真实夹取", str(exc))
                return
            if current_signature != self._grasp_dry_run_valid_signature:
                self._log("[安全拦截] 同次识别预演未通过，或图像/点云/标定/配置/接近方向在预演后发生变化；未发布目标")
                QMessageBox.warning(
                    self, "请先成功预演",
                    "真实夹取前必须先点击“夹取预演”并看到“预演通过”。\n"
                    "若预演报 tip_clearance_m 或版本混用，机械臂不会转动；"
                    "请先同步新版 grasp_geometry.py 等文件并重启，不要反复点击开始夹取。")
                return
            if confirm_descent:
                if current_signature != getattr(self, "_hover_aligned_signature", None):
                    self._hover_aligned_signature = None
                    self._btn_grasp_start.setText("开始夹取")
                    self._log("[安全拦截] 图像/点云/标定/配置/接近方向已变化，上次悬停核对不能用于下降")
                    QMessageBox.warning(
                        self, "悬停核对已失效",
                        "当前输入与上次悬停核对不一致，未发布下降目标。\n"
                        "请重新预演并先执行一次仅悬停核对。")
                    return
                answer = QMessageBox.question(
                    self, "二次确认：继续下降夹取",
                    "机械臂已到3cm悬停点，并已回读确认姿态误差合格。\n"
                    "请实物确认：夹爪闭合方向与盒子短边一致，两指位于短边两侧，"
                    "识别中心、盒高和下降空间均正确。\n\n"
                    "点击“是”将对这一次同点云任务放行下降、闭爪和抬升；"
                    "不会改写 alignment_check_only=true。\n"
                    "点击“否”保持悬停，不下降、不闭爪。急停须在手边。")
            else:
                answer = QMessageBox.question(
                    self, "确认真实夹取",
                    "本次同次识别预演已通过。确认识别中心、短轴方向、盒高及来源、"
                    "有效指面和短盒安全冗余均已核对？\n"
                    "若 alignment_check_only=true，本次先仅悬停旋转核对，不下降、不闭爪；"
                    "到位后还会弹出第二次确认，无需手改参数。\n"
                    "急停须在手边，示教器夹爪插件须已断开。")
            if answer != QMessageBox.Yes:
                return
            self._grasp_wait_source = grasp_result_path
            self._grasp_runtime_log_path = os.path.join(
                os.path.dirname(os.path.abspath(grasp_result_path)), "grasp_runtime.log")
            self._grasp_runtime_log_offset = 0
            self._grasp_runtime_log_partial = ""
            self._grasp_wait_min_time = time.time()
        if self._sam_result is None:
            QMessageBox.warning(self, "提示", "请先执行 SAM 分割")
            return

        session_dir = getattr(self, '_last_session_dir', None)
        if not session_dir or not os.path.isdir(session_dir):
            QMessageBox.warning(self, "无数据", "没有可用的分割结果目录")
            return

        result_json_path = os.path.join(session_dir, "result.json")
        if not os.path.exists(result_json_path):
            QMessageBox.warning(self, "无数据",
                f"找不到 result.json:\n{result_json_path}")
            return

        # 找到 publish_target.py 脚本路径 (同目录)
        script_dir = os.path.dirname(os.path.abspath(__file__))
        publish_script = os.path.join(script_dir, "publish_target.py")

        if not os.path.exists(publish_script):
            QMessageBox.warning(self, "脚本未找到",
                f"找不到 publish_target.py\n"
                f"已搜索:\n  {publish_script}\n"
                f"\n请确认 publish_target.py 与 {os.path.basename(__file__)} 在同一目录下。")
            return

        if action == "grasp":
            action_text = ("二次确认后的单次下降夹取" if confirm_descent
                           else "夹取/按保护配置先悬停核对")
        else:
            action_text = "仅悬停(action=hover)"
        self._log(f"🤖 发布目标: {action_text}")
        self._log("   注意：publish 成功只代表文件落盘，需常驻控制器接管才会动作")
        self._log(f"   result.json: {result_json_path}")
        self._robot_status_label.setText("状态: ⏳ 正在发送...")
        self._robot_status_label.setStyleSheet(
            "color: #FF9800; font-weight: bold; font-size: 11px;"
        )

        # 保存和读取都使用绝对路径，避免从不同目录启动时读到别处的旧文件。
        config_path = os.path.join(script_dir, "config_elfin.json")
        calib_path = os.path.join(script_dir, "eye_to_hand.json")
        pending_path = os.path.join(script_dir, "pending_target.json")
        self._log("[发布路径] 配置: " + config_path)
        self._log("[发布路径] 标定: " + calib_path)
        self._log("[发布路径] 目标: " + pending_path)
        # 通过后台线程调用 publish_target.py（原版同步 subprocess.run 会
        # 阻塞 Qt 主线程最长 15s，相机预览冻结——Elfin 迁移补丁第三处）
        cmd = [sys.executable, publish_script, os.path.abspath(result_json_path),
               "--action", action, "--config", config_path,
               "--calib", calib_path, "--pending", pending_path]
        if confirm_descent:
            cmd.append("--confirm-descent")
        approach_text = self._approach_dir_input.text().strip()
        if approach_text:
            cmd += ["--approach", approach_text]
        if getattr(self, "_t0_search", None):
            cmd += ["--t0", "%.3f" % self._t0_search]   # Elfin 补丁：链路计时起点
        self._btn_send_to_robot.setEnabled(False)
        if action == "grasp":
            self._btn_grasp_dry.setEnabled(False)
            self._btn_grasp_start.setEnabled(False)
            self._grasp_info_label.setText("正在发布短边优先夹取目标...")
        self._send_worker = SendWorker(cmd, os.path.dirname(publish_script),
                                       timeout=15)
        self._send_worker.send_done.connect(self._on_send_done)
        self._send_worker.send_fail.connect(self._on_send_fail)
        self._send_worker.start()

    def _on_send_done(self, returncode, stdout, stderr):
        self._btn_send_to_robot.setEnabled(True)
        # 无论成功失败都完整显示发布器输出；参数校验原因常在 stdout，不能只显示 stderr。
        if stdout:
            for line in stdout.strip().splitlines():
                self._log("[发布] " + line)
        if stderr and stderr.strip():
            self._log("[发布错误] " + stderr.strip())
        if returncode == 0:
            self._log_ts("✅ 目标已发送（终点坐标已得出）")
            if self._send_action == "grasp":
                self._robot_status_label.setText("状态: 夹取目标已落盘，等待常驻控制器接管")
                next_step = ("二次确认已记录→重新悬停复核→下降→闭爪→抬升"
                             if self._send_confirm_descent else
                             "等待接管→原位开爪→保持姿态到悬停→原地旋转复核→等待二次确认")
                self._grasp_info_label.setText(next_step)
                self._grasp_wait_started = time.time()
                self._grasp_wait_deadline = self._grasp_wait_started + 240.0
                self._log("夹取目标已落盘，正在等待 pending_target.json 被接管...")
                self._grasp_result_timer.start(500)
                return
            self._robot_status_label.setText(
                "状态: ✅ 已发送 — 机械臂正在运动"
            )
            self._robot_status_label.setStyleSheet(
                "color: #4CAF50; font-weight: bold; font-size: 11px;"
            )
            auto = (getattr(self, "_auto_chain_cb", None) is not None
                    and self._auto_chain_cb.isChecked())
            if auto:
                # Elfin 补丁：自动模式不弹模态窗（免点击），延时恢复实时画面
                self._log("自动模式：目标已发送，1.5s 后恢复实时画面")
                QTimer.singleShot(1500, self._auto_chain_resume)
            else:
                QMessageBox.information(self, "发送成功",
                "目标坐标已发送给机械臂控制器。\n\n"
                f"{stdout.strip()}")
        else:
            if self._send_action == "grasp":
                self._btn_grasp_dry.setEnabled(True)
                self._btn_grasp_start.setEnabled(True)
                self._grasp_info_label.setText("夹取目标发布失败，请查看日志")
            self._log(f"❌ 发送失败 (code={returncode})")
            self._robot_status_label.setText("状态: ❌ 发送失败")
            self._robot_status_label.setStyleSheet(
                "color: #F44336; font-weight: bold; font-size: 11px;"
            )
            QMessageBox.warning(self, "发送失败",
                f"publish_target.py 返回错误码 {returncode}\n\n"
                f"{stderr.strip()[-500:] if stderr else '无错误输出'}\n\n"
                f"请确认 elfin_point_controller 正在运行:\n"
                f"  python3 elfin_point_controller.py")

    def _on_send_fail(self, message):
        self._btn_send_to_robot.setEnabled(True)
        if self._send_action == "grasp":
            self._btn_grasp_dry.setEnabled(True)
            self._btn_grasp_start.setEnabled(True)
        self._log(f"❌ 发送异常: {message}")
        self._robot_status_label.setText(f"状态: ❌ {message}")
        QMessageBox.warning(self, "发送异常", f"发送失败: {message}")

    # ------------------------------------------------------------------
    # 结果保存 (V3: 增加标定参数和点云信息)
    # ------------------------------------------------------------------
    def _save_results(self, result):
        output_base = self._output_base_dir()
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        text_info = self._image_label.get_selected_text_info()
        text_name = ""
        if text_info:
            text_name = "".join(
                c if c.isalnum() or c in ('_', '-') else '_' for c in text_info[0]
            )[:30]
        session_dir = os.path.abspath(os.path.join(
            output_base, f"{timestamp}_{text_name}" if text_name else timestamp
        ))
        os.makedirs(session_dir, exist_ok=True)
        self._last_session_dir = session_dir    # 保存、点云、发布和日志共用本绝对目录

        frame = self._frozen_frame
        mask = result["mask"]
        bbox = result["bbox"]
        h, w = frame.shape[:2] if frame is not None else (0, 0)

        saved_files = []

        if frame is not None:
            original_path = os.path.join(session_dir, "original_frame.png")
            cv2.imwrite(original_path, frame)
            saved_files.append(original_path)

        mask_img = (mask.astype(np.uint8) * 255)
        mask_path = os.path.join(session_dir, "mask_binary.png")
        cv2.imwrite(mask_path, mask_img)
        saved_files.append(mask_path)

        if frame is not None:
            overlay = make_overlay_image(frame, mask, color=(0, 255, 0), alpha=0.4)
            bx, by, bw_, bh_ = bbox
            cv2.rectangle(overlay, (bx, by), (bx + bw_, by + bh_), (0, 255, 255), 2)

            if text_info:
                text, conf, poly = text_info
                pts = np.array(poly, np.int32).reshape((-1, 1, 2))
                cv2.polylines(overlay, [pts], True, (255, 0, 0), 2)

            overlay_path = os.path.join(session_dir, "mask_overlay.png")
            cv2.imwrite(overlay_path, overlay)
            saved_files.append(overlay_path)

        if frame is not None:
            bx, by, bw_, bh_ = bbox
            bx = max(0, bx)
            by = max(0, by)
            bx2 = max(bx + 1, min(w, bx + bw_))
            by2 = max(by + 1, min(h, by + bh_))
            cropped = frame[by:by2, bx:bx2].copy()
            crop_path = os.path.join(session_dir, "cropped_box.png")
            cv2.imwrite(crop_path, cropped)
            saved_files.append(crop_path)

            crop_mask = mask[by:by2, bx:bx2]
            if crop_mask.shape == cropped.shape[:2]:
                masked_crop = cropped.copy()
                masked_crop[~crop_mask] = 0
                masked_crop_path = os.path.join(session_dir, "cropped_masked.png")
                cv2.imwrite(masked_crop_path, masked_crop)
                saved_files.append(masked_crop_path)

        # V3: 保存深度帧（如果有）
        if self._frozen_depth is not None:
            depth_path = os.path.join(session_dir, "depth_raw.png")
            cv2.imwrite(depth_path, self._frozen_depth.astype(np.uint16))
            saved_files.append(depth_path)

            # 深度伪彩色预览图
            depth_colormap = depth_to_colormap(self._frozen_depth)
            depth_color_path = os.path.join(session_dir, "depth_colormap.png")
            cv2.imwrite(depth_color_path, depth_colormap)
            saved_files.append(depth_color_path)

            # V4: 导出 mask 区域内每个像素的深度值 (CSV)
            dh, dw = self._frozen_depth.shape[:2]
            mh, mw = mask.shape[:2]
            if dh == mh and dw == mw:
                ys, xs = np.where(mask)
                depth_vals = self._frozen_depth[ys, xs]
                csv_path = os.path.join(session_dir, "mask_pixel_depth.csv")
                with open(csv_path, 'w') as f:
                    f.write("pixel_x,pixel_y,depth_mm\n")
                    for x, y, d in zip(xs, ys, depth_vals):
                        f.write(f"{x},{y},{d}\n")
                saved_files.append(csv_path)
                self._log(f"   └─ mask像素深度表: {len(xs)} 行 → mask_pixel_depth.csv")

        # V3: 保存标定参数
        if self._camera_params:
            calib_path = os.path.join(session_dir, "camera_params.json")
            with open(calib_path, 'w', encoding='utf-8') as f:
                json.dump(self._camera_params, f, ensure_ascii=False, indent=2)
            saved_files.append(calib_path)

        # JSON 数据 (V3: 增加深度信息)
        json_data = {
            "timestamp": timestamp,
            "model_type": result["model_type"],
            "model_path": result["model_path"],
            "image_size": [w, h],
            "has_depth": self._frozen_depth is not None,
            "box_measurement": "gemini335-rgbd",
            "selected_text": {
                "text": text_info[0] if text_info else "",
                "confidence": text_info[1] if text_info else 0,
                "polygon": text_info[2] if text_info else [],
                "center": poly_center(text_info[2]) if text_info else [],
            },
            "mask": {
                "bbox": result["bbox"],
                "area_pixels": result["area"],
                "center": result["center"],
                "contour": result["contour"],
                "bbox_corners": {
                    "top_left": [result["bbox"][0], result["bbox"][1]],
                    "top_right": [result["bbox"][0] + result["bbox"][2], result["bbox"][1]],
                    "bottom_left": [result["bbox"][0], result["bbox"][1] + result["bbox"][3]],
                    "bottom_right": [result["bbox"][0] + result["bbox"][2], result["bbox"][1] + result["bbox"][3]],
                },
                "relative": {
                    "bbox": [result["bbox"][0]/w, result["bbox"][1]/h,
                             result["bbox"][2]/w, result["bbox"][3]/h],
                    "center": [result["center"][0]/w, result["center"][1]/h],
                },
            },
            "saved_files": [os.path.basename(f) for f in saved_files],
        }
        json_path = os.path.join(session_dir, "result.json")
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(json_data, f, ensure_ascii=False, indent=2)
        saved_files.append(json_path)

        self._log(f"📁 结果已保存到: {session_dir}")
        for fname in [os.path.basename(f) for f in saved_files]:
            self._log(f"   └─ {fname}")

        self._status_label.setText(f"✅ 已保存 {len(saved_files)} 个文件到 {session_dir}")

    # ------------------------------------------------------------------
    # 辅助方法
    # ------------------------------------------------------------------
    def _browse_output(self):
        path = QFileDialog.getExistingDirectory(self, "选择输出目录", self._output_dir_input.text())
        if path:
            self._output_dir_input.setText(path)

    def _log(self, msg):
        timestamp = datetime.now().strftime("%H:%M:%S")
        self._log_text.append(f"[{timestamp}] {msg}")

    def closeEvent(self, ev):
        self._log("正在关闭...")
        self._ocr_timer.stop()
        self._grasp_result_timer.stop()
        self._ocr_worker.stop()
        self._camera.stop()
        if self._sam_worker is not None and self._sam_worker.isRunning():
            self._sam_worker.wait(3000)
        self._ocr_worker.wait(3000)
        self._camera.wait(3000)
        super().closeEvent(ev)


# ===========================================================================
#                                入口
# ===========================================================================
def main():
    if hasattr(Qt, 'AA_EnableHighDpiScaling'):
        QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    if hasattr(Qt, 'AA_UseHighDpiPixmaps'):
        QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)

    app = QApplication(sys.argv)
    app.setStyle("Fusion")

    dark_style = """
    QMainWindow { background-color: #1e1e1e; }
    QGroupBox {
        border: 1px solid #444; border-radius: 6px; margin-top: 12px; padding-top: 8px;
        color: #ddd; font-weight: bold; font-size: 12px;
    }
    QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 6px; }
    QLabel { color: #ccc; }
    QPushButton {
        background-color: #3a3a3a; color: #ddd; border: 1px solid #555;
        border-radius: 4px; padding: 6px 12px; min-height: 24px;
    }
    QPushButton:hover { background-color: #4a4a4a; }
    QPushButton:pressed { background-color: #2a2a2a; }
    QPushButton:disabled { background-color: #2a2a2a; color: #666; }
    QComboBox, QLineEdit {
        background-color: #2a2a2a; color: #ddd; border: 1px solid #555;
        border-radius: 3px; padding: 4px 8px;
    }
    QComboBox::drop-down { border: none; }
    QComboBox QAbstractItemView {
        background-color: #2a2a2a; color: #ddd; selection-background-color: #4a4a4a;
    }
    QTextEdit { background-color: #0d0d0d; color: #aaa; border: 1px solid #444; border-radius: 4px; }
    QStatusBar { background-color: #252525; color: #aaa; }
    QCheckBox { color: #ccc; }
    QMessageBox {
        background-color: #2a2a2a;
    }
    QMessageBox QLabel {
        color: #ddd;
        font-size: 13px;
        min-width: 300px;
    }
    QMessageBox QPushButton {
        min-width: 80px;
        padding: 4px 16px;
    }
    """
    app.setStyleSheet(dark_style)

    window = MainWindow()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
