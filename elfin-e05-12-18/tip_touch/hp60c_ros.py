#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
hp60c_ros.py — HP60C (安思疆 Angstrong) 相机接入 worker

路线 (沿用 HP60C验证/show_hp60c.py v4 的结论, 避开设备互斥老坑):
  RGB/深度全部走 ROS2 话题, 由官方 ascamera 驱动出流:
    /ascamera_hp60c/camera_publisher/rgb0/image        (bgr8)
    /ascamera_hp60c/camera_publisher/depth0/image_raw

本模块增加的能力 (测试负载用):
  * 按所选分辨率/帧率 自动生成 launch 文件并 (重)启动驱动
  * rgb/depth 双流同时统计: 实际 fps + 实际数据率 MB/s (按消息字节数)
  * 若驱动已在运行: 默认复用, 不动它 (此时改分辨率无效, 界面会提示)

依赖: rclpy (source ROS 后可用); 缺失时 HP60C 面板禁用, 不影响其他相机。
"""
import os
import re
import glob
import shutil
import shlex
import signal
import subprocess
import threading
import time

import numpy as np

try:
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
    from sensor_msgs.msg import Image, CameraInfo
    HAS_RCLPY = True
except ImportError:
    HAS_RCLPY = False
    Node = object

try:
    import cv2
except ImportError:
    cv2 = None

from PyQt5.QtCore import QThread, pyqtSignal
from PyQt5.QtGui import QImage

RGB_TOPIC = "/ascamera_hp60c/camera_publisher/rgb0/image"
RGB_INFO_TOPIC = "/ascamera_hp60c/camera_publisher/rgb0/camera_info"
DEPTH_TOPIC = "/ascamera_hp60c/camera_publisher/depth0/image_raw"
DRIVER_LOG = "/tmp/haoranv2_hp60c_driver.log"
GEN_LAUNCH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "generated_hp60c.launch.py")
DRIVER_STARTUP_TIMEOUT = 45.0

# 常用档位预设 (驱动对不支持的档位会"静默回落"到 640x480, 2026-11-06 实测:
# 1920x1080@15 请求实际出流 640x480@15; 出流分辨率以日志"实际出流"行为准)
PRESETS = [
    {"label": "640x480@25 rgb + 640x480 depth (默认/已验证)",
     "rw": 640, "rh": 480, "dw": 640, "dh": 480, "fps": 25},
    {"label": "1280x720@25 rgb + 640x480 depth (试验/可能回落)",
     "rw": 1280, "rh": 720, "dw": 640, "dh": 480, "fps": 25},
    {"label": "1280x720@15 rgb + 1280x720 depth (试验/可能回落)",
     "rw": 1280, "rh": 720, "dw": 1280, "dh": 720, "fps": 15},
    {"label": "1920x1080@15 rgb + 640x480 depth (实测回落到640x480@15)",
     "rw": 1920, "rh": 1080, "dw": 640, "dh": 480, "fps": 15},
]


def ros_env_lines():
    """返回需要 source 的 ROS 环境命令行列表 (bash)"""
    lines = []
    for f in sorted(glob.glob("/opt/ros/*/setup.bash")):
        lines.append(f"source {shlex.quote(f)}")
        break
    # ascamera 工作空间 (历史上有多个名字, 全找一遍)
    home = os.path.expanduser("~")
    for ws in ("ascamera_ws", "ascam_ws", "ascam_ros2_ws"):
        for setup in (os.path.join(home, ws, "install", "setup.bash"),):
            if os.path.exists(setup):
                lines.append(f"source {shlex.quote(setup)}")
                return lines
        # 也可能是源码空间直接 install 到 /opt 或 其他位置
    for f in sorted(glob.glob(os.path.join(home, "*", "install", "setup.bash"))):
        if "ascam" in f or "camera" in f:
            lines.append(f"source {shlex.quote(f)}")
            break
    return lines


def find_config_dir():
    """找驱动 configurationfiles 目录 (hp60c 配置 json 所在)"""
    home = os.path.expanduser("~")
    pats = [
        os.path.join(home, "*", "src", "ascamera", "configurationfiles"),
        os.path.join(home, "*", "install", "ascamera", "share", "ascamera",
                     "configurationfiles"),
        "/opt/ros/*/share/ascamera/configurationfiles",
        "/usr/local/share/ascamera/configurationfiles",
    ]
    for pat in pats:
        for d in sorted(glob.glob(pat)):
            if glob.glob(os.path.join(d, "hp60c*.json")):
                return d
    return ""


def driver_alive():
    for pat in ("ascamera_node", "hp60c.launch"):
        try:
            r = subprocess.run(["pgrep", "-f", pat], capture_output=True,
                               timeout=5)
            if r.returncode == 0:
                return True
        except Exception:
            pass
    return False


def write_launch(cfg):
    """按参数生成 launch 文件 (等价官方 hp60c.launch.py, 参数可变)"""
    cfg_dir = cfg.get("confiPath") or find_config_dir()
    txt = f"""# 自动生成 (USB负载测试) — 勿手改
from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    return LaunchDescription([Node(
        namespace="ascamera_hp60c",
        package="ascamera",
        executable="ascamera_node",
        respawn=True,
        output="both",
        parameters=[
            {{"usb_bus_no": -1}},
            {{"usb_path": "null"}},
            {{"confiPath": "{cfg_dir}"}},
            {{"color_pcl": False}},
            {{"pub_tfTree": True}},
            {{"depth_width": {cfg['dw']}}},
            {{"depth_height": {cfg['dh']}}},
            {{"rgb_width": {cfg['rw']}}},
            {{"rgb_height": {cfg['rh']}}},
            {{"fps": {cfg['fps']}}},
        ],
    )])
"""
    with open(GEN_LAUNCH, "w") as f:
        f.write(txt)
    return cfg_dir


class _SubNode(Node):
    def __init__(self):
        super().__init__("usbtest_hp60c_sub")
        qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT,
                         history=HistoryPolicy.KEEP_LAST)
        self.rgb = {"n": 0, "bytes": 0, "wh": None, "t": []}
        self.depth = {"n": 0, "bytes": 0, "wh": None, "t": []}
        self.last_rgb_msg = None
        # 标定用: 线程安全的 BGR 帧缓存 + 出厂内参 (camera_info)
        self._bgr_lock = threading.Lock()
        self._bgr = None
        self._bgr_t = 0.0
        self._intr = None
        self.create_subscription(Image, RGB_TOPIC, self._rgb, qos)
        self.create_subscription(Image, DEPTH_TOPIC, self._depth, qos)
        # camera_info 是 CameraInfo 类型 (错用 Image 会静默收不到, 已踩坑);
        # QoS 用 best_effort: 订阅端 BE 与发布端 reliable/BE 都能匹配
        self.create_subscription(CameraInfo, RGB_INFO_TOPIC, self._info, qos)

    def _tick(self, box, now):
        box["t"] = [t for t in box["t"] if now - t < 5.0]
        box["t"].append(now)

    def _rgb(self, msg):
        now = time.time()
        self._tick(self.rgb, now)
        self.rgb["n"] += 1
        self.rgb["bytes"] += len(msg.data)
        self.rgb["wh"] = (msg.width, msg.height)
        # 即时转 BGR 缓存 (bgr8 直拷, 其余编码尽力转; 供标定跨线程取帧)
        bgr = msg_to_bgr(msg)
        if bgr is not None:
            with self._bgr_lock:
                self.last_rgb_msg = msg
                self._bgr = bgr
                self._bgr_t = time.monotonic()

    def _depth(self, msg):
        now = time.time()
        self._tick(self.depth, now)
        self.depth["n"] += 1
        self.depth["bytes"] += len(msg.data)
        self.depth["wh"] = (msg.width, msg.height)

    def _info(self, msg):
        try:
            K, D = list(msg.k), list(msg.d) + [0.0] * (5 - len(msg.d))
            intr = {"fx": float(K[0]), "fy": float(K[4]),
                    "cx": float(K[2]), "cy": float(K[5]),
                    "distortion": [float(v) for v in D[:5]],
                    "width": int(msg.width), "height": int(msg.height),
                    "source": "ascamera rgb0/camera_info"}
            self._intr = intr
        except Exception:
            pass

    @staticmethod
    def fps(box):
        if len(box["t"]) >= 2:
            return (len(box["t"]) - 1) / (box["t"][-1] - box["t"][0])
        return 0.0

    # ---- 标定取帧接口 (任意线程可调) ----
    def latest_bgr(self, max_age=1.0):
        """返回 (bgr 或 None, monotonic 时刻)"""
        with self._bgr_lock:
            if self._bgr is None or time.monotonic() - self._bgr_t > max_age:
                return None, 0.0
            return self._bgr.copy(), self._bgr_t

    def intrinsics(self):
        return dict(self._intr) if self._intr else None

    def wait_fresh(self, after_t, timeout=3.0):
        """等 after_t 之后到达的新帧 (臂静止后采样用)。返回 (bgr, 原因)。"""
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            with self._bgr_lock:
                bgr, t = (self._bgr.copy() if self._bgr is not None else None), \
                    self._bgr_t
            if bgr is not None and t > after_t + 0.15:
                return bgr, ""
            time.sleep(0.05)
        bgr, _ = self.latest_bgr(0.5)
        return bgr, ("新帧等待超时，用最新缓存帧" if bgr is not None
                     else "HP60C 无帧")


def msg_to_bgr(msg):
    """sensor_msgs/Image → BGR numpy (与 show_hp60c.py 同款)"""
    if cv2 is None:
        return None
    h, w = msg.height, msg.width
    enc = msg.encoding.lower()
    data = np.frombuffer(bytes(msg.data), dtype=np.uint8)
    try:
        if enc == "bgr8":
            return data.reshape(h, msg.step)[:, :w * 3].reshape(h, w, 3).copy()
        if enc == "rgb8":
            return cv2.cvtColor(
                data.reshape(h, msg.step)[:, :w * 3].reshape(h, w, 3),
                cv2.COLOR_RGB2BGR)
        if enc in ("yuv422", "yuyv", "yuyv422"):
            yuv = data.reshape(h, msg.step)[:, :w * 2].reshape(h, w, 2)
            return cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_YUYV)
        if enc == "nv12":
            return cv2.cvtColor(data.reshape(h * 3 // 2, w), cv2.COLOR_YUV2BGR_NV12)
        if "jpeg" in enc or "png" in enc:
            return cv2.imdecode(data, cv2.IMREAD_COLOR)
        if "16" in enc:  # 深度: 直接伪彩给个灰度显示
            d = np.frombuffer(bytes(msg.data), dtype="<u2").reshape(h, w)
            return cv2.applyColorMap((np.clip(d, 0, 3000) / 3000 * 255).astype(np.uint8),
                                     cv2.COLORMAP_JET)
        return data.reshape(h, msg.step)[:, :w * 3].reshape(h, w, 3).copy()
    except Exception:
        return None


def _to_qimage(bgr, max_w=480):
    """BGR ndarray → 缩小后的 QImage (预览用)"""
    if bgr is None:
        return None
    h, w = bgr.shape[:2]
    if w > max_w:
        s = max_w / w
        bgr = cv2.resize(bgr, (max_w, max(1, int(h * s))))
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    return QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()


class HP60CWorker(QThread):
    """驱动管理 + 话题订阅 + 统计, 全在自己线程里"""

    frame_sig = pyqtSignal(QImage)          # RGB 预览
    stats_sig = pyqtSignal(dict)            # 每秒统计
    log_sig = pyqtSignal(str)
    error_sig = pyqtSignal(str)
    bus_found_sig = pyqtSignal(int, str)    # HP60C 的 USB 总线定位结果

    def __init__(self, parent=None):
        super().__init__(parent)
        self._running = True
        self._cmd = None                    # ("start", cfg) / ("stop_driver",)
        self._lock = threading.Lock()
        self._proc = None                   # 自己启动的驱动进程
        self._reused = False
        self._last_cfg = None
        self._bus_reported = False
        self._last_bus_probe = 0.0
        self._last_wh_logged = None
        self._intr_logged = False

    # ---- 对外接口 (UI 线程调用) ----
    def start_stream(self, cfg):
        with self._lock:
            self._cmd = ("start", cfg)

    def stop_driver(self):
        with self._lock:
            self._cmd = ("stop_driver", None)

    def shutdown(self):
        self._running = False

    # ---- 标定取帧 (跨线程; 转发给内部 _SubNode) ----
    def latest_bgr(self, max_age=1.0):
        node = getattr(self, "_node", None)
        return node.latest_bgr(max_age) if node is not None else (None, 0.0)

    def intrinsics(self):
        node = getattr(self, "_node", None)
        return node.intrinsics() if node is not None else None

    def wait_fresh(self, after_t, timeout=3.0):
        node = getattr(self, "_node", None)
        if node is None:
            return None, "HP60C worker 未运行"
        return node.wait_fresh(after_t, timeout)

    # ---- 驱动进程管理 ----
    def _launch_driver(self, cfg):
        cfg_dir = write_launch(cfg)
        self.log_sig.emit(f"[HP60C] 生成 launch: {GEN_LAUNCH}")
        self.log_sig.emit(f"[HP60C] confiPath={cfg_dir or '(驱动默认)'} "
                          f"rgb={cfg['rw']}x{cfg['rh']} depth={cfg['dw']}x{cfg['dh']} "
                          f"@{cfg['fps']}fps")
        env_cmd = " ; ".join(ros_env_lines()) or "true"
        with open(DRIVER_LOG, "w") as log:
            self._proc = subprocess.Popen(
                ["bash", "-c", f"{env_cmd} ; exec ros2 launch {shlex.quote(GEN_LAUNCH)}"],
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        self._bus_reported = False
        self._last_bus_probe = 0.0
        self.log_sig.emit(f"[HP60C] 驱动已启动 (日志 {DRIVER_LOG})")

    def _stop_driver_proc(self, force=False):
        if self._proc is None or self._proc.poll() is not None:
            return
        self.log_sig.emit("[HP60C] 停止驱动 ...")
        try:
            os.killpg(os.getpgid(self._proc.pid), signal.SIGINT)
            self._proc.wait(timeout=10)
        except Exception:
            try:
                os.killpg(os.getpgid(self._proc.pid), signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                self._proc.wait(timeout=5)
            except Exception:
                try:
                    os.killpg(os.getpgid(self._proc.pid), signal.SIGKILL)
                except ProcessLookupError:
                    pass
                self.log_sig.emit("[HP60C] 警告: 驱动被强杀, 若下次异常请拔插相机")
        self._proc = None

    def _probe_bus_from_log(self):
        """从驱动日志解析 HP60C 的 USB 位置 (驱动打印 bnum:/port_numbers:)"""
        try:
            with open(DRIVER_LOG, "r", errors="ignore") as f:
                text = f.read()
        except Exception:
            return
        m_bus = re.search(r"bnum:\s*(\d+)", text)
        m_port = re.search(r"port_numbers:\s*([\d.]+)", text)
        if not (m_bus and m_port):
            return
        bus, port = int(m_bus.group(1)), m_port.group(1)
        self._bus_reported = True
        from usb_topology import find_by_bus_port
        dev = find_by_bus_port(bus, port)
        if dev is not None:
            self.bus_found_sig.emit(dev.busnum, f"{dev.vid}:{dev.pid} {dev.product}")
            self.log_sig.emit(f"[HP60C] USB 定位: 总线{dev.busnum} 端口{port} "
                              f"[{dev.vid}:{dev.pid}] {dev.product} ({dev.speed_name})")
        else:
            self.bus_found_sig.emit(bus, f"端口{port}(sysfs未匹配)")
            self.log_sig.emit(f"[HP60C] 驱动报告 总线{bus} 端口{port}, "
                              "sysfs 未匹配到设备 (不影响测试, 带宽先挂到该总线)")

    # ---- 主循环 ----
    def run(self):
        if not HAS_RCLPY:
            self.error_sig.emit("缺少 ROS2 相机依赖，请用 start_hp60c_grasp.sh 启动。")
            return

        # 注意: Node 默认用 default context — 必须用 rclpy.init() 默认上下文,
        # 自建 Context 又不传给 Node 会报 "rclpy.init() has not been called"
        node = None
        try:
            if not rclpy.ok():
                rclpy.init()
            node = getattr(self, "node_class", _SubNode)()
            self._node = node          # 供 latest_bgr/intrinsics 跨线程访问
            self._run_stream(node)
        except Exception as e:
            self.error_sig.emit(f"HP60C 相机线程错误：{e}。驱动日志：{DRIVER_LOG}")
        finally:
            self._node = None
            try:
                if node is not None:
                    node.destroy_node()
                if rclpy.ok():
                    rclpy.shutdown()
            finally:
                self._stop_driver_proc()

    def _start_or_reuse_driver(self, node, cfg):
        if node.count_publishers(RGB_TOPIC):
            self._reused = True
        elif driver_alive():
            # 已有进程的 ROS 发现可能需要一点时间。不要因为进程名称相同就假定话题可用。
            deadline = time.monotonic() + 1.0
            while time.monotonic() < deadline and not node.count_publishers(RGB_TOPIC):
                rclpy.spin_once(node, timeout_sec=0.1)
            if not node.count_publishers(RGB_TOPIC):
                raise RuntimeError(f"发现 ascamera 进程，但当前 ROS 环境没有发布 {RGB_TOPIC}。"
                                   "检查驱动的话题和 ROS_DOMAIN_ID，或关闭旧相机程序后重开")
            self._reused = True
        else:
            self._reused = False
            self._launch_driver(cfg)
        if self._reused:
            self.log_sig.emit(f"[HP60C] 复用已有 RGB 发布者：{RGB_TOPIC}")

    def _run_stream(self, node):
        last_report = time.time()
        streaming = False
        stream_t0 = 0.0
        last_frame_at = 0.0
        last_preview_at = 0.0

        while self._running:
            # 处理命令
            with self._lock:
                cmd = self._cmd
                self._cmd = None
            if cmd:
                kind, cfg = cmd
                if kind == "stop_driver":
                    streaming = False
                    if self._reused:
                        self.log_sig.emit("[HP60C] 复用的驱动保留运行, 不停止")
                        self._reused = False
                    self._stop_driver_proc()
                elif kind == "start":
                    # 停旧驱动 (仅停自己启动的)
                    self._stop_driver_proc()
                    try:
                        self._start_or_reuse_driver(node, cfg)
                    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
                        streaming = False
                        self.error_sig.emit(str(exc))
                        continue
                    self._last_cfg = cfg
                    streaming = True
                    stream_t0 = time.time()
                    last_frame_at = last_preview_at = time.monotonic()

            rclpy.spin_once(node, timeout_sec=0.2)

            if streaming:
                now_mono = time.monotonic()
                frame, frame_at = node.latest_bgr()
                if frame_at > last_frame_at:
                    last_frame_at = frame_at
                if frame is not None and frame_at > last_preview_at:
                    if now_mono - last_preview_at >= 0.125:
                        last_preview_at = frame_at
                        self.frame_sig.emit(_to_qimage(frame))
                driver_exited = self._proc is not None and self._proc.poll() is not None
                if driver_exited or now_mono - last_frame_at > DRIVER_STARTUP_TIMEOUT:
                    streaming = False
                    reason = '驱动已退出' if driver_exited else '未收到可解码的 RGB 画面'
                    self.error_sig.emit(f'HP60C {reason}。话题：{RGB_TOPIC}。驱动日志：{DRIVER_LOG}')
                    self._stop_driver_proc()

            # 每秒统计
            now = time.time()
            if now - last_report >= 1.0 and streaming:
                # 每 2 秒尝试从驱动日志解析 HP60C 的 USB 位置 (只在自己启动驱动后)
                if (self._proc is not None and not self._bus_reported
                        and now - self._last_bus_probe > 2.0):
                    self._last_bus_probe = now
                    self._probe_bus_from_log()
                # 内参首次收到时打一条日志 (收不到 = 标定写不了 intrinsics.json)
                if not self._intr_logged:
                    intr = node.intrinsics()
                    if intr:
                        self._intr_logged = True
                        self.log_sig.emit(
                            "[HP60C] 内参已收到 (camera_info: fx=%.1f, %dx%d)"
                            % (intr["fx"], intr["width"], intr["height"]))
                dt = now - last_report
                rgb, dep = node.rgb, node.depth
                rgb_fps, dep_fps = _SubNode.fps(rgb), _SubNode.fps(dep)
                rgb_mb = rgb["bytes"] / dt / 1e6
                dep_mb = dep["bytes"] / dt / 1e6
                rgb["bytes"] = 0
                dep["bytes"] = 0
                req = self._last_cfg or {}
                # 实际出流分辨率 vs 请求 (驱动对不支持的档位会静默回落, 必须点破)
                wh_key = (rgb["wh"], dep["wh"])
                if (rgb["wh"] or dep["wh"]) and wh_key != self._last_wh_logged:
                    self._last_wh_logged = wh_key
                    rwh = f"{rgb['wh'][0]}x{rgb['wh'][1]}" if rgb["wh"] else "无"
                    dwh = f"{dep['wh'][0]}x{dep['wh'][1]}" if dep["wh"] else "无"
                    req_txt = (f"{req.get('rw','?')}x{req.get('rh','?')}"
                               if req else "?")
                    fallback = ("  <-- 回落!档位不支持" if req and rgb["wh"]
                                and rgb["wh"] != (req.get("rw"), req.get("rh"))
                                else "")
                    self.log_sig.emit(
                        f"[HP60C] 实际出流: RGB {rwh}, Depth {dwh} "
                        f"(请求 rgb {req_txt} @{req.get('fps','?')}fps){fallback}")
                stats = {
                    "state": "running" if (rgb_fps > 0 or dep_fps > 0) else "wait",
                    "wait_sec": now - stream_t0,
                    "streams": [],
                }
                if rgb["wh"] or rgb_fps > 0:
                    w, h = rgb["wh"] or (req.get("rw", 0), req.get("rh", 0))
                    stats["streams"].append({
                        "label": f"RGB {w}x{h}",
                        "fps_meas": rgb_fps, "fps_req": float(req.get("fps", 0)),
                        "mbps_meas": rgb_mb * 8,
                        "mbps_theory": w * h * 3 * float(req.get("fps", 0)) * 8 / 1e6
                        if req else None,
                        "note": "ROS数据率(线缆可能为压缩流)"})
                if dep["wh"] or dep_fps > 0:
                    w, h = dep["wh"] or (req.get("dw", 0), req.get("dh", 0))
                    stats["streams"].append({
                        "label": f"Depth {w}x{h}",
                        "fps_meas": dep_fps, "fps_req": float(req.get("fps", 0)),
                        "mbps_meas": dep_mb * 8,
                        "mbps_theory": w * h * 2 * float(req.get("fps", 0)) * 8 / 1e6
                        if req else None,
                        "note": "ROS数据率"})
                if not stats["streams"]:
                    stats["state"] = "wait"
                    if now - stream_t0 > DRIVER_STARTUP_TIMEOUT:
                        stats["note"] = (f"超时无帧, 查驱动日志: {DRIVER_LOG} "
                                         f"(可能分辨率不支持→set rgb param fail)")
                self.stats_sig.emit(stats)
                last_report = now
