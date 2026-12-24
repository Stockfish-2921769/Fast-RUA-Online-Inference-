#!/usr/bin/env python3
"""335 算出腕部拍摄位 → 转腕部；腕部分割取顶端（去掉桌面深度）→ 悬停 → 下降。"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PyQt5.QtCore import Qt, QLibraryInfo, QTimer
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton, QDoubleSpinBox,
    QSlider, QVBoxLayout, QHBoxLayout, QGroupBox, QTextEdit, QGridLayout,
    QMessageBox, QDialog,
)

HERE = Path(__file__).resolve().parent
VISION = HERE.parent / 'elfin_vision'
if str(VISION) not in sys.path:
    sys.path.append(str(VISION))

from hp60c_capture import GrabCamera
from hp60c_ros import HAS_RCLPY, PRESETS
from tip_device import DeviceWorker
from tip_plan import make_touch_plan, object_window, tip_error_mm
import rod_tip as rod_tip_mod

try:
    from vision_components import SAMWorker
except Exception:
    SAMWorker = None
from wrist_geometry import flange_pose_in_base
if 'cv2' in os.environ.get('QT_QPA_PLATFORM_PLUGIN_PATH', ''):
    os.environ['QT_QPA_PLATFORM_PLUGIN_PATH'] = QLibraryInfo.location(QLibraryInfo.PluginsPath)

DARK = """
    QMainWindow { background-color: #1e1e1e; }
    QGroupBox { border: 1px solid #444; border-radius: 6px; margin-top: 12px;
        padding-top: 8px; color: #ddd; font-weight: bold; }
    QLabel { color: #ccc; }
    QPushButton { background-color: #3a3a3a; color: #ddd; border: 1px solid #555;
        border-radius: 4px; padding: 6px 12px; min-height: 24px; }
    QPushButton:disabled { color: #666; }
    QDoubleSpinBox { background-color: #2a2a2a; color: #ddd; border: 1px solid #555; padding: 4px 8px; }
    QSlider#ovBar { background-color: #2a2a2a; }
    QSlider#ovBar[stageOn="true"] { background-color: #2d6a2d; }
    QTextEdit { background-color: #0d0d0d; color: #aaa; border: 1px solid #444; }
"""


def numpy_to_qimage(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    return QImage(rgb.data, w, h, w * 3, QImage.Format_RGB888).copy()


def colorize_depth(xyz, mask=None, mark=None, bgr=None):
    """腕部点云 Z（相机光轴，米）转伪彩：近蓝远红，无效为黑。"""
    del bgr
    z = np.asarray(xyz)[..., 2].astype(np.float32)
    valid = np.isfinite(z) & (z > 0.05) & (z < 2.0)
    vis = np.zeros(z.shape + (3,), np.uint8)
    lo = hi = 0.0
    if valid.any():
        lo, hi = np.percentile(z[valid], [5, 95])
        hi = max(float(hi), float(lo) + 0.01)
        n = np.clip((z - lo) / (hi - lo), 0, 1)
        vis = cv2.applyColorMap((n * 255).astype(np.uint8), cv2.COLORMAP_JET)
        vis[~valid] = 0
    if mask is not None:
        m = np.asarray(mask, bool)
        if m.shape[:2] == vis.shape[:2]:
            vis[m] = (vis[m].astype(np.float32) * 0.55
                      + np.array([0, 180, 0], np.float32)).clip(0, 255).astype(np.uint8)
    if mark is not None:
        cv2.drawMarker(vis, tuple(int(v) for v in mark), (0, 255, 255), cv2.MARKER_CROSS, 28, 2)
    return vis, lo, hi, int(valid.sum())


class ImageView(QLabel):
    def __init__(self, clicked, parent=None):
        super().__init__(parent)
        self._clicked = clicked
        self._bgr = None
        self._mark = None
        self._mask = None
        self._zoom = 1.0
        self._focus = None
        self._crop = (0, 0, 1, 1)
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(720, 540)
        self.setStyleSheet('background:#111; color:#888;')
        self.setText('等待 HP60C…')
        self.setFocusPolicy(Qt.WheelFocus)

    def zoom(self):
        return self._zoom

    def set_zoom(self, zoom, focus=None):
        self._zoom = max(1.0, min(8.0, float(zoom)))
        if focus is not None:
            self._focus = (int(focus[0]), int(focus[1]))
        if self._bgr is not None:
            self._redraw()

    def set_focus(self, u, v):
        self._focus = (int(u), int(v))
        if self._bgr is not None:
            self._redraw()

    def reset_view(self):
        self._zoom = 1.0
        self._focus = None
        if self._bgr is not None:
            self._redraw()

    def set_bgr(self, bgr, mark=None, mask=None):
        self._bgr = bgr
        self._mark = mark
        self._mask = mask
        self._redraw()

    def _redraw(self):
        bgr = self._bgr
        if bgr is None:
            return
        vis = bgr.copy()
        if self._mask is not None:
            overlay = vis.copy()
            overlay[np.asarray(self._mask, bool)] = (
                overlay[np.asarray(self._mask, bool)] * 0.55 + np.array([0, 90, 0])).clip(0, 255)
            vis = overlay.astype(np.uint8)
        if self._mark is not None:
            cv2.drawMarker(vis, tuple(int(v) for v in self._mark), (0, 0, 255), cv2.MARKER_CROSS, 28, 2)
        h, w = vis.shape[:2]
        z = self._zoom
        if z <= 1.01:
            x0, y0, x1, y1 = 0, 0, w, h
        else:
            cw = max(16, int(round(w / z)))
            ch = max(16, int(round(h / z)))
            fu, fv = self._focus if self._focus is not None else (w // 2, h // 2)
            x0 = int(fu - cw // 2)
            y0 = int(fv - ch // 2)
            x0 = max(0, min(x0, w - cw))
            y0 = max(0, min(y0, h - ch))
            x1, y1 = x0 + cw, y0 + ch
        self._crop = (x0, y0, x1, y1)
        q = numpy_to_qimage(vis[y0:y1, x0:x1])
        self.setPixmap(QPixmap.fromImage(q).scaled(
            self.size(), Qt.KeepAspectRatio, Qt.FastTransformation))

    def _map_click(self, event):
        if self._bgr is None or self.pixmap() is None:
            return None
        pm = self.pixmap()
        x = event.pos().x() - (self.width() - pm.width()) // 2
        y = event.pos().y() - (self.height() - pm.height()) // 2
        if not (0 <= x < pm.width() and 0 <= y < pm.height()):
            return None
        x0, y0, x1, y1 = self._crop
        u = int(round(x0 + x * (x1 - x0) / pm.width()))
        v = int(round(y0 + y * (y1 - y0) / pm.height()))
        h, w = self._bgr.shape[:2]
        return max(0, min(w - 1, u)), max(0, min(h - 1, v))

    def mousePressEvent(self, event):
        if event.button() != Qt.LeftButton:
            return
        uv = self._map_click(event)
        if uv is None:
            return
        self._clicked(uv[0], uv[1])

    def wheelEvent(self, event):
        if self._bgr is None:
            return
        uv = self._map_click(event)
        step = 1.25 if event.angleDelta().y() > 0 else 0.8
        self.set_zoom(self._zoom * step, focus=uv or self._focus)


class MainWindow(QMainWindow):
    def __init__(self, config=None, calib=None):
        super().__init__()
        self.setWindowTitle('尖点触碰')
        self.resize(1280, 820)
        self.config = Path(config or HERE / 'config_elfin.json').resolve()
        self.calib_path = Path(calib or HERE / 'eye_in_hand.json').resolve()
        self.cfg = json.loads(self.config.read_text(encoding='utf8'))
        self.calib = json.loads(self.calib_path.read_text(encoding='utf8'))
        self.busy = False
        self.stream = False
        self.connected = False
        self.snapshot = None
        self.plan = None
        self.hover_ok = False
        self.stage1_ok = False
        self.stage1_tip = None
        self.pending = None
        self.pixel = None
        self.mask = None
        self.sam = None
        self.fixed = None
        self._pending_335 = None
        self.camera = GrabCamera(self)
        self.camera.frame_sig.connect(self._frame)
        self.camera.log_sig.connect(self._log)
        self.camera.error_sig.connect(self._cam_fail)
        self.device = DeviceWorker(self.camera, self.config, self)
        self.device.completed.connect(self._done)
        self.device.failed.connect(self._fail)
        self.device.log.connect(self._log)
        self.device.start()
        self._build()
        self._log('335 测高度。第一段只转到能看见；腕部只改 XY，Z 用 335。')
        QTimer.singleShot(400, self._toggle_fixed)

    def _build(self):
        root = QWidget()
        self.setCentralWidget(root)
        row = QHBoxLayout(root)
        self.view = ImageView(self._click)
        row.addWidget(self.view, 3)
        side = QWidget()
        side.setFixedWidth(380)
        g = QVBoxLayout(side)
        box = QGroupBox('设备')
        grid = QGridLayout(box)
        self.arm_btn = QPushButton('连接机械臂')
        self.arm_btn.clicked.connect(self._connect)
        self.restart_btn = QPushButton('重新开始')
        self.restart_btn.clicked.connect(self._restart)
        self.freeze_btn = QPushButton('冻结画面')
        self.freeze_btn.clicked.connect(self._freeze)
        self.sam_btn = QPushButton('分割物体')
        self.sam_btn.clicked.connect(self._segment)
        self.zoom_in_btn = QPushButton('放大')
        self.zoom_in_btn.clicked.connect(lambda: self._zoom_by(1.5))
        self.zoom_out_btn = QPushButton('缩小')
        self.zoom_out_btn.clicked.connect(lambda: self._zoom_by(1 / 1.5))
        grid.addWidget(self.arm_btn, 0, 0)
        grid.addWidget(self.restart_btn, 0, 1)
        grid.addWidget(self.freeze_btn, 1, 0)
        grid.addWidget(self.sam_btn, 1, 1)
        grid.addWidget(self.zoom_in_btn, 2, 0)
        grid.addWidget(self.zoom_out_btn, 2, 1)
        g.addWidget(box)
        box = QGroupBox('触碰')
        grid = QGridLayout(box)
        grid.addWidget(QLabel('拍摄高度'), 0, 0)
        self.first_mm = QDoubleSpinBox()
        self.first_mm.setRange(150, 500)
        self.first_mm.setValue(self.cfg['robot'].get('wrist_look_m', self.cfg['robot'].get('first_hover_m', 0.30)) * 1000)
        self.first_mm.setSuffix(' mm')
        grid.addWidget(self.first_mm, 0, 1)
        grid.addWidget(QLabel('悬停'), 1, 0)
        self.hover_mm = QDoubleSpinBox()
        self.hover_mm.setRange(10, 80)
        self.hover_mm.setValue(self.cfg['robot']['tip_hover_m'] * 1000)
        self.hover_mm.setSuffix(' mm')
        grid.addWidget(self.hover_mm, 1, 1)
        grid.addWidget(QLabel('触碰余量'), 2, 0)
        self.clear_mm = QDoubleSpinBox()
        self.clear_mm.setRange(0, 10)
        self.clear_mm.setValue(self.cfg['robot'].get('touch_clearance_m', 0.002) * 1000)
        self.clear_mm.setSuffix(' mm')
        grid.addWidget(self.clear_mm, 2, 1)
        self.ov_first = self._add_override_bar(grid, 3, '第一段倍率')
        self.ov_second = self._add_override_bar(grid, 4, '第二段倍率')
        self.ov_third = self._add_override_bar(grid, 5, '第三段倍率')
        self.ov_default_btn = QPushButton('默认')
        self.ov_default_btn.setToolTip('三段倍率都恢复 15%')
        self.ov_default_btn.clicked.connect(self._reset_override)
        grid.addWidget(self.ov_default_btn, 6, 0, 1, 2)
        self.plan_btn = QPushButton('预演（不运动）')
        self.plan_btn.clicked.connect(self._preview)
        self.first_btn = QPushButton('第一段悬停')
        self.first_btn.clicked.connect(lambda: self._go('first'))
        self.hover_btn = QPushButton('腕部悬停')
        self.hover_btn.clicked.connect(lambda: self._go('second'))
        self.touch_btn = QPushButton('下降触碰')
        self.touch_btn.clicked.connect(lambda: self._go('touch'))
        self.depth_btn = QPushButton('查看深度图')
        self.depth_btn.clicked.connect(self._show_depth)
        self.err_btn = QPushButton('回读尖点误差')
        self.err_btn.clicked.connect(self._read_error)
        self.hint = QLabel('335 点物体测高。第一段到能看见；腕部只修 XY。三段倍率随时可调，当前段亮绿。')
        self.hint.setWordWrap(True)
        grid.addWidget(self.plan_btn, 7, 0, 1, 2)
        grid.addWidget(self.first_btn, 8, 0)
        grid.addWidget(self.hover_btn, 8, 1)
        grid.addWidget(self.touch_btn, 9, 0)
        grid.addWidget(self.depth_btn, 9, 1)
        grid.addWidget(self.err_btn, 10, 0, 1, 2)
        grid.addWidget(self.hint, 11, 0, 1, 2)
        g.addWidget(box)
        self.log = QTextEdit()
        self.log.setReadOnly(True)
        g.addWidget(self.log, 1)
        row.addWidget(side)
        self.setStyleSheet(DARK)
        self._controls()

    def _log(self, msg):
        self.log.append(time.strftime('[%H:%M:%S] ') + str(msg))

    def _add_override_bar(self, grid, row, title):
        grid.addWidget(QLabel(title), row, 0)
        wrap = QWidget()
        lay = QHBoxLayout(wrap)
        lay.setContentsMargins(0, 0, 0, 0)
        bar = QSlider(Qt.Horizontal)
        bar.setObjectName('ovBar')
        bar.setRange(15, 60)
        bar.setValue(15)
        bar.setTickPosition(QSlider.TicksBelow)
        bar.setTickInterval(5)
        lab = QLabel('15%')
        lab.setMinimumWidth(36)
        bar.valueChanged.connect(lambda v, label=lab: label.setText('%d%%' % v))
        lay.addWidget(bar, 1)
        lay.addWidget(lab)
        grid.addWidget(wrap, row, 1)
        return bar

    def _lit_override(self, bar, on):
        bar.setProperty('stageOn', 'true' if on else 'false')
        bar.style().unpolish(bar)
        bar.style().polish(bar)

    def _reset_override(self):
        for bar in (self.ov_first, self.ov_second, self.ov_third):
            bar.setValue(15)
        self._log('三段倍率已恢复 15%')

    def _stage_override(self, stage):
        if stage == 'first':
            return int(self.ov_first.value())
        if stage == 'touch':
            return int(self.ov_third.value())
        return int(self.ov_second.value())

    def _controls(self):
        ready = not self.busy
        first = self.plan is not None and self.plan.get('stage') == 'first'
        second = self.plan is not None and self.plan.get('stage') == 'second'
        self.arm_btn.setEnabled(ready and not self.connected)
        self.restart_btn.setEnabled(ready)
        self.freeze_btn.setEnabled(ready and self.connected and (self.stream or self.fixed is not None))
        self.sam_btn.setEnabled(ready and self.snapshot is not None and self.pixel is not None)
        self.plan_btn.setEnabled(ready and self.snapshot is not None and self.pixel is not None)
        self.first_btn.setEnabled(ready and self.connected and first)
        self.hover_btn.setEnabled(ready and self.connected and second)
        self.touch_btn.setEnabled(ready and self.connected and self.hover_ok)
        self.err_btn.setEnabled(ready and self.connected and self.plan is not None)
        self.depth_btn.setEnabled(ready and self.snapshot is not None and self.snapshot.get('xyz') is not None)
        frozen = ready and self.snapshot is not None
        self.zoom_in_btn.setEnabled(frozen)
        self.zoom_out_btn.setEnabled(frozen)
        self.ov_first.setEnabled(ready)
        self.ov_second.setEnabled(ready)
        self.ov_third.setEnabled(ready)
        self._lit_override(self.ov_first, first)
        self._lit_override(self.ov_second, second)
        self._lit_override(self.ov_third, self.hover_ok)
        self.ov_default_btn.setEnabled(ready)

    def _open_cam(self):
        if not HAS_RCLPY:
            QMessageBox.warning(self, '相机', '请用 bash start_tip_touch.sh 启动。')
            return
        if self.stream and self.camera.isRunning():
            self._log('相机已在开流')
            self._controls()
            return
        if not self.camera.isRunning():
            self.camera.start()
        self.stream = True
        self.camera.start_stream(PRESETS[0])
        self._log('正在打开相机')
        self._controls()

    def _cam_fail(self, msg):
        self.stream = False
        self._log('[相机] ' + msg)

    def _restart(self):
        if self.busy:
            return
        self.snapshot = None
        self.plan = None
        self.pixel = None
        self.mask = None
        self.hover_ok = False
        self.stage1_ok = False
        self.stage1_tip = None
        self.view.reset_view()
        if self.fixed is None:
            self._toggle_fixed()
        else:
            self.view.setText('335 实时…')
            self._log('已重新开始，切回外部 335，请再冻结选点。')
            self._controls()

    def _connect(self):
        if self.busy:
            return
        self.busy = True
        self._controls()
        self.device.submit('connect')

    def _zoom_by(self, factor):
        if self.snapshot is None:
            return
        focus = self.pixel or self.view._focus
        self.view.set_zoom(self.view.zoom() * factor, focus=focus)
        self._log('画面放大 %.1f×，滚轮也可缩放。' % self.view.zoom())

    def _zoom_reset(self):
        self.view.reset_view()
        self._log('画面已恢复 1:1。')

    def _stop_fixed(self):
        if self.fixed is None:
            return True
        worker = self.fixed
        worker.requestInterruption()
        worker.stop()
        if not worker.wait(3000):
            QMessageBox.warning(self, '335', '335 正在停止，请稍后重试。')
            return False
        self.fixed = None
        worker.deleteLater()
        return True

    def _toggle_fixed(self):
        if self.busy:
            return
        if self.fixed is not None:
            if not self._stop_fixed():
                return
            self._log('已关闭 335，画面切回腕部。')
            self._controls()
            return
        try:
            from importlib import import_module
            for extra in (VISION, HERE.parent / '12-17' / 'elfin_vision', HERE.parent.parent / 'elfin_vision'):
                extra = extra.resolve()
                if extra.is_dir() and str(extra) not in sys.path:
                    sys.path.append(str(extra))
            fixed = import_module('335_medicine_box_app_v7').OrbbecCameraThread(parent=self)
        except (ImportError, OSError) as exc:
            QMessageBox.warning(self, '335', '无法加载外部 335：%s\n请确认 elfin_vision/335_medicine_box_app_v7.py 在同级。' % exc)
            return
        self.fixed = fixed
        self.snapshot = None
        self.plan = None
        self.pixel = None
        self.mask = None
        self.hover_ok = False
        self.stage1_tip = None
        self.view.setText('正在打开 335…')
        fixed.frame_ready.connect(self._fixed_frame)
        fixed.camera_error.connect(self._fixed_fail)
        fixed.start()
        self._log('335 侧视已开。冻结后点物体分割，先做第一段悬停。')
        self._controls()

    def _fixed_frame(self, bgr):
        if self.sender() is not self.fixed or self.snapshot is not None or self.busy:
            return
        self.view.set_bgr(bgr)

    def _fixed_fail(self, message):
        if self.sender() is not self.fixed:
            return
        self._log('[335] ' + message)

    def _freeze(self):
        if self.busy or not self.connected:
            return
        self.plan = None
        self.hover_ok = False
        if self.fixed is not None:
            try:
                from box_measurement import deproject_depth
                frame, depth, rgb = self.fixed.latest_pair()
                xyz, intr = deproject_depth(depth, frame.shape[:2], rgb)
            except Exception as exc:
                QMessageBox.warning(self, '冻结', str(exc))
                return
            self._pending_335 = dict(
                source='335', bgr=frame, xyz=xyz, depth_mm=depth, rgb=rgb, intrinsics=intr)
            self.busy = True
            self.pending = 'pose'
            self._controls()
            self.device.submit('pose')
            return
        self.busy = True
        self.pending = 'snapshot'
        self._controls()
        self.device.submit('snapshot')

    def _frame(self, qimage):
        if self.fixed is not None or self.busy or self.snapshot is not None:
            return
        self.view.setPixmap(QPixmap.fromImage(qimage).scaled(
            self.view.size(), Qt.KeepAspectRatio, Qt.FastTransformation))

    def _click(self, u, v):
        if self.snapshot is None:
            self._log('先冻结再点标记')
            return
        self.pixel = [u, v]
        self.mask = None
        self.plan = None
        self.hover_ok = False
        self.view.set_focus(u, v)
        self.view.set_bgr(self.snapshot['bgr'], self.pixel)
        cam = self.snapshot.get('source') or 'HP60C'
        self._log('已点物体 %d, %d（%s）。请分割，取最高点。' % (u, v, cam))
        self._controls()

    def _segment(self):
        if self.snapshot is None or self.pixel is None:
            return
        if SAMWorker is None:
            QMessageBox.warning(self, '分割', '找不到 FastSAM。请用抓取页同一 Python 启动。')
            return
        if self.sam is not None and self.sam.isRunning():
            return
        if self.sam is None:
            self.sam = SAMWorker('FastSAM-s.pt', 'fastsam', 'cuda:0', self)
            self.sam.sam_done.connect(self._sam_done)
            self.sam.sam_error.connect(self._sam_error)
        self.busy = True
        self._controls()
        self._log('正在分割，取最高点当尖点…')
        self.sam.setup(self.snapshot['bgr'], self.pixel)
        self.sam.start()

    def _sam_done(self, result):
        self.busy = False
        self.mask = result['mask']
        self.plan = None
        self.hover_ok = False
        self.view.set_bgr(self.snapshot['bgr'], self.pixel, self.mask)
        src = '335 粗定位' if (self.snapshot or {}).get('source') == '335' else '腕部修 XY'
        self._log('分割完成（%s）。正在预演。' % src)
        self._controls()
        self._preview()

    def _sam_error(self, message):
        self.busy = False
        self.mask = None
        self._log('分割失败：' + str(message))
        QMessageBox.warning(self, '分割', str(message))
        self._controls()

    def _preview(self):
        if self.snapshot is None or self.pixel is None:
            return
        if self.mask is None:
            QMessageBox.information(self, '预演', '先点物体再分割。侧视要用分割后的最高点，不要只用点击像素。')
            return
        self.cfg = json.loads(self.config.read_text(encoding='utf8'))
        self.cfg['robot']['wrist_look_m'] = self.first_mm.value() / 1000.0
        self.cfg['robot']['first_hover_m'] = self.first_mm.value() / 1000.0
        self.cfg['robot']['tip_hover_m'] = self.hover_mm.value() / 1000.0
        self.cfg['robot']['touch_clearance_m'] = self.clear_mm.value() / 1000.0
        try:
            snap = dict(self.snapshot)
            if self.stage1_ok or self.stage1_tip is not None:
                if self.stage1_tip is None:
                    raise ValueError('第一段没有记下 335 高度。请重新开始，用 335 点顶端分割。')
                snap['prior_tip_m'] = list(self.stage1_tip)
            self.plan = make_touch_plan(
                snap, self.pixel, self.calib, self.cfg, mask=self.mask)
        except Exception as exc:
            self.plan = None
            QMessageBox.warning(self, '预演', str(exc))
            self._log('预演失败：' + str(exc))
            self._controls()
            return
        self.hover_ok = False
        p = self.plan
        t = np.array(p['target_base_m']) * 1000
        if p.get('stage') == 'first':
            self.stage1_tip = list(p['target_base_m'])
            next_step = '高度已记下 %.0f mm。点「第一段悬停」只转到能看见。' % t[2]
            text = (
                '335 测得 / mm  %.1f, %.1f, %.1f（%s）\n'
                '腕部拍摄高度 %.0f mm。法兰 Z %.1f。直线约 %.1f mm。%s'
                % (t[0], t[1], t[2], p.get('target_source', ''), p['hover_m'] * 1000,
                   p['hover_flange'][2], p['travel_mm'], next_step)
            )
        else:
            src = str(p.get('target_source', ''))
            if src != 'wrist_xy_335_z' and self.stage1_ok:
                self.plan = None
                QMessageBox.warning(self, '预演', '第二段没有用上 335 高度（来源 %s）。请重新开始。' % src)
                self._controls()
                return
            if src == 'wrist_xy_335_z':
                next_step = '高度锁 335（%.0f mm），腕部只改 XY。点「腕部悬停」。' % t[2]
            else:
                next_step = '点「腕部悬停」。'
            text = (
                '%s 顶端 / mm  %.1f, %.1f, %.1f\n'
                '尖点再抬 %.0f mm；触碰余量 %.0f mm\n'
                '法兰悬停 Z %.1f；触碰 Z %.1f。%s 直线约 %.1f mm。%s'
                % (p.get('source_camera', ''), t[0], t[1], t[2], p['hover_m'] * 1000,
                   p['touch_clearance_m'] * 1000, p['hover_flange'][2], p['touch_flange'][2],
                   p.get('target_source', ''), p['travel_mm'], next_step)
            )
        self.hint.setText(text)
        self._log(text.replace('\n', '；'))
        self._controls()

    def _go(self, stage):
        if self.busy:
            return
        if self.plan is None or (stage == 'first' and self.plan.get('stage') != 'first'):
            QMessageBox.information(
                self, '第一段悬停',
                '请先连接机械臂，在 335 画面冻结、点目标并分割。')
            return
        pose = self.plan['touch_flange' if stage == 'touch' else 'hover_flange']
        titles = {
            'first': '第一段悬停',
            'second': '腕部悬停',
            'touch': '下降触碰',
        }
        extras = {
            'first': '记下 335 高度。手臂只转到腕部能看见物体，夹爪不对准尖点。',
            'second': '腕部只改 XY，高度仍用 335。仍不触碰。',
            'touch': '将沿竖直下降，尖点约到目标上方 %.0f mm。手按急停。'
            % (self.plan['touch_clearance_m'] * 1000),
        }
        if QMessageBox.question(self, titles[stage], extras[stage] + '\n是否运动？',
                                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return
        if stage == 'first':
            self.stage1_tip = list(self.plan['target_base_m'])
            if self._stop_fixed() is False:
                return
            if not self.stream:
                self._open_cam()
        speed = self._stage_speed(stage)
        override = self._stage_override(stage)
        self.cfg['motion']['override_percent'] = override
        self.busy = True
        self.pending = stage
        self._controls()
        self._log('%s 指令 %.0f mm/s，倍率 %d%%' % (titles[stage], speed, override))
        payload = {'pose': pose, 'speed': speed, 'override': override}
        if stage == 'first':
            self.device.submit('approach', payload)
        else:
            self.device.submit('move', payload)

    def _stage_speed(self, stage):
        app = self.cfg['app']
        motion = self.cfg['motion']
        cap = float(motion.get('max_speed_line', 200))
        first = float(app.get('speed_first', 80))
        second = float(app.get('speed_second', 50))
        down = float(app.get('speed_touch', 30))
        if stage == 'first':
            base = first
        elif stage == 'touch':
            base = down
        else:
            base = second
        return min(base, cap)

    def _show_depth(self):
        snap = self.snapshot or {}
        xyz = snap.get('xyz')
        if xyz is None:
            QMessageBox.information(self, '深度图', '请先冻结画面。')
            return
        dbg = (self.plan or {}).get('rod_debug') or rod_tip_mod.LAST_DEBUG
        dlg = QDialog(self)
        lay = QVBoxLayout(dlg)
        lab = QLabel()
        lab.setAlignment(Qt.AlignCenter)
        if dbg and self.mask is not None and 'roi' in dbg:
            vis = rod_tip_mod.debug_mosaic(snap['bgr'], xyz, self.mask, dbg)
            dlg.setWindowTitle('杆尖调试  RGB/深度/无效/分割/ROI/有效点')
            info = QLabel(
                '尖端像素 (%.0f, %.0f)。ROI有效点 %d，占比 %.0f%%。轴线残差 %.2f mm，射线距轴线 %.2f mm，置信度 %.2f。'
                '相机系尖点 %s mm。'
                % (dbg.get('tip_pixel_u', 0), dbg.get('tip_pixel_v', 0),
                   dbg.get('valid_in_roi', 0), 100 * dbg.get('valid_fraction', 0),
                   dbg.get('fit_rms_mm', 0), dbg.get('ray_axis_gap_mm', 0),
                   dbg.get('confidence', 0),
                   ', '.join('%.1f' % (1000 * v) for v in dbg.get('tip_cam_m', [0, 0, 0]))))
            self._log(info.text())
        else:
            vis, lo, hi, n = colorize_depth(xyz, self.mask, self.pixel)
            x0, y0, x1, y1 = object_window(xyz.shape, self.mask, self.pixel)
            vis = vis[y0:y1, x0:x1]
            vis = cv2.resize(vis, (vis.shape[1] * 4, vis.shape[0] * 4), interpolation=cv2.INTER_NEAREST)
            dlg.setWindowTitle('局部深度图  近蓝远红  黑=无深度')
            info = QLabel('有效点 %d；显示范围 %.0f～%.0f mm。绿=分割。' % (n, lo * 1000, hi * 1000))
            self._log('深度图有效点 %d' % n)
        q = numpy_to_qimage(vis)
        lab.setPixmap(QPixmap.fromImage(q).scaled(980, 640, Qt.KeepAspectRatio, Qt.FastTransformation))
        lay.addWidget(lab)
        info.setWordWrap(True)
        lay.addWidget(info)
        close = QPushButton('关闭')
        close.clicked.connect(dlg.accept)
        lay.addWidget(close)
        dlg.resize(1000, 720)
        dlg.exec_()

    def _read_error(self):
        if self.plan is None or self.device.robot is None:
            return
        actual = self.device.robot.read_pose()
        err = tip_error_mm(actual, self.plan['touch_tip_m'], self.plan['tool_tcp_mm_deg'])
        text = ('当前尖点相对计划触碰点：XY %.2f mm，Z %.2f mm，空间 %.2f mm'
                % (err['xy_mm'], err['z_mm'], err['norm_mm']))
        self._log(text)
        self.hint.setText(text)
        QMessageBox.information(self, '误差', text)

    def _done(self, name, result):
        self.busy = False
        if name == 'connect':
            self.connected = True
            self._log('已连接 tcp=%s ucs=%s' % (result.get('tcp_name'), result.get('ucs_name')))
            if result.get('tcp_name') != 'TCP':
                QMessageBox.warning(self, 'TCP', '请切回法兰 TCP 全 0。不要用示教器上的 TCP_4 跑本页。')
        elif name == 'pose':
            snap = dict(self._pending_335 or {})
            self._pending_335 = None
            if 'bgr' not in snap or 'xyz' not in snap:
                QMessageBox.warning(self, '冻结', '335 画面已丢失，请再冻一次。')
            else:
                snap['act_pos'] = result
                snap['source'] = '335'
                self.snapshot = snap
                self.pixel = None
                self.mask = None
                self.plan = None
                self.hover_ok = False
                self.view.reset_view()
                self.view.set_bgr(snap['bgr'])
                pose = flange_pose_in_base(result)
                self._log('335 已冻结 法兰 xyz=%.1f,%.1f,%.1f。点「放大」或滚轮后选点。' % tuple(pose[:3]))
        elif name in ('snapshot', 'approach'):
            result.setdefault('source', 'HP60C')
            self.snapshot = result
            tcp = (result.get('act_pos') or {}).get('tcp_pose') or [0] * 6
            if max(abs(float(v)) for v in tcp[:3]) > 0.5:
                QMessageBox.warning(self, '工具', '回读 tcp_pose 不是约 0。请切法兰全 0。')
            self.pixel = None
            self.mask = None
            self.plan = None
            self.hover_ok = False
            self.view.reset_view()
            self.view.set_bgr(result['bgr'])
            pose = flange_pose_in_base(result['act_pos'])
            if name == 'approach':
                self.stage1_ok = True
                ztxt = ''
                if self.stage1_tip is not None:
                    result['prior_tip_m'] = list(self.stage1_tip)
                    ztxt = ' 已锁 335 高度 %.0f mm，腕部只点尖端修 XY，不要用腕部深度。' % (
                        self.stage1_tip[2] * 1000)
                self._log('第一段悬停到位，已切腕部 法兰 xyz=%.1f,%.1f,%.1f。%s'
                          % (pose[0], pose[1], pose[2], ztxt or '请点目标分割。'))
            else:
                if self.stage1_tip is not None:
                    result['prior_tip_m'] = list(self.stage1_tip)
                self._log('腕部已冻结 法兰 xyz=%.1f,%.1f,%.1f' % tuple(pose[:3]))
        elif name == 'move':
            if self.pending == 'second':
                self.hover_ok = True
                self._log('已到第二段悬停。看尖点是否在目标正上方，再下降。')
            elif self.pending == 'touch':
                self._log('已到触碰高度。用尺子量，或点「回读尖点误差」。')
                self._read_error()
            self.pending = None
        self._controls()

    def _fail(self, name, message):
        self.busy = False
        self.pending = None
        self._pending_335 = None
        if name not in ('second', 'touch'):
            self.hover_ok = False
        self._log('[%s 失败] %s' % (name, message))
        QMessageBox.warning(self, name, message)
        self._controls()

    def closeEvent(self, event):
        self._stop_fixed()
        self.device.shutdown()
        self.camera.shutdown()
        for worker in (self.sam, self.device, self.camera):
            if worker is not None and worker.isRunning() and not worker.wait(4000):
                event.ignore()
                return
        event.accept()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config')
    parser.add_argument('--calib')
    args = parser.parse_args()
    app = QApplication([])
    win = MainWindow(args.config, args.calib)
    win.show()
    return app.exec_()


if __name__ == '__main__':
    sys.exit(main())
