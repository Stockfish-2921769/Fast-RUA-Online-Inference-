#!/usr/bin/env python3
"""HP60C 眼在手重标定：法兰 TCP 全 0 下重新拍照求解 T_tcp_cam。"""
import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import cv2
from PyQt5.QtCore import Qt, QLibraryInfo, QTimer
from PyQt5.QtGui import QPixmap
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton, QDoubleSpinBox,
    QVBoxLayout, QHBoxLayout, QGroupBox, QLineEdit, QTextEdit, QGridLayout,
    QMessageBox,
)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'tools'))
from calibrate_handeye import detect_corners
from hp60c_handeye_solve import (
    DEFAULT_DATA, load_and_solve, set_historical_tcp, write_eye_in_hand,
)
from hp60c_capture import GrabCamera
from hp60c_ros import HAS_RCLPY, PRESETS
from vision_components import numpy_to_qimage
from wrist_grasp import DeviceWorker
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
    QLineEdit, QSpinBox, QDoubleSpinBox { background-color: #2a2a2a; color: #ddd;
        border: 1px solid #555; padding: 4px 8px; }
    QTextEdit { background-color: #0d0d0d; color: #aaa; border: 1px solid #444; }
"""


def overlay_corners(bgr, board, corners, ok):
    vis = bgr.copy()
    if not ok or corners is None:
        cv2.putText(vis, 'NO CORNERS', (40, 80), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 0, 255), 4)
        return vis
    cv2.drawChessboardCorners(vis, board, corners, True)
    for i, pt in enumerate(corners.reshape(-1, 2)):
        x, y = int(round(float(pt[0]))), int(round(float(pt[1])))
        cv2.circle(vis, (x, y), 10, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.circle(vis, (x, y), 3, (0, 0, 255), -1, cv2.LINE_AA)
        if i == 0:
            cv2.circle(vis, (x, y), 16, (0, 255, 255), 3, cv2.LINE_AA)
    cv2.putText(vis, 'corners %d' % len(corners), (40, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 255, 0), 4)
    return vis


def parse_board(text):
    parts = str(text).lower().replace('*', 'x').split('x')
    if len(parts) != 2:
        raise ValueError('板型须为 横x竖，例如 9x6')
    nx, ny = int(parts[0]), int(parts[1])
    if nx < 3 or ny < 3:
        raise ValueError('内角点数太小')
    return nx, ny


class MainWindow(QMainWindow):
    def __init__(self, config=None):
        super().__init__()
        self.setWindowTitle('HP60C 眼在手标定（法兰 TCP）')
        self.resize(1280, 820)
        self.config = Path(config or HERE / 'config_elfin.json').resolve()
        self.data_dir = Path(DEFAULT_DATA)
        self.busy = False
        self.stream = False
        self.connected = False
        self.pending = None
        self.hold_preview = False
        self.last_bgr = None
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
        self._log('示教器必须切到法兰 TCP（名字 TCP，XYZ 全 0）。棋盘格固定桌面。不要和抓取页同时开。')
        QTimer.singleShot(800, self._open_cam)

    def _build(self):
        root = QWidget()
        self.setCentralWidget(root)
        row = QHBoxLayout(root)
        self.view = QLabel('等待 HP60C…')
        self.view.setAlignment(Qt.AlignCenter)
        self.view.setMinimumSize(720, 540)
        self.view.setStyleSheet('background:#111; color:#888;')
        row.addWidget(self.view, 3)
        side = QWidget()
        side.setFixedWidth(380)
        g = QVBoxLayout(side)
        box = QGroupBox('棋盘格')
        grid = QGridLayout(box)
        grid.addWidget(QLabel('内角点 横x竖'), 0, 0)
        self.board = QLineEdit('9x6')
        grid.addWidget(self.board, 0, 1)
        grid.addWidget(QLabel('方格边长'), 1, 0)
        self.size = QDoubleSpinBox()
        self.size.setRange(5, 80)
        self.size.setValue(25)
        self.size.setSuffix(' mm')
        grid.addWidget(self.size, 1, 1)
        g.addWidget(box)
        box = QGroupBox('设备')
        grid = QGridLayout(box)
        self.cam_btn = QPushButton('打开相机')
        self.cam_btn.clicked.connect(self._open_cam)
        self.arm_btn = QPushButton('连接机械臂')
        self.arm_btn.clicked.connect(self._connect)
        grid.addWidget(self.cam_btn, 0, 0)
        grid.addWidget(self.arm_btn, 0, 1)
        g.addWidget(box)
        box = QGroupBox('采集')
        grid = QGridLayout(box)
        self.cap_btn = QPushButton('停稳后采集并标注角点')
        self.cap_btn.clicked.connect(self._capture)
        self.live_btn = QPushButton('继续实时预览')
        self.live_btn.clicked.connect(self._resume_live)
        self.clear_btn = QPushButton('清空样本')
        self.clear_btn.clicked.connect(self._clear)
        self.count = QLabel('样本: 0')
        grid.addWidget(self.cap_btn, 0, 0, 1, 2)
        grid.addWidget(self.live_btn, 1, 0)
        grid.addWidget(self.clear_btn, 1, 1)
        grid.addWidget(self.count, 2, 0, 1, 2)
        g.addWidget(box)
        box = QGroupBox('求解')
        grid = QGridLayout(box)
        self.solve_btn = QPushButton('求解（不写入）')
        self.solve_btn.clicked.connect(lambda: self._solve(False))
        self.apply_btn = QPushButton('写入 eye_in_hand.json')
        self.apply_btn.clicked.connect(lambda: self._solve(True))
        self.result = QLabel('尚未求解')
        self.result.setWordWrap(True)
        grid.addWidget(self.solve_btn, 0, 0)
        grid.addWidget(self.apply_btn, 0, 1)
        grid.addWidget(self.result, 1, 0, 1, 2)
        g.addWidget(box)
        self.log = QTextEdit()
        self.log.setReadOnly(True)
        g.addWidget(self.log, 1)
        row.addWidget(side)
        self.setStyleSheet(DARK)
        self._refresh_count()

    def _log(self, msg):
        self.log.append(time.strftime('[%H:%M:%S] ') + str(msg))

    def _open_cam(self):
        if not HAS_RCLPY:
            QMessageBox.warning(self, '相机', '请用 bash start_hp60c_handeye.sh 启动（需要 ROS2）。')
            return
        self.hold_preview = False
        if self.stream and self.camera.isRunning():
            self._log('相机已在开流，已切回实时预览')
            return
        if not self.camera.isRunning():
            self.camera.start()
        self.stream = True
        self.camera.start_stream(PRESETS[0])
        self.view.setText('正在等待 HP60C…')
        self._log('正在打开相机，请等几秒出画面。仍无画面再点一次「打开相机」。')

    def _cam_fail(self, msg):
        self.stream = False
        self.hold_preview = False
        self._log('[相机] ' + msg)
        self._log('请关掉抓取页和旧标定页后，再点「打开相机」。')

    def _connect(self):
        if self.busy:
            return
        self.busy = True
        self.device.submit('connect')

    def _capture(self):
        if self.busy or not self.connected:
            QMessageBox.information(self, '采集', '先连接机械臂，示教器停稳后再采。')
            return
        try:
            parse_board(self.board.text())
        except ValueError as exc:
            QMessageBox.warning(self, '板型', str(exc))
            return
        self.busy = True
        self.hold_preview = True
        self.pending = 'capture'
        self.device.submit('snapshot')

    def _resume_live(self):
        self.hold_preview = False
        self._log('已恢复实时预览')

    def _done(self, name, result):
        if name == 'connect':
            self.busy = False
            self.connected = True
            self._log('机械臂已连接 tcp=%s ucs=%s' % (result.get('tcp_name'), result.get('ucs_name')))
            if result.get('tcp_name') != 'TCP':
                QMessageBox.warning(self, 'TCP', '配置不是法兰 TCP。请把示教器和 config 都切到 TCP 全 0。')
            return
        if name != 'snapshot' or self.pending != 'capture':
            self.busy = False
            return
        self.pending = None
        act = result.get('act_pos') or {}
        tcp = act.get('tcp_pose') or [0] * 6
        if max(abs(float(v)) for v in tcp[:3]) > 0.5:
            self.busy = False
            QMessageBox.warning(
                self, '当前工具不是法兰',
                '回读 tcp_pose 平移约 [%.1f, %.1f, %.1f] mm。请把示教器切到法兰 TCP 全 0 再采。'
                % tuple(tcp[:3]))
            return
        bgr = result['bgr']
        QApplication.setOverrideCursor(Qt.WaitCursor)
        self._log('已抓图，正在标注角点…')
        QApplication.processEvents()
        try:
            board = parse_board(self.board.text())
            ok, corners = detect_corners(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), board)
            vis = overlay_corners(bgr, board, corners, ok)
        finally:
            QApplication.restoreOverrideCursor()
        self.hold_preview = True
        self._show(vis)
        self.busy = False
        if not ok:
            self._log('未找到棋盘格，本帧未保存。检查板型/对焦/是否入画。左侧停在本帧。')
            return
        pose = flange_pose_in_base(act)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        poses_path = self.data_dir / 'poses.json'
        records = json.loads(poses_path.read_text(encoding='utf8')) if poses_path.exists() else []
        idx = len(records) + 1
        img_path = self.data_dir / ('frame_%02d.png' % idx)
        cv2.imwrite(str(img_path), bgr)
        records.append({'image': str(img_path), 'pose': [float(v) for v in pose], 'board': list(board)})
        poses_path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding='utf8')
        intr = result.get('intrinsics') or {}
        (self.data_dir / 'intrinsics.json').write_text(json.dumps({
            'fx': float(intr.get('fx', 0)), 'fy': float(intr.get('fy', 0)),
            'cx': float(intr.get('cx', 0)), 'cy': float(intr.get('cy', 0)),
            'distortion': list(intr.get('distortion') or [0, 0, 0, 0, 0]),
            'width': int(intr.get('width', bgr.shape[1])),
            'height': int(intr.get('height', bgr.shape[0])),
        }, indent=2), encoding='utf8')
        self._refresh_count()
        self._log('已保存第 %d 组，角点已画在左侧。点动前点「继续实时预览」。法兰 xyz=%.1f,%.1f,%.1f mm'
                  % (idx, pose[0], pose[1], pose[2]))

    def _fail(self, name, message):
        self.busy = False
        self.pending = None
        self._log('[%s 失败] %s' % (name, message))
        QMessageBox.warning(self, name, message)

    def _frame(self, qimage):
        if self.busy or self.hold_preview:
            return
        self.view.setPixmap(QPixmap.fromImage(qimage).scaled(
            self.view.size(), Qt.KeepAspectRatio, Qt.FastTransformation))

    def _show(self, bgr):
        q = numpy_to_qimage(bgr)
        self.view.setPixmap(QPixmap.fromImage(q).scaled(
            self.view.size(), Qt.KeepAspectRatio, Qt.FastTransformation))

    def _refresh_count(self):
        path = self.data_dir / 'poses.json'
        n = 0
        if path.exists():
            n = len(json.loads(path.read_text(encoding='utf8')))
        self.count.setText('样本: %d' % n)

    def _clear(self):
        if QMessageBox.question(self, '清空', '删除本目录已采样本？', QMessageBox.Yes | QMessageBox.No) != QMessageBox.Yes:
            return
        if self.data_dir.exists():
            shutil.rmtree(self.data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self._refresh_count()
        self._log('已清空 ' + str(self.data_dir))

    def _solve(self, apply):
        try:
            board = parse_board(self.board.text())
            results = load_and_solve(str(self.data_dir), board, float(self.size.value()), verbose=False)
        except Exception as exc:
            QMessageBox.warning(self, '求解', str(exc))
            self._log('求解失败：' + str(exc))
            return
        best = results[0]
        grade = '优秀' if best['scatter_mm'] < 3 else ('可用' if best['scatter_mm'] < 5 else '不合格')
        t = best['X'][:3, 3] * 1000
        text = ('约定 %s，%d 组\n板原点散布 %.2f mm（%s）\nT_tcp_cam 平移 [%.1f, %.1f, %.1f] mm'
                % (best['convention'], best['n'], best['scatter_mm'], grade, t[0], t[1], t[2]))
        self.result.setText(text)
        self._log(text.replace('\n', '；'))
        if not apply:
            return
        if best['scatter_mm'] >= 5:
            QMessageBox.warning(self, '未写入', '散布 ≥5 mm，请补采差开姿态后再求。')
            return
        out = HERE / 'eye_in_hand.json'
        bak = HERE / ('eye_in_hand_backup_%s.json' % time.strftime('%Y%m%d_%H%M%S'))
        if out.exists():
            shutil.copy2(out, bak)
            self._log('已备份 ' + str(bak))
        write_eye_in_hand(str(out), best, [0, 0, 0, 0, 0, 0])
        set_historical_tcp(str(HERE / 'hp60c_grasp_app.py'), [0, 0, 0, 0, 0, 0])
        self._log('已写入 eye_in_hand.json，HISTORICAL_TCP 已改为全 0。关掉本页，用 start_hp60c_grasp.sh 验证。')
        QMessageBox.information(self, '已写入', '外参已保存。抓取页须重启。HISTORICAL_TCP 现为法兰全 0。')

    def closeEvent(self, event):
        self.device.shutdown()
        self.camera.shutdown()
        for worker in (self.device, self.camera):
            if worker.isRunning() and not worker.wait(4000):
                event.ignore()
                QMessageBox.information(self, '退出', '相机或机械臂线程还在退出，请稍后再关。')
                return
        event.accept()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config')
    args = parser.parse_args()
    app = QApplication([])
    win = MainWindow(args.config)
    win.show()
    return app.exec_()


if __name__ == '__main__':
    sys.exit(main())
