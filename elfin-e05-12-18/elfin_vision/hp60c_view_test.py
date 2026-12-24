"""HP60C 拍摄位置测试。使用冻结帧计算参数，测量和比较均不下发运动。"""
import csv
import math
import time
from pathlib import Path

import numpy as np
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (QAbstractItemView, QCheckBox, QFileDialog, QHeaderView,
                             QHBoxLayout, QLabel, QMessageBox, QPushButton, QTableWidget,
                             QTableWidgetItem, QVBoxLayout, QWidget)

from wrist_geometry import (automatic_box_height, base_camera, box_from_mask_and_depth,
                            depth_coverage, flange_pose_in_base)


def measure_view(frame, mask, calibration, historical_tcp):
    camera = base_camera(calibration, frame['act_pos'], historical_tcp)
    xyz = frame['xyz']
    coverage = depth_coverage(xyz, mask)
    sample = {
        '时间': time.strftime('%H:%M:%S'),
        '有效深度%': round(coverage['valid_fraction'] * 100, 2),
        '有效点': coverage['valid_depth_pixels'], '分割像素': coverage['mask_pixels'],
        '倾角°': round(math.degrees(math.acos(np.clip(-camera[2, 2], -1, 1))), 1),
        'RGB时间戳': frame['rgb_stamp'], '深度时间戳': frame['depth_stamp'],
    }
    pose = flange_pose_in_base(frame['act_pos'])
    for key, value in zip(('X', 'Y', 'Z', 'RX', 'RY', 'RZ'), pose):
        sample['法兰' + key] = round(value, 3)
    for key, value in zip('XYZ', camera[:3, 3]):
        sample['光心' + key + 'mm'] = round(value * 1000, 2)
    view = frame.get('observation', {})
    for key, label in [('distance_mm', '设定距离mm'), ('tilt_deg', '设定倾角°'), ('azimuth_deg', '设定方位°')]:
        if key in view:
            sample[label] = view[key]
    if 'radius_factor' in view:
        sample['设定倍数'] = view['radius_factor']
        sample['首帧半对角mm'] = round(view['corner_mm'], 2)
        sample['计算距离mm'] = round(view['requested_mm'], 2)
    if view:
        sample['定位相机'] = view.get('source_camera', 'HP60C')
    try:
        box = box_from_mask_and_depth(xyz, mask, camera, frame['intrinsics'])
        center = np.r_[box['center_base_xy_m'], box['top_m']]
        offset = camera[:3, 3] - center
        sample['距离mm'] = round(np.linalg.norm(offset) * 1000, 1)
        # 长轴有两个等效方向。正上方拍摄时水平投影近零，方位无定义。
        radius = np.linalg.norm(offset[:2])
        if radius > .001:
            cosine = abs(offset[:2] @ box['long_axis_base_xy']) / radius
            sample['方位°'] = round(math.degrees(math.acos(min(1., cosine))), 1)
        sample['长mm'] = round(box['long_m'] * 1000, 1)
        sample['宽mm'] = round(box['short_m'] * 1000, 1)
        sample['实测倍数'] = round(2 * float(np.linalg.norm(offset)) / math.hypot(box['long_m'], box['short_m']), 3)
        height = automatic_box_height(xyz, mask, camera, box['center_base_xy_m'])
        sample['高mm'] = round(height['height_m'] * 1000, 1)
    except ValueError as exc:
        # 缺少桌面或盒面时，仍保留本次能够测得的各项。
        sample['备注'] = str(exc)
    return sample


class ViewTest(QWidget):
    columns = ('时间', '距离mm', '倾角°', '方位°', '长mm', '宽mm', '高mm', '有效深度%')

    def __init__(self, parent):
        super().__init__(parent)
        self.samples = []
        self.settings = None
        self.factor = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        bar = QHBoxLayout()
        bar.addWidget(QLabel('拍摄实测'))
        self.dots = QCheckBox('显示有效深度点')
        bar.addWidget(self.dots)
        bar.addStretch()
        self.apply = QPushButton('带入抓取页')
        self.export = QPushButton('导出 CSV')
        bar.addWidget(self.apply)
        bar.addWidget(self.export)
        layout.addLayout(bar)
        self.table = QTableWidget(0, len(self.columns))
        self.table.setHorizontalHeaderLabels(self.columns)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.verticalHeader().hide()
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setFixedHeight(136)
        self.table.setStyleSheet('QHeaderView::section{background:#383838;padding:4px;}'
                                 'QTableWidget{gridline-color:#444;selection-background-color:#245576;}')
        layout.addWidget(self.table)
        self.detail = QLabel('冻结后点盒子并执行分割，每次测量自动记一行。')
        self.detail.setWordWrap(True)
        layout.addWidget(self.detail)
        self.table.itemSelectionChanged.connect(self._selected)
        self.export.clicked.connect(self._export)
        self.export.setEnabled(False)
        self.apply.setEnabled(False)

    def append(self, sample):
        self.samples.append(sample)
        row = self.table.rowCount()
        self.table.insertRow(row)
        for column, key in enumerate(self.columns):
            item = QTableWidgetItem(str(sample.get(key, '—')))
            item.setTextAlignment(Qt.AlignCenter)
            self.table.setItem(row, column, item)
        self.table.selectRow(row)
        self.table.scrollToBottom()
        self.export.setEnabled(True)

    def _selected(self):
        rows = self.table.selectionModel().selectedRows()
        self.settings = None
        self.factor = None
        self.apply.setEnabled(False)
        if not rows:
            return
        sample = self.samples[rows[0].row()]
        pose = ', '.join(str(sample['法兰'+k]) for k in ('X','Y','Z','RX','RY','RZ'))
        info = f"法兰 TCP / Base（mm, °）  {pose}    有效点 {sample['有效点']} / {sample['分割像素']}"
        if '设定距离mm' in sample:
            self.factor = sample.get('设定倍数')
            self.settings = (sample['设定距离mm'], sample['设定倾角°'], sample['设定方位°'])
            info += '\n拍摄设定  %s mm  /  %s°  /  %s°' % self.settings
        elif '距离mm' in sample:
            self.factor = sample.get('实测倍数')
            self.settings = (sample['距离mm'], sample['倾角°'], sample.get('方位°', 0))
        if self.factor is not None:
            info += f'    半径 {self.factor:.3f} 倍'
        if '备注' in sample:
            info += '\n' + sample['备注']
        self.detail.setText(info)
        self.apply.setEnabled(self.settings is not None)

    def _export(self):
        path, _ = QFileDialog.getSaveFileName(self, '导出拍摄记录', 'HP60C_' + time.strftime('%Y%m%d_%H%M%S') + '.csv', 'CSV (*.csv)')
        if not path:
            return
        columns = list(dict.fromkeys([*self.columns, *(key for row in self.samples for key in row)]))
        try:
            with Path(path).open('w', encoding='utf-8-sig', newline='') as file:
                writer = csv.DictWriter(file, fieldnames=columns)
                writer.writeheader()
                writer.writerows(self.samples)
        except OSError as exc:
            QMessageBox.warning(self, '导出失败', str(exc))
