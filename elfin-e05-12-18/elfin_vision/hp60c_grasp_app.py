#!/usr/bin/env python3
"""haoranV3：HP60C 腕部相机换视角重拍与抓取。"""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import cv2
import numpy as np
from PyQt5.QtCore import Qt,QThread,pyqtSignal,QLibraryInfo,QTimer
from PyQt5.QtGui import QFont
from PyQt5.QtWidgets import (QApplication,QMainWindow,QWidget,QLabel,QPushButton,QDoubleSpinBox,QTabBar,
    QVBoxLayout,QHBoxLayout,QGroupBox,QLineEdit,QTextEdit,QScrollArea,QCheckBox,QMessageBox,QComboBox,QGridLayout,QFileDialog)
from vision_components import (ClickableImageLabel,OCRWorker,SAMWorker,poly_center,
    make_overlay_image,point_in_polygon)
from hp60c_capture import GrabCamera
from hp60c_ros import HAS_RCLPY,PRESETS
from wrist_grasp import DeviceWorker,make_plan,prepare_view,HERE
from wrist_geometry import camera_k
from hp60c_view_test import ViewTest, measure_view

# 与 eye_in_hand.json 同一父系：12-17 程序闭合点（针尖XY + Z已减针长）。由旧 TCP_1 换父系得到，未重采。
HISTORICAL_TCP=[0.956,-4.125,168.455,0,0,0]
DARK_STYLE='\n    QMainWindow { background-color: #1e1e1e; }\n    QGroupBox {\n        border: 1px solid #444; border-radius: 6px; margin-top: 12px; padding-top: 8px;\n        color: #ddd; font-weight: bold; font-size: 12px;\n    }\n    QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 6px; }\n    QLabel { color: #ccc; }\n    QPushButton {\n        background-color: #3a3a3a; color: #ddd; border: 1px solid #555;\n        border-radius: 4px; padding: 6px 12px; min-height: 24px;\n    }\n    QPushButton:hover { background-color: #4a4a4a; }\n    QPushButton:pressed { background-color: #2a2a2a; }\n    QPushButton:disabled { background-color: #2a2a2a; color: #666; }\n    QComboBox, QLineEdit {\n        background-color: #2a2a2a; color: #ddd; border: 1px solid #555;\n        border-radius: 3px; padding: 4px 8px;\n    }\n    QComboBox::drop-down { border: none; }\n    QComboBox QAbstractItemView {\n        background-color: #2a2a2a; color: #ddd; selection-background-color: #4a4a4a;\n    }\n    QTextEdit { background-color: #0d0d0d; color: #aaa; border: 1px solid #444; border-radius: 4px; }\n    QStatusBar { background-color: #252525; color: #aaa; }\n    QCheckBox { color: #ccc; }\n    QMessageBox {\n        background-color: #2a2a2a;\n    }\n    QMessageBox QLabel {\n        color: #ddd;\n        font-size: 13px;\n        min-width: 300px;\n    }\n    QMessageBox QPushButton {\n        min-width: 80px;\n        padding: 4px 16px;\n    }\n    '
if 'cv2' in os.environ.get('QT_QPA_PLATFORM_PLUGIN_PATH',''):
    os.environ['QT_QPA_PLATFORM_PLUGIN_PATH']=QLibraryInfo.location(QLibraryInfo.PluginsPath)


class TargetImage(ClickableImageLabel):
    point_selected=pyqtSignal(float,float)
    def mousePressEvent(self,event):
        if event.button()==Qt.LeftButton and self._interactive and self._original_frame is not None:
            x,y=self._label_to_image(event.x(),event.y())
            if any(point_in_polygon((x,y),item[2]) for item in self._ocr_results):
                super().mousePressEvent(event);return
            h,w=self._original_frame.shape[:2]
            if 0<=x<w and 0<=y<h:self.point_selected.emit(x,y)
        super().mousePressEvent(event)


class PlanWorker(QThread):
    done=pyqtSignal(object);failed=pyqtSignal(str)
    def __init__(self,args,parent=None):super().__init__(parent);self.args=args
    def run(self):
        try:self.done.emit(make_plan(*self.args))
        except Exception as exc:self.failed.emit(str(exc))


class MainWindow(QMainWindow):
    def __init__(self,config=None,calib=None,autostart=True):
        super().__init__();self.setWindowTitle('HP60C 腕部相机抓取 — haoranV3')
        self.fixed = None
        self.refining = False
        self.measured = False
        self.resize(1320,960);self.setMinimumSize(1080,760)
        self.config=Path(config or HERE/'config_elfin.json').resolve()
        self.calib=Path(calib or HERE/'eye_in_hand.json').resolve()
        self.snapshot=None;self.mask=None;self.point=None;self.texts=[];self.record=None
        self.busy=False;self.connected=False;self.connecting=False;self.hover_ready=False;self.stream=False
        self.ocr=None;self.sam=None;self.planner=None;self.ocr_pending=False
        self.searching=False;self.live_texts=[];self._ocr_mode=None;self._auto_target=None;self._auto_segment=False;self._ocr_failed=False
        self.live_ocr_frame=None;self.live_ocr_at=0.;self._scene_generation=0
        self._ocr_generation=-1;self._ocr_source_frame=None;self._needs_frozen_ocr=False
        self.camera=GrabCamera(self);self.camera.frame_sig.connect(self._frame)
        self.camera.log_sig.connect(self._log)
        self.camera.error_sig.connect(self._camera_failed)
        self.device=DeviceWorker(self.camera,self.config,self)
        self.device.completed.connect(self._device_done);self.device.failed.connect(self._device_failed)
        self.device.log.connect(self._log);self.device.start()
        self._build_ui();self._controls()
        self._log('HP60C抓取页；启动自动取景，机械臂仍需点击连接。不需要另开point_controller。')
        self._log('手眼按闭合点TCP=(0.956,-4.125,168.455)mm换系；示教器仍用法兰零偏置TCP / Base。')
        self.ocr_timer=QTimer(self);self.ocr_timer.timeout.connect(self._live_ocr_tick);self.ocr_timer.start(1500)
        if autostart:QTimer.singleShot(500,self._auto_open_camera)

    def _build_ui(self):
        root=QWidget();self.setCentralWidget(root);row=QHBoxLayout(root);row.setContentsMargins(8,8,8,8);row.setSpacing(8)
        left=QWidget();layout=QVBoxLayout(left);layout.setContentsMargins(0,0,0,0)
        self.image=TargetImage();self.image.setMinimumWidth(600)
        self.image.point_selected.connect(self._select_point);self.image.text_selected.connect(self._select_text)
        layout.addWidget(self.image,1)
        self.caption=QLabel('等待HP60C画面…');self.caption.setWordWrap(True);layout.addWidget(self.caption)
        self.trials = ViewTest(self)
        self.trials.hide()
        self.trials.dots.toggled.connect(self._display_scene)
        self.trials.apply.clicked.connect(self._apply_view)
        layout.addWidget(self.trials)
        row.addWidget(left,3)
        panel=QWidget();self.right=QVBoxLayout(panel);self.right.setSpacing(7)
        def group(title):
            box=QGroupBox(title);lay=QGridLayout(box);self.right.addWidget(box);return lay
        def text(value):
            l=QLabel(value);l.setWordWrap(True);return l
        def btn(title,cb):
            b=QPushButton(title);b.clicked.connect(cb);return b
        g=group('相机 · Gemini 335 / HP60C')
        self.open_button=btn('打开相机',self._open_camera);self.close_camera_button=btn('关闭相机',self._close_camera)
        g.addWidget(self.open_button,1,0);g.addWidget(self.close_camera_button,1,1)
        self.fixed_button=btn('用 335 定位盒子 → HP60C 观察', self._toggle_fixed)
        g.addWidget(self.fixed_button,2,0,1,2)
        g=group('🔍 功能1: 预设文本自动搜索')
        self.search_group = g.parentWidget()
        g.addWidget(QLabel('目标文本:'),0,0);self.search=QLineEdit();self.search.setPlaceholderText('输入药盒上的药品名称...');g.addWidget(self.search,0,1)
        self.search_button=btn('▶ 开始搜索',self._start_search);self.stop_search_button=btn('⏹ 停止搜索',self._stop_search)
        g.addWidget(self.search_button,1,0);g.addWidget(self.stop_search_button,1,1)
        self.auto_chain=QCheckBox('自动模式：找到后自动分割+预演');g.addWidget(self.auto_chain,2,0,1,2)
        g=group('⏸ 功能2: 冻结画面选择')
        self.freeze_group = g.parentWidget()
        self.freeze_button=btn('冻结画面',self._manual_freeze);self.resume_button=btn('恢复画面',self._resume)
        g.addWidget(self.freeze_button,0,0);g.addWidget(self.resume_button,0,1)
        self.selection=text('选中文本: —');self.selection.setStyleSheet('color:#4CAF50;font-weight:bold;');g.addWidget(self.selection,1,0,1,2)
        self.ocr_button=btn('重新识别文字',self._ocr);g.addWidget(self.ocr_button,2,0,1,2)
        g=group('🎯 SAM分割')
        self.sam_group = g.parentWidget()
        g.addWidget(QLabel('模型:'),0,0);self.model=QComboBox();self.model.addItems(['FastSAM-s.pt','FastSAM-x.pt','MobileSAM (mobile_sam.pt)','自定义模型路径...']);g.addWidget(self.model,0,1)
        self.model_path=QLineEdit(str(HERE/'FastSAM-s.pt'));g.addWidget(self.model_path,1,0,1,2)
        self.model.currentIndexChanged.connect(self._model_changed);self._model_changed(0)
        g.addWidget(QLabel('设备:'),2,0);self.compute_device=QComboBox();self.compute_device.addItems(['GPU (cuda:0)','CPU']);g.addWidget(self.compute_device,2,1)
        self.sam_button=btn('执行分割',self._segment);g.addWidget(self.sam_button,3,0,1,2)
        self.sam_button.setStyleSheet('QPushButton{background:#FF6F00;color:white;font-weight:bold;padding:8px;} QPushButton:disabled{background:#555;color:#888;}')
        g=group('机械臂控制 (Elfin E05)')
        self.connect_button=btn('连接机械臂',self._connect);g.addWidget(self.connect_button,0,0,1,2)
        self.pose_label=text('状态: 未连接');g.addWidget(self.pose_label,1,0,1,2)
        g=group('换视角拍摄')
        self.view_settings = []
        for column, (label, unit, low, high, default) in enumerate([
                ('光心距离', ' mm', 300, 600, 400), ('偏离竖直', '°', 0, 45, 25),
                ('相对长轴', '°', 0, 90, 45)]):
            field = QDoubleSpinBox()
            field.setDecimals(1)
            field.setRange(low, high)
            field.setValue(default)
            field.setSuffix(unit)
            self.view_settings.append(field)
            g.addWidget(QLabel(label), 0, column)
            g.addWidget(field, 1, column)
        self.factor_mode=QCheckBox('按盒顶半对角线计算半径')
        self.factor=QDoubleSpinBox()
        self.factor.setRange(.01, 100.0)
        self.factor.setDecimals(3)
        self.factor.setSingleStep(.1)
        self.factor.setValue(4.965)
        self.factor.setSuffix(' 倍')
        self.factor.setToolTip('相机光心到盒顶中心的距离 = 盒顶半对角线 × 倍数，范围 300～600 mm')
        self.factor_mode.toggled.connect(self._controls)
        g.addWidget(self.factor_mode,2,0,1,2)
        g.addWidget(self.factor,2,2)
        self.view_button=btn('计算并移动到拍摄位置…',self._plan_view)
        g.addWidget(self.view_button,3,0,1,3)
        g.addWidget(QLabel('相机观察高度'),4,0)
        self.cam_look_height=QDoubleSpinBox()
        self.cam_look_height.setRange(250.0,600.0)
        self.cam_look_height.setDecimals(1)
        self.cam_look_height.setSingleStep(10.0)
        self.cam_look_height.setValue(300.0)
        self.cam_look_height.setSuffix(' mm')
        self.cam_look_height.setToolTip('腕部相机光心到盒顶的竖直高度，只用来看观察位，不改夹爪悬停、不下降夹取。')
        g.addWidget(self.cam_look_height,4,1)
        self.look_button=btn('移到观察高度（只看）',self._look_camera)
        g.addWidget(self.look_button,4,2)
        self.view_hint=text('分割后可规划换视角，或只移到观察高度看相机位置。确认移动后会重拍，不会开始夹取。')
        g.addWidget(self.view_hint,5,0,1,3)
        g=group('夹取')
        self.grasp_group = g.parentWidget()
        self.plan_label=text('等待分割结果：将计算长宽、短轴方向和夹爪RZ');g.addWidget(self.plan_label,0,0,1,2)
        self.preview_button=btn('夹取预演',self._preview);self.hover_button=btn('开始夹取',lambda:self._execute(self.hover_ready))
        g.addWidget(self.preview_button,1,0);g.addWidget(self.hover_button,1,1)
        self.status=text('等待分割结果...');g.addWidget(self.status,2,0,1,2)
        self.compensation=QCheckBox('沿用V1经验XY补偿');self.compensation.toggled.connect(self._invalidate_plan)
        self.compensation.setToolTip('默认不叠加；历史TCP换系仍自动计算。');g.addWidget(self.compensation,3,0,1,2)
        self.manual_height=QCheckBox('手动输入盒高')
        self.manual_height.setToolTip('勾选后不再用相机测桌面/盒顶高度差；中心XY和盒顶仍用相机，盒高用手填。')
        self.manual_height.toggled.connect(self._on_manual_height)
        self.box_height=QDoubleSpinBox()
        self.box_height.setRange(5.0,300.0)
        self.box_height.setDecimals(1)
        self.box_height.setSingleStep(1.0)
        self.box_height.setValue(40.0)
        self.box_height.setSuffix(' mm')
        self.box_height.setToolTip('实物盒高，毫米。勾选手动输入后生效。')
        self.box_height.valueChanged.connect(self._invalidate_plan)
        g.addWidget(self.manual_height,4,0)
        g.addWidget(self.box_height,4,1)
        self.manual_top=QCheckBox('手动盒顶Z')
        self.manual_top.setToolTip('勾选后用示教器在盒面读到的机座Z，不再用相机盒顶高度。XY仍用相机。相机把盒顶算矮会撞盒时用此项。')
        self.manual_top.toggled.connect(self._on_manual_top)
        self.box_top=QDoubleSpinBox()
        self.box_top.setRange(100.0,900.0)
        self.box_top.setDecimals(1)
        self.box_top.setSingleStep(1.0)
        self.box_top.setValue(450.0)
        self.box_top.setSuffix(' mm')
        self.box_top.setToolTip('盒顶机座Z，毫米。示教器法兰TCP全0，爪尖轻挨盒顶后，用示教器Z减去168.5。例如示教器520则填351.5。')
        self.box_top.valueChanged.connect(self._invalidate_plan)
        g.addWidget(self.manual_top,5,0)
        g.addWidget(self.box_top,5,1)
        self.manual_size=QCheckBox('手动输入长宽')
        self.manual_size.setToolTip('勾选后抓取用尺子长宽，不再用分割推算的毫米尺寸；中心和朝向仍用相机，便于排除分割、只看TCP。')
        self.manual_size.toggled.connect(self._on_manual_size)
        self.box_long=QDoubleSpinBox();self.box_short=QDoubleSpinBox()
        for box,value,tip in ((self.box_long,95.0,'药盒长边，毫米'),(self.box_short,60.0,'药盒短边，毫米')):
            box.setRange(10.0,300.0);box.setDecimals(1);box.setSingleStep(1.0)
            box.setValue(value);box.setSuffix(' mm');box.setToolTip(tip)
            box.valueChanged.connect(self._invalidate_plan)
        g.addWidget(self.manual_size,6,0,1,2)
        g.addWidget(QLabel('长'),7,0);g.addWidget(self.box_long,7,1)
        g.addWidget(QLabel('宽'),8,0);g.addWidget(self.box_short,8,1)
        g=group('📁 保存设置');g.addWidget(QLabel('输出目录:'),0,0)
        self.save_group = g.parentWidget()
        self.output=QLineEdit(str(HERE/'results'));g.addWidget(self.output,0,1)
        browse=btn('...',self._browse_output);browse.setMaximumWidth(35);g.addWidget(browse,0,2)
        g=group('状态日志');self.log=QTextEdit();self.log.setReadOnly(True);self.log.setMaximumHeight(150);self.log.setMinimumHeight(80);g.addWidget(self.log,0,0)
        self.right.addStretch()
        self.pages = QTabBar()
        self.pages.addTab('腕部抓取')
        self.pages.addTab('拍摄位置测试')
        self.pages.setStyleSheet('QTabBar::tab{padding:10px;background:#333;color:#ccc;}'
                                'QTabBar::tab:selected{color:white;border-bottom:3px solid #ff7900;}')
        self.pages.currentChanged.connect(self._change_page)
        side = QVBoxLayout()
        side.addWidget(self.pages)
        self.scroll=QScrollArea();self.scroll.setWidgetResizable(True);self.scroll.setWidget(panel)
        self.scroll.setFixedWidth(400)
        side.addWidget(self.scroll)
        row.addLayout(side,1)
        self.setStyleSheet('QWidget{background-color:#242424;color:#ddd;}'+DARK_STYLE)

    @property
    def testing(self):
        return self.pages.currentIndex() == 1

    def _change_page(self):
        self._stop_search()
        self._invalidate_plan()
        for group in (self.search_group, self.grasp_group, self.save_group):
            group.setVisible(not self.testing)
        self.freeze_group.setTitle('冻结画面选择' if self.testing else '⏸ 功能2: 冻结画面选择')
        self.sam_group.setTitle('SAM 分割' if self.testing else '🎯 SAM分割')
        self.model_path.setVisible(not self.testing or self.model.currentIndex() == 3)
        self.trials.setVisible(self.testing)
        self.scroll.verticalScrollBar().setValue(0)
        self._view_help()
        if self.fixed is None and self.testing and self.mask is not None and not self.measured:
            self._measure()
        elif self.snapshot is not None:
            self._display_scene()
            if self.mask is None:
                self.caption.setText('已冻结，可点选盒体进行分割。')
            elif self.fixed is not None:
                self.caption.setText('335 已分割，确认移动后由 HP60C 重新观察。')
            elif self.testing:
                self.caption.setText('当前分割已记录。可换角度重拍，也可重新点选目标。')
            else:
                self.caption.setText('已选中目标，可直接夹取预演。')

    def _view_help(self):
        if self.fixed is not None:
            self.view_hint.setText('335 冻结并分割后，按设定半径规划。确认移动后用 HP60C 重拍。')
        elif self.testing:
            self.view_hint.setText('分割后自动测量。调整参数并确认移动后，自动重拍、分割并追加对比。')
        else:
            self.view_hint.setText('分割后可规划换视角，或只移到观察高度看相机位置。确认移动后会重拍，不会开始夹取。')

    def _apply_view(self):
        values = self.trials.settings
        if values is None or self.busy:
            return
        factor = self.trials.factor
        if any(not field.minimum() <= value <= field.maximum()
               for i, (field, value) in enumerate(zip(self.view_settings, values))
               if i or factor is None):
            self.trials.detail.setText('所选实测位置超出规划参数范围，可在右侧手动调整。')
            return
        for field, value in zip(self.view_settings, values):
            field.setValue(value)
        self.factor_mode.setChecked(factor is not None)
        if factor is not None:
            self.factor.setValue(factor)
        self.pages.setCurrentIndex(0)
        self.view_hint.setText('参数已带入。可点“用 335 定位盒子”，分割新目标后再确认移动。')

    def _measure(self):
        self._display_scene()
        if self.snapshot.get('act_pos') is None:
            self.caption.setText('已分割。连接机械臂后重新冻结，取得拍照位姿和深度即可测量。')
            return
        try:
            calibration = json.loads(self.calib.read_text(encoding='utf8'))
            sample = measure_view(self.snapshot, self.mask, calibration, HISTORICAL_TCP)
        except (OSError, ValueError, KeyError, cv2.error) as exc:
            self.caption.setText('测量失败：' + str(exc))
            return
        self.trials.append(sample)
        self.measured = True
        self.caption.setText('绿色为当前分割。可换角度重拍，也可重新点选目标。')
        self._view_help()

    def _model_changed(self,index):
        if index<3:self.model_path.setText(str(HERE/['FastSAM-s.pt','FastSAM-x.pt','mobile_sam.pt'][index]))
        self.model_path.setReadOnly(index<3)
        if hasattr(self,'pages'):
            self.model_path.setVisible(not self.testing or index == 3)

    def _browse_output(self):
        path=QFileDialog.getExistingDirectory(self,'选择输出目录',self.output.text())
        if path:self.output.setText(path)

    def _log(self,message):self.log.append(time.strftime('[%H:%M:%S] ')+str(message))
    def _display_scene(self):
        if self.snapshot is None:return
        frame=self.snapshot['bgr'].copy()
        if self.mask is not None:
            frame=make_overlay_image(frame,self.mask)
            contours,_=cv2.findContours(self.mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(frame,contours,-1,(0,220,0),2)
            if self.testing and self.trials.dots.isChecked() and 'xyz' in self.snapshot:
                xyz = self.snapshot['xyz']
                valid = self.mask & np.isfinite(xyz).all(axis=2) & (xyz[:,:,2] > .05)
                frame[valid] = (10, 110, 255)
        if self.point is not None:
            center=tuple(int(round(x)) for x in self.point)
            cv2.drawMarker(frame,center,(0,255,255),cv2.MARKER_CROSS,18,2)
        if self.record is not None:
            plan=self.record['plan'];base=np.array(plan['target_m'],float)
            axis=np.array(plan['box']['short_axis_base_xy']+[0.],float)
            base_points=np.array([base,base-axis*.025,base+axis*.025])
            t=np.array(self.record['base_from_camera']);camera=(base_points-t[:3,3])@t[:3,:3]
            if np.all(camera[:,2]>.01):
                intr=self.snapshot['intrinsics']
                pixels,_=cv2.projectPoints(camera,np.zeros(3),np.zeros(3),camera_k(intr),np.asarray(intr.get('distortion',[]),float))
                p=[tuple(int(round(x)) for x in row) for row in pixels.reshape(-1,2)]
                cv2.arrowedLine(frame,p[1],p[2],(255,110,30),2,tipLength=.15)
                cv2.drawMarker(frame,p[0],(0,0,255),cv2.MARKER_CROSS,22,2)
        self.image.set_frame(frame,self.texts,True)
    def _error(self,message):
        self._log(message);self.status.setText(str(message));QMessageBox.warning(self,'操作未完成',str(message))
    def _on_manual_height(self,_checked=False):
        self._invalidate_plan()
    def _on_manual_top(self,_checked=False):
        self._invalidate_plan()
    def _on_manual_size(self,_checked=False):
        self._invalidate_plan()
    def _invalidate_plan(self):
        self.record=None;self.hover_ready=False;self.plan_label.setText('目标或参数已变化，请重新预演。');self._controls()
    def _controls(self):
        ready=not self.busy
        self.pages.setEnabled(ready and not self.connecting and not self.hover_ready)
        self.trials.setEnabled(ready)
        fixed = self.fixed is not None
        live = self.stream or fixed
        self.fixed_button.setEnabled(ready and not self.hover_ready and not self.connecting)
        self.fixed_button.setText('切回 HP60C 取景' if fixed else '用 335 定位盒子 → HP60C 观察')
        self.open_button.setEnabled(ready and not live)
        self.close_camera_button.setEnabled(ready and live)
        self.connect_button.setEnabled(ready and not self.connected and not self.connecting)
        self.freeze_button.setEnabled(ready and live)
        self.resume_button.setEnabled(ready and self.snapshot is not None)
        self.ocr_button.setEnabled(ready and self.snapshot is not None and not self.ocr_pending)
        self.sam_button.setEnabled(ready and self.snapshot is not None and self.point is not None)
        pose_bound=self.snapshot is not None and self.snapshot.get('act_pos') is not None
        fixed_target = fixed and self.snapshot is not None and self.snapshot.get('source') == '335'
        self.view_button.setEnabled(ready and live and self.connected and (pose_bound or fixed_target)
                                    and self.mask is not None and not self.ocr_pending and not self.hover_ready)
        self.look_button.setEnabled(ready and live and self.connected and pose_bound
                                    and self.mask is not None and not self.ocr_pending and not self.hover_ready
                                    and not fixed)
        self.cam_look_height.setEnabled(ready)
        for field in self.view_settings:
            field.setEnabled(ready)
        self.factor_mode.setEnabled(ready)
        self.view_settings[0].setEnabled(ready and not self.factor_mode.isChecked())
        self.factor.setEnabled(ready and self.factor_mode.isChecked())
        self.view_settings[0].setToolTip('倍数模式根据本次盒顶尺寸重算，确认窗显示实际拍摄距离。'
                                         if self.factor_mode.isChecked() else '手动设置光心到盒顶中心的距离')
        self.preview_button.setEnabled(ready and self.mask is not None and pose_bound and not fixed)
        self.preview_button.setToolTip('抓取预演需要拍照时的机械臂位姿。仅识别模式请先连接机械臂，再恢复并重新冻结。' if not pose_bound else '只计算，不运动')
        self.hover_button.setEnabled(not self.testing and ready and self.connected and self.record is not None and not self.ocr_pending)
        self.hover_button.setText('继续下降夹取' if self.hover_ready else '开始夹取')
        self.compensation.setEnabled(ready);self.search.setEnabled(ready)
        self.manual_height.setEnabled(ready)
        self.box_height.setEnabled(ready and self.manual_height.isChecked())
        self.manual_top.setEnabled(ready)
        self.box_top.setEnabled(ready and self.manual_top.isChecked())
        self.manual_size.setEnabled(ready)
        size_on=ready and self.manual_size.isChecked()
        self.box_long.setEnabled(size_on);self.box_short.setEnabled(size_on)
        self.model.setEnabled(ready);self.compute_device.setEnabled(ready)
        self.model_path.setEnabled(ready);self.output.setEnabled(ready)
        self.search_button.setEnabled(ready and live and self.snapshot is None and not self.searching)
        self.stop_search_button.setEnabled(self.searching);self.auto_chain.setEnabled(ready)

    def _auto_open_camera(self):
        if HAS_RCLPY:self._open_camera()
        else:self._camera_failed('未检测到 ROS2 相机环境，请用 start_hp60c_grasp.sh 启动。')

    def _start_search(self):
        if not self.search.text().strip():self._error('请先输入目标文本。');return
        self.searching=True;self._ocr_failed=False;self._controls();self.status.setText('正在实时搜索目标文本…');self._live_ocr_tick()

    def _stop_search(self):
        self.searching=False;self._auto_target=None;self._auto_segment=False;self._controls()

    def _live_ocr_tick(self):
        if self.snapshot is not None or self.busy or self.ocr_pending or self._ocr_failed:return
        if self.fixed is not None:
            frame=self.fixed.get_latest_frame()
        elif self.stream:
            frame,_=self.camera.latest_bgr(max_age=1.0)
        else:return
        if frame is not None:self._run_ocr(frame,'live')

    def _manual_freeze(self):
        self._stop_search();self._freeze()

    def _stop_fixed(self):
        if self.fixed is None:
            return
        worker = self.fixed
        worker.requestInterruption()
        worker.stop()
        if not worker.wait(3000):
            self._error('335 正在停止，请稍后重试。')
            return False
        self.fixed = None
        self.auto_chain.setText('自动模式：找到后自动分割+预演')
        self.view_button.setStyleSheet('')
        worker.deleteLater()
        return True

    def _toggle_fixed(self):
        if self.busy or self.hover_ready:
            return
        self._stop_search()
        if self.fixed is not None:
            if not self._stop_fixed():
                return
            self._resume()
            self._open_camera()
            return
        try:
            from importlib import import_module
            fixed = import_module('335_medicine_box_app_v7').OrbbecCameraThread(parent=self)
        except (ImportError, OSError) as exc:
            self._error(f'无法加载 335 相机，请检查 pyorbbecsdk 和 V3 文件。{exc}')
            return
        self.fixed = fixed
        self._resume()
        self.auto_chain.setText('自动模式：找到后分割并弹窗确认移动')
        self.view_button.setStyleSheet('QPushButton:enabled{background:#155b89;font-weight:bold;}')
        self.image.clear()
        self.caption.setText('正在打开 335 体外相机…')
        fixed.frame_ready.connect(self._fixed_frame)
        fixed.camera_error.connect(self._fixed_failed)
        fixed.start()
        self._controls()

    def _fixed_frame(self, bgr):
        if self.sender() is self.fixed and self.fixed is not None and self.snapshot is None:
            self._render_live(bgr)

    def _fixed_failed(self, message):
        if self.sender() is not self.fixed:
            return
        self._log('[335] ' + message)
        self.caption.setText(message)
        self._controls()

    def _open_camera(self):
        if self.stream:return
        if not HAS_RCLPY:self._error('缺少ROS2 rclpy。请用 bash start_hp60c_grasp.sh 启动。');return
        self.stream=True
        self.caption.setText('正在等待HP60C实时画面…')
        self.camera.start_stream(PRESETS[0])
        if not self.camera.isRunning():self.camera.start()
        self._controls()

    def _camera_failed(self,message):
        self.stream=False
        self._stop_search()
        self._log('[HP60C] '+message)
        self.caption.setText(message)
    def _close_camera(self):
        if self._stop_fixed() is False:return
        if self.stream:self.camera.stop_driver()
        self.stream=False;self._resume();self.image.clear()
        self.caption.setText('相机已关闭');self._controls()
    def _frame(self,qimage):
        if self.fixed is None and self.snapshot is None and self.stream:
            # 信号中的QImage是480宽缩略预览；OCR坐标来自完整BGR，不能混用。
            frame,_=self.camera.latest_bgr(max_age=1.0)
            if frame is None:return
            self._render_live(frame)

    def _render_live(self,frame):
        source = '335' if self.fixed is not None else 'HP60C'
        if self.live_ocr_frame is not None and time.monotonic()-self.live_ocr_at<2.5:
            # 文字框只画到产生该结果的同一张完整图上，避免尺寸和时间错位。
            self.image.set_frame(self.live_ocr_frame,self.live_texts,False)
            self.caption.setText(source+' 最近识别帧：文字框与原图配对。可冻结后点选，或直接搜索目标。')
        else:
            self.image.set_frame(frame,[],False)
            self.caption.setText(source+' 实时画面；冻结后可点文字框，也可直接点盒子分割。')
    def _connect(self):
        if QMessageBox.question(self,'连接真实机械臂','将按现有配置连接、上电和使能。请关闭V1、调机台和point_controller，保持现场急停可用。是否连接？',QMessageBox.Yes|QMessageBox.No,QMessageBox.No)!=QMessageBox.Yes:return
        self.connecting=True
        self.pose_label.setText('正在连接机械臂…')
        self._controls()
        self.device.submit('connect')
    def _freeze(self):
        target,segment=self._auto_target,self._auto_segment
        self._resume()
        self._auto_target,self._auto_segment=target,segment
        if self.fixed is not None:
            try:
                frame, depth, rgb = self.fixed.latest_pair()
            except Exception as exc:
                self._error(str(exc))
                return
            self.snapshot = dict(source='335', bgr=frame, depth_mm=depth, rgb=rgb)
            self.image.set_frame(frame,[],True)
            self.caption.setText('335 已冻结，请点选盒子并执行分割。')
            self._ocr();self._controls();return
        if not self.connected:
            frame,_=self.camera.latest_bgr(max_age=1.0)
            if frame is None:self._error('还没有新鲜相机画面，请稍候再冻结。');return
            self.snapshot={'bgr':frame.copy(),'act_pos':None}
            self.image.set_frame(frame,[],True)
            self.caption.setText('冻结画面：可识别、点选及分割；尚未绑定机械臂位姿，不能用于运动。')
            self.status.setText('画面已冻结，可选文字或直接点盒子。抓取前连接机械臂后重新拍照。')
            self._ocr();self._controls();return
        self.busy=True;self._controls();self.status.setText('正在确认停稳并取得新RGB-D与位姿…');self.device.submit('snapshot')
    def _resume(self):
        self.refining=False
        self._view_help()
        self.plan_label.setText('等待新画面和分割结果。')
        self._scene_generation+=1;self._needs_frozen_ocr=False
        self.snapshot=None;self.mask=None;self.point=None;self.texts=[];self.record=None;self.hover_ready=False
        self.searching=False;self._auto_target=None;self._auto_segment=False;self.live_texts=[];self.live_ocr_frame=None
        self.selection.setText('选中文本: —');self.status.setText('已恢复实时画面，旧任务失效。');self._controls()
    def _plan_view(self):
        settings = tuple(field.value() for field in self.view_settings)
        factor = self.factor.value() if self.factor_mode.isChecked() else None
        if self.snapshot is None or self.mask is None or self.busy or not self.connected:
            return
        if self.snapshot.get('source') == '335':
            if self.fixed is None:
                return
            # 这里先读腕部内参与法兰起点，不下发运动。
            if not self.stream:
                self._open_camera()
            if not self.stream:
                return
            self.busy = True
            self._controls()
            self.view_hint.setText('正在定位盒顶并读取 HP60C 内参及机械臂位姿…')
            self.device.submit('fixed_view', dict(frame=self.snapshot, mask=self.mask,
                calib=self.calib, tcp=HISTORICAL_TCP, settings=settings, factor=factor))
            return
        try:
            view = prepare_view(self.snapshot, self.mask, self.calib, self.config, HISTORICAL_TCP,
                                *settings, radius_factor=factor)
        except Exception as exc:
            self._error(str(exc))
            return
        self._confirm_view(view)

    def _look_camera(self):
        if self.fixed is not None:
            self._error('335 仅用于定位，观察高度请切回 HP60C 冻结画面。')
            return
        if self.snapshot is None or self.snapshot.get('act_pos') is None or self.mask is None:
            self._error('先连接机械臂、冻结并分割盒子，再移到观察高度。')
            return
        if self.busy or not self.connected:
            return
        height=self.cam_look_height.value()
        try:
            view=prepare_view(self.snapshot,self.mask,self.calib,self.config,HISTORICAL_TCP,
                              height,0.0,0.0,radius_factor=None)
        except Exception as exc:
            self._error(str(exc))
            return
        self._confirm_view(view,look_only=True)

    def _confirm_view(self, view, look_only=False):
        center = ', '.join(f'{x*1000:.1f}' for x in view['target_base_m'])
        pose = ', '.join(f'{v:.1f}' for v in view['flange_pose'])
        summary = f"{view['source_camera']} 盒顶中心 / mm  {center}\n"
        if 'radius_factor' in view:
            self.view_settings[0].setValue(view['distance_mm'])
            summary += (f"长宽 {view['box_long_mm']:.1f} × {view['box_short_mm']:.1f} mm\n"
                        f"半对角线 {view['corner_mm']:.2f} mm × {view['radius_factor']:.3f}"
                        f" = {view['requested_mm']:.1f} mm\n")
            if view['distance_mm'] != view['requested_mm']:
                summary += "超过 300～600 mm 范围，已按边界调整。\n"
        summary += (f"拍摄半径 {view['distance_mm']:.1f} mm，倾角 {view['tilt_deg']}°，方位 {view['azimuth_deg']}°\n"
                    f"法兰 TCP / Base / mm,°  {pose}\n"
                    f"直线移动 {view['travel_mm']:.1f} mm，转动 {view['turn_deg']:.1f}°")
        if look_only:
            summary = ('只看相机观察位（竖直，不夹取、不下降）\n' + summary)
        self._log(summary)
        self.view_hint.setText(summary)
        action = '测量' if self.testing else '预演'
        if look_only:
            prompt = (summary + '\n\n只把腕部相机移到盒顶正上方观察高度，确认夹爪和线缆有空间。'
                      '不会开始夹取或下降。停稳后重拍方便看画面，是否移动？')
            title = '确认移到观察高度'
        else:
            prompt = (summary + '\n\n请确认盒子未动，夹爪、支架和线缆沿途有足够空间。'
                      f'尚未检查周围障碍和逆解。移动一次，停稳后自动重拍并{action}，是否执行？')
            title = '确认移动到拍摄位置'
        if QMessageBox.question(self,title,prompt,
                                QMessageBox.Yes|QMessageBox.No,QMessageBox.No)!=QMessageBox.Yes:
            return
        if not self.stream:
            self._error('相机已离线，请重新取景')
            return
        if self._stop_fixed() is False:
            return
        self.busy = True
        self._resume()
        self.image.clear()
        self.view_hint.setText('前往拍摄位置，停稳后重新获取 HP60C RGB-D…')
        self.status.setText('正在换视角，首帧抓取计划已清除。')
        self.device.submit('reobserve',view)

    def _device_done(self,name,result):
        if name=='fixed_view':
            self.busy=False;self._controls()
            if self.fixed is not None and self.snapshot is not None and self.stream:
                self._confirm_view(result)
            else:
                self._error('取景状态已变化，未执行移动，请重新取景。')
            return
        if name=='connect':
            self.connecting=False
            self.connected=True
            self.pose_label.setText(f"已连接 · 指令配置 {result['tcp_name']} / {result['ucs_name']}")
            if self.fixed is None and self.snapshot is not None and self.snapshot.get('act_pos') is None and not self.busy:
                self.status.setText('当前是识别图。重新冻结即可绑定拍照位姿，用于抓取预演。')
            self._controls()
            return
        self.busy=False
        if name=='reobserve':
            self.snapshot=result
            self.refining=True
            self._select_point(*[round(value) for value in result['observation']['prompt_px']])
            self.view_hint.setText('已重拍。黄色十字是按实际拍照位姿重新投影的目标。')
            self.caption.setText('第二帧已冻结，正在重新分割目标。')
            self._segment()
            return
        if name=='snapshot':
            self.snapshot=result;self.mask=None;self.point=None;self.texts=[];self.record=None;self.hover_ready=False
            self.image.set_frame(result['bgr'],[],True)
            self.caption.setText('已冻结：RGB-D及拍照时Base位姿已绑定。点盒子内部，或识别文字后点文字框。')
            self._log('拍照时控制器回读位姿 / mm,°：'+', '.join(f'{x:.2f}' for x in result['act_pos']['pose']))
            self.status.setText('拍照完成，请选择目标。')
            self._ocr()
        else:
            self.hover_ready=bool(name=='hover' and result.get('ok') and result.get('stage')=='hover_aligned')
            self.status.setText(result.get('message','执行结束'));self._log(json.dumps(result,ensure_ascii=False))
            self.caption.setText('拍照时的冻结图（非实时）：机械臂已经移动。请在现场确认实际夹爪位置及方向。')
            if self.hover_ready:
                self._controls()
                self._execute(True)
            elif not result.get('ok'):
                QMessageBox.warning(self,'抓取未完成',result.get('message','请查看日志'))
            elif name=='descend':
                self.record=None
                self.plan_label.setText('夹取结束，请重新拍摄下一个目标。')
        self._controls()
    def _device_failed(self,name,message):
        if name in ('fixed_view','reobserve'):
            self.view_hint.setText('换视角未完成，请核对当前位置后重新冻结。')
        if name=='connect':
            self.connecting=False
            self.pose_label.setText('状态: 连接失败')
            self._controls()
            self._error(message)
            return
        self.busy=False;self.hover_ready=False;self._controls();self._error(message)
    def _select_point(self,x,y):
        if self.busy or self.snapshot is None:return
        self._scene_generation+=1;self._needs_frozen_ocr=False
        self.image.clear_selection()
        self.point=[x,y];self.mask=None;self._invalidate_plan();self.selection.setText(f'分割提示像素：({x:.0f}, {y:.0f})')
        self._display_scene()
    def _select_text(self,index):
        if self.busy or self.snapshot is None or not 0<=index<len(self.texts):return
        self._scene_generation+=1;self._needs_frozen_ocr=False
        self.point=poly_center(self.texts[index][2]);self.mask=None;self._invalidate_plan()
        self.selection.setText('选中文本：'+self.texts[index][0]);self._controls()
        self._display_scene()
    def _ocr(self):
        if self.snapshot is not None:
            if self.ocr_pending:self._needs_frozen_ocr=True
            else:self._needs_frozen_ocr=False;self._run_ocr(self.snapshot['bgr'],'frozen')

    def _run_ocr(self,frame,mode):
        if self.ocr_pending:return
        if self.ocr is None:
            self.ocr=OCRWorker(device='gpu:0' if self.compute_device.currentIndex()==0 else 'cpu',parent=self)
            self.ocr.ocr_done.connect(self._ocr_done);self.ocr.ocr_error.connect(self._ocr_error)
            self.ocr.start()
        elif not self.ocr.isRunning():self.ocr.start()
        self._ocr_mode=mode;self._ocr_generation=self._scene_generation;self._ocr_source_frame=frame.copy()
        self.ocr_pending=True;self._controls()
        if mode=='frozen':self.status.setText('OCR识别中…')
        self.ocr.process_frame(frame)
    def _ocr_done(self,results):
        self.ocr_pending=False
        if self._ocr_generation!=self._scene_generation:
            if self._needs_frozen_ocr and self.snapshot is not None and not self.busy:self._ocr()
            self._controls();return
        if self._ocr_mode=='live':
            self.live_texts=results;self.live_ocr_frame=self._ocr_source_frame;self.live_ocr_at=time.monotonic()
            if self.snapshot is None and self.live_ocr_frame is not None:self._render_live(self.live_ocr_frame)
            if self.searching:
                target=self.search.text().strip().casefold()
                if target and any(target in text.casefold() for text,_score,_poly in results):
                    self._auto_target=target;self._auto_segment=self.auto_chain.isChecked()
                    self.searching=False;self._freeze();return
            self._controls();return
        if self.snapshot is None:return
        self.texts=results;self._display_scene()
        target=self._auto_target or self.search.text().strip().casefold();matched=False
        for i,(text,_score,_poly) in enumerate(results):
            if target and target in text.casefold():self.image.set_selected(i);matched=True;break
        self.status.setText(f'识别到{len(results)}处文字；点文字框或直接点盒子。');self._controls()
        if self._auto_segment:
            self._auto_segment=False
            if matched:self._segment();return
            self._log('新冻结帧未再次识别到目标，已停止自动分割，请手动选择。')
        self._auto_target=None
    def _ocr_error(self,message):
        self.ocr_pending=False;self._ocr_failed=True;self._stop_search();self._controls()
        if self._ocr_mode=='live':self._log(message+'；已暂停实时OCR，可冻结后直接点盒子分割。')
        else:self._error(message+'；也可以直接点盒子内部后分割。')
    def _segment(self):
        if self.sam is not None and self.sam.isRunning():return
        self.busy=True;self._controls();self.status.setText('正在分割目标…')
        filename=self.model_path.text().strip()
        if not filename:self._sam_error('请选择模型文件。');return
        backend='mobilesam' if self.model.currentIndex()==2 else 'fastsam'
        device='cuda:0' if self.compute_device.currentIndex()==0 else 'cpu'
        settings=(filename,backend,device)
        if self.sam is None or getattr(self,'_sam_settings',None)!=settings:
            if self.sam is not None:self.sam.deleteLater()
            self.sam=SAMWorker(str(HERE/filename),backend,device,self)
            self.sam.sam_done.connect(self._sam_done);self.sam.sam_error.connect(self._sam_error)
            self._sam_settings=settings
        selected=self.image.get_selected_text_info()
        area=abs(cv2.contourArea(np.array(selected[2],np.float32))) if selected else 0
        self.sam.setup(self.snapshot['bgr'],self.point,area)
        self.sam.start()
    def _sam_done(self,result):
        self.measured = False
        refining, self.refining = self.refining, False
        if refining:
            x, y = np.rint(self.point).astype(int)
            if not result['mask'][y, x]:
                self._sam_error('第二帧分割未覆盖原目标投影，请在新画面重新点选盒体。')
                return
        self.busy=False;self.mask=result['mask'];self._invalidate_plan()
        if self.snapshot.get('source') == '335':
            self._display_scene()
            self.caption.setText('335 已分割。核对绿色区域后点击“计算并移动到拍摄位置…”。')
            self.status.setText('体外相机只定位。到位后用 HP60C 重新分割并预演。')
            self._view_help();self._controls()
            if self.auto_chain.isChecked() and self.connected and not self.testing:
                self._plan_view()
            return
        if self.testing:
            self._measure()
            return
        self._display_scene();self.caption.setText('冻结画面：绿色填充及轮廓为分割区域；黄色十字为提示点。核对后点击抓取预演。')
        self.status.setText('分割完成，请核对绿色区域后预演。');self._controls()
        if self.snapshot.get('act_pos') is None:
            self.status.setText('分割完成。识别和分割不需要连接机械臂；抓取前连接后重新拍照。')
            self.plan_label.setText('当前仅识别/分割；抓取预演需要拍照时的机械臂位姿。')
        if refining:
            self.view_hint.setText('第二帧已分割。请核对左侧绿色区域是否为原目标。')
        if (refining or self.auto_chain.isChecked()) and self.snapshot.get('act_pos') is not None:self._preview()
    def _sam_error(self,message):
        self.refining=False
        self.busy=False
        self._controls()
        self._error(message)
    def _preview(self):
        if self.fixed is not None:
            self._error('335 仅用于定位，请先移动到拍摄位置并由 HP60C 重拍。')
            return
        if self.snapshot is None or self.snapshot.get('act_pos') is None:
            self._error('这张图未绑定拍照时的机械臂位姿；请连接机械臂、恢复画面并重新冻结。');return
        self.busy=True;self.hover_ready=False;self._controls()
        base=Path(self.output.text().strip() or str(HERE/'results')).expanduser()
        if not base.is_absolute():base=HERE/base
        folder=base/('hp60c_'+time.strftime('%Y%m%d_%H%M%S')+'_'+str(time.time_ns())[-6:])
        self.last_preview_folder=folder
        folder.mkdir(parents=True,exist_ok=False);cv2.imwrite(str(folder/'original_frame.png'),self.snapshot['bgr'])
        cv2.imwrite(str(folder/'mask.png'),self.mask.astype(np.uint8)*255)
        height=self.box_height.value()/1000.0 if self.manual_height.isChecked() else None
        top_m=self.box_top.value()/1000.0 if self.manual_top.isChecked() else None
        long_m=short_m=None
        if self.manual_size.isChecked():
            long_m=self.box_long.value()/1000.0;short_m=self.box_short.value()/1000.0
        self.planner=PlanWorker((self.snapshot,self.mask,self.calib,self.config,HISTORICAL_TCP,folder,
            self.compensation.isChecked(),height,long_m,short_m,top_m),self)
        self.planner.done.connect(self._plan_done);self.planner.failed.connect(self._plan_failed);self.planner.start()
    def _plan_done(self,record):
        self.busy=False;self.record=record;p=record['plan'];box=p['box']
        size_note=box.get('size_source') or '相机分割拟合'
        tip_hover=p['hover'][2]-p['tool_z_offset']*1000
        top_note=box.get('top_source') or '相机盒顶'
        self.plan_label.setText(f"预演通过：长×短 {box['long_m']*1000:.1f}×{box['short_m']*1000:.1f} mm（{size_note}）\n"
            +f"盒高：{p['contact']['box_height_m']*1000:.1f} mm（{p['contact']['height_source']}）\n"
            +f"盒顶Z {p['target_m'][2]*1000:.1f} mm（{top_note}）；爪尖悬停约 {tip_hover:.1f} mm；法兰悬停 {p['hover'][2]:.1f} mm（含闭合点{p['tool_z_offset']*1000:.1f}+余量{p['physical_hover']*1000:.0f}）\n"
            +f"最终中心 / mm：{', '.join(f'{v*1000:.1f}' for v in p['target_m'])}\n"
            +f"目标RZ {p['hover'][5]:.2f}°\n"
            +p['contact']['contact_strategy_text'])
        self._log('已保存本次点云、位姿、外参组合和计划：'+record['payload']['source_result'])
        self._display_scene();self.caption.setText('冻结画面：绿色=分割盒体；黄色=提示点；红色=抓取中心；蓝色=短轴闭合方向（仅计算，未运动）。')
        self.status.setText('预演通过，下一步先张爪悬停。');self._controls()
    def _plan_failed(self,message):
        self.busy=False;self.record=None;self._controls()
        folder=getattr(self,'last_preview_folder',None)
        if folder is not None:
            self._log('预演失败，输入及错误记录已保存：'+str(folder))
            path=folder/'depth_coverage.png'
            if path.exists():
                image=cv2.imread(str(path))
                if image is not None:
                    self.image.set_frame(image,[],False)
                    self.caption.setText('冻结图：绿色是分割区域，红点是实际有效深度。深度分布仅用于查看，不按覆盖率限制抓取。')
        self._error(message)
    def _execute(self,descend):
        record = self.record
        if self.busy or record is None or descend != self.hover_ready:
            return
        if descend:
            title = '二次确认：继续下降夹取'
            text = ('已到悬停点。请现场核对夹爪居中、开合方向与短边平行，且下降空间充足。\n\n'
                    '选“是”将复核悬停位置，下降、夹取并抬升。选“否”保持悬停。')
        else:
            title = '确认真实夹取'
            text = '确认盒子未移动、目标和尺寸正确？将先张开夹爪并悬停对齐，到位后再次弹窗确认下降。'
        answer = QMessageBox.question(self,title,text,QMessageBox.Yes|QMessageBox.No,QMessageBox.No)
        if record is not self.record or descend != self.hover_ready:
            return
        if answer != QMessageBox.Yes:
            if descend:
                self.status.setText('已保持悬停。需要继续时点击“继续下降夹取”。')
            return
        self.busy=True;self.hover_ready=False;self._controls();self.status.setText('执行中，请查看日志和现场。')
        self.device.submit('descend' if descend else 'hover',record)
    def closeEvent(self,event):
        if self.busy or self.ocr_pending or self.connecting:
            QMessageBox.information(self,'操作进行中','请等待当前操作完成后退出。关闭页面不能替代机械臂现场停止。');event.ignore();return
        if self._stop_fixed() is False:
            event.ignore();return
        self.ocr_timer.stop();self.device.shutdown();self.camera.shutdown()
        if self.ocr:self.ocr.stop()
        workers=[self.device,self.camera]+([self.ocr] if self.ocr else [])+([self.sam] if self.sam else [])+([self.planner] if self.planner else [])
        if any(worker.isRunning() and not worker.wait(3000) for worker in workers):
            event.ignore();return
        event.accept()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config');parser.add_argument('--calib')
    parser.add_argument('--view-test',action='store_true',help='启动后直接进入拍摄位置测试')
    parser.add_argument('--from-335', action='store_true', help='先用 335 定位，确认移动后切到 HP60C')
    args=parser.parse_args()
    app=QApplication(sys.argv);app.setFont(QFont('Microsoft YaHei',10))
    window=MainWindow(args.config,args.calib,autostart=not args.from_335)
    if args.from_335:
        window.factor_mode.setChecked(True)
        window.view_settings[0].setValue(309)
        window.view_settings[1].setValue(12.7)
        window.view_settings[2].setValue(37.9)
        QTimer.singleShot(0, window._toggle_fixed)
    if args.view_test:window.pages.setCurrentIndex(1)
    window.show();return app.exec_()


if __name__=='__main__':raise SystemExit(main())
