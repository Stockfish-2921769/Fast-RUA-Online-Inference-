"""复用V1的OCR、SAM与文字框交互组件；不导入相机SDK，不连接硬件。"""
from __future__ import annotations
import os, sys, cv2
import numpy as np
from pathlib import Path
from wrist_geometry import select_largest_mask_component
from PyQt5.QtWidgets import QLabel
from PyQt5.QtCore import Qt,QThread,pyqtSignal,QMutex,QWaitCondition,QRect,QPoint
from PyQt5.QtGui import QImage,QPixmap,QPainter,QPen,QColor,QFont,QPolygon,QMouseEvent
SCRIPT_DIR=os.path.dirname(os.path.abspath(__file__))
FASTSAM_MODEL='FastSAM-s.pt'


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

            # --- 后处理：主体轮廓用于尺寸，小离散岛删除，较大分离区域拒绝猜测 ---
            raw_mask_u8 = (mask > 0).astype(np.uint8)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            opened = cv2.morphologyEx(raw_mask_u8, cv2.MORPH_OPEN, kernel)
            cleanup_source = '3x3 opened mask'
            if not np.any(opened):
                opened = raw_mask_u8
                cleanup_source = 'raw mask after empty opening'
            mask_bool, mask_cleanup = select_largest_mask_component(opened)
            mask_cleanup['input_source'] = cleanup_source

            contours, _ = cv2.findContours(
                mask_bool.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            if not contours:
                self.sam_error.emit("mask无有效轮廓")
                return
            largest = contours[0]
            largest_area = cv2.contourArea(largest)
            bx_l, by_l, bw_l, bh_l = cv2.boundingRect(largest)

            area = int(largest_area)
            bx, by, bw, bh = bx_l, by_l, bw_l, bh_l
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
                "mask_cleanup": mask_cleanup,
            }
            self.sam_done.emit(result)

        except Exception as e:
            import traceback
            traceback.print_exc()
            self.sam_error.emit(f"SAM分割异常: {e}")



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
