#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""只读检查：图像/深度/内参分辨率、相机坐标和基座目标是否一致。"""

import argparse
import glob
import json
import math
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from grasp_geometry import get_grasp_geometry  # noqa: E402
from publish_target import EyeToHandCalib, load_mask_center_3d  # noqa: E402


def read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def png_size(path):
    if not os.path.isfile(path):
        return None
    with open(path, "rb") as f:
        header = f.read(24)
    if header[:8] != b"\x89PNG\r\n\x1a\n" or header[12:16] != b"IHDR":
        return None
    return list(struct.unpack(">II", header[16:24]))


def latest_result():
    for name in ("pending_target.json", "pending_target.working.json",
                 "pending_target.done.json"):
        path = os.path.join(HERE, name)
        if os.path.isfile(path):
            source = read_json(path).get("source_result")
            if source and os.path.isfile(source):
                return source
    candidates = glob.glob(os.path.join(HERE, "results", "*", "result.json"))
    return max(candidates, key=os.path.getmtime) if candidates else None


def main(argv=None):
    ap = argparse.ArgumentParser(description="只读检查内参和坐标传递，不连接机械臂")
    ap.add_argument("result_json", nargs="?", help="本次识别的 result.json；缺省找最近一次")
    ap.add_argument("--config", default=os.path.join(HERE, "config_elfin.json"))
    ap.add_argument("--calib", default=os.path.join(HERE, "eye_to_hand.json"))
    args = ap.parse_args(argv)
    result_path = args.result_json or latest_result()
    if not result_path or not os.path.isfile(result_path):
        print("找不到 result.json，请把本次识别结果路径放在命令后面")
        return 1
    result_path = os.path.abspath(result_path)
    folder = os.path.dirname(result_path)
    result = read_json(result_path)
    print("=" * 68)
    print("1. 本次识别文件")
    print(result_path)
    print("result.image_size =", result.get("image_size"))
    for filename in ("original_frame.png", "mask_binary.png", "depth_raw.png"):
        print("%-20s = %s" % (filename, png_size(os.path.join(folder, filename))))

    print("\n2. 本次实际保存的内参（点云反投影的来源）")
    params_path = os.path.join(folder, "camera_params.json")
    if not os.path.isfile(params_path):
        print("缺失:", params_path)
        return 2
    rgb = read_json(params_path).get("rgb", {})
    print("内参声明尺寸 = %s x %s" % (rgb.get("width"), rgb.get("height")))
    print("fx=%s fy=%s cx=%s cy=%s" % tuple(
        rgb.get(k) for k in ("fx", "fy", "cx", "cy")))
    print("intrinsics_source =", rgb.get("intrinsics_source", "旧文件未记录"))
    image_size = result.get("image_size")
    if image_size and rgb.get("width") and rgb.get("height"):
        sx = float(image_size[0]) / float(rgb["width"])
        sy = float(image_size[1]) / float(rgb["height"])
        print("图像尺寸/内参尺寸: scale_x=%.6f scale_y=%.6f" % (sx, sy))
        if abs(sx - sy) > 1e-6:
            print("[警告] 非等比换算：必须核对导出点云时是否用了缩放后的 fx/fy/cx/cy")
        elif abs(sx - 1.0) > 1e-6:
            print("[提示] 等比缩放：点云必须使用同步缩放后的内参")
        else:
            print("[正常] 图像尺寸与内参声明尺寸一致，无二次缩放")
    try:
        fx, fy = float(rgb["fx"]), float(rgb["fy"])
        if abs(fx - fy) / max(fx, fy) > 0.10:
            print("[异常] fx/fy 差异超过10%，疑似昨天的342.5/456.7伪内参")
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        print("[异常] 内参数值不完整")

    print("\n3. 坐标传递复算")
    xyz_cam = load_mask_center_3d(result_path)
    calib_data = read_json(args.calib)
    xyz_base = EyeToHandCalib.from_dict(calib_data).transform_point(xyz_cam)
    print("相机系 P_cam (m) =", ["%.6f" % v for v in xyz_cam])
    print("基座系 P_base(m) =", ["%.6f" % v for v in xyz_base])
    print("手眼外参生成信息 =", calib_data.get("_meta", {}))
    print("手眼平移 t(m) =", calib_data.get("translation"))

    print("\n4. 发布器实际保存的目标")
    source_real = os.path.realpath(result_path)
    found = False
    for name in ("pending_target.json", "pending_target.working.json",
                 "pending_target.done.json"):
        path = os.path.join(HERE, name)
        if not os.path.isfile(path):
            continue
        payload = read_json(path)
        print(name, "source_result =", payload.get("source_result"))
        print("  target_cam_m  =", payload.get("target_cam_m"))
        print("  target_base_m =", payload.get("target_base_m"))
        if payload.get("source_result") and os.path.realpath(payload["source_result"]) == source_real:
            found = True
            saved = payload.get("target_base_m", [])
            if len(saved) == 3:
                error = [(float(saved[i]) - xyz_base[i]) * 1000 for i in range(3)]
                print("  与本次复算差(mm) =", ["%.3f" % v for v in error])
    if not found:
        print("未找到同一 result 的发布记录；请先在 GUI 点发送目标")

    print("\n5. 当前高度配置")
    geometry = get_grasp_geometry(read_json(args.config))
    for key, value in geometry.items():
        print("%s = %s" % (key, value))
    print("=" * 68)
    print("判读：先看第1/2节是否同尺寸、同内参；再看第3/4节坐标是否一致。")
    print("若到这里都一致，而实物仍偏，才继续查外参/TCP，禁止直接加固定X/Y补偿。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
