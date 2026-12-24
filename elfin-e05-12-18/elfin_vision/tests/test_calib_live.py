# -*- coding: utf-8 -*-
"""calib_live 的离线验证（键盘映射/点动限幅/扫掠表/棋盘叠加/记录格式）。

不需要相机与机器人（pyorbbecsdk/elfin 均为 main() 内惰性导入）。

用法::

    python tests/test_calib_live.py
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
VISION = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(VISION, "tools"))

from calib_live import (                     # noqa: E402
    MAX_JOG_DEG, STEPS_DEG, SWEEP_DELTAS, append_record, draw_board_overlay,
    handle_key, jog_target, load_records,
)

PASSED = []


def check(name, condition, detail=""):
    if not condition:
        raise AssertionError("FAILED: %s %s" % (name, detail))
    PASSED.append(name)
    print("  ok  %s" % name)


def synth_board(w, h, sq):
    """合成 10x7 方格棋盘（内角点 9x6），中灰底 + 黑白格。

    背景不能是纯黑：黑色格会与背景粘连，角点检测反而失败。
    """
    img = np.full((h, w, 3), 128, np.uint8)
    for r in range(7):
        for c in range(10):
            value = 0 if (r + c) % 2 else 255
            cv2.rectangle(img, (60 + c * sq, 60 + r * sq),
                          (60 + (c + 1) * sq - 1, 60 + (r + 1) * sq - 1),
                          (value, value, value), -1)
    return img


def main():
    print("[1] 键盘映射（handle_key 纯函数，不修改 state）")
    st = {"axis": 2, "step_idx": 2}
    a, v = handle_key(st, ord("w"))
    check("w=+步长", a == "jog" and v == 5.0)
    a, v = handle_key(st, ord("s"))
    check("s=-步长", a == "jog" and v == -5.0)
    a, v = handle_key(st, ord("d"))
    check("d=下一轴", a == "axis" and v == 3)
    a, v = handle_key(st, ord("a"))
    check("a=上一轴", a == "axis" and v == 1)
    a, v = handle_key({"axis": 5, "step_idx": 0}, ord("d"))
    check("J6 之后环回 J1", a == "axis" and v == 0)
    a, v = handle_key(st, ord("1"))
    check("数字键跳轴", a == "axis" and v == 0)
    a, v = handle_key({"axis": 0, "step_idx": 0}, ord("x"))
    check("x=步长增大", a == "step" and v == 1)
    a, v = handle_key({"axis": 0, "step_idx": len(STEPS_DEG) - 1}, ord("x"))
    check("步长钳上限", a == "step" and v == len(STEPS_DEG) - 1)
    a, v = handle_key({"axis": 0, "step_idx": 0}, ord("z"))
    check("z=步长钳下限", a == "step" and v == 0)
    check("空格=采样", handle_key(st, ord(" "))[0] == "sample")
    check("g=扫掠", handle_key(st, ord("g"))[0] == "sweep")
    check("p=打印", handle_key(st, ord("p"))[0] == "print")
    check("h=帮助", handle_key(st, ord("h"))[0] == "help")
    check("q=退出", handle_key(st, ord("q"))[0] == "quit")
    check("Esc=退出", handle_key(st, 27)[0] == "quit")
    check("未知键忽略", handle_key(st, ord("k"))[0] is None)
    check("state 未被修改", st == {"axis": 2, "step_idx": 2})

    print("[2] 点动目标与限幅（jog_target）")
    tgt = jog_target([0.0] * 6, 2, 5.0)
    check("目标只有选中轴变化", tgt[2] == 5.0 and sum(tgt) == 5.0)
    try:
        jog_target([0.0] * 6, 6, 5.0)
        ok = False
    except ValueError:
        ok = True
    check("轴号越界抛错", ok)
    try:
        jog_target([0.0] * 6, 0, MAX_JOG_DEG + 1.0)
        ok = False
    except ValueError:
        ok = True
    check("单次超上限抛错", ok)
    check("步长表恒≤上限", max(STEPS_DEG) <= MAX_JOG_DEG)

    print("[3] 扫掠表（与 collect 的 auto_sweep 一致）")
    check("13 个姿态", len(SWEEP_DELTAS) == 13)
    check("首项为种子", SWEEP_DELTAS[0] == [0] * 6)
    check("单关节增量≤20°", all(abs(v) <= 20 for d in SWEEP_DELTAS for v in d))

    print("[4] 棋盘叠加检测（合成图，覆盖降采样/原尺寸两条路径）")
    img = synth_board(1280, 960, 80)
    out, ok1 = draw_board_overlay(img.copy(), (9, 6))
    check("1280 宽（降采样路径）可检出", ok1)
    check("叠加不改变图像尺寸", out.shape == img.shape)
    _, ok2 = draw_board_overlay(synth_board(640, 480, 40), (9, 6))
    check("640 宽（原尺寸路径）可检出", ok2)
    _, ok3 = draw_board_overlay(np.zeros((480, 640, 3), np.uint8), (9, 6))
    check("空白图不误检", not ok3)

    print("[5] 采样记录与 collect 同格式")
    tmp = tempfile.mkdtemp()
    try:
        check("空目录读到空表", load_records(tmp) == [])
        recs = load_records(tmp)
        fake = np.zeros((480, 640, 3), np.uint8)
        idx = append_record(tmp, recs, fake,
                            [300.0, -100.0, 200.0, 180.0, 0.0, 0.0])
        check("首条编号 1 并存图", idx == 1
              and os.path.exists(os.path.join(tmp, "frame_01.png")))
        idx = append_record(tmp, recs, fake,
                            [310.0, -90.0, 210.0, 180.0, 0.0, 0.0])
        check("编号连续 2", idx == 2)
        reread = load_records(tmp)
        check("重读条数 2", len(reread) == 2)
        check("字段与 collect 一致",
              set(reread[0].keys()) == {"image", "pose"}
              and reread[0]["pose"] == [300.0, -100.0, 200.0, 180.0, 0.0, 0.0])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print("\n共 %d 项检查通过" % len(PASSED))
    print("ALL PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
