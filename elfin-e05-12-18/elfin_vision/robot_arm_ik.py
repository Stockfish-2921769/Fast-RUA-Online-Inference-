#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""robot_arm_ik.py 兼容垫片（elfin_vision 专用）。

v7 的 diagnose_depth.py 等 Debug 工具 `from robot_arm_ik import ...`；
原版 robot_arm_ik.py 的解析 IK 与工作空间检查是 **CS63 专属**，不适用
Elfin E05。本垫片：
  * EyeToHandCalib —— 与 v7 逐式一致的手眼变换（品牌无关）
  * check_workspace —— 不再按 CS63 限值判断，恒通过并附说明
    （Elfin 的可达性由控制器对 MoveL 的拒绝/报错负责）

如需原始实现见 艾力特开发程序/本地的文件/335_medicine_box_app_v7/。
"""

from __future__ import annotations


class EyeToHandCalib(object):
    """相机系 → 机器人基座系刚体变换（与 v7 实现等价，纯标准库）。"""

    def __init__(self, T):
        self.T = [list(map(float, row)) for row in T]

    @classmethod
    def from_identity(cls):
        return cls([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])

    @classmethod
    def from_dict(cls, d):
        if "rotation" in d and "translation" in d:
            R, t = d["rotation"], d["translation"]
            T = [[float(R[0][0]), float(R[0][1]), float(R[0][2]), float(t[0])],
                 [float(R[1][0]), float(R[1][1]), float(R[1][2]), float(t[1])],
                 [float(R[2][0]), float(R[2][1]), float(R[2][2]), float(t[2])],
                 [0.0, 0.0, 0.0, 1.0]]
        elif "matrix" in d:
            T = d["matrix"]
        else:
            raise ValueError("标定文件需要 rotation+translation 或 matrix 字段")
        return cls(T)

    def transform_point(self, xyz):
        x, y, z = float(xyz[0]), float(xyz[1]), float(xyz[2])
        T = self.T
        return [T[0][0] * x + T[0][1] * y + T[0][2] * z + T[0][3],
                T[1][0] * x + T[1][1] * y + T[1][2] * z + T[1][3],
                T[2][0] * x + T[2][1] * y + T[2][2] * z + T[2][3]]


def check_workspace(xyz_robot):
    """v7 原版按 CS63 工作空间校验；Elfin E05 无此限值表，恒通过。

    返回 (ok, messages)：ok 恒 True，messages 附说明。
    真正的可达性由 Elfin 控制器对 MoveL 的应答负责（不可达会返回错误码，
    elfin_point_controller 会打印控制器自己的解释）。
    """
    return True, ["跳过工作空间检查：CS63 限值不适用于 Elfin E05"
                  "（可达性由 Elfin 控制器判定）"]
