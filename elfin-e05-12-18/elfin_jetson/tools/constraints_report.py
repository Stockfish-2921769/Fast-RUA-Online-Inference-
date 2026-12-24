#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""机械臂运动限制条件报告：已有什么 / 能加什么 / 加不了什么。

用法::

    python3 tools/constraints_report.py               # 离线：按 config 报告
    python3 tools/constraints_report.py --live        # 连真机核对当前值

背景：本项目架构（ADR-004）下 IK 与轨迹规划在 Elfin 控制器固件内，
上位机只发终点。因此限制分三层：上位机库拦截（elfin_jetson）、
控制器固件（安全配置/碰撞/急停回路）、应用层（elfin_point_controller）。
"""

from __future__ import annotations

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

BAR = "=" * 70
SUB = "-" * 70


def _kv(k, v):
    print("    %-26s %s" % (k, v))


def report_offline(config):
    motion = config.get("motion", {})
    limits = config.get("limits", {})

    print(BAR)
    print("一、已经生效的限制")
    print(BAR)
    print("\n[1.1 上位机库拦截]（elfin_jetson，指令下发前拒绝，代码级）")
    _kv("关节限位 joint_min/max", limits.get("joint_min", "?"))
    _kv("", limits.get("joint_max", "?"))
    _kv("单步关节变化 max_step_deg", "%.0f°" % motion.get("max_step_deg", 0))
    _kv("单步直线位移 max_step_mm", "%.0f mm" % motion.get("max_step_mm", 0))
    _kv("速度上限 max_speed_joint", "%.0f°/s" % motion.get("max_speed_joint", 0))
    _kv("速度上限 max_speed_line", "%.0f mm/s" % motion.get("max_speed_line", 0))
    _kv("全局速度比例 override", "%d%%（config 默认，运行时可调）"
        % motion.get("override_percent", 0))
    box = (limits.get("cartesian_min"), limits.get("cartesian_max"))
    _kv("笛卡尔工作区盒 cartesian", "未启用（null）" if box[0] is None
        else "%s ~ %s mm" % (box[0], box[1]))
    _kv("运动门禁", "急停/安全保护停止/报警/未使能/未上电 → 拒绝下发任何运动")

    print("\n[1.2 控制器固件]（Elfin 控制器自身，运动中强制执行）")
    _kv("安全空间/碰撞等级", "由网页端 http://<IP>/dist 的安全配置管理")
    _kv("碰撞检测", "控制器内建（触发即停，状态机可见）")
    _kv("急停回路", "独立实体按钮，双通道硬件级（最高优先级）")
    _kv("软停 GrpStop", "上位机可发，毫秒级停止当前运动")

    print("\n[1.3 应用层]（elfin_point_controller，视觉指向应用）")
    _kv("旧标定防呆", "eye_to_hand.json robot!=elfin_e05 → 拒发目标")
    _kv("交互确认", "终端运行需输入 yes 才执行（无人值守可关）")
    _kv("悬停逻辑", "只到目标上方 standoff 米处，不直接接触")

    print("\n" + BAR)
    print("二、可以增加的限制（按落地难度排序）")
    print(BAR)
    print("""
[2.1 ✅ 立即可用——改 config.json 即生效，库已实现]
    · 笛卡尔工作区盒    limits.cartesian_min/max 填 [x,y,z] 后，
      直线运动目标点出盒即拒（当前为 null 未启用）
      例: "cartesian_min": [150, -250, 50], "cartesian_max": [550, 250, 450]
    · 收紧单步量/速度   motion.max_step_mm / max_speed_* / override_percent
    · 以上改动对 MoveJ/MoveL 均生效，mock 测试可离线验证

[2.2 ✅ 立即可用——应用层组合]
    · 路径形状约束      MoveL 链 + blend 平滑半径拼"途经点"路线
                      （如：先到上方→垂直下插，publish 的 top 模式即此法）
    · 负载限制          SetPayload（协议 §3.34 + 官方 SDK 均有），动力学保护

[2.3 ⚠️ 需真机探测——命令存在但细节未证]
    · 固件级安全空间    SetAcsSafeSpaceLimit（关节角安全范围）/
      SetPcsSafeSpaceLimit（空间安全范围）：仅在协议索引出现
      （"Set angle/ space safety range"），旧版协议正文无参数格式、
      官方 Python SDK 未封装、V6 固件是否支持未知。
      做法：真机发一条探测命令看应答，能通再封装进库（含 mock 回归）
    · 碰撞等级调整      SetCollideLevel（SDK V1.0.3.0+ 有封装），灵敏度可调

[2.4 ⚠️ 软引导——无硬保证]
    · IK 支路引导       WayPoint 命令的参考关节角(acs)可影响控制器
      选支；能否如愿取决于固件行为，需 repeatability_test 实验B 的
      真机结论佐证（多支→引导有价值；单支→无需引导）
""")

    print(BAR)
    print("三、当前架构下加不了的限制（除非重开路线 B / MoveIt）")
    print(BAR)
    print("""
[3.1 避障 / 自动绕行规划]
    IK 与插补在控制器固件内，上位机无运动学模型、无插补权，
    无法做"看见障碍→重新规划路径"。需要则回到 MoveIt 路线 B
    （ADR-004 的架构决策，需重新立项评估）。

[3.2 任意路径形状]
    MoveL=直线、MoveJ=关节插补、MoveC=圆弧（协议有、库未封装），
    三者之外没有自由曲线；密集途经点只能"近似"想要的形状。

[3.3 IK 支路硬约束（如"强制肘部朝上"）]
    选支发生在控制器内部，上位机只有种子影响力（2.4），
    没有"解不合意就拒绝重解"的权限。

[3.4 力控 / 柔顺约束]
    控制器有力控特性但走力传感器专项通道，与当前 10003 命令栈
    不是一层（SDK 有 SetFT* 族，未纳入本项目范围）。
""")


def report_live(config):
    sys.path.insert(0, ROOT)
    from elfin import ElfinRobot
    robot = ElfinRobot(config)
    robot.connect(power_on=False, enable=False)
    print("\n" + SUB)
    print("[--live 真机核对]")
    _kv("当前关节角", ["%.2f" % v for v in robot.read_joints()])
    _kv("当前位姿", ["%.1f" % v for v in robot.read_pose()])
    _kv("当前速度比例", "%d%%" % robot.read_override())
    _kv("状态", robot.read_status().summary())
    robot.disconnect()


def main(argv=None):
    parser = argparse.ArgumentParser(description="运动限制条件报告")
    parser.add_argument("--config", default=os.path.join(ROOT, "config.json"))
    parser.add_argument("--live", action="store_true",
                        help="连真机核对当前值（只读，不动臂）")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    with open(args.config, "r", encoding="utf-8") as f:
        config = json.load(f)
    print("Elfin E05 运动限制条件报告 · 生成于 %s · 架构: ADR-004"
          % __import__("time").strftime("%Y-%m-%d %H:%M"))
    report_offline(config)
    if args.live:
        report_live(config)
    print(BAR)
    return 0


if __name__ == "__main__":
    sys.exit(main())
