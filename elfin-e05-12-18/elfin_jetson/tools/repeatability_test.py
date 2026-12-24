#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""机械臂重复性 / IK 一致性 / 路径一致性 综合测试（问题1 的完整答案）。

三个实验（可分别跳过）::

    A. 同起点终点重复性   —— 同一 MoveJ(home)→MoveL(target) 循环 N 次，
       统计终点关节角/位姿散布 → 回答"重复精度 + IK 结果是否确定"
    B. 异起点支路一致性   —— 从多个不同起点姿态 MoveL 到同一目标，
       比对最终关节角 → 回答"IK 是否多解（选支是否随起点变化）"
    C. 路径一致性         —— 运动中高频采样关节角，把每次运行的
       关节-时间曲线按时间归一重采样后逐点比对 → 回答"路径是否一致"

用法::

    python3 tools/repeatability_test.py                     # 全默认（见下）
    python3 tools/repeatability_test.py --runs 20 --path-runs 8
    python3 tools/repeatability_test.py --target 350,-50,250,180,0,90
    python3 tools/repeatability_test.py --tests A,C         # 只跑 A 和 C

默认约定（保证安全）：
  * 起点 = 脚本启动时的关节角；home = 起点 + J1 -10°（--home-offset 改）
  * MoveL 目标 = 启动时的 TCP 位姿（即回到原位，--target 可显式指定）
    ⇒ 所有运动都发生在"启动位姿附近、用户已确认安全"的区域内
  * 速度比例 20%、MoveJ 15°/s、MoveL 30mm/s（均可调）
报告：控制台摘要 + JSON 存 reports/。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from elfin import ElfinRobot, ElfinError            # noqa: E402

DEFAULT_VARIANT_DELTAS = [                          # 实验 B 的起点变体（相对 home）
    [0, 10, 0, 0, 0, 0],
    [0, 0, -10, 0, 0, 0],
    [0, 0, 0, 0, 15, 0],
]
CURVE_BINS = 50                                     # 路径曲线归一重采样点数


# ---------------------------------------------------------------------------
# 统计工具（纯标准库）
# ---------------------------------------------------------------------------
def _mean(xs):
    return sum(xs) / len(xs)


def _std(xs):
    m = _mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / max(1, len(xs) - 1))


def _spread(xs):
    return max(xs) - min(xs)


def _fmt(v, nd=3):
    return ("%." + str(nd) + "f") % v


def series_stats(runs):
    """runs: [[6 关节], ...] → 每轴 {std, spread} + 全场最大 spread。"""
    per_joint = []
    for j in range(6):
        xs = [r[j] for r in runs]
        per_joint.append({"std": _std(xs), "spread": _spread(xs), "mean": _mean(xs)})
    max_spread = max(p["spread"] for p in per_joint)
    return per_joint, max_spread


def resample_curve(samples, bins=CURVE_BINS):
    """samples: [(t, [6 joints]), ...] → 按时间归一 [0,1] 重采样为 bins×6。"""
    if not samples:
        return None
    t0, t1 = samples[0][0], samples[-1][0]
    if t1 - t0 < 1e-6:
        return [list(samples[0][1]) for _ in range(bins)]
    out = []
    for b in range(bins):
        f = b / (bins - 1) * (t1 - t0) + t0
        # 找到 f 所在区间做线性插值
        k = 0
        while k < len(samples) - 2 and samples[k + 1][0] < f:
            k += 1
        ta, ja = samples[k]
        tb, jb = samples[k + 1]
        ratio = (f - ta) / (tb - ta) if tb > ta else 0.0
        out.append([a + (bb - a) * ratio for a, bb in zip(ja, jb)])
    return out


def curve_consistency(curves):
    """curves: [bins×6, ...] → 每轴逐点 std 的最大值（路径一致性指标）。"""
    n = len(curves)
    bins = len(curves[0])
    per_joint_max_std = []
    for j in range(6):
        worst = 0.0
        for b in range(bins):
            xs = [curves[i][b][j] for i in range(n)]
            worst = max(worst, _std(xs))
        per_joint_max_std.append(worst)
    return per_joint_max_std, max(per_joint_max_std)


# ---------------------------------------------------------------------------
# 运动与采样
# ---------------------------------------------------------------------------
def move_and_record(robot, target, mover, sample_interval):
    """执行一次运动并在运动中采样关节角。mover: 发起运动的回调（wait=False）。

    返回 [(t, joints), ...]（t 相对运动开始）。
    """
    samples = []
    mover(target)                                   # wait=False 发起
    t0 = time.monotonic()
    deadline = t0 + robot.wait_timeout
    settle = 0
    while time.monotonic() < deadline:
        status = robot.read_status()
        joints = robot.read_joints()
        samples.append((time.monotonic() - t0, joints))
        if not status.moving:
            settle += 1
            if settle >= 2:                         # 连续两拍静止才算完成
                break
        else:
            settle = 0
        time.sleep(sample_interval)
    robot.wait_motion_done()                        # 统一异常/边界处理
    return samples


# ---------------------------------------------------------------------------
# 三个实验
# ---------------------------------------------------------------------------
def test_a_same_start(robot, home, target_pose, runs, cfg):
    """A. 同起点循环：MoveJ(home) → MoveL(target) → 记录终点关节/位姿。"""
    print("\n[实验 A] 同起点终点重复性（%d 次循环）" % runs)
    joint_runs, pose_runs, durations = [], [], []
    for i in range(runs):
        robot.move_joint(home, speed=cfg["jog_speed"])
        t0 = time.monotonic()
        robot.move_line(target_pose, speed=cfg["line_speed"])
        durations.append(time.monotonic() - t0)
        joint_runs.append(list(robot.read_joints()))
        pose_runs.append(list(robot.read_pose()))
        print("  run %2d/%d  终点关节 %s" % (i + 1, runs,
              " ".join(_fmt(v, 2) for v in joint_runs[-1])))

    jstats, jmax = series_stats(joint_runs)
    pstats = []
    for k in range(6):                              # 位姿各分量
        xs = [p[k] for p in pose_runs]
        pstats.append({"std": _std(xs), "spread": _spread(xs)})
    pos_spread = max(p["spread"] for p in pstats[:3])       # XYZ mm
    rot_spread = max(p["spread"] for p in pstats[3:])       # RPY °
    print("  → 关节角散布(°): 每轴 %s | 最大 %.4f°"
          % (" ".join(_fmt(p["spread"], 3) for p in jstats), jmax))
    print("  → TCP 位姿散布: XYZ 最大 %.3f mm | RPY 最大 %.3f°"
          % (pos_spread, rot_spread))
    print("  → 运动时长: 均值 %s s, 散布 %s s"
          % (_fmt(_mean(durations), 2), _fmt(_spread(durations), 2)))
    verdict = ("确定（散布在伺服噪声量级）" if jmax < 0.05
               else ("基本确定（%.3f°）" % jmax if jmax < 1.0
                     else "存在变化（>1°，观察是否多支）" % jmax))
    print("  → 结论: 同起点 IK/终点 %s" % verdict)
    return {"runs": runs, "joint_stats": jstats, "pose_stats": pstats,
            "joint_max_spread_deg": jmax, "xyz_max_spread_mm": pos_spread,
            "rpy_max_spread_deg": rot_spread,
            "duration_mean_s": _mean(durations),
            "duration_spread_s": _spread(durations), "verdict": verdict,
            "final_joints": joint_runs[-1]}


def test_b_multistart(robot, home, target_pose, variant_deltas, cfg):
    """B. 异起点：不同起点 MoveL 同一目标，比对最终关节角（IK 选支行为）。"""
    print("\n[实验 B] 异起点 IK 支路一致性（%d 个起点）" % (len(variant_deltas) + 1))
    results = []
    starts = [("home", list(home))] + [
        ("V%d%s" % (i + 1, d), [h + dv for h, dv in zip(home, d)])
        for i, d in enumerate(variant_deltas)]
    for name, start in starts:
        robot.move_joint(start, speed=cfg["jog_speed"])
        robot.move_line(target_pose, speed=cfg["line_speed"])
        joints = list(robot.read_joints())
        results.append({"start": name, "start_joints": start,
                        "final_joints": joints})
        print("  起点 %-10s → 终点关节 %s" % (name,
              " ".join(_fmt(v, 2) for v in joints)))

    base = results[0]["final_joints"]
    print("  → 与 home 起点终点差(°):")
    for r in results[1:]:
        diffs = [abs(a - b) for a, b in zip(r["final_joints"], base)]
        r["max_diff_vs_home_deg"] = max(diffs)
        print("     %-10s 每轴 %s | 最大 %.3f°" % (r["start"],
              " ".join(_fmt(d, 2) for d in diffs), max(diffs)))
    all_max = max(r.get("max_diff_vs_home_deg", 0.0) for r in results)
    verdict = ("单一支路（各起点终点一致）" if all_max < 1.0
               else "存在多支/选支随起点变化（最大 %.2f°）" % all_max)
    print("  → 结论: %s" % verdict)
    return {"results": results, "max_diff_deg": all_max, "verdict": verdict}


def test_c_path(robot, home, target_pose, runs, cfg):
    """C. 路径一致性：运动中采样，关节-时间曲线归一比对。"""
    print("\n[实验 C] 路径一致性（%d 次采样运行，~%dHz）"
          % (runs, int(1.0 / cfg["sample_interval"])))
    curves, durations = [], []
    for i in range(runs):
        robot.move_joint(home, speed=cfg["jog_speed"])
        samples = move_and_record(
            robot, target_pose,
            lambda t: robot.move_line(t, speed=cfg["line_speed"], wait=False),
            cfg["sample_interval"])
        curve = resample_curve(samples)
        if curve:
            curves.append(curve)
            durations.append(samples[-1][0])
        print("  run %2d/%d  采样 %d 点, 历时 %s s"
              % (i + 1, runs, len(samples), _fmt(samples[-1][0], 2)))

    if len(curves) < 2:
        print("  ⚠️ 有效曲线不足，跳过比对")
        return None
    per_joint, worst = curve_consistency(curves)
    print("  → 每轴路径曲线最大逐点 std(°): %s | 全场最大 %.4f°"
          % (" ".join(_fmt(v, 4) for v in per_joint), worst))
    print("  → 运动时长散布: %s s（时长本身漂移会让归一曲线略差）"
          % _fmt(_spread(durations), 3))
    verdict = ("路径高度一致" if worst < 0.1
               else ("路径基本一致（%.3f°）" % worst if worst < 1.0
                     else "路径存在明显差异（%.2f°）" % worst))
    print("  → 结论: %s" % verdict)
    return {"runs": len(curves), "per_joint_max_std_deg": per_joint,
            "worst_std_deg": worst, "duration_spread_s": _spread(durations),
            "verdict": verdict}


# ---------------------------------------------------------------------------
def main(argv=None):
    parser = argparse.ArgumentParser(
        description="机械臂重复性/IK一致性/路径一致性 综合测试")
    parser.add_argument("--config", default=os.path.join(ROOT, "config.json"))
    parser.add_argument("--tests", default="A,B,C", help="要跑的实验，如 A,C")
    parser.add_argument("--runs", type=int, default=10, help="实验A循环次数")
    parser.add_argument("--path-runs", type=int, default=5, help="实验C采样次数")
    parser.add_argument("--variants", type=int, default=3,
                        help="实验B起点变体数(0=仅home)")
    parser.add_argument("--variant-deltas",
                        default=";".join(",".join(str(v) for v in d)
                                         for d in DEFAULT_VARIANT_DELTAS),
                        help="实验B变体关节增量，分号分组")
    parser.add_argument("--target", default=None,
                        help="MoveL 目标 X,Y,Z,RX,RY,RZ (mm/°)；默认=启动位姿")
    parser.add_argument("--home", default=None,
                        help="home 关节角 J1..J6 (°)；默认=启动关节角+J1-10")
    parser.add_argument("--home-offset", default="-10",
                        help="默认 home 的 J1 偏移（度），配合默认 home 用")
    parser.add_argument("--jog-speed", type=float, default=15.0)
    parser.add_argument("--line-speed", type=float, default=30.0)
    parser.add_argument("--override", type=int, default=None,
                        help="速度比例；默认取 config 的 override_percent")
    parser.add_argument("--sample-interval", type=float, default=0.03,
                        help="实验C采样间隔秒")
    parser.add_argument("--max-step-mm", type=float, default=None,
                        help="临时放宽单次直线位移上限 mm（仅本测试生效，"
                             "不改 config；末端半径大时 J1 弧长可能超默认 100）")
    parser.add_argument("--yes", action="store_true", help="跳过确认")
    parser.add_argument("--out", default=None, help="报告 JSON 路径")
    args = parser.parse_args(argv)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    with open(args.config, "r", encoding="utf-8") as f:
        config = json.load(f)
    override = args.override if args.override is not None \
        else int(config.get("motion", {}).get("override_percent", 20))
    cfg = {"jog_speed": args.jog_speed, "line_speed": args.line_speed,
           "sample_interval": args.sample_interval}

    robot = ElfinRobot(config)
    robot.connect(power_on=True, enable=True)
    robot.set_override(override)

    start_joints = list(robot.read_joints())
    start_pose = list(robot.read_pose())
    home = ([float(v) for v in args.home.split(",")] if args.home
            else [j + (float(args.home_offset) if k == 0 else 0.0)
                  for k, j in enumerate(start_joints)])
    target = ([float(v) for v in args.target.split(",")] if args.target
              else start_pose)
    variant_deltas = []
    if args.variants > 0:
        all_deltas = [[float(v) for v in grp.split(",")]
                      for grp in args.variant_deltas.split(";")]
        variant_deltas = all_deltas[:args.variants]

    # 预估单次 MoveL 距离（home 偏移引起的末端弧长；粗估但够用）
    radius = math.hypot(target[0], target[1])
    arc = radius * math.radians(abs(float(args.home_offset)))
    if args.max_step_mm is not None:
        robot.max_step_mm = float(args.max_step_mm)
        print("ℹ️  本轮临时 max_step_mm = %.0f（仅本次测试）" % robot.max_step_mm)
    elif arc > robot.max_step_mm:
        print("⚠️  预计单次 MoveL 距离 ≈ %.0f mm（末端半径 %.0f × %.0f°），"
              "超过当前上限 %.0f mm——会像刚才一样被拦。" 
              % (arc, radius, abs(float(args.home_offset)), robot.max_step_mm))
        print("    处理：加 --max-step-mm %.0f，或减小 --home-offset，"
              "或把末端收得更靠近基座。" % (arc * 1.5))
    plan = [
        "实验: %s" % args.tests.upper(),
        "预计单次 MoveL ≈ %.0f mm（上限 %.0f）" % (arc, robot.max_step_mm),
        "home 关节角: %s" % ["%.2f" % v for v in home],
        "MoveL 目标:  %s (mm/°)" % ["%.1f" % v for v in target],
        "起点变体(B): %d 个 %s" % (len(variant_deltas), variant_deltas),
        "循环: A×%d  C×%d | 速度: MoveJ %.0f°/s MoveL %.0fmm/s 比例 %d%%"
        % (args.runs, args.path_runs, args.jog_speed, args.line_speed, override),
        "结束动作: 回到启动关节角",
    ]
    print("=" * 64)
    print("重复性测试计划（所有运动都在启动位姿附近）")
    for line in plan:
        print("  " + line)
    if not args.yes and sys.stdin.isatty():
        try:
            if input("确认开始？[yes/N] ").strip().lower() not in ("y", "yes"):
                robot.disconnect()
                print("已退出")
                return 1
        except EOFError:
            pass

    tests = {t.strip().upper() for t in args.tests.split(",")}
    report = {"started": time.strftime("%Y-%m-%dT%H:%M:%S"),
              "home_joints": home, "target_pose": target,
              "override_percent": override, "config": args.config}
    error = None
    try:
        if "A" in tests:
            report["A_same_start"] = test_a_same_start(
                robot, home, target, args.runs, cfg)
        if "B" in tests and (args.variants >= 0):
            report["B_multistart"] = test_b_multistart(
                robot, home, target, variant_deltas, cfg)
        if "C" in tests:
            report["C_path"] = test_c_path(
                robot, home, target, args.path_runs, cfg)
    except (ElfinError, Exception) as exc:           # noqa: BLE001
        error = "%s: %s" % (type(exc).__name__, exc)
        print("\n❌ 测试中断: %s" % error)
        try:
            robot.stop()
        except Exception:                            # noqa: BLE001
            pass
    finally:
        try:
            robot.move_joint(start_joints, speed=args.jog_speed)  # 回启动位
        except Exception:                            # noqa: BLE001
            pass
        robot.disconnect()

    report["error"] = error
    out = args.out or os.path.join(
        ROOT, "reports", "repeatability_%s.json"
        % time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print("\n报告已存 %s" % out)
    return 0 if error is None else 2


if __name__ == "__main__":
    sys.exit(main())
