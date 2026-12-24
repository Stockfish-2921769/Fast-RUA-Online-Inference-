#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""只读验证 Elfin TCP_1，不自动运动、不写入控制器 TCP 参数。

快速回读（在 Jetson 的 elfin_vision 目录执行）：
    python3 verify_tcp.py read

四点复算对比：
    python3 verify_tcp.py four-point

四点复算步骤：
1. 在示教器把当前 TCP 切到系统默认法兰 TCP（默认名称 TCP）。
2. 固定一个尖点，人工低速点动，让同一个实物工具点在四种明显不同的
   姿态下对准该尖点；每次停稳后按 Enter，程序只读取当前法兰位姿。
3. 程序调用控制器 CalTcp4P 复算 TCP 位置，与已保存的 TCP_1 比较。

注意：CalTcp4P 只做计算，本脚本不调用 ConfigTCP/SetCurTCP/MoveJ/MoveL。
四点法主要验证 TCP 位置，不能单独证明工具坐标方向正确；通过后仍应切回
TCP_1，低速做实物旋转观察。默认 2 mm 是本次抓取联调阈值，不是厂商指标。
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CONFIG = os.path.join(HERE, "config_elfin.json")
SCREENSHOT_TCP1 = [43.5, 43.5, 174.5, 0.0, 0.0, 0.0]


def load_elfin(cfg):
    """定位同级 elfin_jetson 工程；独立实现以便单文件上传到 Jetson。"""
    home = os.path.abspath(os.path.join(
        HERE, os.environ.get("ELFIN_HOME", cfg.get("elfin_home", "../elfin_jetson"))))
    if not os.path.isdir(home):
        raise VerificationError(
            "找不到 elfin_jetson 工程目录: %s；请检查 config_elfin.json 的 elfin_home。"
            % home)
    if home not in sys.path:
        sys.path.insert(0, home)
    from elfin import ElfinRobot  # noqa: E402
    return ElfinRobot


class VerificationError(RuntimeError):
    """验证前置条件不满足或控制器返回数据异常。"""


def as_six(values, label):
    """把控制器返回值转换为六个有限浮点数。"""
    try:
        result = [float(v) for v in values]
    except (TypeError, ValueError) as exc:
        raise VerificationError("%s 含非数值字段: %r" % (label, values)) from exc
    if len(result) != 6 or not all(math.isfinite(v) for v in result):
        raise VerificationError("%s 应为六个有限数值，实际为: %r" % (label, values))
    return result


def max_abs_delta(a, b):
    """两个六参数数组的最大逐项绝对差。"""
    if len(a) != 6 or len(b) != 6:
        raise ValueError("只支持六参数数组")
    return max(abs(x - y) for x, y in zip(a, b))


def rpy_to_matrix(rpy):
    """RPY（度）转旋转矩阵，约定 R=Rz(yaw)*Ry(pitch)*Rx(roll)。"""
    roll, pitch, yaw = [math.radians(v) for v in rpy]
    sr, cr = math.sin(roll), math.cos(roll)
    sp, cp = math.sin(pitch), math.cos(pitch)
    sy, cy = math.sin(yaw), math.cos(yaw)
    return [
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ]


def rotation_angle_deg(pose_a, pose_b):
    """两个位姿之间的三维相对旋转角，避免直接相减 RPY 的跳变问题。"""
    ra = rpy_to_matrix(pose_a[3:6])
    rb = rpy_to_matrix(pose_b[3:6])
    trace = sum(ra[k][i] * rb[k][i] for i in range(3) for k in range(3))
    cosine = max(-1.0, min(1.0, (trace - 1.0) / 2.0))
    return math.degrees(math.acos(cosine))


def orientation_is_diverse(candidate, samples, min_rotation_deg):
    """新样本与此前每个样本都至少相差指定姿态角。"""
    return all(rotation_angle_deg(candidate, old) >= min_rotation_deg
               for old in samples)


def calculate_four_point(robot, samples):
    """调用控制器四点计算接口；只算，不保存、不切换当前 TCP。"""
    if len(samples) != 4:
        raise ValueError("四点复算必须恰好提供四个位姿")
    flat = [float(v) for pose in samples for v in as_six(pose, "样本位姿")]
    raw = robot._rpc("CalTcp4P", robot.box_id, *flat, timeout=30.0)
    if len(raw) < 6:
        raise VerificationError("CalTcp4P 返回字段不足: %r" % (raw,))
    return raw


def evaluate_four_point(stored_tcp, calculated_values, tolerance_mm):
    """只比较四点法能够可靠验证的 XYZ 位置，不用它判定 RX/RY/RZ。"""
    stored = as_six(stored_tcp, "已保存 TCP")
    calculated = as_six(calculated_values[:6], "复算 TCP")
    delta = [calculated[i] - stored[i] for i in range(3)]
    error = math.sqrt(sum(v * v for v in delta))
    return {
        "stored_xyz_mm": stored[:3],
        "calculated_xyz_mm": calculated[:3],
        "delta_xyz_mm": delta,
        "error_3d_mm": error,
        "tolerance_mm": float(tolerance_mm),
        "position_passed": error <= tolerance_mm,
    }


def connect_read_only(robot):
    """仅建立 TCP  Socket；不执行 ConnectToBox、GrpReset、上电或使能。"""
    robot.link.connect()


def read_named_tcp(robot, name):
    return as_six(
        robot._rpc("ReadTCPByName", robot.robot_id, name, timeout=15.0),
        "TCP %s" % name,
    )


def read_current_tcp(robot):
    return as_six(
        robot._rpc("ReadCurTCP", robot.robot_id, timeout=15.0),
        "当前 TCP",
    )


def print_tcp(label, values):
    print("%-22s [%s]" % (
        label,
        ", ".join("%.3f" % v for v in values),
    ))


def check_screenshot_values(named_tcp, expected, tolerance=0.01):
    delta = max_abs_delta(named_tcp, expected)
    print("与截图参数最大差值: %.6f（mm 或度）" % delta)
    if delta > tolerance:
        print("参数与 2026-12-07 截图不一致，请先确认是否有人修改过 TCP_1。")
        return False
    print("参数与截图一致。")
    return True


def command_read(robot, args):
    named = read_named_tcp(robot, args.name)
    current = read_current_tcp(robot)
    print_tcp(args.name + " 保存值", named)
    print_tcp("控制器当前 TCP 值", current)
    expected_ok = check_screenshot_values(named, args.expected)
    active_delta = max_abs_delta(current, named)
    if active_delta <= 0.01:
        print("当前激活参数与 %s 一致。" % args.name)
    else:
        print("注意：当前激活参数与 %s 不一致，最大差值 %.6f。" %
              (args.name, active_delta))
        print("这通常表示示教器当前选择了别的 TCP；脚本不会替你切换。")
    print("提示：read 只核对参数，不代表实物 TCP 标定已经通过。")
    return 0 if expected_ok else 2


def collect_samples(robot, args, default_tcp):
    samples = []
    print("\n开始四点采样：")
    print("1. 固定尖点不能移动，每次必须使用夹爪上的同一个实物参考点。")
    print("2. 由现场人员低速点动并观察碰撞风险，程序不会驱动机械臂。")
    print("3. 四种姿态需明显不同；仅平移或只绕同一轴转动不适合四点验证。")
    print("4. 每次对准并完全停稳后按 Enter；输入 q 放弃。\n")

    while len(samples) < 4:
        index = len(samples) + 1
        answer = input("第 %d/4 点已对准固定尖点？Enter=采样，q=退出: " % index)
        if answer.strip().lower() == "q":
            raise VerificationError("用户取消采样，未执行四点计算。")

        current = read_current_tcp(robot)
        if max_abs_delta(current, default_tcp) > 0.01:
            raise VerificationError(
                "采样期间当前 TCP 已变化，不再是默认法兰 TCP；请重新验证。")
        status = robot.read_status()
        if status.moving:
            print("机械臂仍在运动，本次未采样。停稳后再按 Enter。")
            continue

        pose = as_six(robot.read_pose(), "第 %d 点位姿" % index)
        if not orientation_is_diverse(pose, samples, args.min_rotation_deg):
            print("该姿态与已有样本相差不足 %.1f 度，本次未采样。" %
                  args.min_rotation_deg)
            print("请改变姿态后重新对准同一个固定尖点。")
            continue

        samples.append(pose)
        print_tcp("已记录第 %d 点" % index, pose)
    return samples


def save_report(robot, args, named_tcp, default_tcp, samples, raw, evaluation):
    timestamp = datetime.datetime.now()
    report = {
        "created": timestamp.isoformat(timespec="seconds"),
        "method": "CalTcp4P four-point position verification",
        "tcp_name": args.name,
        "default_tcp_name": args.default_tcp,
        "stored_tcp_mm_deg": named_tcp,
        "default_tcp_mm_deg": default_tcp,
        "sample_poses_mm_deg": samples,
        "calculated_tcp_mm_deg": [float(v) for v in raw[:6]],
        "quality_raw": float(raw[6]) if len(raw) >= 7 else None,
        "source_point_errors_raw": [float(v) for v in raw[7:11]],
        "controller_raw": raw,
        "evaluation": evaluation,
        "robot_host": robot.config.get("network", {}).get("host"),
        "min_rotation_deg": args.min_rotation_deg,
        "limitations": [
            "Four-point comparison validates TCP position only, not tool orientation.",
            "The 2 mm default threshold is a project commissioning threshold, not a vendor specification.",
            "No TCP configuration, activation, power, reset or motion command is sent by this script.",
        ],
    }
    os.makedirs(args.output_dir, exist_ok=True)
    safe_name = "".join(c if c.isalnum() or c in "_-" else "_" for c in args.name)
    path = os.path.join(
        args.output_dir,
        "%s_four_point_%s.json" % (safe_name, timestamp.strftime("%Y%m%d_%H%M%S")),
    )
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    return path


def command_four_point(robot, args):
    named = read_named_tcp(robot, args.name)
    current = read_current_tcp(robot)
    default_tcp = read_named_tcp(robot, args.default_tcp)

    print_tcp(args.name + " 保存值", named)
    print_tcp("控制器当前 TCP 值", current)
    print_tcp(args.default_tcp + " 默认值", default_tcp)
    if not check_screenshot_values(named, args.expected):
        raise VerificationError("为避免验证错误对象，已停止。")

    active_delta = max_abs_delta(current, default_tcp)
    if active_delta > 0.01:
        raise VerificationError(
            "四点采样要求当前使用系统默认法兰 TCP '%s'，但当前参数与它相差 %.6f。"
            "请在示教器手动选择默认 TCP 后重试；不要使用 %s 采样。"
            % (args.default_tcp, active_delta, args.name))

    print("\n已确认当前参数与默认法兰 TCP '%s' 一致。" % args.default_tcp)
    samples = collect_samples(robot, args, default_tcp)
    print("\n四个位姿已记录，调用 CalTcp4P 只读复算，不保存新 TCP。")
    raw = calculate_four_point(robot, samples)
    calculated = as_six(raw[:6], "复算 TCP")
    evaluation = evaluate_four_point(named, raw, args.tolerance_mm)

    print("\n===== 四点复算结果 =====")
    print_tcp("复算 TCP", calculated)
    print_tcp("原 " + args.name, named)
    print("XYZ 差值（复算-原值）: [%.3f, %.3f, %.3f] mm" %
          tuple(evaluation["delta_xyz_mm"]))
    print("三维位置误差: %.3f mm；本次阈值: %.3f mm" %
          (evaluation["error_3d_mm"], args.tolerance_mm))
    if len(raw) >= 7:
        print("控制器结果质量原值: %s（仅记录，不在此臆测评分标准）" % raw[6])
    if len(raw) >= 11:
        print("四个源点错误指示原值: %s" % list(raw[7:11]))

    report_path = save_report(
        robot, args, named, default_tcp, samples, raw, evaluation)
    print("验证报告: %s" % report_path)

    if evaluation["position_passed"]:
        print("结论：TCP 位置复算通过。")
        print("下一步：示教器切回 %s，低速做实物旋转观察；方向仍需单独确认。" %
              args.name)
        return 0

    print("结论：TCP 位置复算未通过。先检查四点是否对准、姿态是否有差异，再复测。")
    print("脚本没有修改原参数；不要根据单次结果直接覆盖 TCP_1。")
    return 2


def build_parser():
    parser = argparse.ArgumentParser(
        description="TCP_1 参数回读与四点复算验证（不自动运动、不写 TCP）")
    parser.add_argument("action", choices=["read", "four-point"], help="验证方式")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="机械臂配置文件")
    parser.add_argument("--name", default="TCP_1", help="待验证 TCP 名称")
    parser.add_argument("--default-tcp", default="TCP", help="系统默认法兰 TCP 名称")
    parser.add_argument("--expected", type=float, nargs=6,
                        default=SCREENSHOT_TCP1,
                        metavar=("X", "Y", "Z", "RX", "RY", "RZ"),
                        help="截图中的预期六参数，默认 43.5 43.5 174.5 0 0 0")
    parser.add_argument("--tolerance-mm", type=float, default=2.0,
                        help="四点复算 XYZ 三维误差阈值，默认 2.0 mm")
    parser.add_argument("--min-rotation-deg", type=float, default=10.0,
                        help="任意两个采样姿态的最小相对旋转角，默认 10 度")
    parser.add_argument("--output-dir", default=os.path.join(HERE, "logs"),
                        help="验证 JSON 报告目录")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if args.tolerance_mm <= 0 or args.min_rotation_deg <= 0:
        print("阈值和最小旋转角必须大于 0。", file=sys.stderr)
        return 1

    with open(args.config, "r", encoding="utf-8") as handle:
        cfg = json.load(handle)
    ElfinRobot = load_elfin(cfg)
    robot = ElfinRobot(cfg)
    try:
        connect_read_only(robot)
        print("已建立只读连接；不上电、不复位、不使能、不运动、不写 TCP。")
        if args.action == "read":
            return command_read(robot, args)
        return command_four_point(robot, args)
    except (VerificationError, EOFError) as exc:
        print("验证停止：%s" % exc, file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\n用户中断；未写入任何 TCP 参数。", file=sys.stderr)
        return 130
    except Exception as exc:  # 连接和控制器异常统一转成现场可读信息
        print("验证失败：%s" % exc, file=sys.stderr)
        return 1
    finally:
        robot.disconnect()


if __name__ == "__main__":
    sys.exit(main())
