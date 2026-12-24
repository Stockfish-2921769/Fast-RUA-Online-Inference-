# -*- coding: utf-8 -*-
"""Elfin 机械臂高层封装：连接、使能、运动、IO、状态。

设计目标
--------
1. **只做控制器许可的事**：所有运动都走控制器 ``WayPoint`` 指令队列，
   不在上位机里做插补，避免和控制器内部规划打架。
2. **默认安全**：速度/加速度/单次位移都有上限；未使能、有报警、急停、
   安全保护停止时直接拒绝运动。
3. **可测试**：协议层与业务层分离，仓库里带一个假控制器
   （``tools/mock_controller.py``），没有真机也能跑通全流程。

坐标与单位约定（与厂商 SDK 一致）
--------------------------------
* 关节角：度（°），顺序 J1..J6
* 笛卡尔位姿：``[X, Y, Z, RX, RY, RZ]``，位置 mm，姿态 度
* TCP / UCS 用**名字**而不是编号，默认 ``"TCP"`` / ``"Base"``
* 关节运动速度 °/s、加速度 °/s²；直线运动速度 mm/s、加速度 mm/s²

典型用法::

    from elfin import ElfinRobot
    robot = ElfinRobot.from_config("config.json")
    robot.connect()                 # 上电 -> 起控制器 -> 复位 -> 使能
    print(robot.read_status().summary())
    robot.move_joint([0, 0, 90, 0, 90, 0], speed=15)
    robot.disconnect()
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .errors import (
    ElfinCommandError,
    ElfinError,
    ElfinNotReady,
    ElfinSafetyStop,
    ElfinTimeout,
    fsm_name,
)
from .protocol import ElfinLink, format_value

JOINT_COUNT = 6

#: 控制器返回的"需要再发一条使能指令"的状态码（厂商 SDK 用同一判定）
CODE_ALREADY_POWERED = 20005


@dataclass
class RobotStatus:
    """``ReadRobotState`` 解析结果。"""

    moving: bool = False
    enabled: bool = False
    error: bool = False
    error_code: int = 0
    error_axis: int = 0
    braking: bool = False
    paused: bool = False
    emergency: bool = False
    safeguard: bool = False
    electrified: bool = False
    box_connected: bool = False
    blending_done: bool = False
    in_actual_pose: bool = False
    raw: List[str] = field(default_factory=list)

    def summary(self) -> str:
        bits = [
            "使能" if self.enabled else "未使能",
            "运动中" if self.moving else "静止",
            "已上电" if self.electrified else "未上电",
            "电箱已连接" if self.box_connected else "电箱未连接",
        ]
        if self.emergency:
            bits.append("急停")
        if self.safeguard:
            bits.append("安全保护停止")
        if self.paused:
            bits.append("暂停")
        if self.error:
            bits.append("报警 code=%s 轴=%s" % (self.error_code, self.error_axis))
        return " | ".join(bits)


def _flag(text: str) -> bool:
    return str(text).strip() not in ("0", "", "None")


def _as_int(text: str, default: int = 0) -> int:
    try:
        return int(float(str(text).strip()))
    except (TypeError, ValueError):
        return default


class ElfinRobot:
    """一台 Elfin 机械臂 + 电控箱。

    :param config: 见 ``config.json``；缺省项会用本类里的默认值补全
    """

    #: 缺省配置（会被 config.json 覆盖）
    DEFAULTS = {
        "network": {
            "host": "192.168.0.10",
            "port": 10003,
            "connect_timeout_s": 5.0,
            "command_timeout_s": 15.0,
            "heartbeat": True,
        },
        "robot": {
            "box_id": 0,
            "robot_id": 0,
            "tcp_name": "TCP",
            "ucs_name": "Base",
        },
        "motion": {
            "speed_joint": 20.0,
            "accel_joint": 60.0,
            "speed_line": 50.0,
            "accel_line": 150.0,
            "max_speed_joint": 90.0,
            "max_speed_line": 300.0,
            "override_percent": 30,
            "wait_timeout_s": 120.0,
            "max_step_deg": 45.0,
            "max_step_mm": 100.0,
        },
        "limits": {
            "joint_min": [-175.0] * JOINT_COUNT,
            "joint_max": [175.0] * JOINT_COUNT,
            "cartesian_min": None,
            "cartesian_max": None,
        },
        "io": {
            "end_do_count": 3,
            "end_di_count": 3,
            "box_do_count": 8,
            "box_di_count": 8,
        },
    }

    def __init__(self, config: Optional[dict] = None, logger=None):
        merged = _deep_merge(self.DEFAULTS, config or {})
        self.config = merged
        net = merged["network"]
        self.log = logger
        self._link = ElfinLink(
            host=net["host"],
            port=net["port"],
            connect_timeout=net.get("connect_timeout_s", 5.0),
            default_timeout=net.get("command_timeout_s", 15.0),
            heartbeat=bool(net.get("heartbeat", True)),
            logger=logger,
        )
        self.robot_id = int(merged["robot"]["robot_id"])
        self.box_id = int(merged["robot"]["box_id"])
        self.tcp_name = str(merged["robot"]["tcp_name"])
        self.ucs_name = str(merged["robot"]["ucs_name"])

        motion = merged["motion"]
        self.speed_joint = float(motion["speed_joint"])
        self.accel_joint = float(motion["accel_joint"])
        self.speed_line = float(motion["speed_line"])
        self.accel_line = float(motion["accel_line"])
        self.max_speed_joint = float(motion["max_speed_joint"])
        self.max_speed_line = float(motion["max_speed_line"])
        self.wait_timeout = float(motion["wait_timeout_s"])
        self.max_step_deg = float(motion["max_step_deg"])
        self.max_step_mm = float(motion["max_step_mm"])

        limits = merged["limits"]
        self.joint_min = [float(v) for v in limits["joint_min"]]
        self.joint_max = [float(v) for v in limits["joint_max"]]
        self.cartesian_min = limits.get("cartesian_min")
        self.cartesian_max = limits.get("cartesian_max")
        if self.cartesian_min:
            self.cartesian_min = [float(v) for v in self.cartesian_min]
        if self.cartesian_max:
            self.cartesian_max = [float(v) for v in self.cartesian_max]

        self._wp_id = 0
        self._connected = False

    # ------------------------------------------------------------------
    # 构造
    # ------------------------------------------------------------------
    @classmethod
    def from_config(cls, path: str, logger=None) -> "ElfinRobot":
        """从 JSON 配置文件构造（不依赖 pyyaml，Jetson 上无需额外装包）。"""
        import json
        import os

        if not os.path.exists(path):
            raise FileNotFoundError("找不到配置文件：%s" % path)
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        return cls(data, logger=logger)

    # ------------------------------------------------------------------
    # 连接 / 使能
    # ------------------------------------------------------------------
    @property
    def link(self) -> ElfinLink:
        return self._link

    @property
    def connected(self) -> bool:
        return self._connected and self._link.is_open

    def _rpc(self, command: str, *args, **kwargs) -> List[str]:
        try:
            return self._link.execute(command, *args, **kwargs)
        except ElfinCommandError as exc:
            # 让控制器自己解释错误码，现场排错不用翻文档
            note = self.error_text(exc.code)
            if note:
                self._warn("错误码 %s（%s）控制器解释：%s"
                           % (exc.code, command, note))
            raise

    def connect(self, power_on: bool = True, enable: bool = True) -> None:
        """完整上电流程（与厂商 SDK 的推荐顺序一致）。

        ``ConnectToBox`` -> ``Electrify``（约 45 s）-> ``StartMaster``（约 5 s）
        -> 等控制器启动 -> ``GrpReset`` -> ``GrpPowerOn``/``GrpEnable``

        :param power_on: 已经上过电（例如手动点过示教器）可置 False 跳过
        :param enable: 连接后是否直接使能
        """
        self._link.connect()
        self._connected = True
        self._info("已连接 %s:%s" % (self._link.host, self._link.port))

        # 20018 = 状态机不允许：电箱已在连接/已启动状态（开机自启或
        # 示教器已操作过）时 ConnectToBox 会返回它。幂等处理：跳过，
        # 后面用 ReadControllerState 等实际状态复核。
        try:
            self._rpc("ConnectToBox", timeout=30.0)
        except ElfinCommandError as exc:
            if exc.code != 20018:
                raise
            self._warn("ConnectToBox 返回 20018：电箱已处于连接/启动状态，跳过")

        if power_on:
            self._info("上电中（Electrify，约 45 秒，请耐心等待）…")
            try:
                self._rpc("Electrify", timeout=180.0)
            except ElfinCommandError as exc:
                # 已经上过电时控制器会直接报错，不视为失败，后面用状态位复核
                self._warn("Electrify 返回 %s，继续检查控制器状态" % exc.code)
            self._info("启动主站（StartMaster）…")
            try:
                self._rpc("StartMaster", timeout=120.0)
            except ElfinCommandError as exc:
                self._warn("StartMaster 返回 %s，继续检查控制器状态" % exc.code)

        self._wait_controller_started(timeout=60.0)

        self._rpc("GrpReset", self.robot_id, timeout=30.0)
        if enable:
            self.enable()

        status = self.read_status()
        if not status.box_connected:
            self._warn("电箱连接状态为 0，请检查本体控制线（EtherCAT）是否插好")
        if not status.electrified:
            self._warn("上电状态为 0，机器人可能未真正上电")
        self._info("就绪：%s" % status.summary())

    def _wait_controller_started(self, timeout: float = 90.0) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                data = self._rpc("ReadControllerState", timeout=10.0)
            except ElfinError:
                time.sleep(0.5)
                continue
            if data and str(data[0]).strip() in ("1", "True", "true"):
                return
            time.sleep(0.5)
        raise ElfinTimeout(
            "控制器在 %.0f 秒内没有启动完成。请检查示教器是否正常、"
            "本体 EtherCAT 线是否插好、是否有未复位的报警。" % timeout
        )

    def enable(self, wait: float = 10.0) -> None:
        """使能（伺服上电）。使能是异步状态迁移，发出后等待状态位生效。"""
        try:
            self._rpc("GrpPowerOn", self.robot_id, timeout=30.0)
        except ElfinCommandError as exc:
            if exc.code != CODE_ALREADY_POWERED:
                raise
            self._rpc("GrpEnable", self.robot_id, timeout=30.0)
        else:
            if not self.read_status().enabled:
                # 部分版本需要再发一次 GrpEnable
                self._rpc("GrpEnable", self.robot_id, timeout=30.0)
        deadline = time.monotonic() + wait
        while time.monotonic() < deadline:
            if self.read_status().enabled:
                self._info("已使能")
                return
            time.sleep(0.5)
        # 不当致命错误：个别固件状态位不上报，真正的运动门禁在
        # _ensure_motion_ready()，那里会再拦一次。
        self._warn("使能指令已发出，但 %.0f 秒内状态位仍显示未使能。"
                   "若运动被拒绝，请在示教器确认使能状态" % wait)

    def disable(self) -> None:
        """去使能（伺服下电，机器人会因抱闸保持位置）。"""
        try:
            self._rpc("GrpPowerOff", self.robot_id, timeout=30.0)
        except ElfinCommandError as exc:
            if exc.code != CODE_ALREADY_POWERED:
                raise
            self._rpc("GrpDisable", self.robot_id, timeout=30.0)
        self._info("已去使能")

    def stop(self) -> None:
        """停止当前运动（软停，不等同于急停）。"""
        self._rpc("GrpStop", self.robot_id, timeout=15.0)

    def reset(self) -> None:
        """清除报警/复位。"""
        self._rpc("GrpReset", self.robot_id, timeout=30.0)

    def disconnect(self, power_off: bool = False) -> None:
        """断开连接。``power_off=True`` 会先下电（会释放抱闸，慎用）。"""
        try:
            if self._link.is_open:
                if power_off:
                    try:
                        self.disable()
                    except ElfinError as exc:
                        self._warn("去使能失败：%s" % exc)
                    try:
                        self._rpc("BlackOut", timeout=60.0)
                    except ElfinError as exc:
                        self._warn("下电失败：%s" % exc)
        finally:
            self._link.close()
            self._connected = False

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.disconnect()
        return False

    # ------------------------------------------------------------------
    # 状态读取
    # ------------------------------------------------------------------
    def read_status(self) -> RobotStatus:
        """读机器人状态（``ReadRobotState``）。"""
        data = self._rpc("ReadRobotState", self.robot_id)
        if len(data) < 13:
            raise ElfinError("ReadRobotState 返回字段不足：%r" % (data,))
        return RobotStatus(
            moving=_flag(data[0]),
            enabled=_flag(data[1]),
            error=_flag(data[2]),
            error_code=_as_int(data[3]),
            error_axis=_as_int(data[4]),
            braking=_flag(data[5]),
            paused=_flag(data[6]),
            emergency=_flag(data[7]),
            safeguard=_flag(data[8]),
            electrified=_flag(data[9]),
            box_connected=_flag(data[10]),
            blending_done=_flag(data[11]),
            in_actual_pose=_flag(data[12]),
            raw=list(data),
        )

    def read_fsm(self) -> Tuple[int, str]:
        """读状态机编号及其中文名。"""
        data = self._rpc("ReadCurFSM", self.robot_id)
        code = _as_int(data[0]) if data else -1
        return code, fsm_name(code)

    def read_joints(self) -> List[float]:
        """读当前关节角（度）。"""
        data = self._rpc("ReadActACS", self.robot_id)
        if len(data) < JOINT_COUNT:
            raise ElfinError("ReadActACS 返回字段不足：%r" % (data,))
        return [float(v) for v in data[:JOINT_COUNT]]

    def read_act_pos(self) -> Dict[str, List[float]]:
        """读一组位置：关节角、笛卡尔位姿、TCP 位姿、UCS 位姿。

        ``ReadActPos`` 返回 24 个值：``0-5`` 关节角，``6-11`` 当前位姿
        （即厂商 ``ReadActTcpPos`` 取的段），``12-17`` TCP 位姿，
        ``18-23`` UCS 位姿。
        """
        data = self._rpc("ReadActPos", self.robot_id)
        if len(data) < 12:
            raise ElfinError("ReadActPos 返回字段不足：%r" % (data,))
        values = [float(v) for v in data]
        return {
            "joints": values[0:6],
            "pose": values[6:12],
            "tcp_pose": values[12:18] if len(values) >= 18 else [],
            "ucs_pose": values[18:24] if len(values) >= 24 else [],
        }

    def read_pose(self) -> List[float]:
        """读当前笛卡尔位姿 ``[X, Y, Z, RX, RY, RZ]``（mm / °）。"""
        return self.read_act_pos()["pose"]

    def read_override(self) -> int:
        """读当前速度比例（1~100）。协议回 0.01~1 的小数，这里换算成百分数。"""
        data = self._rpc("ReadOverride", self.robot_id)
        if not data:
            return 0
        value = float(data[0])
        if value <= 1.0:            # 0.05 = 5%
            value *= 100.0
        return int(round(value))

    def set_override(self, percent: int) -> None:
        """设置速度比例（1~100）。首次联调建议 10~30。

        协议要求线上传 0.01~1 的小数（百分比÷100），如 5% -> 0.05；
        传百分数整数会被控制器以参数越界拒绝。
        """
        percent = int(percent)
        if not 1 <= percent <= 100:
            raise ValueError("速度比例必须在 1~100 之间")
        self._rpc("SetOverride", self.robot_id, percent / 100.0)
        self._info("速度比例设为 %d%%" % percent)

    def read_version(self) -> List[str]:
        """读版本信息（整机/CPS/控制器/电箱/固件…）。"""
        return self._rpc("ReadVersion", self.robot_id)

    def read_model(self) -> str:
        """读机器人型号。"""
        data = self._rpc("ReadRobotModel", self.robot_id)
        return data[0] if data else ""

    def error_text(self, code: int) -> str:
        """把控制器错误码翻译成文字（直接走链路查询，查不到返回空串）。"""
        try:
            data = self._link.execute("GetErrorCodeStr", int(code), timeout=5.0)
        except ElfinError:
            return ""
        return str(data[0]).strip() if data else ""

    # ------------------------------------------------------------------
    # 运动
    # ------------------------------------------------------------------
    def move_joint(
        self,
        joints: Sequence[float],
        speed: Optional[float] = None,
        accel: Optional[float] = None,
        blend: float = 0.0,
        wait: bool = True,
        force: bool = False,
    ) -> None:
        """关节空间运动到目标关节角（MoveJ）。

        :param joints: 6 个关节角（度）
        :param speed: °/s，默认取配置
        :param accel: °/s²，默认取配置（且不小于速度）
        :param blend: 平滑半径 mm，0 表示精确停止
        :param wait: 是否阻塞到运动完成
        :param force: 跳过"单次位移过大"检查（谨慎使用）
        """
        target = self._check_joints(joints)
        current = self.read_joints()
        delta = max(abs(t - c) for t, c in zip(target, current))
        if delta > self.max_step_deg and not force:
            raise ElfinSafetyStop(
                "单次关节位移 %.1f° 超过上限 %.1f°（当前 %s -> 目标 %s）。"
                "确认无误后可用 force=True 或调大 motion.max_step_deg。"
                % (delta, self.max_step_deg, _fmt_list(current), _fmt_list(target))
            )
        speed = self._clamp_speed(speed if speed is not None else self.speed_joint,
                                  self.max_speed_joint, "关节速度")
        accel = self._check_accel(accel if accel is not None else self.accel_joint,
                                 speed)
        self._ensure_motion_ready()
        pose = [0.0] * 6  # isJoint=1 时位姿字段被控制器忽略
        self._way_point(pose, target, self.tcp_name, self.ucs_name, speed, accel,
                        blend, move_type=0, is_joint=1)
        self._info("MoveJ -> %s（%.1f°/s）" % (_fmt_list(target), speed))
        if wait:
            self.wait_motion_done(blend=blend > 0)

    def move_line(
        self,
        pose: Sequence[float],
        speed: Optional[float] = None,
        accel: Optional[float] = None,
        blend: float = 0.0,
        wait: bool = True,
        joints_hint: Optional[Sequence[float]] = None,
        force: bool = False,
    ) -> None:
        """直线运动到目标位姿（MoveL，在指定 UCS 下）。

        :param pose: ``[X, Y, Z, RX, RY, RZ]``（mm / °）
        :param joints_hint: 逆解的参考关节角，默认用当前关节角
        :param force: 跳过"目标点超出工作空间盒"检查
        """
        target = self._check_pose(pose)
        current_pose = self.read_pose()
        distance = sum((t - c) ** 2 for t, c in zip(target[:3], current_pose[:3])) ** 0.5
        if distance > self.max_step_mm and not force:
            raise ElfinSafetyStop(
                "单次直线位移 %.1f mm 超过上限 %.1f mm（当前 %s -> 目标 %s）。"
                "确认无误后可用 force=True 或调大 motion.max_step_mm。"
                % (distance, self.max_step_mm, _fmt_list(current_pose),
                   _fmt_list(target))
            )
        speed = self._clamp_speed(speed if speed is not None else self.speed_line,
                                 self.max_speed_line, "直线速度")
        accel = self._check_accel(accel if accel is not None else self.accel_line,
                                  speed)
        self._ensure_motion_ready()
        hint = self._check_joints(joints_hint) if joints_hint else self.read_joints()
        self._way_point(target, hint, self.tcp_name, self.ucs_name, speed, accel,
                        blend, move_type=1, is_joint=0)
        self._info("MoveL -> %s（%.1fmm/s）" % (_fmt_list(target), speed))
        if wait:
            self.wait_motion_done(blend=blend > 0)

    def _way_point(self, points, acs, tcp, ucs, speed, accel, blend,
                   move_type: int, is_joint: int) -> None:
        """下发一个 WayPoint。

        :param points: 目标位姿 ``[X,Y,Z,RX,RY,RZ]``（``is_joint=1`` 时被忽略）
        :param acs: 目标关节角；``is_joint=0`` 时作为逆解的参考关节角
        :param move_type: 0=MoveJ，1=MoveL
        """
        self._wp_id = (self._wp_id + 1) % 100000
        args = [self.robot_id]
        args.extend(float(v) for v in points)
        args.extend(float(v) for v in acs)
        args.extend([tcp, ucs, float(speed), float(accel), float(blend),
                     int(move_type), int(is_joint), 0, 0, 0, self._wp_id])
        self._rpc("WayPoint", *args, timeout=max(30.0, self.wait_timeout))

    def wait_motion_done(self, timeout: Optional[float] = None,
                         blend: bool = False, poll: float = 0.05) -> None:
        """阻塞等待运动完成。

        :param blend: True 时只等"平滑过渡已排空"（连续路点的中间点用），
                      False 时等到完全停稳
        :raises ElfinSafetyStop: 急停/安全保护停止/碰撞停止
        :raises ElfinCommandError: 控制器报错
        """
        limit = float(timeout if timeout is not None else self.wait_timeout)
        deadline = time.monotonic() + limit
        while True:
            status = self.read_status()
            if status.emergency:
                raise ElfinSafetyStop("检测到急停，运动已中止")
            if status.safeguard:
                raise ElfinSafetyStop("检测到安全保护停止，运动已中止")
            if status.error:
                raise ElfinCommandError(status.error_code, "ReadRobotState",
                                        "关节 %s 报警" % status.error_axis)
            if not status.enabled:
                raise ElfinNotReady("机器人已去使能（可能掉电或被急停），运动中止")
            if status.blending_done and (blend or not status.moving):
                return
            if time.monotonic() > deadline:
                raise ElfinTimeout(
                    "等待运动完成超时（%.1fs）。可用 robot.stop() 停止，"
                    "并检查是否被安全限制挡住。" % limit
                )
            time.sleep(poll)

    def _ensure_motion_ready(self) -> None:
        """运动前的统一检查，任何一项不满足都直接拒绝下发。"""
        if not self.connected:
            raise ElfinNotReady("尚未连接控制器")
        status = self.read_status()
        if status.emergency:
            raise ElfinSafetyStop("急停处于按下状态，请先松开并复位")
        if status.safeguard:
            raise ElfinSafetyStop("安全保护停止生效中，请先排除并复位")
        if status.error:
            raise ElfinCommandError(status.error_code, "ReadRobotState",
                                    "机器人处于报警状态，请先复位")
        if not status.enabled:
            raise ElfinNotReady("机器人未使能，请先调用 enable()")
        if not status.electrified:
            raise ElfinNotReady("机器人未上电（electrified=0）")

    # ------------------------------------------------------------------
    # 参数检查
    # ------------------------------------------------------------------
    def _check_joints(self, joints: Sequence[float]) -> List[float]:
        values = [float(v) for v in joints]
        if len(values) != JOINT_COUNT:
            raise ValueError("需要 6 个关节角，收到 %d 个" % len(values))
        for idx, value in enumerate(values):
            low, high = self.joint_min[idx], self.joint_max[idx]
            if not low <= value <= high:
                raise ElfinSafetyStop(
                    "J%d=%.1f° 超出配置限位 [%.1f, %.1f]，"
                    "请确认型号限位后修改 config.json 的 limits 段"
                    % (idx + 1, value, low, high)
                )
        return values

    def _check_pose(self, pose: Sequence[float]) -> List[float]:
        values = [float(v) for v in pose]
        if len(values) != 6:
            raise ValueError("位姿需要 6 个值 [X,Y,Z,RX,RY,RZ]，收到 %d 个"
                             % len(values))
        if self.cartesian_min and self.cartesian_max:
            for idx in range(3):
                low, high = self.cartesian_min[idx], self.cartesian_max[idx]
                if not low <= values[idx] <= high:
                    raise ElfinSafetyStop(
                        "%s=%.1fmm 超出配置的工作空间 [%.1f, %.1f]"
                        % ("XYZ"[idx], values[idx], low, high)
                    )
        return values

    def _clamp_speed(self, speed: float, limit: float, name: str) -> float:
        speed = float(speed)
        if speed <= 0:
            raise ValueError("%s必须大于 0" % name)
        if speed > limit:
            raise ElfinSafetyStop(
                "%s %.1f 超过上限 %.1f，请调低或修改 config.json"
                % (name, speed, limit)
            )
        return speed

    @staticmethod
    def _check_accel(accel: float, speed: float) -> float:
        accel = float(accel)
        if accel < speed:
            # 控制器要求加速度不小于速度，否则起步会报参数错误
            accel = speed * 2.0
        return accel

    # ------------------------------------------------------------------
    # IO
    # ------------------------------------------------------------------
    def set_box_do(self, bit: int, state: bool) -> None:
        """设置电箱数字输出 CO0..CO7（PNP，见电箱 IO 接口）。"""
        self._rpc("SetBoxDO", int(bit), 1 if state else 0)

    def read_box_di(self, bit: int) -> bool:
        """读电箱数字输入 CI0..CI7。"""
        data = self._rpc("ReadBoxDI", int(bit))
        return _flag(data[0]) if data else False

    def read_box_do(self, bit: int) -> bool:
        """读电箱数字输出 CO0..CO7 的当前状态。"""
        data = self._rpc("ReadBoxDO", int(bit))
        return _flag(data[0]) if data else False

    def set_end_do(self, bit: int, state: bool) -> None:
        """设置末端数字输出 DO0..DO1（常用作夹爪开合）。"""
        self._rpc("SetEndDO", self.robot_id, int(bit), 1 if state else 0)

    def read_end_di(self, bit: int) -> bool:
        """读末端数字输入。"""
        data = self._rpc("ReadEI", self.robot_id, int(bit))
        return _flag(data[0]) if data else False

    def read_end_do(self, bit: int) -> bool:
        """读末端数字输出。"""
        data = self._rpc("ReadEO", self.robot_id, int(bit))
        return _flag(data[0]) if data else False

    # ------------------------------------------------------------------
    # 末端 Modbus 转发（大寰 PGI 夹爪等末端 485 设备）
    # ------------------------------------------------------------------
    def read_end_modbus(self, slave_id: int, func: int, addr: int,
                        count: int) -> List[str]:
        """读末端 485 上 Modbus 从站的寄存器（控制器转发）。

        对应官方 SDK ``HRIF_ReadEndHoldingRegisters``，TCP 命令
        ``ReadHoldingRegisters``。``func``: 0x01~0x04 读功能码。
        返回 payload 字符串列表（顺序即寄存器值）。
        """
        return self._rpc("ReadHoldingRegisters", self.robot_id,
                         int(slave_id), int(func), int(addr), int(count))

    def write_end_modbus(self, slave_id: int, func: int, addr: int,
                         values: Sequence[int]) -> None:
        """写末端 485 上 Modbus 从站的寄存器（控制器转发）。

        对应官方 SDK ``HRIF_WriteEndHoldingRegisters``，TCP 命令
        ``WriteHoldingRegisters``。``func``: 0x05/0x06/0x0F/0x10 写功能码；
        ``values`` 为要写的数值列表（长度即寄存器数量）。
        """
        nums = [int(v) for v in values]
        self._rpc("WriteHoldingRegisters", self.robot_id, int(slave_id),
                  int(func), int(addr), len(nums), *nums)

    # ------------------------------------------------------------------
    # 负载
    # ------------------------------------------------------------------
    def set_payload(self, mass: float, center=(0.0, 0.0, 0.0)) -> None:
        """设置末端负载（kg）与重心偏移（mm），影响力控与安全碰撞检测。"""
        cx, cy, cz = (list(center) + [0.0, 0.0, 0.0])[:3]
        self._rpc("SetPayload", self.robot_id, float(mass), float(cx),
                  float(cy), float(cz))
        self._info("负载设为 %.2fkg，重心 (%.1f, %.1f, %.1f)"
                   % (mass, cx, cy, cz))

    # ------------------------------------------------------------------
    def _info(self, text: str) -> None:
        if self.log:
            self.log.info(text)

    def _warn(self, text: str) -> None:
        if self.log:
            self.log.warning(text)


def _fmt_list(values: Sequence[float]) -> str:
    return "[" + ", ".join(format_value(float(v)) for v in values) + "]"


def _deep_merge(base: dict, override: dict) -> dict:
    """把 override 合并进 base 的副本（只合并 dict 层）。"""
    result = {}
    for key, value in base.items():
        if isinstance(value, dict):
            result[key] = _deep_merge(value, override.get(key, {}) or {})
        else:
            result[key] = value
    for key, value in (override or {}).items():
        if key not in result:
            result[key] = value
        elif isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result
