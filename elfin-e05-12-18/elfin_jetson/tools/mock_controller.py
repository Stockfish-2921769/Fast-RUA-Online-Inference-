# -*- coding: utf-8 -*-
"""假控制器：在没有机械臂的情况下跑通上位机全流程。

它监听 10003 同款 ASCII 协议（``Cmd,arg,...,;`` / ``Cmd,OK,...,;``），
只实现本项目用到的指令，行为尽量贴近真机：

* ``Electrify``/``StartMaster`` 会"耗时"，用来验证长超时设置；
* ``WayPoint`` 下发后 ``moving`` 保持一小段时间，``blending_done`` 之后
  才置 1，用来验证 :meth:`ElfinRobot.wait_motion_done`；
* ``GrpPowerOn`` 在已上电但未使能时返回 20005，用来验证使能分支。

单独运行即可当作调试服务器::

    python tools/mock_controller.py --port 10003
"""

from __future__ import annotations

import argparse
import os
import socket
import threading
import time


class MockController(object):
    def __init__(self, host: str = "127.0.0.1", port: int = 0,
                 motion_time: float = 0.25, preconnected: bool = False):
        self.host = host
        self.motion_time = float(motion_time)
        # preconnected=True 模拟真机常见现场：开机时电箱已自动上电、控制器
        # 已启动，此时 ConnectToBox 会返回 20018（状态机不允许重复连接）。
        self.preconnected = bool(preconnected) or \
            os.environ.get("MOCK_BOX_PRECONNECTED") == "1"
        self._server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._server.bind((host, port))
        self._server.listen(5)
        self.port = self._server.getsockname()[1]
        self._stop = threading.Event()
        self._threads = []
        self._lock = threading.Lock()

        # 机器人"内部状态"
        self.controller_started = self.preconnected
        self.powered = self.preconnected
        self.enabled = False
        self.error = False
        self.emergency = False
        self.safeguard = False
        self.override = 0.5            # 协议格式：0.01~1 小数（=50%）
        self.joints = [0.0, 0.0, 90.0, 0.0, 90.0, 0.0]
        self.pose = [400.0, 0.0, 400.0, 180.0, 0.0, 180.0]
        self.moving_until = 0.0
        self.box_do = {i: 0 for i in range(8)}
        self.box_di = {i: 0 for i in range(8)}
        self.end_do = {i: 0 for i in range(4)}
        self.end_di = {i: 0 for i in range(4)}
        self.end_modbus = {}          # (slave_id, register_addr) -> int
        self.waypoints = []
        self.commands = []

    # ------------------------------------------------------------------
    def start(self) -> "MockController":
        thread = threading.Thread(target=self._serve, name="mock-elfin",
                                  daemon=True)
        thread.start()
        self._threads.append(thread)
        return self

    def stop(self) -> None:
        self._stop.set()
        try:
            self._server.close()
        except OSError:
            pass

    def __enter__(self):
        return self.start()

    def __exit__(self, exc_type, exc, tb):
        self.stop()
        return False

    # ------------------------------------------------------------------
    def _serve(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._server.accept()
            except OSError:
                return
            worker = threading.Thread(target=self._handle, args=(conn,),
                                      daemon=True)
            worker.start()

    def _handle(self, conn: socket.socket) -> None:
        buf = b""
        try:
            while not self._stop.is_set():
                chunk = conn.recv(4096)
                if not chunk:
                    return
                buf += chunk
                while b";" in buf:
                    frame, buf = buf.split(b";", 1)
                    text = frame.decode("utf-8", "ignore").strip().strip(",")
                    if not text:
                        continue
                    reply = self._dispatch(text)
                    conn.sendall((reply + ";").encode("utf-8"))
        except OSError:
            return
        except Exception as exc:  # noqa: BLE001 - 假控制器里出错要能被看见
            print("[mock] 处理指令时出错：%r" % (exc,))
            raise
        finally:
            try:
                conn.close()
            except OSError:
                pass

    # ------------------------------------------------------------------
    def _dispatch(self, frame: str) -> str:
        parts = [p.strip() for p in frame.split(",")]
        command = parts[0]
        args = parts[1:]
        with self._lock:
            self.commands.append(frame)
            handler = getattr(self, "_cmd_" + command, None)
            if handler is None:
                return "%s,Fail,39505," % command
            try:
                data = handler(*args)
            except _MockError as exc:
                return "%s,Fail,%s," % (command, exc.code)
            if data is None:
                data = []
            return "%s,OK,%s," % (command, ",".join(str(v) for v in data))

    # ------------------------------------------------------------------
    # 指令实现
    # ------------------------------------------------------------------
    def _cmd_IsSimulation(self, *args):
        return ["0"]

    def _cmd_ConnectToBox(self, *args):
        if self.preconnected:
            raise _MockError(20018)
        return []

    def _cmd_Electrify(self, *args):
        time.sleep(0.05)          # 真机约 45s，这里缩短
        self.powered = True
        return []

    def _cmd_BlackOut(self, *args):
        self.powered = False
        self.enabled = False
        return []

    def _cmd_StartMaster(self, *args):
        time.sleep(0.02)          # 真机约 4s
        self.controller_started = True
        return []

    def _cmd_ReadControllerState(self, *args):
        return ["1" if self.controller_started else "0"]

    def _cmd_ReadFastCmdPort(self, *args):
        # 返回自身端口，官方 SDK 就不会再去连"快速口"
        return [self.port]

    def _cmd_ReadCmdList(self, *args):
        return []

    def _cmd_GrpReset(self, *args):
        self.error = False
        return []

    def _cmd_GrpPowerOn(self, *args):
        if self.enabled:
            raise _MockError(20005)   # 已上电未使能
        self.powered = True
        self.enabled = True
        return []

    def _cmd_GrpEnable(self, *args):
        self.enabled = True
        return []

    def _cmd_GrpPowerOff(self, *args):
        if not self.enabled:
            raise _MockError(20005)
        self.enabled = False
        return []

    def _cmd_GrpDisable(self, *args):
        self.enabled = False
        return []

    def _cmd_GrpStop(self, *args):
        self.moving_until = 0.0
        return []

    def _cmd_ReadRobotState(self, *args):
        moving = 1 if time.monotonic() < self.moving_until else 0
        return [
            moving,                                  # 0 运动状态
            1 if self.enabled else 0,                # 1 使能
            1 if self.error else 0,                  # 2 报警
            0,                                       # 3 错误码
            0,                                       # 4 错误轴
            0,                                       # 5 抱闸
            0,                                       # 6 暂停
            1 if self.emergency else 0,              # 7 急停
            1 if self.safeguard else 0,              # 8 安全保护停止
            1 if self.powered else 0,                # 9 上电
            1 if self.controller_started else 0,     # 10 电箱连接
            0 if moving else 1,                      # 11 平滑完成
            1,                                       # 12 实际位姿有效
        ]

    def _cmd_ReadCurFSM(self, *args):
        if not self.enabled:
            return ["24"]
        return ["25" if time.monotonic() < self.moving_until else "33"]

    def _cmd_ReadActACS(self, *args):
        return list(self.joints)

    def _cmd_ReadActPos(self, *args):
        return (list(self.joints) + list(self.pose) + list(self.pose)
                + [0.0] * 6)

    def _cmd_ReadVersion(self, *args):
        return ["6.4.0-mock", "1.1.1.0", "6.4.0", "mock-box", "0", "0", "0", "0"]

    def _cmd_ReadRobotModel(self, *args):
        return ["ELFIN-MOCK"]

    def _cmd_GetErrorCodeStr(self, code="0"):
        names = {"20005": "机器人已上电，尚未使能"}
        return [names.get(str(code), "模拟错误码 %s" % code)]

    def _cmd_ReadOverride(self, *args):
        return [self.override]

    def _cmd_SetOverride(self, *args):
        # 协议要求 0.01~1 的小数；传百分数（如 30）按真机行为拒绝
        value = float(args[-1])
        if not 0.01 <= value <= 1.0:
            raise _MockError(20006)
        self.override = value
        return []

    def _cmd_SetPayload(self, *args):
        return []

    def _cmd_ReadBoxDI(self, bit="0"):
        return [self.box_di.get(int(float(bit)), 0)]

    def _cmd_ReadBoxDO(self, bit="0"):
        return [self.box_do.get(int(float(bit)), 0)]

    def _cmd_SetBoxDO(self, bit="0", state="0"):
        self.box_do[int(float(bit))] = int(float(state))
        return []

    def _cmd_ReadEI(self, *args):
        bit = int(float(args[-1]))
        return [self.end_di.get(bit, 0)]

    def _cmd_ReadEO(self, *args):
        bit = int(float(args[-1]))
        return [self.end_do.get(bit, 0)]

    def _cmd_SetEndDO(self, *args):
        bit = int(float(args[-2]))
        state = int(float(args[-1]))
        self.end_do[bit] = state
        return []

    def _cmd_WriteHoldingRegisters(self, *args):
        """模拟末端485写寄存器：rbt,slave,func,addr,count,*values。"""
        if len(args) < 5:
            raise _MockError(20006)
        slave, func, addr, count = map(int, args[1:5])
        values = [int(v) for v in args[5:]]
        if func not in (5, 6, 15, 16) or len(values) != count:
            raise _MockError(20006)
        for offset, value in enumerate(values):
            self.end_modbus[(slave, addr + offset)] = value
        return []

    def _cmd_ReadHoldingRegisters(self, *args):
        """模拟末端485读寄存器：rbt,slave,func,addr,count。"""
        if len(args) != 5:
            raise _MockError(20006)
        slave, func, addr, count = map(int, args[1:])
        if func not in (1, 2, 3, 4) or count < 1:
            raise _MockError(20006)
        return [self.end_modbus.get((slave, addr + offset), 0)
                for offset in range(count)]

    def _cmd_WayPoint(self, *args):
        """WayPoint,rbtID,pose*6,acs*6,tcp,ucs,speed,acc,radius,type,isJoint,...,cmdID"""
        values = list(args)
        # args: rbtID, pose*6, acs*6, tcp, ucs, speed, acc, radius,
        #       type, isJoint, isSeek, bit, state, cmdID  -> 共 24 个
        if len(values) < 24:
            raise _MockError(39501)
        pose = [float(v) for v in values[1:7]]
        acs = [float(v) for v in values[7:13]]
        move_type = int(float(values[18]))   # 0=MoveJ 1=MoveL
        is_joint = int(float(values[19]))
        if not self.enabled:
            raise _MockError(20014)
        if is_joint:
            self.joints = acs
        else:
            self.pose = pose
        self.waypoints.append({
            "type": move_type,
            "is_joint": is_joint,
            "pose": pose,
            "acs": acs,
            "tcp": values[13],
            "ucs": values[14],
            "speed": float(values[15]),
        })
        self.moving_until = time.monotonic() + self.motion_time
        return []


class _MockError(Exception):
    def __init__(self, code):
        self.code = code
        super().__init__(str(code))


def main() -> int:
    parser = argparse.ArgumentParser(description="Elfin 假控制器")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=10003)
    args = parser.parse_args()
    server = MockController(args.host, args.port).start()
    print("mock Elfin controller listening on %s:%d（Ctrl+C 退出）"
          % (args.host, server.port))
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("bye")
    finally:
        server.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
