# -*- coding: utf-8 -*-
"""Elfin / 华沿控制器命令通道（ASCII over TCP，默认端口 10003）。

帧格式与厂商 HuayanRobot CPS SDK（CPS.py，V1.1.1.0）完全一致：

==============  ==========================================
请求            ``Cmd,arg1,arg2,...,;``
成功应答        ``Cmd,OK,val1,val2,...,;``
失败应答        ``Cmd,Fail,<errorCode>,;``
==============  ==========================================

注意最后一个逗号：每个参数后面都跟一个逗号，最后以 ``;`` 结束。
例如 ``ReadActPos,0,;``、``Electrify,;``、``SetBoxDO,3,1,;``。

为什么自己实现而不是直接调厂商的 ``CPS.py``：

* 厂商随 SDK 提供的 Linux 库常见为 x86_64 的 ``.so``，Jetson 是 ARM64，
  不一定能加载；纯 Python 实现只要标准库，两种架构都能跑。
* 厂商参考实现里等待运动完成的分支在出错时会直接 ``os._exit(0)``，
  在需要长期运行的上位机程序里不可接受。

协议本身极简，这里只做：建链、加锁收发、超时、心跳、帧解析。
"""

from __future__ import annotations

import logging
import os
import socket
import threading
import time
from typing import List, Sequence

from .errors import (
    ElfinCommandError,
    ElfinConnectError,
    ElfinProtocolError,
    ElfinTimeout,
)

_MAX_FRAME = 1 << 20  # 单帧上限 1 MiB，防止异常数据把内存吃满


def _debug_logger():
    """``ELFIN_DEBUG=1`` 时把原始收发帧打到 stderr，联调时很有用。"""
    if os.environ.get("ELFIN_DEBUG", "").strip() in ("", "0", "false", "False"):
        return None
    logger = logging.getLogger("elfin.protocol")
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("[elfin] %(message)s"))
        logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    return logger


def format_value(value) -> str:
    """把参数格式化成协议要求的文本形式。

    控制器按 ASCII 解析，浮点数不能出现科学计数法（``1e-06``），
    因此这里统一用定点格式并去掉多余的 0。
    """
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, float):
        text = "%.6f" % value
        text = text.rstrip("0").rstrip(".")
        if text in ("", "-0", "-"):
            text = "0"
        return text
    return str(value)


def build_frame(command: str, args: Sequence = ()) -> str:
    """拼出请求帧：``Cmd,arg1,arg2,...,;``"""
    parts = [command]
    parts.extend(format_value(a) for a in args)
    return ",".join(parts) + ",;"


class ElfinLink:
    """到控制器的 TCP 命令通道。

    一个控制器可以同时被多个上位机连接（SDK 里的 boxID 概念），
    但同一进程内请共用一个 :class:`ElfinLink` 实例，因为控制器对
    同一连接的请求是串行应答的，并发写会串帧。
    """

    def __init__(
        self,
        host: str,
        port: int = 10003,
        connect_timeout: float = 5.0,
        default_timeout: float = 15.0,
        heartbeat: bool = True,
        heartbeat_interval: float = 1.0,
        logger=None,
    ):
        self.host = host
        self.port = int(port)
        self.connect_timeout = float(connect_timeout)
        self.default_timeout = float(default_timeout)
        self.heartbeat_enabled = bool(heartbeat)
        self.heartbeat_interval = float(heartbeat_interval)
        self.log = logger if logger is not None else _debug_logger()

        self._sock = None  # type: socket.socket | None
        self._lock = threading.Lock()
        self._hb_thread = None  # type: threading.Thread | None
        self._hb_stop = threading.Event()
        self.last_error = None  # type: object | None

    # ------------------------------------------------------------------
    # 连接管理
    # ------------------------------------------------------------------
    @property
    def is_open(self) -> bool:
        return self._sock is not None

    def connect(self) -> None:
        """建立 TCP 连接并启动心跳线程。"""
        if self._sock is not None:
            return
        try:
            sock = socket.create_connection(
                (self.host, self.port), timeout=self.connect_timeout
            )
        except OSError as exc:
            raise ElfinConnectError(
                "连不上 %s:%s（%s）。请检查网线/网段、控制器是否开机，"
                "以及 Jetson 与控制器是否同网段。" % (self.host, self.port, exc)
            )
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._sock = sock
        if self.heartbeat_enabled:
            self._start_heartbeat()

    def close(self) -> None:
        """停止心跳并关闭连接。"""
        self._hb_stop.set()
        thread = self._hb_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)
        self._hb_thread = None
        sock, self._sock = self._sock, None
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                sock.close()
            except OSError:
                pass

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    # ------------------------------------------------------------------
    # 收发
    # ------------------------------------------------------------------
    def execute(self, command: str, *args, **kwargs) -> List[str]:
        """发一条命令并返回数据字段（已去掉命令名、状态字和结尾分号）。

        :param command: 命令名，如 ``ReadActPos``
        :param args: 命令参数，按协议顺序给出
        :param timeout: 覆盖默认超时（秒）；``Electrify`` 这类要等几十秒
        :raises ElfinCommandError: 控制器返回 ``Fail``
        """
        timeout = float(kwargs.pop("timeout", self.default_timeout))
        if kwargs:
            raise TypeError("未知参数: %s" % ",".join(kwargs))
        if not self.is_open:
            raise ElfinConnectError("连接尚未建立，请先调用 connect()")
        frame = build_frame(command, args)
        if self.log:
            self.log.debug(">> %s", frame)
        with self._lock:
            sock = self._sock
            if sock is None:
                raise ElfinConnectError("连接已关闭")
            try:
                sock.sendall(frame.encode("utf-8"))
                raw = self._recv_frame(sock, timeout)
            except (ElfinConnectError, ElfinTimeout, ElfinProtocolError,
                    ElfinCommandError):
                raise
            except OSError as exc:
                self._fail()
                raise ElfinConnectError("与控制器通信失败：%s" % exc)
        if self.log:
            self.log.debug("<< %s", raw)
        return self._parse(command, raw)

    def _recv_frame(self, sock: socket.socket, timeout: float) -> str:
        """读到以 ``;`` 结尾的完整应答帧。"""
        deadline = time.monotonic() + timeout
        buf = b""
        while True:
            remain = deadline - time.monotonic()
            if remain <= 0:
                raise ElfinTimeout("等待应答超时（%.1fs）" % timeout)
            sock.settimeout(remain)
            try:
                chunk = sock.recv(4096)
            except socket.timeout:
                raise ElfinTimeout("等待应答超时（%.1fs）" % timeout)
            except OSError as exc:
                self._fail()
                raise ElfinConnectError("读取应答失败：%s" % exc)
            if not chunk:
                self._fail()
                raise ElfinConnectError("控制器关闭了连接")
            buf += chunk
            if len(buf) > _MAX_FRAME:
                raise ElfinProtocolError("应答帧超过 %d 字节，疑似串帧" % _MAX_FRAME)
            if buf.endswith(b";"):
                return buf.decode("utf-8", "ignore").strip()

    @staticmethod
    def _parse(command: str, frame: str) -> List[str]:
        """``Cmd,OK,a,b,;`` -> ``['a', 'b']``；``Cmd,Fail,123,;`` -> 抛异常。"""
        fields = frame.split(",")
        if len(fields) < 3:
            raise ElfinProtocolError("应答字段不足：%r" % frame)
        if fields[0] != command:
            raise ElfinProtocolError(
                "应答命令名不匹配：期望 %s，收到 %s" % (command, fields[0])
            )
        status = fields[1].strip().upper()
        if status == "FAIL":
            code_text = fields[2].strip()
            try:
                code = int(code_text)
            except ValueError:
                raise ElfinProtocolError("错误码不是整数：%r" % frame)
            raise ElfinCommandError(code, command)
        if status != "OK":
            raise ElfinProtocolError("未知状态字 %r（帧：%r）" % (fields[1], frame))
        # 最后一段是分号前的空串（因为每个参数后都有逗号），按厂商做法截掉
        return fields[2:-1]

    def _fail(self) -> None:
        """通信层出错后把连接标记为不可用，避免继续往坏 socket 上写。"""
        sock, self._sock = self._sock, None
        self._hb_stop.set()
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass

    # ------------------------------------------------------------------
    # 心跳：控制器侧掉线/重启时能尽早发现，免得运动指令石沉大海
    # ------------------------------------------------------------------
    def _start_heartbeat(self) -> None:
        self._hb_stop.clear()
        thread = threading.Thread(
            target=self._heartbeat_loop, name="elfin-heartbeat", daemon=True
        )
        self._hb_thread = thread
        thread.start()

    def _heartbeat_loop(self) -> None:
        while not self._hb_stop.is_set():
            time.sleep(self.heartbeat_interval)
            if self._hb_stop.is_set():
                return
            if not self._lock.acquire(False):
                # 正在等一条长指令（如 Electrify 要 40s+）时不要插队
                continue
            try:
                sock = self._sock
                if sock is None:
                    return
                sock.sendall(build_frame("IsSimulation").encode("utf-8"))
                self._recv_frame(sock, timeout=3.0)
            except Exception as exc:  # noqa: BLE001 - 心跳失败即判定链路断开
                self.last_error = exc
                if self.log:
                    self.log.warning("心跳失败，判定连接断开：%s", exc)
                self._fail()
                return
            finally:
                self._lock.release()
