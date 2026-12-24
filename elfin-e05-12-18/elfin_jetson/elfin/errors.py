# -*- coding: utf-8 -*-
"""异常类型与状态码说明。

接口返回值的含义（与华沿 HuayanRobot CPS SDK 一致）：

* ``0``           调用成功
* ``39500~39505`` 客户端侧问题（未连接 / 参数错 / 收发超时 / 协议不匹配）
* 其它正整数      控制器返回的错误码，可用 ``GetErrorCodeStr,<code>,;`` 取文字说明

所以本模块只管"客户端侧"的异常；控制器错误统一是 :class:`ElfinCommandError`。
"""

from __future__ import annotations


class ElfinError(Exception):
    """所有本 SDK 异常的基类。"""


class ElfinConnectError(ElfinError):
    """TCP 连接建立失败，或连接被控制器/网络断开。"""


class ElfinTimeout(ElfinError):
    """在超时时间内没有收到完整应答帧。"""


class ElfinProtocolError(ElfinError):
    """应答帧不符合协议（命令名不匹配、字段数不足、状态字未知等）。"""


class ElfinCommandError(ElfinError):
    """控制器明确返回 Fail,<错误码>。"""

    def __init__(self, code: int, command: str = "", detail: str = ""):
        self.code = code
        self.command = command
        self.detail = detail
        msg = "控制器返回错误码 %s" % code
        if command:
            msg += "（命令 %s）" % command
        if detail:
            msg += "：%s" % detail
        msg += "。可用 GetErrorCodeStr 查询含义，或查看示教器报警信息。"
        super().__init__(msg)


class ElfinNotReady(ElfinError):
    """机器人未使能 / 未连接到控制器，拒绝执行运动类指令。"""


class ElfinSafetyStop(ElfinError):
    """急停、安全光幕、碰撞停止等安全状态被触发，运动被中止。"""


#: CPS 状态机（ReadCurFSM / ReadCurFSM,<rbtID>,; 返回的状态号）文字说明。
FSM_NAMES = {
    0: "预初始化",
    1: "初始化",
    2: "电箱断开",
    3: "电箱连接中",
    4: "急停处理中",
    5: "急停",
    6: "48V 断电中",
    7: "48V 已断电",
    8: "48V 上电中",
    9: "安全保护处理中",
    10: "安全保护停止",
    11: "安全保护恢复中",
    12: "安全保护状态",
    13: "控制器断开中",
    14: "控制器已断开",
    15: "控制器连接中",
    16: "控制器版本不匹配",
    17: "EtherCAT 错误",
    18: "控制器自检中",
    19: "复位中",
    20: "机器人超出安全空间",
    21: "碰撞停止",
    22: "错误",
    23: "使能中",
    24: "未使能",
    25: "运动中",
    26: "长点动运动",
    27: "停止中",
    28: "去使能中",
    29: "开启自由驱动中",
    30: "关闭自由驱动中",
    31: "自由驱动",
    32: "机器人保持",
    33: "待机",
    34: "脚本运行中",
    35: "脚本暂停处理中",
    36: "脚本暂停",
    37: "脚本停止中",
    38: "脚本已停止",
    39: "HRApp 断开",
    40: "HRApp 错误",
    41: "负载辨识中",
    42: "抱闸操作中",
    43: "温度过低",
    44: "FT 开启自由驱动中",
    45: "FT 关闭自由驱动中",
    46: "FT 自由驱动",
}


def fsm_name(code: int) -> str:
    """把状态机编号翻译成中文名称。"""
    return FSM_NAMES.get(int(code), "未知状态(%s)" % code)
