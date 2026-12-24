#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""上机前一键自检：本机环境 + 到控制器的三层连通。

用法::

    python3 tools/0_env_check.py                     # 用 config.json 里的 IP
    python3 tools/0_env_check.py --host 192.168.0.10 # 临时指定控制器 IP
    python3 tools/0_env_check.py --skip-net          # 只查本机环境（无机器人时）

检查内容与判定：

  A. 本机环境（必须全过，否则退出码 1）
     1. Python >= 3.8
     2. 平台信息（Jetson 上应显示 linux / aarch64）
     3. 工程代码可导入（elfin 协议栈、机器人封装、异常模块）

  B. 到控制器连接（需要机器人已开机；失败退出码 2，会给出排查指引）
     4. TCP 10003 端口可连
     5. 协议探针：用工程自己的协议栈发 IsSimulation 并收到应答
     6. 网页端 http://<ip>/dist 可访问（信息性，失败不影响判定）

  C. 附加信息
     7. vendor/CPS.py 官方 SDK 是否就位（示例 5 用到，缺了不影响其他功能）

退出码：0=全部通过  1=本机环境有问题  2=环境OK但连不上控制器
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import socket
import sys
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

OK, FAIL, SKIP, INFO = "[OK]  ", "[FAIL]", "[SKIP]", "[INFO]  "


def _out(mark, msg):
    print("%s %s" % (mark, msg))


def main() -> int:
    parser = argparse.ArgumentParser(description="Elfin 控制工程上机前自检")
    parser.add_argument("--host", default=None, help="控制器 IP（默认读 config.json）")
    parser.add_argument("--port", type=int, default=None, help="端口（默认读 config.json）")
    parser.add_argument("--config", default=os.path.join(ROOT, "config.json"))
    parser.add_argument("--skip-net", action="store_true", help="只查本机环境，不连机器人")
    args = parser.parse_args()

    # Windows 的 GBK 控制台打不出部分字符时兜底
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    print("=" * 62)
    print("Elfin / 华沿机械臂 控制工程 · 上机前自检")
    print("=" * 62)

    env_fail = 0

    # --- A1. Python 版本 ------------------------------------------------
    v = sys.version_info
    if v >= (3, 8):
        _out(OK, "Python %d.%d.%d（>= 3.8）" % (v.major, v.minor, v.micro))
    else:
        _out(FAIL, "Python %d.%d.%d 过低，需要 >= 3.8" % (v.major, v.minor, v.micro))
        env_fail += 1

    # --- A2. 平台 --------------------------------------------------------
    _out(INFO, "平台: %s / %s" % (platform.system(), platform.machine()))
    if platform.system() == "Linux" and platform.machine() != "aarch64":
        _out(INFO, "Linux 但不是 aarch64——普通 PC 也能跑，仅提示")

    # --- A3. 工程导入 ----------------------------------------------------
    try:
        from elfin import protocol, robot, errors  # noqa: F401
        _out(OK, "工程代码可导入（elfin 协议栈/机器人封装/异常模块）")
    except Exception as exc:
        _out(FAIL, "工程代码导入失败: %r——目录不完整或文件损坏" % exc)
        env_fail += 1

    if env_fail:
        print("-" * 62)
        _out(INFO, "本机环境有问题：先解决 A 组再继续。重新解压部署包可排除文件损坏。")
        return 1
    _out(OK, "A. 本机环境全部通过")

    # --- 读取目标地址 ----------------------------------------------------
    host, port = args.host, args.port
    if host is None or port is None:
        try:
            with open(args.config, "r", encoding="utf-8") as fh:
                cfg = json.load(fh)
            host = host or cfg["network"]["host"]
            port = port or int(cfg["network"]["port"])
        except Exception as exc:
            _out(FAIL, "读配置 %s 失败: %r（或用 --host/--port 手动指定）"
                % (args.config, exc))
            return 1
    _out(INFO, "目标控制器: %s:%d" % (host, port))

    if args.skip_net:
        _out(SKIP, "--skip-net：跳过连接检查")
        return 0

    print("-" * 62)
    net_fail = 0

    # --- B4. TCP 端口 ----------------------------------------------------
    try:
        sock = socket.create_connection((host, port), timeout=5.0)
        sock.close()
        _out(OK, "TCP %s:%d 可连接" % (host, port))
    except OSError as exc:
        _out(FAIL, "TCP %s:%d 连不上（%s）" % (host, port, exc))
        net_fail += 1
        _out(INFO, "排查：1) ping %s 通不通（链路层） 2) 网线是否插在 LAN1/2/3"
            "（ROBOT 口是 EtherCAT 专用） 3) 电箱是否已开机、控制器是否启动完" % host)

    # --- B5. 协议探针（用工程自己的协议栈）--------------------------------
    if net_fail == 0:
        try:
            from elfin.protocol import ElfinLink
            link = ElfinLink(host, port, connect_timeout=5.0, default_timeout=5.0)
            with link:
                fields = link.execute("IsSimulation")
            _out(OK, "协议探针通过：IsSimulation -> %s" % (fields,))
            _out(INFO, "协议栈与控制器应答格式匹配，可以跑 examples/ 下的示例了")
        except Exception as exc:
            _out(FAIL, "协议探针失败: %s" % exc)
            net_fail += 1
            _out(INFO, "排查：端口开着但应答异常——确认连的是 Elfin 控制器（网页端"
                " http://%s/dist 能否打开）；固件版本差异见 README 第 7/8 节" % host)

    # --- B6. 网页端（信息性）----------------------------------------------
    try:
        req = urllib.request.Request("http://%s/dist" % host, method="HEAD")
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            _out(OK, "网页端 http://%s/dist 可访问（HTTP %s）" % (host, resp.status))
    except Exception as exc:
        _out(SKIP, "网页端不可访问（%s）——不影响 SDK 控制，仅示教器网页端用不了" % exc)

    # --- C7. 官方 SDK 就位（信息性）---------------------------------------
    cps = os.path.join(ROOT, "vendor", "CPS.py")
    if os.path.isfile(cps):
        _out(OK, "vendor/CPS.py 官方 SDK 就位（示例 5 可用）")
    else:
        _out(SKIP, "vendor/CPS.py 不存在——仅影响示例 5，其余功能不受影响")

    print("=" * 62)
    if net_fail == 0:
        _out(OK, "全部通过。下一步：python3 examples/1_read_status.py --power-on")
        return 0
    _out(FAIL, "环境 OK，但连不上控制器（按上面提示排查后重跑本脚本）")
    return 2


if __name__ == "__main__":
    sys.exit(main())
