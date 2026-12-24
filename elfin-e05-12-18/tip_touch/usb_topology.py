#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
usb_topology.py — USB 控制器/拓扑/带宽工具 (仅 Linux/Jetson 有效)

功能:
  1. 扫描 /sys/bus/usb/devices, 得到每个 USB 控制器(总线)及其下挂设备树
  2. 识别相机类设备 (有 video4linux 节点 或 名称含相机关键字)
  3. 定位 Orbbec(VID=2bc5) / HP60C(Angstrong) / 普通 UVC 相机各在哪条总线
  4. 提供带宽容量: USB2=480Mbps, USB3=5000Mbps (按设备实际协商速度)

CLI 用法:
    python3 usb_topology.py          # 打印 USB 拓扑树 + 相机定位
"""
import os
import re

USB_SYSFS = "/sys/bus/usb/devices"

# Orbbec 官方 VID
ORBBEC_VIDS = {"2bc5"}
# 安思疆 Angstrong (HP60C 系列) VID — 实测 3482:6723 "ASJ ZNX_NVT"
ANGSTRONG_VIDS = {"3482"}
# 已知 3D 相机关键字 (HP60C 为安思疆 Angstrong)
CAM_KEYWORDS = ("orbbec", "gemini", "hp60c", "angstrong", "camera", "webcam",
                "uvc", "depth", "usb2.0 camera", "logicool", "logitech")

USB_SPEED_NAME = {
    "1.5": "1.5Mbps(LS)",
    "12": "12Mbps(FS)",
    "480": "480Mbps(HS/USB2)",
    "5000": "5Gbps(SS/USB3)",
    "10000": "10Gbps(SS+/USB3.1)",
}


def _read(path):
    """读 sysfs 单值文件, 失败返回空串"""
    try:
        with open(path, "r") as f:
            return f.read().strip()
    except Exception:
        return ""


class UsbDevice:
    """一个 USB 设备 (非根集线器)"""
    def __init__(self, sysfs_dir):
        self.sysfs_dir = sysfs_dir
        self.name = os.path.basename(sysfs_dir)              # 如 "2-1.2"
        self.busnum = int(_read(os.path.join(sysfs_dir, "busnum")) or 0)
        self.devpath = _read(os.path.join(sysfs_dir, "devpath"))
        self.vid = _read(os.path.join(sysfs_dir, "idVendor")).lower()
        self.pid = _read(os.path.join(sysfs_dir, "idProduct")).lower()
        self.product = _read(os.path.join(sysfs_dir, "product"))
        self.manufacturer = _read(os.path.join(sysfs_dir, "manufacturer"))
        self.serial = _read(os.path.join(sysfs_dir, "serial"))
        self.speed = _read(os.path.join(sysfs_dir, "speed"))  # Mbps, 如 480/5000
        self.v4l2_nodes = []                                  # ["video0", ...]

    @property
    def speed_name(self):
        return USB_SPEED_NAME.get(self.speed, self.speed + "Mbps")

    @property
    def is_orbbec(self):
        return self.vid in ORBBEC_VIDS or "orbbec" in self.desc_lower

    @property
    def is_hp60c(self):
        d = self.desc_lower
        return (self.vid in ANGSTRONG_VIDS or "hp60c" in d
                or "angstrong" in d or "asj" in d)

    @property
    def desc_lower(self):
        return (self.product + " " + self.manufacturer).lower()

    @property
    def is_camera_like(self):
        if self.v4l2_nodes:
            return True
        return any(k in self.desc_lower for k in CAM_KEYWORDS)

    def __repr__(self):
        return (f"bus{self.busnum} {self.name} [{self.vid}:{self.pid}] "
                f"{self.product} ({self.speed_name})")


class UsbBus:
    """一个 USB 控制器 (根集线器) 及其下挂设备"""
    def __init__(self, busnum, speed_mbps):
        self.busnum = busnum
        self.speed_mbps = speed_mbps or 0        # 根集线器能力
        self.devices = []

    @property
    def label(self):
        cap = USB_SPEED_NAME.get(str(self.speed_mbps),
                                 f"{self.speed_mbps}Mbps")
        return f"usb{self.busnum} ({cap})"

    @property
    def capacity_mbps(self):
        return float(self.speed_mbps)


def scan():
    """返回 (buses: {busnum: UsbBus}, devices: [UsbDevice])"""
    # 1. 根集线器 usbN
    buses = {}
    devices = []
    if not os.path.isdir(USB_SYSFS):
        return buses, devices

    # 2. 设备节点: 形如 "2-1", "2-1.3" (接口节点含 ':' 跳过)
    for entry in os.listdir(USB_SYSFS):
        if ":" in entry or entry.startswith("usb"):
            continue
        if not re.match(r"^\d+-", entry):
            continue
        full = os.path.join(USB_SYSFS, entry)
        dev = UsbDevice(full)
        if dev.busnum == 0:
            continue
        devices.append(dev)
        if dev.busnum not in buses:
            # 容量未知时用设备协商速度兜底
            buses[dev.busnum] = UsbBus(dev.busnum, int(dev.speed or 480))

    # 3. 根集线器容量 (比设备速度更准)
    for entry in os.listdir(USB_SYSFS):
        m = re.match(r"^usb(\d+)$", entry)
        if not m:
            continue
        busnum = int(m.group(1))
        sp = _read(os.path.join(USB_SYSFS, entry, "speed"))
        if busnum in buses and sp:
            buses[busnum].speed_mbps = int(float(sp))

    # 4. 挂 video4linux 节点到设备
    v4l2_root = "/sys/class/video4linux"
    if os.path.isdir(v4l2_root):
        for node in os.listdir(v4l2_root):
            link = os.path.join(v4l2_root, node, "device")
            try:
                real = os.path.realpath(link)
            except Exception:
                continue
            for dev in devices:
                if real == dev.sysfs_dir or real.startswith(dev.sysfs_dir + "/"):
                    dev.v4l2_nodes.append(node)
                    break

    for dev in devices:
        if dev.busnum in buses:
            buses[dev.busnum].devices.append(dev)

    return buses, devices


def find_orbbec(devices):
    return [d for d in devices if d.is_orbbec]


def find_hp60c(devices, exclude=None):
    """按名称找 HP60C; 找不到时退回 '剩下的非 Orbbec 相机类设备'"""
    excl = set(id(d) for d in (exclude or []))
    hits = [d for d in devices if d.is_hp60c and id(d) not in excl]
    if hits:
        return hits
    # 兜底: 非 Orbbec、非排除、带 video 节点的设备
    return [d for d in devices
            if d.v4l2_nodes and not d.is_orbbec and id(d) not in excl]


def find_plain_uvc(devices, exclude=None):
    """普通 UVC 相机 (排除 Orbbec / HP60C)"""
    excl = set(id(d) for d in (exclude or []))
    return [d for d in devices
            if d.is_camera_like and not d.is_orbbec and id(d) not in excl]


def v4l2_busnum_map():
    """{/dev/videoN: busnum} — 供 V4L2 相机面板把流归到 USB 控制器"""
    buses, devices = scan()
    m = {}
    for d in devices:
        for n in d.v4l2_nodes:
            m[n] = d.busnum
    return m


def match_bus_by_serial(serial, devices):
    """Orbbec: 用 SDK 序列号匹配 sysfs 设备, 返回 busnum 或 None"""
    if not serial:
        return None
    for d in devices:
        if d.serial and d.serial.strip() == serial.strip():
            return d.busnum
    return None


def find_by_bus_port(busnum, port_numbers):
    """按 总线号+端口路径(如 '1.2') 定位设备。

    HP60C 的 ascamera 驱动启动时会在日志里打印:
        usb camera / bnum:2 / dnum:3 / port_numbers:1.2
    HP60C 走 libusb 直连, 内核无 UVC 节点, 只能靠这个定位。
    """
    _, devices = scan()
    port = str(port_numbers).strip()
    for d in devices:                      # 精确匹配
        if d.busnum == busnum and d.devpath == port:
            return d
    for d in devices:                      # 宽松: devpath 以 port 开头
        if d.busnum == busnum and d.devpath.startswith(port):
            return d
    return None


# ---------------------------------------------------------------------------
# CLI: 打印拓扑
# ---------------------------------------------------------------------------
def _cli():
    buses, devices = scan()
    if not buses:
        print("未扫描到 USB 设备 (此工具只能在 Jetson/Linux 上运行)")
        return
    print("=" * 72)
    print("USB 控制器与设备树")
    print("=" * 72)
    for busnum in sorted(buses):
        bus = buses[busnum]
        print(f"\n[{bus.label}]  容量 {bus.capacity_mbps:.0f} Mbps")
        for d in bus.devices:
            v4l2 = f"  video={','.join(d.v4l2_nodes)}" if d.v4l2_nodes else ""
            tag = ""
            if d.is_orbbec:
                tag = "  <-- Orbbec"
            elif d.is_hp60c:
                tag = "  <-- HP60C?"
            elif d.is_camera_like:
                tag = "  <-- 相机类"
            print(f"  {d.name:10s} [{d.vid}:{d.pid}] {d.product:32s}"
                  f" @{d.speed_name}{v4l2}{tag}")
    print("\n提示: 3D 相机(Gemini335/HP60C)建议插 USB3 (5Gbps) 口;")
    print("      普通 2D 相机高分辨率 RAW 流(YUYV)单个即可吃满 USB2 480Mbps。")


if __name__ == "__main__":
    _cli()
