# 用 Jetson 控制华沿（大族）Elfin 机械臂

> 目标：让 Jetson 通过网线直接控制这套 Elfin 机械臂——读状态、读关节/位姿、
> 发关节和直线运动指令、控制夹爪和 IO。
>
> 本目录是基于 `D:\开发\华研机械臂` 里那四份手册 + `V6SDK新.zip`（官方 SDK）整理出来的可运行工程。
> 纯 Python 标准库，Python 3.8+，x86 和 ARM64（Jetson）都能跑，
> **不需要**厂商的 `.so`，Jetpack 里自带的 `python3` 就能用。

---

## 0. 先说结论（文档里没直接写的那部分）

这四份文档是**操作与电气手册**，没有一页讲"外部计算机怎么编程控制"。把文档里散落
的线索拼起来，实际可用的控制入口只有三个：

| 入口 | 文档依据 | 能力 | 建议 |
|---|---|---|---|
| **控制器 TCP 命令接口（端口 10003）** | 文档未写；厂商 HuayanRobot Library（C#/C++/Python/Java）都包这一层 | 全部：使能、关节/直线/圆弧运动、IO、负载、安全状态 | ⭐ **主力方案**，本工程按它实现 |
| **Modbus TCP** | 软件说明书 4.7（机器人作客户端连 Modbus 服务端）、4.11.2（机器人可作从站，默认关闭） | IO 与寄存器级联动，不适合直接跑轨迹 | 与 PLC/传感器联动时用 |
| **机器人脚本里作 TCP 客户端** | 软件说明书 5.4.10~5.4.13（Communication/Send/Receive） | 机器人程序里收发字符串，动作逻辑写在示教器里 | 逻辑要留在示教器上时用 |

选第 1 条的理由：它是厂商 SDK 的底层，指令集完整、延迟低（毫秒级），
Jetson 上写 Python 就能用，也不用把控制逻辑塞进示教器程序。

> **好消息**：你目录里的 `V6SDK新.zip` 就是这套官方 SDK。其中
> `HansRobotPythonSDK/pyc文件/3.10.9/CPS.py` 是**纯 Python** 实现（不依赖 .so/.pyd），
> Jetson（ARM64）上可以直接用；C++ SDK 里还带了 `Linux/arm64/libHR_Pro.so`。
> 本工程不依赖它（自己实现了同样的协议），但也给了官方 SDK 的用法示例：
> `examples/5_official_sdk_demo.py`。两条路怎么选见
> [docs/02 第 7 节](docs/02-控制方案与协议.md)。

---

## 1. 目录结构

```
elfin_jetson/
├── README.md                  ← 本文件：快速上手 + 联调步骤 + 排错
├── config.json                ← 唯一需要改的配置文件（IP、限位、速度）
├── elfin/                     ← 控制库（本工程的代码核心）
│   ├── protocol.py            ← TCP 10003 上的 ASCII 协议：建链/收发/超时/心跳
│   ├── robot.py               ← ElfinRobot：连接、使能、运动、IO、状态、安全拦截
│   └── errors.py              ← 异常类型 + 状态机中文名
├── examples/                  ← 五个能直接跑的示例（按 1→4 顺序用）
│   ├── 1_read_status.py       ← 只读：验证网络与协议（第一次联调先跑这个）
│   ├── 2_move_joint.py        ← 关节小幅度运动（MoveJ）
│   ├── 3_move_line.py         ← 直线小位移（MoveL，视觉抓取用得上）
│   ├── 4_io_gripper.py        ← 末端 DO / 电箱 DO·DI / 夹爪脉冲
│   └── 5_official_sdk_demo.py ← 用厂商官方 SDK（CPS.py）做同样的事，可对比
├── tools/
│   ├── 0_env_check.py         ← 上机前一键自检：环境 + 三层连通（连真机前先跑）
│   └── mock_controller.py     ← 假控制器：没机器人也能跑通全流程
├── vendor/
│   └── CPS.py                 ← 官方 Python SDK（示例 5 用；其余功能不依赖它）
├── tests/
│   └── test_mock.py           ← 42 项自检（离线可跑）
└── docs/
    ├── 01-文档要点.md         ← 手册 + 官方 SDK 包里读到什么（含页码），哪些坑已经标出来
    ├── 02-控制方案与协议.md    ← 三种方案对比 + 10003 协议命令表
    └── 03-API速查.md          ← ElfinRobot 接口速查 + 常见配方 + 错误处理
```

---

## 2. 硬件：Jetson 怎么接

### 2.1 网络（必须）

Mini 电控箱的**工控机侧**有 `LAN1 / LAN2 / LAN3` 三个以太网口，说明书明确写了
"适用于 Modbus TCP、Ethernet TCP/IP"，这就是接 Jetson 的口。

```
[Jetson 网口] ──网线──> [Mini 电箱 LAN1/2/3]
```

* 直连或经交换机都行；直连时建议用 Jetson 的 `eth0`，别用 USB 网卡。
* 也可以走电箱自带 WiFi：SSID 为「机型+本体SN号」，默认密码 `<已隐去>`，
  连上后 Jetson 由电箱分配 IP。适合"移动底盘+机械臂"的场景，但链路稳定性
  不如网线，正式跑节拍建议用网线。
* **不要**占用电箱的 `ROBOT` 口（那是 EtherCAT 接本体控制线的），也不要插 `485`。

### 2.2 供电（必须）

| 项目 | 说明 |
|---|---|
| 电箱输入 | 48V(功率) / 24V(安全) / 12V(控制) 三路，见 Mini 电箱说明书第五章 |
| Jetson 供电 | **独立电源**（Orin Nano 建议 5V/5A 或 12V 宽压模块），不要从电箱 IO 口取电 |
| 共地 | Jetson 的 GND 与电箱 24V 的 GND 要共地（同一接地排），否则调试口容易丢包 |
| 接地 | 电箱 PE 必须接地；Jetson 外壳单独接地，避免地环流 |
| 散热 | 机器人工作环境 0~50℃，电箱刹车电阻壳温超 50℃ 会过热保护，机柜内要通风 |

> ⚠️ 电箱 IO 输出单路最大 1A、末端 DO 单路 0.4A 且**没有过流保护**
> （电气说明书 2.11 原文："工具中的数字输出端没有电流限制，若超过所规定的数据，
> 可能会导致永久性损坏"）。夹爪/电磁阀请经继电器或 IO 板转接，感性负载加续流二极管。

### 2.3 安全（红线）

* **物理急停必须保留**，接在电箱 `E-STOP` 口（两通道 PNP，24V 高电平=正常；
  任一路断开则机器人掉电）。Jetson 上的"停止"按钮**不能**代替急停。
* Jetson 是"非安全部件"：软件能做到的只是"不发危险指令 + 出错时发软停"，
  限位、碰撞、安全围栏仍由控制器负责。首次上机请让机械臂在安全围栏/光幕内，
  速度比例压到 10%，人在示教器旁随时能拍急停。
* 机器人一出报警/急停/安全保护停止，本库会立刻抛异常并拒绝继续下发运动指令。

---

## 3. 网络配置

### 3.1 查控制器 IP

示教器上：`菜单 → 管理 → 网络`，这里显示的就是控制器的 IP。出厂常见 `192.168.0.10`。
（说明书 1.2 / 9.5 节：静态 IP 不能是 `192.168.0.0`、`192.168.0.1`、`192.168.0.255`。）

### 3.2 给 Jetson 配同网段静态 IP

```bash
# 临时（重启失效），网卡名按 ip link 查，Jetson 常见 eth0 / enP8p1s0
sudo ip addr add 192.168.0.100/24 dev eth0
sudo ip link set eth0 up
```

永久配置走 Ubuntu 的 netplan（`/etc/netplan/01-elfin.yaml`）：

```yaml
network:
  version: 2
  ethernets:
    eth0:
      addresses: [192.168.0.100/24]
      dhcp4: false
      # 不要写 gateway，避免把默认路由抢走导致 Jetson 断网
```

### 3.3 验证三层

```bash
ping 192.168.0.10                       # 1) 链路通
nc -zv 192.168.0.10 10003               # 2) 10003 端口开着（没装 nc 用下面这行）
python3 -c "import socket;s=socket.create_connection(('192.168.0.10',10003),3);print('ok');s.sendall(b'IsSimulation,;');print(s.recv(256))"
curl -sI http://192.168.0.10/dist | head -1   # 3) 网页端能打开（说明书 1.2 节）
```

三条都通，再往下走。

---

## 4. 部署到 Jetson

```bash
# 从 Windows 拷整个 elfin_jetson 目录过去（scp / U 盘 / git 都行）
scp -r elfin_jetson jetson@<jetson-ip>:~/elfin_jetson

cd ~/elfin_jetson
python3 -V                       # 3.8 以上即可，不需要 pip install 任何东西
python3 tests/test_mock.py       # 离线自检：应打印 ALL PASSED
python3 tools/0_env_check.py     # 上机前自检：环境 + ping→10003→协议探针→网页端
```

`0_env_check.py` 的连接部分需要机器人已开机。退出码：0=全通过，
2=环境 OK 但连不上（按提示排查后重跑）；也可以 `--host <ip>` 临时指定，
`--skip-net` 只查本机。

自检通过说明代码本身没问题；接下来才是连真机。

想直接用官方 SDK 的话（本包已带，在 `vendor/`，其余功能不依赖它）：

```bash
ELFIN_SDK_DIR=vendor python3 examples/5_official_sdk_demo.py   # 只读；加 --move --yes 才动
```

---

## 5. 首次上机：按这五步走，每步只看一件事

| 步骤 | 命令 | 应该看到 | 不对时看 |
|---|---|---|---|
| ① 只读联调 | `python3 examples/1_read_status.py --power-on` | 型号、版本、状态机"待机/未使能"、六轴角度、位姿 | 第 7 节排错表 |
| ② 只读复看 | `python3 examples/1_read_status.py --watch 2` | 数字在变（说明在读真值） | 端口被占/另一个客户端在连着 |
| ③ 最慢单轴 | `python3 examples/2_move_joint.py --axis 1 --delta 5 --speed 5` | 先打印"现在在哪/要去哪"，手输 `yes` 后 J1 转 5° | 速度比例、限位、示教器是否在自动模式 |
| ④ 直线小位移 | `python3 examples/3_move_line.py --axis z --delta -10 --speed 20` | Z 下移 10mm，误差 < 0.5mm | TCP/UCS 名字是否与示教器一致 |
| ⑤ IO/夹爪 | `python3 examples/4_io_gripper.py --read` 然后 `--end-do 0 --state on` | 回读 ON，现场夹爪动作 | 接线、PNP 电平、继电器 |

小技巧：
* 第一次一定要有人在示教器旁，手放在急停上。
* `config.json` 里 `motion.override_percent` 先设 10，跑顺了再往上加。
* 每次改完配置不用改代码，示例会读 `config.json`；也可以用环境变量
  `ELFIN_CONFIG=/path/to/other.json` 指定别的配置。

---

## 6. 在 Jetson 上写自己的程序

```python
import logging
from elfin import ElfinRobot, ElfinSafetyStop

logging.basicConfig(level=logging.INFO)
robot = ElfinRobot.from_config("config.json", logger=logging.getLogger("elfin"))
robot.connect()                       # 上电(约45s) -> 起控制器 -> 复位 -> 使能

print(robot.read_status().summary())  # 已使能 | 静止 | 已上电 | 电箱已连接
print(robot.read_joints())            # [0.0, 0.0, 90.0, ...]  度
print(robot.read_pose())              # [X, Y, Z, RX, RY, RZ]  mm/度

robot.set_override(20)                # 全局速度比例 20%
robot.move_joint([0, 0, 90, 0, 90, 0], speed=15)          # 关节运动
robot.move_line([400, 0, 300, 180, 0, 180], speed=30)     # 直线运动

robot.set_end_do(0, True)             # 末端 DO0 置高（夹爪闭合）
print(robot.read_end_di(0))           # 读末端 DI0（夹爪到位信号）

robot.disconnect()
```

跟视觉配合的典型循环（伪代码）：

```python
while True:
    target = camera.get_grasp_pose()          # 相机给 Base 坐标系下的位姿
    robot.move_joint(robot.read_joints(), speed=10)          # 先回安全位
    robot.move_line([target.x, target.y, target.z + 80] + R, speed=40)  # 到上方
    robot.move_line(list(target.xyz) + R, speed=20)                      # 下插
    robot.set_end_do(0, True)                 # 夹爪闭合
    if robot.read_end_di(0):                  # 等到位信号，读不到就当失败
        robot.move_line([target.x, target.y, target.z + 100] + R, speed=40)
    else:
        robot.set_end_do(0, False)            # 没夹住，张开重来
```

完整接口见 [docs/03-API速查.md](docs/03-API速查.md)。

---

## 7. 常见问题

| 现象 | 原因 | 处理 |
|---|---|---|
| `连不上 192.168.0.10:10003` | 网段不对 / 网线插在 ROBOT 口 / 电箱没开机 | 按 3.3 三层排查；确认插的是 LAN1~3 |
| 连上了但 `ReadControllerState` 一直 0，60 秒后超时 | 机器人没上电，或本体 EtherCAT 线没插 | 加 `--power-on`；检查本体控制线；看示教器是否卡在初始化 |
| `SetOverride 返回错误码 20006` | 速度比例参数越界：协议要求线上传 **0.01~1 小数**（5%→0.05），早期版本误传百分数整数 | 本库已自动换算（2026-10 修复）；报错时日志会附控制器自己的解释（GetErrorCodeStr） | 
| `ConnectToBox 返回错误码 20018` | 电箱已处于连接/启动状态（开机自启、示教器已上过电）时重复连接，状态机拒绝 | 本库已自动跳过（2026-10 修复）；若后续 GrpReset 仍报错，看示教器有无未复位报警 | 
| `控制器返回错误码 20005` | 已上电但未使能，需要再发 `GrpEnable` | 本库已自动处理；仍报错说明被别的客户端占着 |
| 运动指令返回错误，提示 TCP/UCS | `config.json` 里的 `tcp_name`/`ucs_name` 与示教器配置不一致 | 示教器 `配置 → 设置 TCP` 看名字，改成一样的（默认 `TCP` / `Base`） |
| `单次关节位移超过上限` | 安全拦截生效 | 确认真要动这么多再 `force=True`，或调 `motion.max_step_deg` |
| `机器人未使能，请先调用 enable()` | 被去使能/掉了使能 | 先 `robot.reset()` 再 `robot.enable()` |
| `检测到急停` / `安全保护停止` | 安全回路被触发 | 现场排除后松开急停、`robot.reset()` |
| 等运动完成超时 | 点太远、被安全空间挡住、速度比例太低 | `robot.stop()`，看示教器报警；调 `motion.wait_timeout_s` |
| 两个程序抢同一个机器人 | 10003 虽是长连接，但并发指令会互相干扰 | 一个进程独占；要多人用就自己加把锁/服务化 |

更细的排错（systemd 常驻、抓包、日志）见 [docs/02-控制方案与协议.md](docs/02-控制方案与协议.md) 附的排查清单。

---

## 8. 这套代码的边界（请先知道）

* **已在本机验证**：
  * `tests/test_mock.py` 42 项全过，示例 1~4 在假控制器上跑通
    （连接→使能→读状态→MoveJ→MoveL→IO→去使能→重连）。
  * **与官方 SDK 交叉验证**：把 `V6SDK新.zip` 里官方的 `CPS.py` 客户端接到本工程的
    假控制器上，`HRIF_Connect / ReadRobotState(13 字段) / ReadActPos(24 值) /
    HRIF_MoveJ / HRIF_MoveL / SetBoxDO / SetEndDO` 全部返回 0 且数据一致。
    说明协议实现与官方 SDK 逐字节一致，不是"看起来像"。
  * 协议字段与官方 SDK 源码（V1.1.0.0，5937 行）逐条核对：`WayPoint` 参数顺序、
    `ReadRobotState` 13 个状态位的含义、`ReadActPos` 24 个值的分段。
* **未在真机验证**：我这里没有机械臂。上机时最可能出问题的是三处——
  ① `tcp_name`/`ucs_name` 名字对不上；② 固件版本差异导致某条命令的应答字段
  数量不同（本库会报"字段不足"，改 `elfin/robot.py` 里对应解析即可）；
  ③ 示教器模式/权限限制。三处都有明确报错信息，按第 7 节改配置即可。
* **不做的事情**：不做轨迹插补（交给控制器）、不做安全逻辑（交给安全回路）、
  不做多机调度。这些要么控制器已经做了，要么不该由上位机 Python 做。
* 若你更想用厂商原版 SDK：把 `elfin/protocol.py` 换成 `CPS.CPSClient` 即可，
  `elfin/robot.py` 里 `_rpc()` 一处适配就行（见 docs/02 第 5 节）。
