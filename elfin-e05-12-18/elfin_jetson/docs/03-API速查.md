# ElfinRobot 接口速查

```python
from elfin import ElfinRobot
robot = ElfinRobot.from_config("config.json", logger=logging.getLogger("elfin"))
```

---

## 1. 生命周期

| 方法 | 说明 |
|---|---|
| `connect(power_on=True, enable=True)` | 完整上电流程。`power_on=False` 跳过上电（机器人已在运行时）；`enable=False` 只连不使能（只读/IO 用） |
| `disconnect(power_off=False)` | 关连接。`power_off=True` 会先去使能再 `BlackOut` 下电（**会松抱闸**，机械臂可能下沉） |
| `enable()` / `disable()` | 使能 / 去使能（自动处理 20005 补发逻辑） |
| `reset()` | 清报警 |
| `stop()` | 软停（等同 `GrpStop`），不是急停 |
| `connected` | 属性，连接是否可用 |
| `with ElfinRobot(cfg) as robot:` | 上下文管理器，退出时 `disconnect()` |

---

## 2. 读状态

| 方法 | 返回 | 说明 |
|---|---|---|
| `read_status()` | `RobotStatus` | 13 个状态位；`.summary()` 直接给人看 |
| `read_fsm()` | `(int, str)` | 状态机编号 + 中文名 |
| `read_joints()` | `[6] float` | 关节角（度） |
| `read_pose()` | `[6] float` | 当前笛卡尔位姿（mm/度），取自 `ReadActPos[6:12]` |
| `read_act_pos()` | `dict` | `joints` / `pose` / `tcp_pose` / `ucs_pose` 四组 |
| `read_override()` | `int` | 速度比例 1–100 |
| `read_version()` | `list[str]` | 整机/CPS/控制器/电箱/固件版本 |
| `read_model()` | `str` | 型号 |
| `error_text(code)` | `str` | 错误码转文字（走控制器查询） |

`RobotStatus` 字段：`moving, enabled, error, error_code, error_axis, braking,
paused, emergency, safeguard, electrified, box_connected, blending_done,
in_actual_pose, raw`。

---

## 3. 运动

### 3.1 关节运动

```python
robot.move_joint(
    joints=[0, 0, 90, 0, 90, 0],   # 6 个关节角（度）
    speed=15,                       # °/s，默认 config.motion.speed_joint
    accel=None,                     # °/s²，默认 config；小于 speed 会自动抬到 2*speed
    blend=0.0,                      # 平滑半径 mm，0=精确停止
    wait=True,                      # 阻塞到停稳
    force=False,                    # 跳过"单次位移过大"拦截
)
```

### 3.2 直线运动

```python
robot.move_line(
    pose=[400, 0, 300, 180, 0, 180],  # [X,Y,Z,RX,RY,RZ]，在 ucs_name 坐标系下
    speed=30,                          # mm/s
    accel=None,
    blend=0.0,
    wait=True,
    joints_hint=None,                  # 逆解参考关节角，默认用当前关节角
    force=False,
)
```

### 3.3 等待与中断

```python
robot.wait_motion_done(timeout=None, blend=False, poll=0.05)
```

* `blend=False`：等到完全停稳（`字段11==1 且 字段0==0`）
* `blend=True`：只等平滑过渡排空（连续路点的中间点）
* 期间一旦发现急停/安全保护停止/报警/掉使能 → 立刻抛异常（不会傻等）

### 3.4 运动前的自动拦截（默认全部生效）

| 检查 | 触发时的异常 | 怎么调 |
|---|---|---|
| 关节角超 `limits.joint_min/max` | `ElfinSafetyStop` | 按型号改 `config.json` |
| 单次关节位移 > `motion.max_step_deg` | `ElfinSafetyStop` | 调大，或 `force=True` |
| 单次直线位移 > `motion.max_step_mm` | `ElfinSafetyStop` | 同上 |
| 直线目标点在 `limits.cartesian_min/max` 外 | `ElfinSafetyStop` | 配工作空间盒，或改配置 |
| 速度 > `max_speed_joint/line` | `ElfinSafetyStop` | 调低速度或改上限 |
| 未使能 / 有报警 / 急停 / 安全保护停止 | `ElfinNotReady` / `ElfinCommandError` / `ElfinSafetyStop` | 先复位、松开急停、`enable()` |

---

## 4. 速度比例与负载

```python
robot.set_override(20)          # 全局速度比例 1–100
robot.set_payload(1.2, (0, 0, 60))   # 1.2kg，重心在法兰前 60mm
```

> `set_payload` 会影响控制器的碰撞检测与力矩补偿，**换了工具一定要重设**。
> 也可以示教器里做负载辨识后不设，但别留一个错的旧值。

---

## 5. IO

```python
robot.set_box_do(bit, True)     # 电箱 CO0–CO7（PNP，单路 ≤1A）
robot.read_box_di(bit)          # 电箱 CI0–CI7
robot.read_box_do(bit)          # 回读 CO
robot.set_end_do(bit, True)     # 末端 DO0–DO2（PNP，单路 ≤0.4A，无过流保护）
robot.read_end_di(bit)          # 末端 DI0–DI2
robot.read_end_do(bit)          # 回读末端 DO
```

夹爪常用写法：

```python
robot.set_end_do(0, True);  time.sleep(0.3)
gripped = robot.read_end_di(0)     # 夹爪到位信号
```

---

## 6. 异常层次

```
ElfinError
├── ElfinConnectError   连不上 / 连接被关闭 / 发送失败
├── ElfinTimeout        等应答超时、等控制器启动超时、等运动完成超时
├── ElfinProtocolError  帧格式不对（命令名不匹配、字段数不足）
├── ElfinCommandError   控制器明确返回 Fail,<code>   → .code
├── ElfinNotReady       未连接/未使能/未上电
└── ElfinSafetyStop     急停、安全保护停止、上位机安全拦截
```

推荐的处理骨架：

```python
try:
    robot.move_line(target, speed=30)
except ElfinSafetyStop as exc:      # 安全类：停下、报警、等人处理
    robot.stop()
    log.error("安全拦截：%s", exc)
    raise
except ElfinCommandError as exc:    # 控制器定义类：查表后决定重试还是复位
    log.error("控制器报错 %s：%s", exc.code, robot.error_text(exc.code))
    robot.reset()
except ElfinTimeout as exc:         # 超时：先停，再判断是网络还是被挡住
    robot.stop()
    log.error("超时：%s", exc)
except ElfinConnectError:           # 链路断了：重连（注意别在运动中断言重连安全）
    robot.disconnect()
    robot.connect()
```

> 链路断在运动中间时，控制器会按自己的规划继续走完当前路点；
> 重连后**先读状态**再决定下一步，不要立刻重发运动指令。

---

## 7. 配置项（`config.json`）

| 段 | 键 | 含义 |
|---|---|---|
| `network` | `host` / `port` | 控制器 IP / 端口（10003） |
| | `connect_timeout_s` | 建链超时 |
| | `command_timeout_s` | 单条命令默认超时（长指令在代码里单独放宽） |
| | `heartbeat` | 是否每秒发 `IsSimulation` 探活 |
| `robot` | `tcp_name` / `ucs_name` | 工具坐标/用户坐标名字，**必须与示教器一致** |
| | `box_id` / `robot_id` | 多机/多轴组用，单机填 0 |
| `motion` | `speed_joint` / `accel_joint` | 默认关节速度/加速度（°/s、°/s²） |
| | `speed_line` / `accel_line` | 默认直线速度/加速度（mm/s、mm/s²） |
| | `max_speed_joint` / `max_speed_line` | 上限，超过直接拒绝 |
| | `override_percent` | 示例脚本会把它设给控制器 |
| | `wait_timeout_s` | 等运动完成超时 |
| | `max_step_deg` / `max_step_mm` | 单次运动幅度上限 |
| `limits` | `joint_min` / `joint_max` | 逐轴限位 |
| | `cartesian_min` / `cartesian_max` | 可选的工作空间盒（XYZ） |

环境变量 `ELFIN_CONFIG` 可指定其它配置文件；`ELFIN_DEBUG=1` 打印原始收发帧。

---

## 8. 常用配方

**① 开机后不做运动，只确认一切正常**

```python
robot.connect(power_on=False, enable=False)
print(robot.read_status().summary(), robot.read_fsm())
robot.disconnect()
```

**② 回到一个安全位（先关节运动，再小直线下插）**

```python
robot.set_override(15)
robot.move_joint([0, -20, 100, 0, 80, 0], speed=20)
robot.move_line([450, 0, 350, 180, 0, 180], speed=40)
```

**③ 连续路点走顺滑（中间点给平滑半径）**

```python
robot.move_joint([10, -20, 100, 0, 80, 0], speed=30, blend=10, wait=False)
robot.move_joint([20, -20, 100, 0, 80, 0], speed=30, blend=10, wait=False)
robot.move_joint([20, -30, 110, 0, 80, 0], speed=30, blend=0, wait=True)
```

**④ 抓取一次**

```python
def pick(pose, approach=80.0):
    above = list(pose[:3]) + [pose[3], pose[4], pose[5]]
    above[2] += approach
    robot.move_line(above, speed=60)
    robot.move_line(pose, speed=25)
    robot.set_end_do(0, True)
    time.sleep(0.3)
    ok = robot.read_end_di(0)
    robot.move_line(above, speed=25)
    return ok
```

**⑤ 有了视觉，但机械臂在动的时候别让相机结果过期**

```python
pose = camera.get_pose(max_age=0.3)      # 自己实现时间戳校验
if pose is None:
    return                                # 帧太旧，丢弃
robot.move_line(pose, speed=25)
```
