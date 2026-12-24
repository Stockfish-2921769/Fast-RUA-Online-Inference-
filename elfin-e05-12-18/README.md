# Elfin E05 控制与视觉抓取代码（12-18 版）

2026-12-24 从 Jetson 的 `~/Desktop/12-18` 备份，供查阅和追溯。

| 目录 | 用途 |
| --- | --- |
| `elfin_jetson` | 机械臂控制库、示例、假控制器和协议文档 |
| `elfin_vision` | 药盒识别、手眼标定、夹爪控制和抓取 |
| `tip_touch` | 针尖触碰指定点的试验程序 |

## 未包含的内容

这是公开仓库，因此以下文件没有上传：

- 厂商 SDK `elfin_jetson/vendor/CPS.py`（版权归 Huayan Robotics）。`examples/5_official_sdk_demo.py` 需要它，其他示例不需要。
- 模型权重 `FastSAM-s.pt`、`FastSAM-x.pt`、`mobile_sam.pt`，应放在 `elfin_vision/` 下。
- 标定与界面图片、内部试验汇报及其生成脚本、四点标定记录。
- 日志和 Python 缓存。

`elfin_jetson/README.md` 和 `docs/01-文档要点.md` 中的设备默认密码已隐去，其余文件与原件一致。

## 安全提示

- `ElfinRobot.connect()` 默认会上电并使能。即使传入 `power_on=False, enable=False`，它仍会发送 `ConnectToBox` 和 `GrpReset`（清除报警），并非纯只读。
- 配置中没有设置工作空间边界（`cartesian_min/max` 为空）。
- 标定和工具参数只对应当时的现场，换环境后必须重新标定。
