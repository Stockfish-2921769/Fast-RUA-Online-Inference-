# elfin_vision

这是当前抓取应用目录。完整运行说明见[仓库README](../README.md)，算法、参数及三阶段代码差异见[项目说明](../docs/project.md)。

| 文件 | 职责 |
|---|---|
| `335_medicine_box_app_v7.py` | GUI、相机、OCR、分割、点云、预演和同次目标二次确认 |
| `publish_target.py` | 点云到Base、盒体几何估计、目标发布；不连接机械臂 |
| `grasp_geometry.py` | 补偿、开口间隙、自适应接触高度的计算 |
| `grasp_target.py` | 计划检查、开爪、悬停转向、下降、判抓与抬升 |
| `elfin_point_controller.py` | 常驻接管pending目标、执行和结果回传 |
| `gripper.py` | 夹爪末端Modbus通信及状态反馈 |
| `config_elfin.json` | 当前运行参数，修改后需重启两个进程 |
| `eye_to_hand.json` | 现有相机到Base的外参，不是单位阵占位 |
| `tools/` | 手眼标定采集与求解工具，保留供维护使用 |
| `tests/` | 离线几何、状态处理和模拟控制器测试 |

主程序文件名中的`v7`是沿用的入口名称。当前功能不再与原始v7程序相同；发布版本以仓库Git标签为准。

运行数据默认写到本目录的`results/<时间戳>/`，包含图像、深度、mask、点云、内参和执行日志。它们用于现场追溯，不随Git代码上传。先核对日志中的本次路径、TCP、补偿数值和阶段字段，再判断动作是否完成。

命令行预演示例（在本目录执行）：

```bash
python3 grasp_target.py --result-json results/<时间戳>/result.json --dry-run
```

该预演使用临时目标，不覆盖常驻控制器监听的正式pending文件。`hover_aligned`只表示悬停指令检查完成，不代表已经下降夹住，也不代表测得了实物夹角。
