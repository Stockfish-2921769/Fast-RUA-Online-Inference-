#!/usr/bin/env bash
# 独立HP60C抓取页；仅本进程连接机械臂。
set -e
cd "$(dirname "$0")"
for setup in /opt/ros/*/setup.bash; do
    if [ -f "$setup" ]; then source "$setup"; break; fi
done
for workspace in "$HOME/ascamera_ws" "$HOME/ascam_ws" "$HOME/ascam_ros2_ws"; do
    if [ -f "$workspace/install/setup.bash" ]; then source "$workspace/install/setup.bash"; break; fi
done
modules='PyQt5,cv2,numpy,rclpy,tf2_ros,torch,ultralytics'
for option in "$@"; do
    if [ "$option" = "--from-335" ]; then modules="$modules,pyorbbecsdk"; fi
done
if [ -n "${HP60C_PYTHON:-}" ]; then
    chosen_python="$HP60C_PYTHON"
else
    chosen_python=""
    for candidate in python3 "$HOME/miniconda3/envs/zhuzhou/bin/python" "$HOME/miniconda3/envs/4paddle/bin/python"; do
        if "$candidate" -c "import $modules" 2>/dev/null; then
            chosen_python="$candidate"; break
        fi
    done
fi
if [ -z "$chosen_python" ]; then
    echo "未找到同时支持以下依赖的解释器  $modules"
    echo '先激活原识别环境并source ROS，或指定 HP60C_PYTHON=/实际/python路径。'
    exit 1
fi
# 避免OpenCV导入时选择其内置Qt插件目录，保留用户显式指定的路径。
exec "$chosen_python" hp60c_grasp_app.py "$@"
