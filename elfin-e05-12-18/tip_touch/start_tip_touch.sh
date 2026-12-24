#!/usr/bin/env bash
# 尖点触碰页。示教器法兰 TCP 全 0。不要与抓取页同时开。
set -e
cd "$(dirname "$0")"
for setup in /opt/ros/*/setup.bash; do
    if [ -f "$setup" ]; then source "$setup"; break; fi
done
for workspace in "$HOME/ascamera_ws" "$HOME/ascam_ws" "$HOME/ascam_ros2_ws"; do
    if [ -f "$workspace/install/setup.bash" ]; then source "$workspace/install/setup.bash"; break; fi
done
modules='PyQt5,cv2,numpy,rclpy,torch,ultralytics,pyorbbecsdk'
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
    echo '用与抓取页相同的 Python，或指定 HP60C_PYTHON。'
    exit 1
fi
echo "启动 12-18 tip_touch：$chosen_python $(pwd)/tip_touch_app.py"
exec "$chosen_python" tip_touch_app.py "$@"
