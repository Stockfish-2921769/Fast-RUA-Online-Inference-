"""连接、拍照、直线移动。示教器 TCP 必须全 0。"""
import json
import os
import queue
import sys
import time
from contextlib import redirect_stdout
from pathlib import Path

from PyQt5.QtCore import QThread, pyqtSignal

from wrist_geometry import flange_pose_in_base, stable_poses

HERE = Path(__file__).resolve().parent


class _Log:
    def __init__(self, signal):
        self.signal = signal
        self.buffer = ''

    def write(self, text):
        self.buffer += text
        while '\n' in self.buffer:
            line, self.buffer = self.buffer.split('\n', 1)
            if line:
                self.signal.emit(line)

    def flush(self):
        pass


def _elfin_homes(config):
    raw = []
    env = os.environ.get('ELFIN_HOME')
    if env:
        raw.append(Path(env))
    raw.append(Path(config.get('elfin_home', '../elfin_jetson')))
    raw.append(HERE / '../elfin_jetson')
    raw.append(HERE / '../12-17/elfin_jetson')
    seen, homes = set(), []
    for item in raw:
        path = item if item.is_absolute() else (HERE / item).resolve()
        if path in seen:
            continue
        seen.add(path)
        homes.append(path)
    return homes


def make_robot(config):
    homes = _elfin_homes(config)
    home = next((p for p in homes if (p / 'elfin' / '__init__.py').is_file()), None)
    if home is None:
        raise ImportError('找不到 elfin 包。已试：' + '；'.join(str(p) for p in homes)
                          + '。把 tip_touch 放在 12-17 下与 elfin_jetson 同级，或设置 ELFIN_HOME。')
    if str(home) not in sys.path:
        sys.path.insert(0, str(home))
    from elfin import ElfinRobot

    class TipRobot(ElfinRobot):
        def read_pose(self):
            if (self.tcp_name, self.ucs_name) != ('TCP', 'Base'):
                raise ValueError('请把 config 和示教器都保持 TCP / Base 法兰全 0')
            return flange_pose_in_base(self.read_act_pos())

    return TipRobot(config)


class DeviceWorker(QThread):
    completed = pyqtSignal(str, object)
    failed = pyqtSignal(str, str)
    log = pyqtSignal(str)

    def __init__(self, camera, config_path, parent=None):
        super().__init__(parent)
        self.camera = camera
        self.config_path = Path(config_path)
        self.commands = queue.Queue()
        self.robot = None
        self.keep_running = True

    def submit(self, name, data=None):
        self.commands.put((name, data))

    def shutdown(self):
        self.keep_running = False

    def _snapshot(self, warmup=False):
        if self.robot is None:
            raise ValueError('先连接机械臂')
        if self.robot.read_status().moving:
            raise ValueError('机械臂仍在移动，请停稳后拍照')
        before = self.robot.read_act_pos()
        time.sleep(1.0 if warmup else 0.3)
        after = time.monotonic()
        pair = self.camera.snapshot(after, timeout=20 if warmup else 4)
        final = self.robot.read_act_pos()
        if (self.robot.read_status().moving
                or not stable_poses(before['pose'], final['pose'])
                or any(before[key] != final[key] for key in ('tcp_pose', 'ucs_pose'))):
            raise ValueError('取景期间机械臂在动，未保存')
        pair['act_pos'] = final
        return pair

    def _move(self, pose, speed, override=None):
        if self.robot is None:
            raise ValueError('先连接机械臂')
        if (self.robot.tcp_name, self.robot.ucs_name) != ('TCP', 'Base'):
            raise ValueError('当前不是法兰 TCP / Base')
        cfg = json.loads(self.config_path.read_text(encoding='utf8'))
        if override is None:
            override = cfg['motion']['override_percent']
        self.robot.set_override(int(override))
        self.robot.move_line(pose, speed=speed, wait=True)
        actual = self.robot.read_pose()
        if not stable_poses(actual, pose, max_mm=2, max_deg=1):
            raise ValueError('未到达目标位姿')
        return {'ok': True, 'actual': actual}

    def run(self):
        try:
            while self.keep_running:
                try:
                    name, data = self.commands.get(timeout=0.1)
                except queue.Empty:
                    continue
                try:
                    with redirect_stdout(_Log(self.log)):
                        if name == 'connect':
                            cfg = json.loads(self.config_path.read_text(encoding='utf8'))
                            if self.robot is None:
                                robot = make_robot(cfg)
                                try:
                                    robot.connect(power_on=cfg['app'].get('power_on', True),
                                                  enable=cfg['app'].get('enable', True))
                                except Exception:
                                    robot.disconnect()
                                    raise
                                self.robot = robot
                            result = {'tcp_name': self.robot.tcp_name, 'ucs_name': self.robot.ucs_name}
                        elif name == 'pose':
                            if self.robot is None:
                                raise ValueError('先连接机械臂')
                            result = self.robot.read_act_pos()
                        elif name == 'snapshot':
                            result = self._snapshot()
                        elif name == 'move':
                            result = self._move(
                                data['pose'], data['speed'], data.get('override'))
                        elif name == 'approach':
                            self._move(
                                data['pose'], data['speed'], data.get('override'))
                            result = self._snapshot(warmup=True)
                            result['source'] = 'HP60C'
                        else:
                            raise ValueError('未知操作')
                    self.completed.emit(name, result)
                except Exception as exc:
                    self.failed.emit(name, str(exc))
        finally:
            if self.robot is not None:
                try:
                    self.robot.disconnect()
                except Exception:
                    pass
