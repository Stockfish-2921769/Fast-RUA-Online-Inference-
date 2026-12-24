"""HP60C抓取计算与串行设备工作线程。GUI不通过文件向另一控制器发运动。"""
import copy
import hashlib
import json
from pathlib import Path
import queue
import sys
import time
import traceback
from contextlib import redirect_stdout
import numpy as np
from PyQt5.QtCore import QThread,pyqtSignal
from wrist_geometry import (
    apply_manual_box_height, apply_manual_box_size, apply_manual_box_top, automatic_box_height,
    base_camera, box_from_mask_and_depth, check_box_top_workspace, depth_coverage,
    flange_pose_in_base, stable_poses,
)
from wrist_view import plan_view, project_pixels

HERE=Path(__file__).resolve().parent


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def runtime_config(path,use_compensation=False):
    cfg=json.loads(Path(path).read_text(encoding='utf8'))
    if cfg['robot']['ucs_name']!='Base' or cfg['robot']['tcp_name']!='TCP':
        raise ValueError('当前抓取几何要求零偏置TCP / Base；不要改成历史TCP_1')
    if not cfg['gripper'].get('alignment_check_only'):raise ValueError('请保持alignment_check_only=true，先悬停确认')
    if not use_compensation:cfg['gripper']['xy_compensation']['distance_m']=0
    return cfg


def prepare_view(snapshot, mask, calib_path, config_path, historical_tcp, *settings,
                 fixed_frame=None, radius_factor=None):
    hashes = {str(p): digest(p) for p in (calib_path, config_path)}
    calibration = json.loads(Path(calib_path).read_text(encoding='utf8'))
    cfg = runtime_config(config_path)
    fixed_box = None
    if fixed_frame is not None:
        from box_measurement import measure_box, deproject_depth
        from publish_target import EyeToHandCalib, CALIB_ROBOT_TAG
        path = HERE / 'eye_to_hand.json'
        hashes[str(path)] = digest(path)
        data = json.loads(path.read_text(encoding='utf8'))
        if str(data.get('robot', '')).lower() != CALIB_ROBOT_TAG:
            raise ValueError('请核对 335 的 Elfin E05 固定外参 eye_to_hand.json')
        if fixed_frame['bgr'].shape[:2] != mask.shape:
            raise ValueError('335 彩色画面和目标分割尺寸不匹配')
        rgb = fixed_frame['rgb']
        xyz, intr = deproject_depth(fixed_frame['depth_mm'], mask.shape, rgb)
        fixed_box, _ = measure_box(xyz, mask, EyeToHandCalib.from_dict(data).T, intr,
                                   locate_only=True)
    view = plan_view(snapshot, mask, calibration, historical_tcp, cfg, *settings,
                     fixed_box=fixed_box, radius_factor=radius_factor)
    view.update(input_hashes=hashes, calibration=calibration, historical_tcp=list(historical_tcp))
    check_record(view)
    return view


def make_plan(snapshot,mask,calib_path,config_path,calibration_tcp,folder,use_compensation=False,
              box_height_m=None,box_long_m=None,box_short_m=None,box_top_m=None):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    # 在几何校验前保存原始输入，拒绝抓取也必须能复算；不改变原有拒绝条件。
    capture={key:snapshot[key] for key in ('act_pos','rgb_stamp','depth_stamp','frame_id',
        'intrinsics','depth_intrinsics','rgb_from_depth','depth_frame_id','observation') if key in snapshot}
    capture.update({'calibration_tcp_mm_deg':list(calibration_tcp),'use_v1_xy_compensation':bool(use_compensation),
        'manual_box_height_m':None if box_height_m is None else float(box_height_m),
        'manual_box_top_m':None if box_top_m is None else float(box_top_m),
        'manual_box_long_m':None if box_long_m is None else float(box_long_m),
        'manual_box_short_m':None if box_short_m is None else float(box_short_m),
        'calibration':json.loads(Path(calib_path).read_text(encoding='utf8')),
        'config':json.loads(Path(config_path).read_text(encoding='utf8'))})
    (folder/'capture.json').write_text(json.dumps(capture,ensure_ascii=False,indent=2),encoding='utf8')
    arrays={'xyz_m':snapshot['xyz'],'mask':np.asarray(mask,bool)}
    if 'raw_depth_m' in snapshot:arrays['raw_depth_m']=snapshot['raw_depth_m']
    np.savez_compressed(folder/'capture_xyz.npz',**arrays)
    try:
        return _make_plan(snapshot,mask,calib_path,config_path,calibration_tcp,folder,use_compensation,
                          box_height_m,box_long_m,box_short_m,box_top_m)
    except Exception as exc:
        (folder/'preview_error.json').write_text(json.dumps({'error':str(exc),'traceback':traceback.format_exc(),
            'motion_executed':False},ensure_ascii=False,indent=2),encoding='utf8')
        raise


def _make_plan(snapshot,mask,calib_path,config_path,calibration_tcp,folder,use_compensation=False,
               box_height_m=None,box_long_m=None,box_short_m=None,box_top_m=None):
    from grasp_geometry import grasp_config_signature,get_grasp_geometry
    from grasp_target import prepare_grasp
    paths=[Path(calib_path),Path(config_path)];signatures={str(p):digest(p) for p in paths}
    if 'observation' in snapshot:
        observation = snapshot['observation']
        check_record(observation)
        if any(observation['input_hashes'].get(path) != sha for path, sha in signatures.items()):
            raise ValueError('换视角后外参或配置已改变，请重新冻结')
        signatures = dict(observation['input_hashes'])
    calib=json.loads(Path(calib_path).read_text(encoding='utf8'))
    t=base_camera(calib,snapshot['act_pos'],calibration_tcp)
    xyz=snapshot['xyz'];mask=np.asarray(mask,bool)
    if mask.shape!=xyz.shape[:2]:raise ValueError('分割图与本次RGB-D尺寸不一致')
    valid=mask&np.isfinite(xyz).all(axis=2)&(xyz[:,:,2]>.05)
    points=xyz[valid]
    from vision_components import save_points_to_ply
    save_points_to_ply(str(Path(folder)/'mask_pointcloud.ply'),points)
    coverage=depth_coverage(xyz,mask)
    (Path(folder)/'depth_coverage.json').write_text(json.dumps(coverage,ensure_ascii=False,indent=2),encoding='utf8')
    if 'bgr' in snapshot:
        import cv2
        image=snapshot['bgr'].copy();image[mask]=(image[mask]*.65+np.array([0,70,0])).clip(0,255).astype(np.uint8)
        vy,vx=np.where(valid)
        for x,y in zip(vx[::max(1,len(vx)//5000)],vy[::max(1,len(vx)//5000)]):
            cv2.circle(image,(int(x),int(y)),1,(0,0,255),-1)
        cv2.imwrite(str(Path(folder)/'depth_coverage.png'),image)
    box=box_from_mask_and_depth(xyz,mask,t,snapshot['intrinsics'])
    cfg=runtime_config(config_path,use_compensation);geometry=get_grasp_geometry(cfg)
    cam=points.mean(axis=0);base=t[:3,:3]@cam+t[:3,3]
    if box_long_m is not None or box_short_m is not None:
        if box_long_m is None or box_short_m is None:
            raise ValueError('手动长宽须同时给出长边和短边')
        apply_manual_box_size(box, box_long_m, box_short_m)
    if box_height_m is not None:
        apply_manual_box_height(box, box_height_m)
    else:
        box.update(automatic_box_height(xyz,mask,t,box['center_base_xy_m']))
    if box_top_m is not None:
        apply_manual_box_top(box, box_top_m)
    check_box_top_workspace(box['top_m'], cfg)
    diagnostics={'box_grasp':box,'base_from_camera':t.tolist(),'mask_pixels':int(mask.sum()),
        'valid_depth_pixels':int(valid.sum()),'valid_depth_fraction':float(valid.sum()/max(1,mask.sum())),
        'geometry_point_count':len(points),'point_selection':'interior points estimate surface; single silhouette defines footprint; raw envelope retained'}
    (Path(folder)/'geometry.json').write_text(json.dumps(diagnostics,ensure_ascii=False,indent=2),encoding='utf8')
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    payload={'created':time.strftime('%Y-%m-%dT%H:%M:%S'),'action':'grasp','descent_confirmed':False,
        'source_result':str(folder/'result.json'),'target_cam_m':cam.tolist(),'target_base_m':base.tolist(),
        'standoff_m':geometry['standoff_m'],'hover_m':cfg['robot']['tip_hover_m'],
        'tool_z_offset_m':geometry['tool_z_offset_m'],'tcp_name':cfg['robot']['tcp_name'],
        'approach':{'mode':'top','vector':None},'box_grasp':box,
        'grasp_config_signature':grasp_config_signature(cfg),'config_file':str(config_path),
        'calib_file':str(calib_path),'camera_mode':'hp60c_eye_in_hand'}
    plan=prepare_grasp(payload,cfg,require_box=True)
    if any(digest(p)!=signatures[str(p)] for p in paths):raise ValueError('计算时外参或配置已变化，请重新预演')
    record={'payload':payload,'plan':plan,'runtime_config':cfg,'input_hashes':signatures,
        'calibration_tcp_mm_deg':list(calibration_tcp),'base_from_camera':t.tolist(),
        'act_pos_at_capture':snapshot['act_pos'],'rgb_stamp':snapshot['rgb_stamp'],
        'depth_stamp':snapshot['depth_stamp'],'point_count':len(points),'frame_id':snapshot['frame_id']}
    (folder/'result.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf8')
    return record


def check_record(record):
    for path,sha in record['input_hashes'].items():
        if digest(path)!=sha:raise ValueError('配置或外参内容已变化，请重新预演和悬停')


def _make_wrist_robot(config):
    home = (HERE / config.get('elfin_home', '../elfin_jetson')).resolve()
    if str(home) not in sys.path:
        sys.path.insert(0, str(home))
    from elfin import ElfinRobot

    class WristElfinRobot(ElfinRobot):
        def read_pose(self):
            # MoveL 的距离检查、抓取起始姿态和悬停回读都走这一个入口。
            if (self.tcp_name, self.ucs_name) != ('TCP', 'Base'):
                raise ValueError('V3 抓取计划使用 TCP / Base，请核对 config_elfin.json')
            return flange_pose_in_base(self.read_act_pos())

    return WristElfinRobot(config)


class _Log:
    def __init__(self,signal):self.signal=signal;self.buffer=''
    def write(self,text):
        self.buffer+=text
        while '\n' in self.buffer:
            line,self.buffer=self.buffer.split('\n',1)
            if line:self.signal.emit(line)
    def flush(self):pass


class DeviceWorker(QThread):
    completed=pyqtSignal(str,object)
    failed=pyqtSignal(str,str)
    log=pyqtSignal(str)

    def __init__(self,camera,config_path,parent=None):
        super().__init__(parent);self.camera=camera;self.config_path=Path(config_path)
        self.commands=queue.Queue();self.robot=None;self.keep_running=True
        self.hover_record=None;self.hover_time=0

    def submit(self,name,data=None):self.commands.put((name,data))
    def shutdown(self):self.keep_running=False

    def _snapshot(self, *, warmup=False):
        if self.robot is None:raise ValueError('先连接机械臂')
        if self.robot.read_status().moving:raise ValueError('机械臂仍在移动，请停稳后拍照')
        before=self.robot.read_act_pos()
        time.sleep(.3);after=time.monotonic()
        pair=self.camera.snapshot(after, timeout=20) if warmup else self.camera.snapshot(after)
        final=self.robot.read_act_pos()
        if (self.robot.read_status().moving
                or not stable_poses(before['pose'],final['pose'])
                or any(before[key] != final[key] for key in ('tcp_pose','ucs_pose'))):
            raise ValueError('取景期间机械臂位姿变化，未保存抓取帧，请停稳后重拍')
        pair['act_pos']=final;self.hover_record=None
        return pair

    def _reobserve(self, view):
        self.hover_record = None
        check_record(view)
        cfg = runtime_config(self.config_path)
        robot = self.robot
        if robot is None or (robot.tcp_name, robot.ucs_name) != ('TCP', 'Base'):
            raise ValueError('换视角需要已连接的 TCP / Base')
        if robot.read_status().moving or not stable_poses(robot.read_pose(), view['start_pose']):
            raise ValueError('机械臂已离开首次拍摄位姿，请停稳后重新冻结')
        robot.set_override(cfg['motion']['override_percent'])
        robot.move_line(view['flange_pose'], speed=cfg['app']['speed_line'], wait=True)
        if not stable_poses(robot.read_pose(), view['flange_pose'], max_mm=2, max_deg=1):
            raise ValueError('未到达计划拍摄位姿，请检查机械臂状态并重新取景')
        frame = self._snapshot()
        check_record(view)
        if any(frame[key] <= view[key] for key in ('rgb_stamp', 'depth_stamp')):
            raise ValueError('没有收到第二次拍摄的新 RGB-D 帧，请重新冻结')
        actual = flange_pose_in_base(frame['act_pos'])
        if not stable_poses(actual, view['flange_pose'], max_mm=2, max_deg=1):
            raise ValueError('二次拍摄位姿发生变化，请重新冻结')
        camera = base_camera(view['calibration'], frame['act_pos'], view['historical_tcp'])
        pixel = project_pixels([view['target_base_m']], camera, frame['intrinsics'])[0]
        frame['observation'] = dict(view, actual_pose=actual, prompt_px=pixel.tolist())
        return frame

    def _execute(self,record,descend):
        from grasp_target import execute_grasp
        check_record(record)
        if self.robot is None:raise ValueError('机械臂未连接')
        if descend and (record is not self.hover_record or time.monotonic()-self.hover_time>300):
            raise ValueError('本次悬停确认已失效，请重新悬停')
        payload=copy.deepcopy(record['payload']);payload['descent_confirmed']=descend
        self.hover_record=None
        result=execute_grasp(self.robot,payload,record['runtime_config'])
        if result.get('ok') and result.get('stage')=='hover_aligned':
            self.hover_record=record;self.hover_time=time.monotonic()
        Path(payload['source_result']).with_name('grasp_result.json').write_text(
            json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
        return result

    def run(self):
        try:
            while self.keep_running:
                try:name,data=self.commands.get(timeout=.1)
                except queue.Empty:continue
                try:
                    with redirect_stdout(_Log(self.log)):
                        if name=='connect':
                            cfg=json.loads(self.config_path.read_text(encoding='utf8'))
                            if self.robot is None:
                                robot=_make_wrist_robot(cfg)
                                try:robot.connect(power_on=cfg['app'].get('power_on',True),enable=cfg['app'].get('enable',True))
                                except Exception:robot.disconnect();raise
                                self.robot=robot
                            result={'tcp_name':self.robot.tcp_name,'ucs_name':self.robot.ucs_name}
                        elif name=='snapshot':result=self._snapshot()
                        elif name=='fixed_view':
                            # 取 HP60C 实际内参及移动前的起始姿态，不对腕部首帧做识别。
                            wrist = self._snapshot(warmup=True)
                            result = prepare_view(wrist, data['mask'], data['calib'], self.config_path,
                                data['tcp'], *data['settings'], fixed_frame=data['frame'],
                                radius_factor=data['factor'])
                        elif name=='reobserve':result=self._reobserve(data)
                        elif name in ('hover','descend'):result=self._execute(data,name=='descend')
                        else:raise ValueError('未知设备操作')
                    self.completed.emit(name,result)
                except Exception as exc:self.failed.emit(name,str(exc))
        finally:
            if self.robot is not None:self.robot.disconnect()
