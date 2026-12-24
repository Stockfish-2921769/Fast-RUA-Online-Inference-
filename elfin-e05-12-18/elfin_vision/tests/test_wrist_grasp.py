"""腕部相机坐标、深度配准及同次预演保护。全部使用合成数据。"""
import copy
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
import numpy as np

HERE=Path(__file__).resolve().parents[1];sys.path.insert(0,str(HERE))
from wrist_geometry import (apply_manual_box_height,apply_manual_box_size,apply_manual_box_top,
    check_box_top_workspace,base_camera,pose_matrix,
    stable_poses,register_depth,decode_depth)


class WristGeometryTests(unittest.TestCase):
    def setUp(self):
        self.cal={'_说明':'HP60C T_tcp_cam','convention':'ZYX','rotation':np.eye(3).tolist(),'translation':[.1,0,0]}
        self.act={'pose':[400,0,300,180,0,90],'tcp_pose':[0]*6,'ucs_pose':[0]*6}

    def test_historical_wrong_tcp_converts_to_same_physical_camera(self):
        old=[43.5,43.5,174.5,0,0,0]
        t=base_camera(self.cal,self.act,old)
        np.testing.assert_allclose(t,pose_matrix(self.act['pose'])@pose_matrix(old)@np.array([[1,0,0,.1],[0,1,0,0],[0,0,1,0],[0,0,0,1]]),atol=1e-10)
        # 换手腕朝向，偏置必须跟着旋转，而不是固定加Base X/Y。
        other=copy.deepcopy(self.act);other['pose'][5]=0
        self.assertGreater(np.linalg.norm(t[:3,3]-base_camera(self.cal,other,old)[:3,3]),.1)

    def test_current_nonzero_tool_and_ucs_are_removed_before_old_tcp(self):
        act={'pose':[300,0,500,0,0,0],'tcp_pose':[10,20,30,0,0,0],'ucs_pose':[100,0,0,0,0,0]}
        t=base_camera(self.cal,act,[43.5,43.5,174.5,0,0,0])
        np.testing.assert_allclose(t[:3,3],[.5335,.0235,.6445])

    def test_fixed_camera_calibration_rejected(self):
        self.cal['_说明']='Gemini相机到Base'
        with self.assertRaises(ValueError):base_camera(self.cal,self.act,[0]*6)

    def test_pose_stability_handles_wrap_and_motion(self):
        self.assertTrue(stable_poses([0,0,0,0,0,179.99],[0,0,0,0,0,-179.99]))
        self.assertFalse(stable_poses([0]*6,[1,0,0,0,0,0]))
        self.assertFalse(stable_poses([0]*6,[0,0,0,1,0,0]))

    def test_depth_registration_uses_extrinsics_instead_of_resize(self):
        k={'fx':100.,'fy':100.,'cx':2.,'cy':2.,'width':5,'height':5,'distortion':[0]*5}
        d=np.zeros((5,5));d[2,2]=1
        t=np.eye(4);t[0,3]=.01
        xyz=register_depth(d,k,k,t)
        np.testing.assert_allclose(xyz[2,3],[.01,0,1])
        self.assertTrue(np.isnan(xyz[2,2]).all())

    def test_depth_resolution_mismatch_rejected(self):
        k={'fx':1,'fy':1,'cx':0,'cy':0,'width':4,'height':4}
        with self.assertRaises(ValueError):register_depth(np.ones((2,2)),k,k,np.eye(4))

    def test_depth_encoding_units_and_padded_bigendian(self):
        msg=types.SimpleNamespace(encoding='16UC1',is_bigendian=True,height=1,width=2,step=6,data=b'\x03\xe8\x07\xd0\x00\x00')
        np.testing.assert_allclose(decode_depth(msg),[[1.,2.]])
        msg.encoding='8UC1'
        with self.assertRaises(ValueError):decode_depth(msg)

    def test_apply_manual_box_height_keeps_camera_top(self):
        box={'top_m':.19,'center_base_xy_m':[.4,-.5]}
        apply_manual_box_height(box,.04)
        self.assertAlmostEqual(box['height_m'],.04)
        self.assertAlmostEqual(box['bottom_m'],.15)
        self.assertIn('manual UI',box['height_source'])
        with self.assertRaises(ValueError):apply_manual_box_height(box,.4)

    def test_apply_manual_box_top_overrides_camera_z(self):
        box={'top_m':.1476,'height_m':.04}
        apply_manual_box_top(box,.45)
        self.assertAlmostEqual(box['top_m'],.45)
        self.assertAlmostEqual(box['bottom_m'],.41)
        check_box_top_workspace(.45,{'robot':{'box_top_z_min_m':.25,'box_top_z_max_m':.70}})
        with self.assertRaises(ValueError):
            check_box_top_workspace(.1476,{'robot':{'box_top_z_min_m':.25,'box_top_z_max_m':.70}})

    def test_reparent_tcp1_to_closing_point_keeps_flange_camera(self):
        old=pose_matrix([43.5,43.5,174.5,0,0,0])
        new=pose_matrix([.956,-4.125,168.455,0,0,0])
        cam=np.eye(4)
        cam[:3,:3]=[[.9266181129990373,-.35530113362565297,.12304461429265401],
                    [.3757157569544932,.887734985874241,-.2660155349429295],
                    [-.014715387803733193,.292724613415385,.9560835518209688]]
        cam[:3,3]=[-.11615697562944545,.0760526733499117,-.15846594415331894]
        cam_new=np.eye(4)
        cam_new[:3,:3]=cam[:3,:3]
        cam_new[:3,3]=[-.07361297562944545,.1236776733499117,-.15242094415331897]
        np.testing.assert_allclose(new@cam_new, old@cam, atol=1e-12)

    def test_apply_manual_box_size_keeps_camera_center(self):
        box={'center_base_xy_m':[.40,-.50],'long_axis_base_xy':[1.,0.],'short_axis_base_xy':[0.,1.],
             'long_m':.12,'short_m':.08}
        apply_manual_box_size(box,.095,.060)
        self.assertAlmostEqual(box['long_m'],.095)
        self.assertAlmostEqual(box['short_m'],.060)
        self.assertEqual(box['center_base_xy_m'],[.40,-.50])
        self.assertIn('manual UI',box['size_source'])
        with self.assertRaises(ValueError):apply_manual_box_size(box,.005,.005)


try:
    import wrist_grasp as wg
except ImportError:
    wg=None


@unittest.skipIf(wg is None,'PyQt5未安装')
class WristPlanTests(unittest.TestCase):
    def test_plan_is_private_and_preserves_config_and_calibration(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);            cfg=json.loads((HERE/'config_elfin.json').read_text(encoding='utf8'))
            cfg['app']['box_height_m']=.04
            cfg['robot'].pop('box_top_z_min_m',None);cfg['robot'].pop('box_top_z_max_m',None)
            config=folder/'config.json';config.write_text(json.dumps(cfg))
            calib=folder/'eye.json';calib.write_text(json.dumps({'_说明':'HP60C T_tcp_cam','convention':'ZYX','rotation':np.eye(3).tolist(),'translation':[0,0,0]}))
            x,y=np.meshgrid(np.linspace(.36,.48,100),np.linspace(-.53,-.47,60))
            xyz=np.stack([x,y,np.ones_like(x)*.1],axis=2)
            snap={'xyz':xyz,'act_pos':{'pose':[0]*6,'tcp_pose':[0]*6,'ucs_pose':[0]*6},'rgb_stamp':1,'depth_stamp':1,'frame_id':'rgb'}
            before=(config.read_bytes(),calib.read_bytes());pending=HERE/'pending_target.json';exists=pending.read_bytes() if pending.exists() else None
            r=wg.make_plan(snap,np.ones(x.shape,bool),calib,config,[0]*6,folder/'output')
            self.assertEqual(r['runtime_config']['gripper']['xy_compensation']['distance_m'],0)
            self.assertGreater(r['plan']['box']['long_m'],r['plan']['box']['short_m'])
            self.assertEqual((config.read_bytes(),calib.read_bytes()),before)
            self.assertEqual(pending.read_bytes() if pending.exists() else None,exists)
            wg.check_record(r);config.write_text(config.read_text()+'\n')
            with self.assertRaises(ValueError):wg.check_record(r)

    def test_descend_requires_same_completed_hover(self):
        worker=wg.DeviceWorker(None,HERE/'config_elfin.json');worker.robot=types.SimpleNamespace(read_act_pos=lambda:{'tcp_pose':[0]*6,'ucs_pose':[0]*6})
        with patch.object(wg,'check_record'):
            with self.assertRaises(ValueError):worker._execute({},True)

    def test_manual_box_height_skips_camera_table_fit(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);cfg=json.loads((HERE/'config_elfin.json').read_text(encoding='utf8'))
            cfg['robot'].pop('box_top_z_min_m',None);cfg['robot'].pop('box_top_z_max_m',None)
            config=folder/'config.json';config.write_text(json.dumps(cfg))
            calib=folder/'eye.json';calib.write_text(json.dumps({'_说明':'HP60C T_tcp_cam','convention':'ZYX','rotation':np.eye(3).tolist(),'translation':[0,0,0]}))
            x,y=np.meshgrid(np.linspace(.36,.48,100),np.linspace(-.53,-.47,60))
            xyz=np.stack([x,y,np.ones_like(x)*.1],axis=2)
            snap={'xyz':xyz,'act_pos':{'pose':[0]*6,'tcp_pose':[0]*6,'ucs_pose':[0]*6},'rgb_stamp':1,'depth_stamp':1,'frame_id':'rgb',
                  'intrinsics':{'fx':100,'fy':100,'cx':50,'cy':30,'width':100,'height':60,'distortion':[0]*5}}
            with patch.object(wg,'automatic_box_height',side_effect=AssertionError('不应测高')):
                r=wg.make_plan(snap,np.ones(x.shape,bool),calib,config,[0]*6,folder/'output',False,.04)
            self.assertAlmostEqual(r['plan']['box']['height_m'],.04)
            self.assertIn('manual UI',r['plan']['box']['height_source'])
            self.assertAlmostEqual(r['plan']['contact']['box_height_m'],.04)


if __name__=='__main__':unittest.main()
