"""独立抓取页离线交互；不打开相机、连接机械臂或执行动作。"""
import copy,json,os,sys,tempfile,time,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
try:
    from PyQt5.QtWidgets import QApplication,QMessageBox
except ImportError:raise unittest.SkipTest('无PyQt5')
HERE=Path(__file__).resolve().parents[1];sys.path.insert(0,str(HERE))
from hp60c_grasp_app import MainWindow


class PageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.app=QApplication.instance() or QApplication([])
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        root=Path(self.temp.name)
        cfg=json.loads((HERE/'config_elfin.json').read_text(encoding='utf8'))
        cfg['app']['box_height_m']=.04
        cfg['robot'].pop('box_top_z_min_m',None);cfg['robot'].pop('box_top_z_max_m',None)
        self.cfg=root/'cfg.json';self.cfg.write_text(json.dumps(cfg))
        self.cal=root/'cal.json';self.cal.write_text(json.dumps({'_说明':'HP60C T_tcp_cam','convention':'ZYX','rotation':np.eye(3).tolist(),'translation':[0,0,0]}))
        self.w=MainWindow(self.cfg,self.cal);self.addCleanup(self.w.close)
        warning=patch.object(QMessageBox,'warning',return_value=QMessageBox.Ok);warning.start();self.addCleanup(warning.stop)
    def snapshot(self):
        x,y=np.meshgrid(np.linspace(.36,.48,100),np.linspace(-.53,-.47,60))
        return {'bgr':np.zeros((60,100,3),np.uint8),'xyz':np.stack([x,y,np.ones_like(x)*.1],axis=2),
            'act_pos':{'pose':[0]*6,'tcp_pose':[0]*6,'ucs_pose':[0]*6},'rgb_stamp':1,'depth_stamp':1,'frame_id':'rgb',
            'intrinsics':{'fx':100,'fy':100,'cx':50,'cy':30,'width':100,'height':60,'distortion':[0]*5}}
    def test_startup_and_cancel_connect_leave_devices_disconnected(self):
        self.assertIsNone(self.w.device.robot);self.assertFalse(self.w.camera.isRunning())
        self.assertFalse(self.w.hover_button.isEnabled())
        self.assertFalse(self.w.look_button.isEnabled())
        self.assertAlmostEqual(self.w.cam_look_height.value(),300.0)
        self.assertFalse(self.w.manual_height.isChecked());self.assertFalse(self.w.box_height.isEnabled())
        self.w.manual_height.setChecked(True)
        self.assertTrue(self.w.box_height.isEnabled())
        self.assertFalse(self.w.manual_top.isChecked());self.assertFalse(self.w.box_top.isEnabled())
        self.w.manual_top.setChecked(True)
        self.assertTrue(self.w.box_top.isEnabled())
        self.assertFalse(self.w.manual_size.isChecked());self.assertFalse(self.w.box_long.isEnabled())
        self.w.manual_size.setChecked(True)
        self.assertTrue(self.w.box_long.isEnabled());self.assertTrue(self.w.box_short.isEnabled())
        with patch.object(QMessageBox,'question',return_value=QMessageBox.No):self.w._connect()
        self.assertFalse(self.w.busy);self.assertTrue(self.w.device.commands.empty())
    def test_capture_selection_segmentation_and_actual_preview_thread(self):
        self.w.connected=True;self.w._device_done('snapshot',self.snapshot())
        self.w._select_point(40,20);self.assertTrue(self.w.sam_button.isEnabled())
        self.w._sam_done({'mask':np.ones((60,100),bool)})
        # No historical offset in this synthetic scene; actual GUI constant is checked separately.
        with patch('hp60c_grasp_app.HISTORICAL_TCP',[0]*6):self.w._preview()
        deadline=time.monotonic()+10
        while self.w.busy and time.monotonic()<deadline:self.app.processEvents();time.sleep(.01)
        self.assertFalse(self.w.busy);self.assertIsNotNone(self.w.record)
        self.assertTrue(self.w.hover_button.isEnabled());self.assertFalse(self.w.descend_button.isEnabled())
        with patch.object(QMessageBox,'question',return_value=QMessageBox.No):self.w._execute(False)
        self.assertTrue(self.w.device.commands.empty())
        self.w.compensation.setChecked(True)
        self.assertIsNone(self.w.record);self.assertFalse(self.w.hover_button.isEnabled())
    def test_resume_and_recapture_invalidate_previous_task(self):
        self.w.record={'old':True};self.w.hover_ready=True
        with patch.object(self.w.device,'submit') as submit:self.w._freeze();submit.assert_called_once_with('snapshot')
        self.assertIsNone(self.w.record);self.assertIsNone(self.w.snapshot)
        self.assertFalse(self.w.descend_button.isEnabled());self.w.busy=False

if __name__=='__main__':unittest.main()
