"""复用现场ascamera驱动，取得同步RGB-D和RGB光学系点阵。"""
from collections import deque
import threading
import time
import numpy as np
import hp60c_ros as driver
from wrist_geometry import decode_depth, register_depth, quaternion_matrix


def stamp(msg):
    return msg.header.stamp.sec+msg.header.stamp.nanosec*1e-9


class GrabNode(driver._SubNode):
    def __init__(self):
        self.pair_lock=threading.Lock();self.colors=deque(maxlen=12);self.depths=deque(maxlen=12)
        self.depth_intr=None;self.rgb_frame='';self.depth_frame=''
        super().__init__()
        from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
        from sensor_msgs.msg import CameraInfo
        self.tf = None
        self.tf_error = ''
        try:
            from tf2_ros import Buffer, TransformListener
            tf = Buffer()
            self.listener = TransformListener(tf, self)
            self.tf = tf
        except Exception as exc:
            # RGB预览和识别可独立工作，只有异坐标系的深度配准需要TF。
            self.tf_error = str(exc)
        qos=QoSProfile(depth=5,reliability=ReliabilityPolicy.BEST_EFFORT,history=HistoryPolicy.KEEP_LAST)
        self.create_subscription(CameraInfo,driver.DEPTH_TOPIC.replace('image_raw','camera_info'),self._depth_info,qos)

    def _rgb(self,msg):
        super()._rgb(msg)
        if self.last_rgb_msg is msg and self._bgr is not None:
            with self.pair_lock:
                self.colors.append((self._bgr_t,stamp(msg),msg.header.frame_id,self._bgr))

    def _depth(self,msg):
        super()._depth(msg)
        try:d=decode_depth(msg)
        except ValueError:return
        with self.pair_lock:self.depths.append((time.monotonic(),stamp(msg),msg.header.frame_id,d))

    def _depth_info(self,msg):
        self.depth_intr={'width':int(msg.width),'height':int(msg.height),'fx':float(msg.k[0]),
            'fy':float(msg.k[4]),'cx':float(msg.k[2]),'cy':float(msg.k[5]),'distortion':list(msg.d)}

    def capture(self,after):
        with self.pair_lock:
            colors=[x for x in self.colors if x[0]>after and time.monotonic()-x[0]<.5]
            depths=list(self.depths)
        if not colors or not depths:raise ValueError('等待新的彩色和深度帧')
        rgb=colors[-1];dep=min(depths,key=lambda d:abs(d[1]-rgb[1]))
        if not rgb[1] or not dep[1] or abs(dep[1]-rgb[1])>.08:raise ValueError('RGB与深度时间差超过80ms')
        intr=self.intrinsics();dintr=self.depth_intr
        if not intr or not dintr:raise ValueError('等待RGB/Depth camera_info')
        if rgb[3].shape[:2]!=(intr['height'],intr['width']):raise ValueError('RGB内参与实际出流尺寸不一致')
        if not rgb[2] or not dep[2]:raise ValueError('图像缺少光学坐标系frame_id')
        t=np.eye(4)
        if rgb[2]!=dep[2]:
            if self.tf is None:
                raise ValueError('RGB 可用，但深度配准无法初始化 TF：'+self.tf_error)
            from rclpy.time import Time
            try:tr=self.tf.lookup_transform(rgb[2],dep[2],Time()).transform
            except Exception as exc:raise ValueError('缺少深度→RGB的TF；请用V2启动驱动开启pub_tfTree。'+str(exc)) from exc
            t[:3,:3]=quaternion_matrix([tr.rotation.x,tr.rotation.y,tr.rotation.z,tr.rotation.w])
            t[:3,3]=[tr.translation.x,tr.translation.y,tr.translation.z]
        xyz=register_depth(dep[3],dintr,intr,t)
        return {'bgr':rgb[3].copy(),'xyz':xyz,'intrinsics':intr,'depth_intrinsics':dintr,
            'rgb_from_depth':t.tolist(),'rgb_stamp':rgb[1],'depth_stamp':dep[1],
            'received_monotonic':rgb[0],'frame_id':rgb[2],'depth_frame_id':dep[2],
            'raw_depth_m':dep[3].copy()}


class GrabCamera(driver.HP60CWorker):
    node_class=GrabNode

    def snapshot(self,after,timeout=4):
        deadline=time.monotonic()+timeout;reason='HP60C尚未启动'
        while time.monotonic()<deadline:
            node=getattr(self,'_node',None)
            if node is not None:
                try:return node.capture(after)
                except ValueError as exc:reason=str(exc)
            time.sleep(.04)
        raise ValueError(reason)
