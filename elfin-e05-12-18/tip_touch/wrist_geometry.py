"""HP60C腕部相机的坐标及RGB-D配准；所有计算均不连接设备。"""
import json
import math
from pathlib import Path
import cv2
import numpy as np


def select_largest_mask_component(mask,max_secondary_ratio=.05):
    """仅自动删除小离散区域；较大分离区域可能改变盒形，必须重新分割。"""
    binary=(np.asarray(mask)>0).astype(np.uint8)
    count,labels,stats,_=cv2.connectedComponentsWithStats(binary,connectivity=8)
    if count<=1:raise ValueError('mask无有效连通区域')
    areas=stats[1:,cv2.CC_STAT_AREA].astype(float)
    largest_index=1+int(np.argmax(areas));largest_area=float(stats[largest_index,cv2.CC_STAT_AREA])
    secondary=[(i+1,float(area)) for i,area in enumerate(areas) if i+1!=largest_index]
    significant=[(i,area) for i,area in secondary if area>=largest_area*max_secondary_ratio]
    if significant:
        ratio=max(area for _,area in significant)/largest_area
        raise ValueError('Mask包含占主体%.1f%%的较大分离区域，无法判断是离散噪声还是盒体缺失，请重新分割'%(ratio*100))
    clean=(labels==largest_index)
    removed=int(binary.sum()-clean.sum())
    return clean,{'input_components':count-1,'kept_component_area':int(largest_area),
        'removed_components':count-2,'removed_pixels':removed,
        'removed_fraction':float(removed/max(1,binary.sum())),
        'max_secondary_ratio':max_secondary_ratio,
        'secondary_areas':[int(area) for _,area in secondary],
        'method':'largest 8-connected component; significant detached regions rejected'}


def pose_matrix(pose):
    p = np.asarray(pose, dtype=float)
    if p.shape != (6,) or not np.isfinite(p).all():
        raise ValueError('位姿必须为6个有限数，单位mm/度')
    x,y,z = np.radians(p[3:]);cx,sx,cy,sy,cz,sz = math.cos(x),math.sin(x),math.cos(y),math.sin(y),math.cos(z),math.sin(z)
    out=np.eye(4)
    out[:3,:3]=np.array([[cz,-sz,0],[sz,cz,0],[0,0,1]]) @ np.array([[cy,0,sy],[0,1,0],[-sy,0,cy]]) @ np.array([[1,0,0],[0,cx,-sx],[0,sx,cx]])
    out[:3,3]=p[:3]/1000
    return out


def validate_transform(t):
    t=np.asarray(t,dtype=float)
    if (t.shape!=(4,4) or not np.isfinite(t).all() or not np.allclose(t[3],[0,0,0,1])
        or not np.allclose(t[:3,:3].T @ t[:3,:3],np.eye(3),atol=1e-5)
        or not np.isclose(np.linalg.det(t[:3,:3]),1,atol=1e-5)):
        raise ValueError('无效刚体变换')
    return t


def base_from_flange(act_pos):
    """还原 Base 下的法兰位姿，消除本次控制器回读的 TCP 和 UCS 偏移。"""
    return (pose_matrix(act_pos['ucs_pose']) @ pose_matrix(act_pos['pose'])
            @ np.linalg.inv(pose_matrix(act_pos['tcp_pose'])))


def flange_pose_in_base(act_pos):
    """把 ReadActPos 换为零偏置 TCP / Base 位姿。"""
    transform = base_from_flange(act_pos)
    if not any(act_pos['tcp_pose']) and not any(act_pos['ucs_pose']):
        # 已在目标坐标系时保留控制器回报的欧拉角表示。
        return list(act_pos['pose'])

    return matrix_to_pose(transform)


def matrix_to_pose(transform):
    """Base 下的刚体矩阵转控制器 ZYX 表示，平移以毫米计。"""
    rotation = validate_transform(transform)[:3, :3]
    cos_pitch = math.hypot(rotation[0, 0], rotation[1, 0])
    pitch = math.atan2(-rotation[2, 0], cos_pitch)
    if cos_pitch > 1e-9:
        roll = math.atan2(rotation[2, 1], rotation[2, 2])
        yaw = math.atan2(rotation[1, 0], rotation[0, 0])
    else:
        roll = 0.0
        yaw = math.atan2(-rotation[0, 1], rotation[1, 1])
    return (transform[:3, 3] * 1000).tolist() + [math.degrees(a) for a in (roll, pitch, yaw)]


def base_camera(calibration, act_pos, calibration_tcp):
    """ReadActPos中pose是UCS下当前工具位姿；返回Base下RGB光学系。"""
    if calibration.get('convention')!='ZYX':raise ValueError('仅支持已核实的ZYX角度约定')
    if 'HP60C' not in calibration.get('_说明','') or 'T_tcp_cam' not in calibration.get('_说明',''):
        raise ValueError('需要HP60C的T_tcp_cam，不能加载固定Gemini相机外参')
    x=np.eye(4);x[:3,:3]=calibration['rotation'];x[:3,3]=calibration['translation']
    validate_transform(x)
    # 历史外参以当时TCP为父系；先还原法兰，再组合历史TCP与相机。
    return validate_transform(base_from_flange(act_pos) @ pose_matrix(calibration_tcp) @ x)


def stable_poses(before, after, max_mm=.3, max_deg=.2):
    a,b=pose_matrix(before),pose_matrix(after)
    angle=math.degrees(math.acos(float(np.clip((np.trace(a[:3,:3].T@b[:3,:3])-1)/2,-1,1))))
    return np.linalg.norm(a[:3,3]-b[:3,3])*1000<=max_mm and angle<=max_deg


def depth_coverage(xyz,mask):
    """记录图像空间深度分布，仅供显示和诊断，不决定是否抓取。"""
    xyz=np.asarray(xyz);mask=np.asarray(mask,bool)
    if xyz.shape!=mask.shape+(3,):raise ValueError('分割图与RGB点阵尺寸不匹配')
    valid=mask&np.isfinite(xyz).all(axis=2)&(xyz[:,:,2]>.05)
    yy,xx=np.where(mask);vy,vx=np.where(valid)
    fraction=len(vx)/max(1,len(xx));spans=[0.,0.]
    if len(xx)>=2 and len(vx)>=2:
        all_pixels=np.c_[xx,yy].astype(float);good=np.c_[vx,vy].astype(float)
        center=all_pixels.mean(axis=0);_,axes=np.linalg.eigh(np.cov(all_pixels.T))
        for i in range(2):
            a=(all_pixels-center)@axes[:,i];b=(good-center)@axes[:,i]
            spans[i]=float(min(1.,np.ptp(np.percentile(b,[1,99]))/max(1.,np.ptp(np.percentile(a,[1,99])))))
    return {'mask_pixels':len(xx),'valid_depth_pixels':len(vx),
        'valid_fraction':fraction,'axis_span_fraction':spans,
        'scope':'仅记录深度分布，不作为点数、覆盖率或跨度门槛'}


def _horizontal_plane(points,name):
    """主导深度层定位后，用中位数和MAD收缩到受支持的水平盒面。"""
    points=np.asarray(points,float)
    if not len(points):raise ValueError(name+'没有可计算的深度数据')
    z=np.sort(points[:,2]);left=0;best=(0,1)
    for right in range(len(z)):
        while z[right]-z[left]>.006:left+=1
        if right-left+1>best[1]-best[0]:best=(left,right+1)
    level=float(np.median(z[best[0]:best[1]]))
    initial=np.abs(points[:,2]-level)<=.003
    local_median=float(np.median(points[initial,2]))
    mad=float(np.median(np.abs(points[initial,2]-local_median)))
    tolerance=min(.003,max(.001,3*1.4826*mad))
    selected=np.abs(points[:,2]-local_median)<=tolerance
    level=float(np.median(points[selected,2]))
    coef=np.array([0.,0.,level]);residual=np.abs(points[:,2]-level)
    return coef,points[selected],{'samples':len(points),'used_points':int(selected.sum()),
        'inlier_fraction':float(selected.mean()),'mad_mm':mad*1000,'tolerance_mm':tolerance*1000,
        'coefficients_z_ax_by_c':coef.tolist(),'method':'dominant depth layer + median/MAD robust horizontal plane',
        'residual_median_mm':float(np.median(residual)*1000),
        'residual_p90_mm':float(np.percentile(residual[selected],90)*1000)}


def automatic_box_height(xyz,mask,base_from_camera,center_xy):
    """同一帧分别拟合盒顶及周围桌面；高度是二者在盒中心处的Z差。"""
    xyz=np.asarray(xyz);mask=np.asarray(mask,bool);t=validate_transform(base_from_camera)
    valid=np.isfinite(xyz).all(axis=2)&(xyz[:,:,2]>.05)
    # 避开分割边缘混合像素，桌面只从物体周围取，不借用另一帧或固定高度。
    inner=cv2.erode(mask.astype(np.uint8),np.ones((5,5),np.uint8))>0
    y,x=np.where(mask)
    if not len(x):raise ValueError('没有盒体Mask，无法自动测高')
    radius=max(30,min(160,int(max(np.ptp(x),np.ptp(y))*.6)))
    outer=cv2.dilate(mask.astype(np.uint8),np.ones((radius*2+1,radius*2+1),np.uint8))>0
    exclusion=cv2.dilate(mask.astype(np.uint8),np.ones((11,11),np.uint8))>0
    ring=outer&~exclusion
    def base_points(selection):
        p=xyz[selection&valid].astype(float)
        return p@t[:3,:3].T+t[:3,3]
    top_data=base_points(inner)
    if not len(top_data):top_data=base_points(mask)
    top_coef,top_points,top_quality=_horizontal_plane(top_data,'盒顶')
    table_data=base_points(ring)
    if not len(table_data):table_data=base_points(~mask)
    table_coef,table_points,table_quality=_horizontal_plane(table_data,'周围桌面')
    xy=np.asarray(center_xy,float);center=np.r_[xy,1.]
    top=float(center@top_coef);bottom=float(center@table_coef);height=top-bottom
    if not .005<=height<=.30:
        raise ValueError('自动测得盒高 %.1fmm 不合理，不能使用这次桌面/盒顶平面'%(height*1000))
    return {'height_m':height,'top_m':top,'bottom_m':bottom,
        'height_source':'current RGB-D box-top plane minus surrounding table plane',
        'height_measurement':{'table_plane':table_quality,'top_plane':top_quality,
            'center_base_xy_m':xy.tolist(),'scope':'水平俯抓模型下的当前深度估计，不代表手眼绝对定位精度'}}


def apply_manual_box_top(box, top_m):
    """示教器读的盒顶机座 Z；XY 仍用相机。用于相机把盒顶算得过低时防撞。"""
    top = float(top_m)
    if not math.isfinite(top) or not .10 <= top <= .90:
        raise ValueError('手动盒顶Z须在 100～900 mm')
    box['top_m'] = top
    height = box.get('height_m')
    if height is not None:
        box['bottom_m'] = top - float(height)
    box['top_source'] = 'manual UI base Z'
    return box


def check_box_top_workspace(top_m, cfg):
    """工作台盒顶合理范围。低于此值多半是手眼Z偏矮，禁止运动。"""
    robot = cfg.get('robot', {})
    lo = robot.get('box_top_z_min_m')
    hi = robot.get('box_top_z_max_m')
    if lo is None or hi is None:
        return
    top = float(top_m)
    if not lo <= top <= hi:
        raise ValueError(
            '盒顶Z %.1f mm 不在工作台范围 %.0f～%.0f mm，已禁止运动以免撞盒。'
            '请勾选「手动盒顶Z」，用示教器点到盒面读Z；或检查腕部手眼。'
            % (top * 1000.0, lo * 1000.0, hi * 1000.0))


def apply_manual_box_height(box, height_m):
    """用尺子量的盒高；XY 中心和盒顶仍用相机。跳过桌面/盒顶求差。"""
    height = float(height_m)
    if not math.isfinite(height) or not .005 <= height <= .30:
        raise ValueError('手动盒高须在 5~300 mm')
    try:
        top = float(box['top_m'])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError('手动盒高需要相机给出的盒顶高度') from exc
    if not math.isfinite(top):
        raise ValueError('相机盒顶高度无效')
    box['height_m'] = height
    box['bottom_m'] = top - height
    box['height_source'] = 'manual UI height + camera box center/top'
    return box


def apply_manual_box_size(box, long_m, short_m):
    """用尺子量的长宽；中心和长短轴方向仍用相机，排除分割尺寸随距离漂。"""
    long_m, short_m = float(long_m), float(short_m)
    if not all(math.isfinite(v) for v in (long_m, short_m)):
        raise ValueError('手动长宽必须是有限数值')
    if short_m > long_m:
        long_m, short_m = short_m, long_m
    if not .010 <= short_m <= long_m <= .30:
        raise ValueError('手动长宽须满足 10 mm ≤ 短边 ≤ 长边 ≤ 300 mm')
    try:
        center = np.asarray(box['center_base_xy_m'], float)
        long_axis = np.asarray(box['long_axis_base_xy'], float)
        short_axis = np.asarray(box['short_axis_base_xy'], float)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError('手动长宽需要相机给出的盒中心和轴向') from exc
    if center.shape != (2,) or long_axis.shape != (2,) or short_axis.shape != (2,):
        raise ValueError('相机盒中心或轴向无效')
    ln = np.linalg.norm(long_axis); sn = np.linalg.norm(short_axis)
    if ln < 1e-9 or sn < 1e-9:
        raise ValueError('相机盒轴向无效')
    long_axis = long_axis / ln; short_axis = short_axis / sn
    corners = np.array([
        center - long_m / 2 * long_axis - short_m / 2 * short_axis,
        center + long_m / 2 * long_axis - short_m / 2 * short_axis,
        center + long_m / 2 * long_axis + short_m / 2 * short_axis,
        center - long_m / 2 * long_axis + short_m / 2 * short_axis,
    ])
    box['long_m'] = long_m
    box['short_m'] = short_m
    box['collision_width_m'] = short_m
    box['long_axis_base_xy'] = long_axis.tolist()
    box['short_axis_base_xy'] = short_axis.tolist()
    box['rectangle_corners_base_xy_m'] = corners.tolist()
    box['size_source'] = 'manual UI length/width + camera center/axis'
    return box


def _robust_rectangle(points,pixel_scale):
    """Huber拟合四边并恢复矩形约束；原始包络另留作碰撞检查。"""
    points=np.asarray(points,float)
    if len(points)<20:raise ValueError('有效轮廓点不足20点，无法鲁棒拟合盒体四边')
    rect=cv2.minAreaRect(points.astype(np.float32));raw_corners=cv2.boxPoints(rect).astype(float)
    edges=np.roll(raw_corners,-1,axis=0)-raw_corners;lengths=np.linalg.norm(edges,axis=1)
    li=int(np.argmax(lengths));si=(li+1)%4
    raw_long,raw_short=float(lengths[li]),float(lengths[si])
    if raw_short<=0:raise ValueError('轮廓无法形成非零长宽')
    long_axis=edges[li]/raw_long;short_axis=edges[si]/raw_short
    raw_center=raw_corners.mean(axis=0);q=points-raw_center
    u=q@long_axis;v=q@short_axis;half_u=raw_long/2;half_v=raw_short/2
    us=np.abs(u)/max(half_u,1e-9);vs=np.abs(v)/max(half_v,1e-9)
    candidates={
        'short_pos':points[(us>vs)&(u>=0)],'short_neg':points[(us>vs)&(u<0)],
        'long_pos':points[(vs>=us)&(v>=0)],'long_neg':points[(vs>=us)&(v<0)]}
    tolerance=max(.0012,min(.008,2.5*pixel_scale));raw_angle=math.atan2(long_axis[1],long_axis[0])
    sides={};angles=[]
    for name,original in candidates.items():
        if len(original)<4:raise ValueError('盒体%s轮廓支撑点不足，拒绝四边拟合'%name)
        along=original@short_axis if name.startswith('short') else original@long_axis
        center_along=raw_center@(short_axis if name.startswith('short') else long_axis)
        limit=(raw_short if name.startswith('short') else raw_long)*.45
        trimmed=original[np.abs(along-center_along)<=limit]
        use=trimmed if len(trimmed)>=6 else original
        line=cv2.fitLine(use.astype(np.float32),cv2.DIST_HUBER,0,.01,.01).reshape(4)
        direction=line[:2]/np.linalg.norm(line[:2]);normal=np.array([-direction[1],direction[0]])
        signed=(use-line[2:])@normal;signed_center=float(np.median(signed))
        inliers=np.abs(signed-signed_center)<=tolerance
        if inliers.sum()<4:raise ValueError('盒体%s有效直线内点不足'%name)
        angle=math.atan2(direction[1],direction[0])-(math.pi/2 if name.startswith('short') else 0)
        angle+=round((raw_angle-angle)/math.pi)*math.pi
        if abs(angle-raw_angle)>math.pi/6:raise ValueError('盒体%s拟合方向偏离矩形初始方向过大'%name)
        angles.append(angle);sides[name]={'points':use,'inliers':inliers}
    angle=float(np.median(angles));long_axis=np.array([math.cos(angle),math.sin(angle)])
    short_axis=np.array([-long_axis[1],long_axis[0]])
    offsets={};side_quality={}
    for name,data in sides.items():
        normal=long_axis if name.startswith('short') else short_axis
        parallel=short_axis if name.startswith('short') else long_axis
        values=data['points']@normal;offset=float(np.median(values[data['inliers']]))
        selected=np.abs(values-offset)<=tolerance
        if selected.sum()<4:raise ValueError('盒体%s正交约束后的有效点不足'%name)
        offset=float(np.median(values[selected]));offsets[name]=offset
        along=data['points'][selected]@parallel
        nominal=raw_short if name.startswith('short') else raw_long
        coverage=float(np.ptp(np.percentile(along,[5,95]))/max(nominal,1e-9))
        if coverage<.20:raise ValueError('盒体%s有效边缘覆盖不足，拒绝拟合'%name)
        residual=np.abs(values[selected]-offset)
        side_quality[name]={'candidate_points':int(len(values)),'used_points':int(selected.sum()),
            'support_fraction':float(selected.mean()),'edge_coverage':coverage,
            'residual_p90_mm':float(np.percentile(residual,90)*1000)}
    long_m=offsets['short_pos']-offsets['short_neg'];short_m=offsets['long_pos']-offsets['long_neg']
    if not np.isfinite(long_m+short_m) or min(long_m,short_m)<=.003:
        raise ValueError('鲁棒四边拟合得到无效盒体尺寸')
    center=((offsets['short_pos']+offsets['short_neg'])/2*long_axis
        +(offsets['long_pos']+offsets['long_neg'])/2*short_axis)
    raw_long_span=float(np.ptp(points@long_axis));raw_short_span=float(np.ptp(points@short_axis))
    if long_m<short_m:
        long_m,short_m=short_m,long_m;long_axis,short_axis=short_axis,-long_axis
        raw_long_span,raw_short_span=raw_short_span,raw_long_span
    for label,raw,fit in (('long',raw_long_span,long_m),('short',raw_short_span,short_m)):
        correction=abs(raw-fit)
        if correction>max(.006,6*pixel_scale) and correction/max(raw,1e-9)>.08:
            raise ValueError('原始包络与四边拟合%s尺寸差异过大，请重新分割'%label)
    corners=np.array([center-long_m/2*long_axis-short_m/2*short_axis,
        center+long_m/2*long_axis-short_m/2*short_axis,
        center+long_m/2*long_axis+short_m/2*short_axis,
        center-long_m/2*long_axis+short_m/2*short_axis])
    return {'long_m':float(long_m),'short_m':float(short_m),'long_axis':long_axis,
        'short_axis':short_axis,'center':center,'corners':corners,'collision_width_m':raw_short_span,
        'raw_envelope':{'long_m':raw_long,'short_m':raw_short,'center':raw_center.tolist(),
            'corners':raw_corners.tolist(),'span_along_final_axes_m':[raw_long_span,raw_short_span]},
        'quality':{'method':'Huber four-side fit with parallel/perpendicular constraints',
            'pixel_scale_mm':pixel_scale*1000,'tolerance_mm':tolerance*1000,
            'sides':side_quality,'long_correction_mm':(raw_long_span-long_m)*1000,
            'short_correction_mm':(raw_short_span-short_m)*1000}}


def project_mask_to_top(xyz,mask,base_from_camera,intrinsics):
    """粗定位和精测共用同一套内圈测深、去畸变与射线投影。"""
    mask=np.asarray(mask,bool);xyz=np.asarray(xyz);t=validate_transform(base_from_camera)
    if xyz.shape != mask.shape + (3,):
        raise ValueError('分割图与本次RGB-D尺寸不一致')
    finite=np.isfinite(xyz).all(axis=2)&(xyz[:,:,2]>.05)
    valid=mask&finite;points=xyz[valid].astype(float)
    if not len(points):raise ValueError('目标内没有任何有效深度，无法计算空间位置')
    inner=cv2.erode(mask.astype(np.uint8),np.ones((5,5),np.uint8))>0
    plane_valid=inner&valid;plane_points=xyz[plane_valid].astype(float)
    selection='5x5 eroded interior points'
    if len(plane_points)<20:
        plane_points=points;selection='full mask fallback: fewer than 20 interior depth points'
    base=points@t[:3,:3].T+t[:3,3]
    plane_base=plane_points@t[:3,:3].T+t[:3,3]
    top_coef,_,quality=_horizontal_plane(plane_base,'盒面')
    quality['point_selection']=selection;quality['input_edge_exclusion_pixels']=2
    contours,_=cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    if not contours:raise ValueError('没有目标轮廓')
    if len(contours)!=1:raise ValueError('尺寸计算需要已清理的单一主体Mask，请先移除离散连通区域')
    uv=contours[0].reshape(-1,2).astype(np.float64)
    rays2=cv2.undistortPoints(uv.reshape(-1,1,2),camera_k(intrinsics),np.asarray(intrinsics.get('distortion',[]),float)).reshape(-1,2)
    rays=np.c_[rays2,np.ones(len(rays2))]@t[:3,:3].T
    normal=np.array([-top_coef[0],-top_coef[1],1.]);den=rays@normal
    distance=(top_coef[2]-t[:3,3]@normal)/np.where(np.abs(den)>1e-10,den,np.nan)
    projected=t[:3,3]+rays*distance[:,None]
    finite_projection=np.isfinite(projected).all(axis=1)&(distance>0)
    projected=projected[finite_projection];valid_distance=distance[finite_projection]
    if len(projected)<3:raise ValueError('相机射线不能与当前估计盒面形成有效轮廓')
    focal=(float(intrinsics['fx'])+float(intrinsics['fy']))/2
    pixel_scale=float(np.median(valid_distance)/focal)
    return projected, pixel_scale, base, quality


def box_from_mask_and_depth(xyz,mask,base_from_camera,intrinsics):
    """内圈深度估计盒面，主体轮廓Huber拟合四边；原始包络用于安全检查。"""
    projected, pixel_scale, base, quality = project_mask_to_top(xyz,mask,base_from_camera,intrinsics)
    fit=_robust_rectangle(projected[:,:2],pixel_scale)
    long_axis=fit['long_axis'];short_axis=fit['short_axis'];center=fit['center']
    angle=(math.degrees(math.atan2(short_axis[1],short_axis[0]))+90)%180-90
    plane=np.asarray(quality.get('coefficients_z_ax_by_c',[0.,0.,float(np.median(projected[:,2]))]),float)
    top_m=float(center[0]*plane[0]+center[1]*plane[1]+plane[2])
    return {'long_m':fit['long_m'],'short_m':fit['short_m'],'long_axis_base_xy':long_axis.tolist(),
        'short_axis_base_xy':short_axis.tolist(),'close_angle_base_deg':angle,
        'center_base_xy_m':center.tolist(),'center_source':'single mask contour + robust four-side rectangle midpoint',
        'point_mean_base_xy_m':base[:,:2].mean(axis=0).tolist(),'collision_width_m':fit['collision_width_m'],
        'collision_percentile':[0,100],'height_m':None,'top_m':top_m,'bottom_m':None,
        'height_source':'awaiting current surrounding table depth','point_count':len(base),
        'projection_percentile':[0,100],'source':'interior robust surface + Huber four-side rectangle + eye-in-hand transform',
        'surface_estimation':quality,'projected_contour_base_m':projected.tolist(),
        'rectangle_corners_base_xy_m':fit['corners'].tolist(),'raw_envelope':fit['raw_envelope'],
        'rectangle_quality':fit['quality'],
        'geometry_assumption':'horizontal rectangular box top; raw envelope retained for opening safety'}


def camera_k(intr):
    k=np.array([[intr['fx'],0,intr['cx']],[0,intr['fy'],intr['cy']],[0,0,1]],float)
    if not np.isfinite(k).all() or k[0,0]<=0 or k[1,1]<=0:raise ValueError('相机内参无效')
    return k


def register_depth(depth_m, depth_intr, rgb_intr, rgb_from_depth):
    """原始深度→RGB光学坐标→彩色像素；近点优先。禁止用resize代替配准。"""
    d=np.asarray(depth_m);h,w=d.shape
    if (w,h)!=(depth_intr['width'],depth_intr['height']):raise ValueError('深度内参尺寸不匹配')
    rh,rw=int(rgb_intr['height']),int(rgb_intr['width'])
    y,x=np.where(np.isfinite(d)&(d>.05)&(d<3.0))
    xy=np.stack([x,y],axis=1).astype(np.float64).reshape(-1,1,2)
    if not len(x):raise ValueError('没有有效深度')
    rays=cv2.undistortPoints(xy,camera_k(depth_intr),np.asarray(depth_intr.get('distortion',[]),float)).reshape(-1,2)
    pts=np.c_[rays,np.ones(len(rays))]*d[y,x,None]
    t=validate_transform(rgb_from_depth);pts=pts@t[:3,:3].T+t[:3,3]
    pts=pts[np.isfinite(pts).all(axis=1)&(pts[:,2]>.05)]
    if not len(pts):raise ValueError('配准后没有正深度')
    uv,_=cv2.projectPoints(pts,np.zeros(3),np.zeros(3),camera_k(rgb_intr),np.asarray(rgb_intr.get('distortion',[]),float))
    uv=np.rint(uv.reshape(-1,2)).astype(int)
    keep=(uv[:,0]>=0)&(uv[:,0]<rw)&(uv[:,1]>=0)&(uv[:,1]<rh)
    pts,uv=pts[keep],uv[keep];flat=uv[:,1]*rw+uv[:,0]
    order=np.argsort(pts[:,2]);_,first=np.unique(flat[order],return_index=True);chosen=order[first]
    xyz=np.full((rh,rw,3),np.nan,np.float32);xyz[uv[chosen,1],uv[chosen,0]]=pts[chosen]
    return xyz


def quaternion_matrix(q):
    x,y,z,w=q;n=math.sqrt(x*x+y*y+z*z+w*w)
    if n<1e-8:raise ValueError('TF四元数无效')
    x,y,z,w=np.asarray(q)/n
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
        [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
        [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])


def decode_depth(msg):
    enc=msg.encoding.lower();dtype='u2' if enc=='16uc1' else 'f4' if enc=='32fc1' else None
    if dtype is None:raise ValueError('不支持的深度编码: '+enc)
    dt=np.dtype(('>' if msg.is_bigendian else '<')+dtype)
    row=np.frombuffer(bytes(msg.data),np.uint8).reshape(msg.height,msg.step)
    arr=row[:,:msg.width*dt.itemsize].copy().view(dt).reshape(msg.height,msg.width).astype(np.float32)
    return arr/1000 if enc=='16uc1' else arr
