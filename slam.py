"""Incremental RGB-D SLAM: ORB/PnP keyframe tracking + voxel or TSDF fusion.
All tracking is CPU OpenCV; Open3D is imported only for TSDF. Camera/world
coordinates are OpenCV (+x right, +y down, +z forward) until rendering.
No global pose-graph optimization is performed.
"""
from dataclasses import dataclass
import logging
import math
import time
import cv2
import numpy as np

AXES = np.array([1., -1., -1.])


def camera_matrix(w, h, fov):
    f = w / (2 * math.tan(math.radians(fov) / 2))
    return np.array([[f, 0, (w-1)/2], [0, f, (h-1)/2], [0, 0, 1]], np.float64)


def load_intrinsics(path, shape, fov):
    h, w = shape
    if not path:
        return camera_matrix(w, h, fov)
    with np.load(path, allow_pickle=False) as data:
        k = np.array(data['K'], dtype=np.float64)
        size = tuple(data['size'])
    if size != (w, h) or k.shape != (3, 3) or not np.isfinite(k).all() or min(k[0,0], k[1,1]) <= 0 or not np.allclose(k[2], [0,0,1]) or abs(k[0,1])>1e-8 or abs(k[1,0])>1e-8:
        raise ValueError('SLAM intrinsics must contain valid K (3x3, zero skew) and size=[width,height] matching registered RGB-D')
    return k


def transform_points(xyz, pose):
    return xyz @ pose[:3,:3].T + pose[:3,3]


def unproject(uv, z, k):
    return np.column_stack(((uv[:,0]-k[0,2])*z/k[0,0], (uv[:,1]-k[1,2])*z/k[1,1], z))


def cloud_arrays(rgb, depth, k, pose, stride):
    h,w = depth.shape
    y,x = np.mgrid[0:h:stride,0:w:stride]
    z = depth[::stride,::stride]
    valid = np.isfinite(z) & (z>0)
    uv = np.column_stack((x[valid],y[valid]))
    xyz = transform_points(unproject(uv,z[valid],k),pose)
    color = rgb[::stride,::stride][valid].astype(np.float64)/255
    return xyz, color


def display_cloud(xyz, color, max_points):
    # World-space positions remain constant; depth layer uses range from map origin.
    if len(xyz)>max_points:
        ix = np.linspace(0,len(xyz)-1,max_points,dtype=np.int64)
        xyz,color=xyz[ix],color[ix]
    xyz = np.asarray(xyz)*AXES
    return np.ascontiguousarray(np.column_stack((xyz,color,np.linalg.norm(xyz,axis=1))),dtype=np.float32)


def pose_delta(a,b):
    d=np.linalg.inv(a)@b
    return float(np.linalg.norm(d[:3,3])), math.degrees(math.acos(np.clip((np.trace(d[:3,:3])-1)/2,-1,1)))


def virtual_view(pose):
    pos=pose[:3,3]*AXES
    forward=pose[:3,2]*AXES
    yaw=math.degrees(math.atan2(forward[0],-forward[2]))
    pitch=math.degrees(math.asin(np.clip(forward[1],-1,1)))
    return tuple(map(float,pos)),yaw,pitch


@dataclass
class Features:
    uv: np.ndarray
    depth: np.ndarray
    desc: np.ndarray | None
    pose: np.ndarray | None = None


@dataclass
class Match:
    pose: np.ndarray
    inliers: int
    ratio: float
    error: float
    scale: float = 1.


class RGBDTracker:
    """Estimate current camera-to-world pose from stored RGB-D observations.
    Match current image to last accepted frame, or bounded older keyframes on loss.
    RANSAC, reprojection error and measured depth consistency gate every update.
    """
    def __init__(self,k, max_keyframes=35,min_inliers=24, ai_depth=False, metric=False):
        self.k=k; self.max_keyframes=max_keyframes; self.min_inliers=min_inliers; self.ai_depth=ai_depth; self.metric=metric
        self.orb=cv2.ORB_create(nfeatures=1600,fastThreshold=12)
        self.matcher=cv2.BFMatcher(cv2.NORM_HAMMING)
        self.last=None; self.keyframes=[]

    def features(self,rgb,depth):
        kp,desc=self.orb.detectAndCompute(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY),None)
        uv=np.array([p.pt for p in kp],np.float32).reshape(-1,2)
        xy=np.rint(uv).astype(int)
        xy[:,0]=np.clip(xy[:,0],0,depth.shape[1]-1); xy[:,1]=np.clip(xy[:,1],0,depth.shape[0]-1)
        return Features(uv,depth[xy[:,1],xy[:,0]],desc)

    def match(self,ref,cur):
        if ref.desc is None or cur.desc is None or len(cur.desc)<2:return None
        pairs=self.matcher.knnMatch(ref.desc,cur.desc,k=2)
        # Keep each target observation at most once, preferring the best match.
        unique={}
        for pair in pairs:
            if len(pair)!=2:continue
            m,n=pair
            if m.distance<.75*n.distance and ref.depth[m.queryIdx]>0 and cur.depth[m.trainIdx]>0:
                if m.trainIdx not in unique or m.distance<unique[m.trainIdx].distance:unique[m.trainIdx]=m
        matches=list(unique.values())
        if len(matches)<self.min_inliers:return None
        i=np.array([m.queryIdx for m in matches]); j=np.array([m.trainIdx for m in matches])
        xyz=unproject(ref.uv[i],ref.depth[i],self.k).astype(np.float64)
        uv=cur.uv[j].astype(np.float64)
        ok,r,t,ins=cv2.solvePnPRansac(xyz,uv,self.k,None,iterationsCount=150,reprojectionError=2.5,confidence=.995,flags=cv2.SOLVEPNP_EPNP)
        if not ok or ins is None or len(ins)<self.min_inliers:return None
        ix=ins.ravel()
        ok,r,t=cv2.solvePnP(xyz[ix],uv[ix],self.k,None,r,t,True,flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:return None
        rot=cv2.Rodrigues(r)[0]; trans=t.ravel()
        predicted=xyz[ix]@rot.T+trans
        # Reject feature mismatches on moving objects or depth discontinuities.
        scale=1.
        observed=cur.depth[j[ix]]
        if self.ai_depth:
            ratios=predicted[:,2]/observed
            good=np.isfinite(ratios)&(ratios>0)
            if np.count_nonzero(good)<self.min_inliers:return None
            scale=float(np.median(ratios[good]))
            lo,hi=(.75,1.33) if self.metric else (.5,2.)
            if not lo<=scale<=hi:return None
        corrected=observed*scale
        tolerance=np.maximum(.12,.15*corrected) if self.ai_depth else np.maximum(.06,.04*corrected)
        consistent=(predicted[:,2]>0)&(np.abs(predicted[:,2]-corrected)<tolerance)
        ix=ix[consistent]
        ratio=len(ix)/len(matches)
        if len(ix)<self.min_inliers or ratio<.35:return None
        if np.min(np.ptp(uv[ix],axis=0))<20:return None
        ok,r,t=cv2.solvePnP(xyz[ix],uv[ix],self.k,None,r,t,True,flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:return None
        predicted_uv=cv2.projectPoints(xyz[ix],r,t,self.k,None)[0].reshape(-1,2)
        error=float(np.sqrt(np.mean(np.sum((predicted_uv-uv[ix])**2,axis=1))))
        if not np.isfinite(error) or error>2.5:return None
        relative=np.eye(4); relative[:3,:3]=cv2.Rodrigues(r)[0]; relative[:3,3]=t.ravel()
        # solvePnP maps reference camera -> current camera. Invert to map current -> world.
        pose=ref.pose@np.linalg.inv(relative)
        if not np.isfinite(pose).all():return None
        return Match(pose,len(ix),ratio,error,scale)

    def propose(self,rgb,depth):
        cur=self.features(rgb,depth)
        if self.last is None:
            if np.count_nonzero(cur.depth>0)<self.min_inliers:return cur,None,'WAITING FOR TEXTURED DEPTH'
            return cur,Match(np.eye(4),0,1.,0.),'INITIALIZED'
        result=self.match(self.last,cur)
        if result is not None:
            distance,angle=pose_delta(self.last.pose,result.pose)
            if distance<=.45 and angle<=35:return cur,result,'TRACKING'
        # Search stored keyframes if the previous image no longer matches. No
        # global graph optimization: a successful revisit reuses an old pose.
        best=None
        for ref in reversed(self.keyframes):
            if ref is self.last:continue
            candidate=self.match(ref,cur)
            if candidate is None:continue
            d,a=pose_delta(ref.pose,candidate.pose)
            if d>.75 or a>55 or candidate.ratio<.5 or candidate.inliers<self.min_inliers+8:continue
            if best is None or candidate.inliers>best.inliers:best=candidate
            if candidate.inliers>=100:break
        return (cur,best,'RELOCALIZED') if best else (cur,None,'TRACKING LOST / RETURN TO KNOWN VIEW')

    def commit(self,cur,pose):
        cur.pose=pose;self.last=cur
        if not self.keyframes or any(x>y for x,y in zip(pose_delta(self.keyframes[-1].pose,pose),(.18,12))):
            self.keyframes.append(cur)
            # Preserve the origin keyframe plus the most recent views.
            if len(self.keyframes)>self.max_keyframes:self.keyframes.pop(1)


class VoxelFusion:
    """Bounded CPU colored voxel map. Existing cells are averaged; new cells
    stop being admitted at the cap, rather than silently discarding old rooms.
    """
    def __init__(self,voxel,max_points):
        self.voxel=voxel;self.max_points=max_points;self.cells={};self.full=False
    def integrate(self,rgb,depth,k,pose,stride):
        xyz,color=cloud_arrays(rgb,depth,k,pose,stride)
        if not len(xyz):return
        ids=np.floor(xyz/self.voxel).astype(np.int64)
        keys,inv=np.unique(ids,axis=0,return_inverse=True)
        count=np.bincount(inv)
        sums=np.column_stack([np.bincount(inv,weights=a) for a in np.column_stack((xyz,color)).T])
        for key,total,n in zip(keys,sums,count):
            key=tuple(key); mean=total/n
            old=self.cells.get(key)
            if old is None:
                if len(self.cells)>=self.max_points:self.full=True;continue
                self.cells[key]=(mean,1)
            else:
                value,weight=old; weight=min(weight,31)
                self.cells[key]=((value*weight+mean)/(weight+1),weight+1)
    def extract(self):
        if not self.cells:return np.empty((0,3)),np.empty((0,3))
        data=np.array([v for v,n in self.cells.values()]);return data[:,:3],data[:,3:]


class TSDFFusion:
    def __init__(self,voxel,max_points):
        try:import open3d as o3d
        except ImportError as e:raise RuntimeError('TSDF requires Open3D. Install requirements.txt or use --slam-fusion voxel.') from e
        self.o3d=o3d
        self.volume=o3d.pipelines.integration.ScalableTSDFVolume(voxel_length=voxel,sdf_trunc=4*voxel,color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8)
        self.full=False
    def integrate(self,rgb,depth,k,pose,stride):
        o=self.o3d;h,w=depth.shape
        intrinsic=o.camera.PinholeCameraIntrinsic(w,h,k[0,0],k[1,1],k[0,2],k[1,2])
        rgbd=o.geometry.RGBDImage.create_from_color_and_depth(o.geometry.Image(np.ascontiguousarray(rgb)),o.geometry.Image(np.ascontiguousarray(depth,dtype=np.float32)),depth_scale=1.,depth_trunc=float(depth.max())+.01,convert_rgb_to_intensity=False)
        self.volume.integrate(rgbd,intrinsic,np.linalg.inv(pose))
    def extract(self):
        p=self.volume.extract_point_cloud();return np.asarray(p.points),np.asarray(p.colors)


class Mapper:
    def __init__(self,args,k,near,far,ai_depth=False,metric=False):
        self.args=args;self.k=k;self.near=near;self.far=far;self.ai_depth=ai_depth;self.last_depth=None;self.last_accepted=False;self.scale=1.
        self.tracker=RGBDTracker(k,args.slam_keyframes,args.slam_min_inliers,ai_depth,metric)
        fusion=VoxelFusion if args.slam_fusion=='voxel' else TSDFFusion
        self.fusion=fusion(args.slam_voxel,args.slam_max_points)
        self.points=np.empty((0,7),np.float32);self.last_fusion_pose=None;self.last_extract=0.;self.last_integrated=0.;self.integrated=0;self.lost=0;self.pose=np.eye(4);self.status='INITIALIZING';self.inliers=0;self.error=0.
    def process(self,rgb,depth,accept=lambda:True):
        self.last_accepted=False
        depth=np.where(np.isfinite(depth)&(depth>=self.near)&(depth<=self.far),depth,0).astype(np.float32)
        if depth.shape!=rgb.shape[:2]:raise ValueError('SLAM requires registered RGB-D of equal resolution')
        if np.count_nonzero(depth)<max(50,depth.size*.03):self.status='INSUFFICIENT DEPTH';self.lost+=1;return self.points,False
        cur,match,status=self.tracker.propose(rgb,depth)
        if not accept():return self.points,False
        self.status=status
        if match is None:self.lost+=1;self.inliers=0;return self.points,False
        self.inliers=match.inliers;self.error=match.error;self.pose=match.pose
        self.scale=match.scale
        depth=depth*match.scale
        depth=np.where((depth>=self.near)&(depth<=self.far),depth,0).astype(np.float32)
        cur.depth=cur.depth*match.scale
        cur.depth=np.where((cur.depth>=self.near)&(cur.depth<=self.far),cur.depth,0)
        self.tracker.commit(cur,self.pose)
        self.last_depth=depth;self.last_accepted=True
        now=time.monotonic()
        # Integrate on spatial change, or periodically to average sensor noise.
        # Bound volume growth in TSDF mode by a configurable spatial radius.
        if np.linalg.norm(self.pose[:3,3])>self.args.slam_max_radius:
            self.status='MAP RADIUS LIMIT / TRACKING ONLY';return self.points,False
        due=self.last_fusion_pose is None or now-self.last_integrated>=1.0 or any(x>y for x,y in zip(pose_delta(self.last_fusion_pose,self.pose),(.035,3.)))
        if due:
            self.fusion.integrate(rgb,depth,self.k,self.pose,self.args.stride)
            self.last_fusion_pose=self.pose.copy();self.last_integrated=now;self.integrated+=1
        if self.fusion.full:self.status='VOXEL LIMIT / EXISTING MAP ONLY'
        if self.integrated and (self.last_extract==0 or now-self.last_extract>=1/self.args.slam_map_fps):
            xyz,color=self.fusion.extract(); self.points=display_cloud(xyz,color,self.args.slam_max_points);self.last_extract=time.monotonic()
            return self.points,True
        return self.points,False
    def metrics(self):
        p,yaw,pitch=virtual_view(self.pose)
        return dict(slam_status=self.status,slam_depth_scale=round(self.scale,3),slam_inliers=self.inliers,slam_reprojection_px=round(self.error,2),slam_keyframes=len(self.tracker.keyframes),slam_integrated=self.integrated,slam_lost_frames=self.lost,slam_map_points=len(self.points),slam_sensor_position=tuple(round(v,3) for v in p),slam_sensor_yaw=round(yaw,1),slam_sensor_pitch=round(pitch,1))
