"""Calibrated horizontal stereo depth, no neural inference. Calibration units: meters."""
import cv2
import numpy as np

class StereoDepth:
    def __init__(self,path,algorithm='sgbm',disparities=128):
        with np.load(path,allow_pickle=False) as c:
            self.size=tuple(map(int,c['size']))
            k1,d1,k2,d2,r,t=(c[k] for k in ('K1','D1','K2','D2','R','T'))
        w,h=self.size
        if not 0<disparities<w-16 or disparities%16:raise ValueError('Disparities must be a multiple of 16 and smaller than image width minus 16')
        r1,r2,p1,p2,self.q,_,_=cv2.stereoRectify(k1,d1,k2,d2,self.size,r,t,flags=cv2.CALIB_ZERO_DISPARITY,alpha=0)
        if abs(p2[1,3])>1e-6 or p2[0,3]>=0:raise ValueError('Stereo requires horizontal rig, left/right correctly ordered and positive disparity')
        self.k=p1[:3,:3].copy()
        self.maps=[cv2.initUndistortRectifyMap(k,d,rr,p,self.size,cv2.CV_32FC1) for k,d,rr,p in ((k1,d1,r1,p1),(k2,d2,r2,p2))]
        self.matcher=(cv2.StereoSGBM_create(minDisparity=0,numDisparities=disparities,blockSize=5,P1=8*25,P2=32*25,disp12MaxDiff=1,uniquenessRatio=10,speckleWindowSize=100,speckleRange=2,mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY) if algorithm=='sgbm' else cv2.StereoBM_create(numDisparities=disparities,blockSize=15))
    def rectify(self,left,right):
        if any(im.shape[:2]!=self.size[::-1] for im in (left,right)):raise ValueError(f'Camera resolution differs from calibration {self.size}; use matching camera resolution')
        return tuple(cv2.remap(im,*m,cv2.INTER_LINEAR) for im,m in zip((left,right),self.maps))
    def rgbd(self,left,right):
        l,r=self.rectify(left,right)
        disparity=self.matcher.compute(cv2.cvtColor(l,cv2.COLOR_BGR2GRAY),cv2.cvtColor(r,cv2.COLOR_BGR2GRAY)).astype(np.float32)/16.
        xyz=cv2.reprojectImageTo3D(disparity,self.q)
        rgb=cv2.cvtColor(l,cv2.COLOR_BGR2RGB)
        return rgb, xyz, disparity
    def reconstruct(self,left,right,stride=2,near=.15,far=20.):
        rgb,xyz,disparity=self.rgbd(left,right)
        return rgb, disparity_cloud(rgb,xyz,disparity,stride,near,far)

def disparity_cloud(rgb,xyz,disparity,stride=2,near=.15,far=20.):
    valid=(disparity>0)&np.isfinite(xyz).all(axis=2)&(xyz[:,:,2]>=near)&(xyz[:,:,2]<=far)
    mask=valid[::stride,::stride]
    coords=xyz[::stride,::stride][mask]
    colors=rgb[::stride,::stride][mask].astype(np.float32)/255.
    points=np.column_stack((coords[:,0],-coords[:,1],-coords[:,2],colors,coords[:,2])).astype(np.float32)
    return points
