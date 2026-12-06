"""Calibrate a rigid horizontal stereo rig from matching checkerboard photos."""
import argparse
from pathlib import Path
import cv2
import numpy as np

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--left',required=True,type=Path);p.add_argument('--right',required=True,type=Path)
    p.add_argument('--cols',type=int,default=9);p.add_argument('--rows',type=int,default=6)
    p.add_argument('--square-m',type=float,required=True,help='Actual checker square edge length in meters')
    p.add_argument('--output',default='stereo_calibration.npz')
    a=p.parse_args()
    if a.square_m<=0 or min(a.cols,a.rows)<3:p.error('Positive square size and at least 3x3 inner corners required')
    pattern=(a.cols,a.rows); obj=np.zeros((a.cols*a.rows,3),np.float32);obj[:,:2]=np.mgrid[:a.cols,:a.rows].T.reshape(-1,2)*a.square_m
    objects=[]; left=[]; right=[]; size=None
    for f in sorted(a.left.iterdir()):
        g=a.right/f.name
        if not f.is_file() or not g.is_file():continue
        l=cv2.imread(str(f),0);r=cv2.imread(str(g),0)
        if l is None or r is None:continue
        if l.shape!=r.shape or (size is not None and size!=l.shape[::-1]):raise ValueError('All image dimensions must match')
        size=l.shape[::-1]
        ok1,c1=cv2.findChessboardCornersSB(l,pattern);ok2,c2=cv2.findChessboardCornersSB(r,pattern)
        print(f'{f.name}: left={ok1} right={ok2}',flush=True)
        if ok1 and ok2:objects.append(obj.copy());left.append(c1);right.append(c2)
    if len(objects)<10:raise RuntimeError('Need at least 10 successful pairs; preferably 20+ varied poses')
    e1,k1,d1,_,_=cv2.calibrateCamera(objects,left,size,None,None)
    e2,k2,d2,_,_=cv2.calibrateCamera(objects,right,size,None,None)
    e,k1,d1,k2,d2,r,t,_,_=cv2.stereoCalibrate(objects,left,right,k1,d1,k2,d2,size,flags=cv2.CALIB_FIX_INTRINSIC)
    print(f'RMS pixels left={e1:.3f} right={e2:.3f} stereo={e:.3f}; baseline={np.linalg.norm(t):.4f} m')
    if e>1:print('WARNING: high reprojection error; check corner ordering, camera movement and checkerboard measurements')
    np.savez(a.output,size=size,K1=k1,D1=d1,K2=k2,D2=d2,R=r,T=t)
    print('Saved',a.output)
if __name__=='__main__':main()
