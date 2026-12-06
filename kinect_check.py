"""Minimal driver and frame acquisition diagnostic, independent of Pygame/AI."""
import argparse
import logging
import time
import numpy as np
from kinect_source import KinectV1


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--index',type=int,default=0)
    p.add_argument('--library',help='Path to native libfreenect_sync library')
    p.add_argument('--frames',type=int,default=10)
    a=p.parse_args()
    if a.frames<1 or a.index<0:p.error('frames must be positive and index nonnegative')
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s')
    sensor=KinectV1(a.index,a.library)
    try:
        start=time.monotonic()
        for i in range(a.frames):
            logging.info('Waiting for RGB + registered depth pair %d...',i+1)
            rgb,depth,rts,dts=sensor.read_pair()
            valid=depth[(depth>0)&(depth<10000)]
            logging.info('RGB %s brightness %.1f | depth %s valid %.1f%% range %s mm | timestamps %s/%s',rgb.shape,rgb.mean(),depth.shape,100*valid.size/depth.size,f'{valid.min()}..{valid.max()}' if valid.size else 'none',rts,dts)
        logging.info('Captured %d pairs at %.1f pairs/s',a.frames,a.frames/max(.001,time.monotonic()-start))
    finally:sensor.close()

if __name__=='__main__':main()
