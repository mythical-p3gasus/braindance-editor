import ctypes as C
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from main import options
from capture import Capture
from kinect_source import KinectV1, measured_cloud, VIDEO_RGB, DEPTH_REGISTERED


class KinectTests(unittest.TestCase):
    def test_cli(self):
        with patch('sys.argv',['main.py','--source','kinect']):
            a=options()
        self.assertEqual((a.source,a.cloud_width,a.fov,a.kinect_index),('kinect',960,62,0))
        with patch('sys.argv',['main.py','--kinect','--kinect-index','1']):
            a=options()
        self.assertEqual((a.source,a.kinect_index),('kinect',1))

    def test_metric_projection_and_filtering(self):
        rgb=np.array([[[255,0,0],[0,255,0],[0,0,255],[255,255,255]]],np.uint8)
        depth=np.array([[1000,0,2500,10000]],np.uint16)
        points,valid=measured_cloud(rgb,depth,stride=1)
        np.testing.assert_allclose(points[:,2],[-1,-2.5])
        np.testing.assert_allclose(points[:,3:6],[[1,0,0],[0,0,1]])
        np.testing.assert_allclose(valid,[1,2.5])
        self.assertEqual(len(measured_cloud(rgb,np.zeros_like(depth),stride=1)[0]),0)

    def test_resize_alignment(self):
        rgb=np.zeros((4,4,3),np.uint8);rgb[::2,::2,0]=255
        depth=np.zeros((4,4),np.uint16);depth[::2,::2]=1500
        points,_=measured_cloud(rgb,depth,width=2,stride=1)
        self.assertEqual(len(points),4)
        np.testing.assert_allclose(points[:,3],1)
        np.testing.assert_allclose(points[:,6],1.5)

    def test_native_abi_and_owned_copy(self):
        rgb=(C.c_uint8*(640*480*3))();depth=(C.c_uint16*(640*480))()
        rgb[0]=123;depth[0]=2100; calls=[]
        def read(buf,stamp,index,mode,data):
            C.cast(buf,C.POINTER(C.c_void_p))[0]=C.addressof(data)
            C.cast(stamp,C.POINTER(C.c_uint32))[0]=42
            calls.append((index,mode));return 0
        def video(buf,stamp,index,mode):return read(buf,stamp,index,mode,rgb)
        def dep(buf,stamp,index,mode):return read(buf,stamp,index,mode,depth)
        def close():calls.append('closed')
        lib=SimpleNamespace(freenect_sync_get_video=video,freenect_sync_get_depth=dep,freenect_sync_stop=close)
        with patch('kinect_source.C.CDLL',return_value=lib):
            sensor=KinectV1(1,'test-library')
            color,d,ts1,ts2=sensor.read_pair()
            rgb[0]=0;depth[0]=0;sensor.close();sensor.close()
        self.assertEqual((color[0,0,0],d[0,0],ts1,ts2),(123,2100,42,42))
        self.assertEqual(calls,[(1,VIDEO_RGB),(1,DEPTH_REGISTERED),'closed'])

    def test_kinect_thread_no_ai_and_pause_resume(self):
        with patch('sys.argv',['main.py','--kinect','--depth-fps','60']):a=options()
        cap=Capture(a);closed=threading.Event()
        class FakeSensor:
            def __init__(self,*args):self.i=0
            def read_pair(self):
                time.sleep(.01);self.i+=1
                return np.full((8,8,3),self.i%255,np.uint8),np.full((8,8),2000,np.uint16),self.i,self.i
            def close(self):closed.set()
        def wait_for(pred):
            deadline=time.monotonic()+2
            while not pred() and time.monotonic()<deadline:time.sleep(.005)
            self.assertTrue(pred(),cap.error)
        with patch('kinect_source.KinectV1',FakeSensor),patch.object(cap,'inference_loop',side_effect=AssertionError('AI must not run')) as ai:
            cap.start()
            try:
                wait_for(lambda:cap.latest is not None)
                cap.set_paused(True);frozen=cap.latest;raw=cap.frame
                time.sleep(.08);self.assertIs(cap.latest,frozen);self.assertIs(cap.frame,raw)
                cap.set_paused(False);wait_for(lambda:cap.latest is not frozen)
                with cap.lock:self.assertEqual(cap.latest[0],cap.frame[0])
                np.testing.assert_allclose(cap.latest[2][:,6],2)
                ai.assert_not_called()
            finally:cap.close()
        self.assertTrue(closed.is_set())

    def test_stale_pair_rejected(self):
        c=Capture(SimpleNamespace());rgb=np.zeros((2,2,3),np.uint8);p=np.zeros((2,7),np.float32)
        g=c.generation;c.set_paused(True);c.set_paused(False)
        self.assertFalse(c.publish_rgbd(rgb,p,g));self.assertIsNone(c.frame)
        self.assertTrue(c.publish_rgbd(rgb,p,c.generation));self.assertEqual(c.latest[0],c.frame[0])

if __name__=='__main__':unittest.main()
