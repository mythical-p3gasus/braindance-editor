import threading, unittest, time
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
from main import options
from capture import Capture
from scanner import ScanFrame,anchor_objects,project_anchor,visible_anchors
from geometry import projection,view_matrix
from slam import Mapper, camera_matrix
from vision import Detection,VisionWorker,VisionResult
from test_slam import scene
from test_v15 import wait_for

class AISLAM(unittest.TestCase):
    def test_real_pnp_and_scale_correction(self):
        rgb,moved,d,k,dx=scene()
        m=Mapper(options(['--slam','--slam-map-fps','30','--stride','3']),k,.15,20,ai_depth=True)
        p,changed=m.process(rgb,d);self.assertTrue(changed);time.sleep(.04)
        p,changed=m.process(moved,d*1.4);self.assertTrue(m.last_accepted)
        self.assertAlmostEqual(m.scale,1/1.4,delta=.03)
        self.assertAlmostEqual(m.pose[0,3],dx,delta=.025)
        self.assertAlmostEqual(float(np.median(m.last_depth)),2.,delta=.05)
        n=m.integrated;m.process(np.zeros_like(rgb),d);self.assertFalse(m.last_accepted);self.assertEqual(m.integrated,n)
    def test_ai_capture_uses_original_sequence(self):
        rgb,_,d,k,_=scene();c=Capture(options(['--slam','--model','fastdepth']))
        c.publish_rgb(rgb,0);seq=c.seq;c.publish_rgb(rgb,0)
        self.assertTrue(c.slam_rgbd(rgb,d,k,.15,20,0,seq=seq,ai_depth=True,metric=False))
        self.assertEqual(c.seq,2);self.assertEqual(c.latest[0],seq);self.assertEqual(c.scan_frame.seq,seq)
        self.assertFalse(c.scan_frame.metric);self.assertTrue(c.scan_frame.mapped)
        c.request_map_reset();self.assertIsNone(c.scan_frame);self.assertEqual(c.map_epoch,1)
    def test_mock_onnx_webcam_slam_and_hot_swap(self):
        rgb,_,d,k,_=scene();c=Capture(options(['--slam','--model','fastdepth','--stride','4']))
        with patch('capture.load_onnx',return_value=(lambda rgb:rgb,lambda rgb,shape:np.ones(shape,np.float32))):
            t=threading.Thread(target=c.inference_loop);t.start()
            try:
                c.publish_rgb(rgb,c.generation);wait_for(lambda:c.latest is not None)
                self.assertTrue(c.mapper.ai_depth);self.assertTrue(c.scan_frame.mapped)
                c.request_depth(options(['--slam','--model','depth-anything-v2-small-onnx','--stride','4']))
                wait_for(lambda:not c.depth_busy);self.assertEqual(c.map_epoch,1);self.assertIsNone(c.latest)
                c.publish_rgb(rgb,c.generation);wait_for(lambda:c.latest is not None);self.assertEqual(c.mapper.integrated,1)
            finally:c.stop.set();t.join(4)

class ScannerTests(unittest.TestCase):
    def sample(self):
        rgb=np.zeros((100,100,3),np.uint8);z=np.full((100,100),2,np.float32);k=camera_matrix(100,100,70);pose=np.eye(4);pose[0,3]=1
        return ScanFrame(4,rgb,z,k,pose,0,2,True,True)
    def test_anchor_projection_and_invalid_depth(self):
        frame=self.sample();d=(Detection('chair',.95,(.3,.3,.7,.7)),)
        a=anchor_objects(frame,d)[0];self.assertAlmostEqual(a.xyz[0],1,delta=.02);self.assertAlmostEqual(a.xyz[2],-2)
        p=projection(1,70)@view_matrix(np.array([1,0,0]),0,0);x,y=project_anchor(a.xyz,p,100,100);self.assertAlmostEqual(x,50,delta=2);self.assertAlmostEqual(y,50,delta=2)
        self.assertIsNone(project_anchor((0,0,2),p,100,100));frame.depth[:]=0;self.assertEqual(anchor_objects(frame,d),())
    def test_epoch_and_replay_filtering(self):
        f=self.sample();a=anchor_objects(f,(Detection('chair',.9,(.3,.3,.7,.7)),));r=VisionResult(f.seq,f.rgb,(),1,0,a,2,True)
        self.assertEqual(visible_anchors(r,5,2,True,False),a)
        self.assertEqual(visible_anchors(r,3,2,True,True),());self.assertEqual(visible_anchors(r,5,3,True,True),())
        self.assertEqual(visible_anchors(r,4,2,False,True),())
    def test_vision_prefers_matching_depth_frame(self):
        a=options(['--vision','--vision-fps','60']);c=Capture(a);f=self.sample();c.scan_frame=f;c.map_epoch=2
        c.publish_rgb(np.ones_like(f.rgb),0);v=VisionWorker(c);v.configure(a)
        with patch('vision.load_detector',return_value=lambda rgb,confidence:(Detection('chair',.9,(.3,.3,.7,.7)),)):
            v.start()
            try:
                wait_for(lambda:v.snapshot()[2] is not None);r=v.snapshot()[2];self.assertEqual(r.seq,4);self.assertIs(r.rgb,f.rgb);self.assertEqual(len(r.anchors),1)
            finally:c.stop.set();v.close()
