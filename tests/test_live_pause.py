import unittest, time, threading, tempfile, sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from contextlib import nullcontext
import cv2
import numpy as np
from capture import Capture
from main import options

class LivePauseTests(unittest.TestCase):
    def test_pause_before_first_frame_and_rapid_toggle(self):
        c=Capture(SimpleNamespace()); rgb=np.zeros((4,4,3),np.uint8); points=np.zeros((4,7),np.float32)
        c.set_paused(True)
        self.assertFalse(c.publish_rgb(rgb,0)); self.assertIsNone(c.frame)
        c.set_paused(False); gen=c.generation
        self.assertTrue(c.publish_rgb(rgb,gen)); self.assertTrue(c.publish_depth(1,points,gen)); frozen=c.latest
        c.set_paused(True); self.assertFalse(c.publish_rgb(rgb,gen)); self.assertFalse(c.publish_depth(1,points,gen))
        c.set_paused(False)
        self.assertFalse(c.publish_depth(1,points,gen)); self.assertFalse(c.publish_depth(1,points,c.generation)); self.assertIs(c.latest,frozen)
        self.assertTrue(c.publish_rgb(rgb,c.generation)); self.assertTrue(c.publish_depth(2,points,c.generation))
    def test_video_pause_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=str(Path(tmp)/'test.avi');writer=cv2.VideoWriter(path,cv2.VideoWriter_fourcc(*'MJPG'),20,(64,48))
            if not writer.isOpened():self.skipTest('No MJPG writer')
            for i in range(30):writer.write(np.full((48,64,3),i*5,dtype=np.uint8))
            writer.release(); c=Capture(SimpleNamespace(video=path,camera=0,width=64,height=48,cloud_width=64))
            t=threading.Thread(target=c.camera_loop,daemon=True);c.threads.append(t);t.start()
            try:
                until=time.monotonic()+3
                while c.frame is None and time.monotonic()<until:time.sleep(.01)
                self.assertIsNotNone(c.frame,c.error);c.set_paused(True);frozen=c.frame
                time.sleep(.18);self.assertIs(c.frame,frozen);c.set_paused(False)
                until=time.monotonic()+3
                while c.frame is frozen and time.monotonic()<until:time.sleep(.01)
                self.assertGreater(c.frame[0],frozen[0])
            finally:c.close()
    def test_model_option_defaults(self):
        for name,size in [('depth-anything-v2-small',392),('depth-anything-v2-base',392),('midas-small',256),('zipdepth',384)]:
            with patch.object(sys,'argv',['main.py','--model',name]):
                args=options();self.assertEqual(args.model,name);self.assertEqual(args.infer_size,size);self.assertEqual(args.depth_fps,30)
    def test_mock_inference_pause_resume(self):
        fake=SimpleNamespace(__version__='test',version=SimpleNamespace(cuda=None,hip=None),cuda=SimpleNamespace(is_available=lambda:False),inference_mode=nullcontext)
        c=Capture(SimpleNamespace(model='zipdepth',device='cpu',infer_size=256,fov=70,stride=1,depth_fps=100))
        started=threading.Event(); release=threading.Event()
        def predict(rgb,shape):
            started.set();release.wait(2);return np.arange(shape[0]*shape[1],dtype=np.float32).reshape(shape)
        rgb=np.ones((8,8,3),np.uint8)*120
        c.publish_rgb(rgb,0)
        with patch.dict(sys.modules,{'torch':fake}),patch('capture.load_backend',return_value=(lambda rgb:rgb,predict)):
            t=threading.Thread(target=c.inference_loop,daemon=True);c.threads.append(t);t.start()
            try:
                self.assertTrue(started.wait(2));c.set_paused(True);c.set_paused(False);release.set();time.sleep(.08);self.assertIsNone(c.latest)
                c.publish_rgb(rgb,c.generation);until=time.monotonic()+2
                while c.latest is None and time.monotonic()<until:time.sleep(.01)
                self.assertIsNotNone(c.latest,c.error);self.assertEqual(c.latest[0],2);self.assertEqual(c.latest[2].shape,(64,7))
            finally:release.set();c.close()
