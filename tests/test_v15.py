import unittest,time,threading
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
from main import options,make_parser
from settings_menu import SettingsMenu
from capture import Capture
from vision import VisionWorker,parse_detections,Detection
from test_settings_menu import VIS

def wait_for(predicate,timeout=3):
    end=time.monotonic()+timeout
    while time.monotonic()<end:
        if predicate():return
        time.sleep(.01)
    if not predicate():raise AssertionError('Timed out waiting for worker')

def publish(c):
    rgb=np.full((8,8,3),120,np.uint8)
    return c.publish_rgb(rgb,c.generation)

class HotSwapTests(unittest.TestCase):
    def test_menu_hot_changes_and_restart_changes(self):
        a=options([]);m=SettingsMenu(a);m.set_choice('model','fastdepth',VIS.copy());self.assertEqual(m.change_mode,'hot')
        cli=m.apply(VIS.copy(),make_parser(),[],options);new=options(cli)
        self.assertEqual(new.model,'fastdepth');m.accept_config(new);self.assertEqual(m.change_mode,'none')
        m.values['vision']=True;self.assertEqual(m.change_mode,'hot')
        m.values['renderer']='cpu';self.assertEqual(m.change_mode,'restart')
        m=SettingsMenu(options(['--source','kinect']));m.values['model']='fastdepth';self.assertEqual(m.change_mode,'restart')
    def test_inflight_swap_rejects_old_depth_and_keeps_scene(self):
        c=Capture(options(['--model','fastdepth']));started=threading.Event();release=threading.Event();calls=[]
        def loader(a,stage):
            calls.append(a.model)
            def predict(rgb,shape):
                if a.model=='fastdepth' and c.seq==2:started.set();release.wait(2)
                return np.arange(np.prod(shape),dtype=np.float32).reshape(shape)+1
            return lambda rgb:rgb,predict
        with patch('capture.load_onnx',side_effect=loader):
            t=threading.Thread(target=c.inference_loop);t.start()
            try:
                publish(c);wait_for(lambda:c.latest is not None);old=c.latest
                publish(c);self.assertTrue(started.wait(2));c.request_depth(options(['--model','depth-anything-v2-small-onnx']));c.set_paused(True);release.set()
                wait_for(lambda:not c.depth_busy);self.assertIs(c.latest,old);self.assertTrue(c.pause.is_set());self.assertEqual(c.take_depth_result()[0].model,'depth-anything-v2-small-onnx')
                c.set_paused(False);publish(c);wait_for(lambda:c.latest is not old)
                self.assertEqual(c.depth_labels[c.latest[0]],'depth-anything-v2-small-onnx');self.assertEqual(calls,['fastdepth','depth-anything-v2-small-onnx'])
            finally:release.set();c.stop.set();t.join(4)
    def test_failed_switch_restores_working_model(self):
        c=Capture(options(['--model','fastdepth']));calls=[]
        def loader(a,stage):
            calls.append(a.model)
            if a.model=='fastdepth-int8':raise FileNotFoundError('missing test weights')
            return lambda rgb:rgb,lambda rgb,shape:np.ones(shape,np.float32)
        with patch('capture.load_onnx',side_effect=loader):
            t=threading.Thread(target=c.inference_loop);t.start()
            try:
                publish(c);wait_for(lambda:c.latest is not None);old=c.latest
                c.request_depth(options(['--model','fastdepth-int8']));wait_for(lambda:not c.depth_busy)
                config,error=c.take_depth_result();self.assertEqual(config.model,'fastdepth');self.assertIn('Swap failed',error);self.assertIs(c.latest,old)
                publish(c);wait_for(lambda:c.latest is not old);self.assertEqual(calls,['fastdepth','fastdepth-int8','fastdepth'])
            finally:c.stop.set();t.join(4)
    def test_initial_load_error_remains_recoverable(self):
        c=Capture(options(['--model','fastdepth-int8']))
        def loader(a,stage):
            if a.model=='fastdepth-int8':raise RuntimeError('missing graph')
            return lambda rgb:rgb,lambda rgb,shape:np.ones(shape,np.float32)
        with patch('capture.load_onnx',side_effect=loader):
            t=threading.Thread(target=c.inference_loop);t.start()
            try:
                wait_for(lambda:c.status=='INFERENCE ERROR');self.assertTrue(t.is_alive());c.request_depth(options(['--model','fastdepth']));publish(c);wait_for(lambda:c.latest is not None);self.assertFalse(c.error)
            finally:c.stop.set();t.join(4)

class VisionTests(unittest.TestCase):
    def test_detection_filter_and_coordinates(self):
        detections=parse_detections(np.array([[10,20,30,40],[0,0,9,9],[1,1,1,1],[0,0,99,99]]),[1,1,1,2],[.9,.1,.99,.99],['bg','chair','N/A'],(50,100,3),.5)
        self.assertEqual(len(detections),1);self.assertEqual(detections[0].label,'chair');np.testing.assert_allclose(detections[0].box,[.1,.4,.3,.8])
    def test_vision_pause_rejects_inflight_and_uses_matching_rgb(self):
        a=options(['--vision','--vision-fps','60']);c=Capture(a);v=VisionWorker(c);v.configure(a)
        started=threading.Event();release=threading.Event()
        def predict(rgb,confidence):
            started.set();release.wait(2);return (Detection('chair',.8,(0.,0.,1.,1.)),)
        with patch('vision.load_detector',return_value=predict):
            v.start()
            try:
                publish(c);self.assertTrue(started.wait(2));c.set_paused(True);release.set();time.sleep(.08);self.assertIsNone(v.snapshot()[2]);c.set_paused(False);publish(c)
                wait_for(lambda:v.snapshot()[2] is not None);r=v.snapshot()[2];self.assertEqual(r.seq,c.seq);self.assertIs(r.rgb,c.frame[1]);self.assertEqual(r.detections[0].label,'chair')
                c.set_paused(True);time.sleep(.05);self.assertIs(v.snapshot()[2],r)
                v.configure(options([]));self.assertFalse(v.snapshot()[0]);self.assertIsNone(v.snapshot()[2])
            finally:release.set();c.stop.set();v.close()
    def test_vision_error_does_not_stop_depth(self):
        a=options(['--vision']);c=Capture(a);v=VisionWorker(c);v.configure(a)
        with patch('vision.load_detector',side_effect=ImportError('test missing torchvision')):
            v.start()
            try:
                wait_for(lambda:v.snapshot()[1]=='ERROR');self.assertFalse(c.stop.is_set());self.assertFalse(c.error);self.assertTrue(publish(c))
            finally:c.stop.set();v.close()
