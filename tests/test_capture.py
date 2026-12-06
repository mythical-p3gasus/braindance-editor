import tempfile,time,unittest
from pathlib import Path
from types import SimpleNamespace
import cv2
import numpy as np
from capture import Capture

class CaptureTest(unittest.TestCase):
    def test_video_input_rgb(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=str(Path(tmp)/'test.avi'); writer=cv2.VideoWriter(path,cv2.VideoWriter_fourcc(*'MJPG'),10,(64,48))
            if not writer.isOpened(): self.skipTest('No MJPG video writer available')
            for i in range(5):writer.write(np.full((48,64,3),[10,30,220],dtype=np.uint8))
            writer.release()
            args=SimpleNamespace(video=path,camera=0,width=64,height=48,cloud_width=64)
            capture=Capture(args)
            import threading
            thread=threading.Thread(target=capture.camera_loop,daemon=True);capture.threads.append(thread);thread.start()
            try:
                deadline=time.monotonic()+3
                while capture.frame is None and not capture.error and time.monotonic()<deadline:time.sleep(.02)
                self.assertIsNotNone(capture.frame,capture.error)
                rgb=capture.frame[1];self.assertEqual(rgb.shape,(48,64,3));self.assertGreater(rgb[:,:,0].mean(),200);self.assertLess(rgb[:,:,2].mean(),25)
            finally:capture.close()

    def test_camera_only_does_not_start_inference(self):
        from unittest.mock import patch
        args=SimpleNamespace(demo=False,camera_only=True)
        cap=Capture(args)
        with patch.object(cap,'camera_loop') as camera, patch.object(cap,'inference_loop') as inference:
            cap.start()
            cap.close()
            camera.assert_called_once()
            inference.assert_not_called()
            self.assertEqual(cap.status,'CAMERA ONLY / AI DISABLED')
