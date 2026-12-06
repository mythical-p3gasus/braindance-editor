import time
import unittest
from diagnostics import Diagnostics

class DiagnosticsTests(unittest.TestCase):
    def test_heartbeat_and_frame_rates(self):
        d=Diagnostics(.02)
        with self.assertLogs(level='INFO') as logs:
            d.stage('AI','Loading weights'); d.update(camera_frames=1)
            d.report(); d.update(camera_frames=3); d.report()
        text='\n'.join(logs.output)
        self.assertIn('Loading weights',text)
        self.assertIn('camera_fps=',text)
        self.assertIn('camera_frames=3',text)

    def test_background_report_during_wait(self):
        d=Diagnostics(.02)
        with self.assertLogs(level='INFO') as logs:
            d.stage('CAMERA','Opening input'); d.start()
            time.sleep(.08); d.close()
        self.assertGreaterEqual(sum('[STATUS' in line for line in logs.output),2)
        self.assertFalse(d.thread.is_alive())
