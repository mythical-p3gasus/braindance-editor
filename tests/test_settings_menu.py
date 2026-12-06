import tempfile
import unittest
from pathlib import Path
from main import make_parser,options
from settings_menu import SettingsMenu,restart_argv

VIS=dict(layer='depth',particle_style='gather',depth_colormap='turbo',point_size=2.5,particle_density=.6,particle_drift=.28,particle_background='white',splash_duration=2.)

class SettingsTests(unittest.TestCase):
    def menu(self,cli=()):return SettingsMenu(options(list(cli)))
    def apply(self,m,cli=()):return m.apply(VIS.copy(),make_parser(),list(cli),options)
    def test_model_and_renderer(self):
        cli=['--device','cuda','--precision','fp16','--opengl','--verbose','--infer-size','280','--onnx-model-path','old.onnx']
        m=self.menu(cli);m.values.update(model='fastdepth',infer_size=224,renderer='cpu')
        a=options(self.apply(m,cli));self.assertEqual((a.model,a.device,a.precision,a.infer_size),('fastdepth','cpu','fp32',224));self.assertTrue(a.software);self.assertFalse(a.opengl);self.assertTrue(a.verbose);self.assertIsNone(a.onnx_model_path);self.assertEqual(a.point_size,2.5);self.assertEqual(a.layer,'depth')
    def test_video_file_with_spaces(self):
        cli=['--source','kinect','--slam','--slam-intrinsics','old.npz'];m=self.menu(cli)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'my video.mp4';p.touch();m.values.update(input_kind='video',video=str(p))
            a=options(self.apply(m,cli));self.assertEqual(a.video,str(p));self.assertEqual(a.source,'webcam');self.assertTrue(a.slam);self.assertIsNone(a.slam_intrinsics)
    def test_missing_file(self):
        m=self.menu();m.values.update(input_kind='video',video='/does-not-exist.mp4');self.assertIsNone(self.apply(m));self.assertIn('existing local video',m.message)
    def test_stereo_requires_calibration(self):
        m=self.menu();m.values.update(input_kind='stereo');self.assertIsNone(self.apply(m));self.assertIn('calibration',m.message)
    def test_kinect_alias_retained(self):
        cli=['--kinect','--slam'];m=self.menu(cli);a=options(self.apply(m,cli));self.assertEqual(a.source,'kinect');self.assertTrue(a.slam)
    def test_model_change_resets_size_and_smoothing(self):
        m=self.menu(['--model','zipdepth']);m.change('model',('zipdepth','fastdepth'),1,VIS.copy());self.assertEqual(m.values['infer_size'],224);self.assertEqual(m.values['depth_smoothing'],.35);self.assertEqual(m.values['device'],'cpu')
    def test_visual_settings_do_not_dirty_pipeline(self):
        m=self.menu();v=VIS.copy();m.change('point_size',(2.,2.5,3.),1,v);self.assertEqual(v['point_size'],3.);self.assertEqual(m.values,m.base)
    def test_validation_error_keeps_menu(self):
        m=self.menu();m.values['infer_size']=281;self.assertIsNone(self.apply(m));self.assertIn('multiple of 14',m.message)
    def test_unrelated_options_retained(self):
        cli=['--fov','85','--status-interval','1','--window-width','1500','--onnx-threads','3'];m=self.menu(cli);a=options(self.apply(m,cli));self.assertEqual((a.fov,a.status_interval,a.window_width,a.onnx_threads),(85,1,1500,3))

if __name__=='__main__':unittest.main()
