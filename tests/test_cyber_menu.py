import unittest
from main import options
from settings_menu import SettingsMenu
from cyber_menu import format_value, SLIDERS

VIS=dict(layer='visual',particle_style='gather',depth_colormap='turbo',point_size=1.8,particle_density=.6,
         particle_drift=.28,particle_background='black',splash_duration=2.)

class CyberMenuTests(unittest.TestCase):
    def test_direct_slider_changes_visual_without_restart(self):
        m=SettingsMenu(options([])); v=VIS.copy()
        m.set_choice('point_size',4.5,v)
        self.assertEqual(v['point_size'],4.5); self.assertEqual(m.values,m.base)
    def test_direct_pipeline_selection_is_pending(self):
        m=SettingsMenu(options([]));v=VIS.copy()
        m.set_choice('depth_smoothing',.6,v)
        self.assertEqual(m.values['depth_smoothing'],.6); self.assertNotEqual(m.values,m.base)
    def test_boolean_toggle_and_model_side_effects(self):
        m=SettingsMenu(options(['--source','kinect'])); v=VIS.copy()
        m.set_choice('slam',True,v); self.assertTrue(m.values['slam'])
        m.set_choice('input_kind','webcam',v);self.assertTrue(m.values['slam'])
        m.set_choice('camera_only',True,v);self.assertFalse(m.values['slam'])
        m.set_choice('model','fastdepth',v);self.assertEqual(m.values['infer_size'],224)
        self.assertEqual(m.values['device'],'cpu')
    def test_slider_ranges_and_labels(self):
        m=SettingsMenu(options([]));keys=set()
        for tab in range(4):
            m.tab=tab
            for key,_,choices in m.rows():
                if key in SLIDERS:
                    keys.add(key);self.assertGreater(choices[-1],choices[0]);self.assertEqual(tuple(sorted(choices)),choices)
        self.assertEqual(keys,SLIDERS)
        self.assertEqual(format_value('particle_density',.6),'60%')
        self.assertEqual(format_value('renderer','auto'),'Automatic')
        self.assertEqual(format_value('slam',False),'OFF')

    def test_simplified_menu_labels(self):
        m=SettingsMenu(options([]))
        for kind in ('webcam','video','kinect','stereo','demo'):
            m.values['input_kind']=kind
            for tab in range(4):
                m.tab=tab
                for key,label,choices in m.rows():
                    self.assertNotIn(' / ',label)
                    if choices!='file':
                        for value in choices:
                            self.assertNotIn(' / ',format_value(key,value))
        self.assertEqual(format_value('layer','visual'),'RGB')
        self.assertEqual(format_value('particle_style','gather-square'),'Square')
        self.assertEqual(format_value('device','cuda'),'GPU')
        self.assertEqual(format_value('renderer','strict'),'OpenGL')
