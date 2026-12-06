import unittest
import numpy as np
from main import options,make_parser
from geometry import layer_colors
from depth_palette import PALETTES, palette_rgb, depth_color_indices
from settings_menu import SettingsMenu
from cyber_menu import format_value
from install_dependencies import select_auto, compatible, wheel_args

class V13Tests(unittest.TestCase):
    def test_input_names(self):
        self.assertEqual(format_value('input_kind','webcam'),'Webcam')
        self.assertEqual(format_value('input_kind','video'),'Video')
    def test_all_palettes(self):
        for name in PALETTES:
            lut=palette_rgb(name)
            self.assertEqual(lut.shape,(256,3));self.assertEqual(lut.dtype,np.uint8)
            self.assertFalse(np.array_equal(lut[0],lut[-1]))
        self.assertEqual(options([]).depth_colormap,'turbo')
    def test_color_mapping_and_layer_independence(self):
        p=np.zeros((5,7),np.float32);p[:,6]=[.1,.65,4.325,8.,20.];p[:,3:6]=.4
        np.testing.assert_array_equal(depth_color_indices(p[:,6]),[255,255,128,0,0])
        rgb=layer_colors(p,0,'turbo');np.testing.assert_array_equal(rgb,p[:,3:6])
        np.testing.assert_array_equal(layer_colors(p,2,'turbo'),layer_colors(p,2,'grayscale'))
        for name in PALETTES:
            expected=palette_rgb(name)[depth_color_indices(p[:,6])]
            np.testing.assert_array_equal(np.rint(layer_colors(p,1,name)*255).astype(np.uint8),expected)
    def test_palette_live_and_restart(self):
        a=options([]);m=SettingsMenu(a);m.tab=2
        v=dict(layer='depth',depth_colormap='turbo',particle_style='gather',point_size=6.,particle_density=1.,particle_drift=0.,particle_background='black',splash_duration=1.6)
        self.assertIn('depth_colormap',[r[0] for r in m.rows()]);self.assertEqual(len(m.rows()),12)
        m.set_choice('depth_colormap','viridis',v)
        self.assertEqual(v['depth_colormap'],'viridis');self.assertEqual(m.base,m.values)
        m.values['renderer']='cpu';updated=options(m.apply(v,make_parser(),[],options))
        self.assertEqual(updated.depth_colormap,'viridis');self.assertTrue(updated.software)
    def test_install_profiles(self):
        self.assertEqual(select_auto('Linux',{'0x1002'},'6.4.2'),'rocm6.4')
        self.assertEqual(select_auto('Linux',{'0x1002'},''),'rocm7.1')
        self.assertEqual(select_auto('Windows',{'0x10de'}),'cu128')
        self.assertEqual(select_auto('Linux',set()),'cpu')
        self.assertTrue(compatible({'hip':'7.1.0'},'rocm7.1'))
        self.assertFalse(compatible({'hip':None,'cuda':None,'torch':'2.10'},'rocm7.1'))
        self.assertIn('https://download.pytorch.org/whl/cu128',wheel_args('cu128'))
