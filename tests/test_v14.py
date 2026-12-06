import unittest
from unittest.mock import patch
import numpy as np
from main import options,make_parser
from settings_menu import SettingsMenu
from particles import splat_image,ParticleView,display_points
from cyber_menu import format_value
from geometry import demo_frame,backproject
from test_settings_menu import VIS

class V14Tests(unittest.TestCase):
    def test_shapes_live_and_valid_cli(self):
        self.assertEqual(options([]).particle_style,'gather')
        self.assertEqual(options(['--particle-style','gather-square']).particle_style,'gather-square')
        m=SettingsMenu(options([]));m.tab=2;v=VIS.copy()
        m.set_choice('particle_style','gather-square',v)
        self.assertFalse(m.dirty)
        self.assertEqual(format_value('particle_style',v['particle_style']),'Square')
        m.values['renderer']='cpu'
        self.assertEqual(options(m.confirm(v,make_parser(),[],options)).particle_style,'gather-square')
    def test_noop_confirmation_does_not_restart(self):
        m=SettingsMenu(options([]));m.show();m.advance(.24);v=VIS.copy()
        m.set_choice('particle_style','gather-square',v)
        with patch.object(m,'apply',side_effect=AssertionError('unexpected restart')):
            self.assertIsNone(m.confirm(v,make_parser(),[],options))
        self.assertFalse(m.active);self.assertTrue(m.visible)
        m.advance(.18);self.assertFalse(m.visible)
    def test_pending_settings_validate_and_restart(self):
        m=SettingsMenu(options([]));m.show();m.values['renderer']='cpu'
        self.assertTrue(m.dirty);self.assertTrue(options(m.confirm(VIS.copy(),make_parser(),[],options)).software)
    def test_animation_reversible(self):
        m=SettingsMenu(options([]));self.assertFalse(m.visible)
        m.show();m.advance(.06);self.assertAlmostEqual(m.progress,.25);self.assertLess(m.eased,.25)
        m.hide();m.advance(.018);self.assertAlmostEqual(m.progress,.15);self.assertTrue(m.visible)
        m.show();m.advance(.24);self.assertEqual(m.eased,1)
        m.hide();m.advance(.18);self.assertEqual(m.eased,0);self.assertFalse(m.visible)
    def test_square_corners_and_rgb(self):
        args=(np.array([7]),np.array([7]),np.array([2.]),np.array([[100,200,50]],np.uint8),8,15,15,(0,0,0))
        c=splat_image(*args);s=splat_image(*args,style='gather-square')
        np.testing.assert_array_equal(c[7,7],s[7,7]);self.assertEqual(c[11,10].sum(),0);self.assertGreater(s[11,10].sum(),0)
        self.assertEqual(s[0,0].sum(),0)
    def test_shape_does_not_change_geometry(self):
        p=backproject(*demo_frame(),stride=3);c=ParticleView(style='gather',density=.5,drift=.3,splash=.4,time=2)
        s=ParticleView(style='gather-square',density=.5,drift=.3,splash=.4,time=2)
        xyz,i=display_points(p,c);xyz2,i2=display_points(p,s)
        np.testing.assert_array_equal(xyz,xyz2);np.testing.assert_array_equal(i,i2)
