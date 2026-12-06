import unittest
from unittest.mock import patch
import numpy as np
from main import options
from particles import ParticleView, display_points, splash_envelope, splat_image, background_rgb
from geometry import backproject, demo_frame

class ParticleTests(unittest.TestCase):
    def test_screenshot_defaults(self):
        a=options([])
        self.assertEqual((a.layer,a.particle_style,a.point_size,a.particle_density,a.particle_drift,a.particle_background,a.splash_duration,a.cloud_width,a.stride,a.history),('visual','gather',6.,1.,0.,'black',1.6,960,1,30))
    def test_classic_removed(self):
        with self.assertRaises(SystemExit): options(['--particle-style','classic'])
        from settings_menu import SettingsMenu
        m=SettingsMenu(options([]));m.tab=2
        self.assertEqual(next(r[2] for r in m.rows() if r[0]=='particle_style'),('gather','gather-square'))
    def test_density_stable(self):
        p=backproject(*demo_frame(),stride=2)
        v=ParticleView(density=.25)
        xyz,ids=display_points(p,v); _,again=display_points(p,v)
        self.assertTrue(.23<len(ids)/len(p)<.27)
        np.testing.assert_array_equal(ids,again);np.testing.assert_array_equal(xyz,p[ids,:3])
    def test_display_only_and_return(self):
        p=backproject(*demo_frame(),stride=3); old=p.copy(); v=ParticleView(splash=1.)
        xyz,ids=display_points(p,v); self.assertGreater(np.linalg.norm(xyz-p[ids,:3]),1)
        v.splash=0.; xyz,ids=display_points(p,v)
        np.testing.assert_array_equal(xyz,p[:,:3]);np.testing.assert_array_equal(p,old)
    def test_envelope(self):
        self.assertEqual(splash_envelope(-1),0);self.assertEqual(splash_envelope(0),0)
        self.assertAlmostEqual(splash_envelope(1.6*.24),1);self.assertEqual(splash_envelope(1.6),0)
    def test_directional_drift(self):
        p=np.array([[-1,0,-2,1,1,1,2],[1,0,-2,1,1,1,2]],np.float32)
        xyz,_=display_points(p,ParticleView(drift=1,time=.5));np.testing.assert_array_equal(xyz[0],p[0,:3]);self.assertGreater(xyz[1,0],1)
    def test_splat_rgb_and_occlusion(self):
        x=np.array([5,5,8]);y=np.array([5,5,5]);z=np.array([4.,1.,2.]);c=np.array([[0,255,0],[255,0,0],[0,0,255]],np.uint8)
        im=splat_image(x,y,z,c,5,12,12,(0,0,0));np.testing.assert_array_equal(im[5,5],[255,0,0]);np.testing.assert_array_equal(im[5,8],[0,0,255]);self.assertEqual(im[:,:,1].max(),0)
        self.assertEqual(im[0,0].sum(),0)
    def test_black_point_on_white(self):
        im=splat_image(np.array([4]),np.array([4]),np.array([1.]),np.zeros((1,3),np.uint8),4,9,9,(245,245,245));self.assertEqual(im[4,4].sum(),0);self.assertEqual(im[0,0].sum(),735)
    def test_background(self):
        self.assertEqual(background_rgb(ParticleView(background='white')),(245,245,245));self.assertEqual(background_rgb(ParticleView()),(0,0,0))

if __name__=='__main__':unittest.main()
