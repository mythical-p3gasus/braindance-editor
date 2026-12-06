import unittest
import numpy as np
from geometry import backproject,relative_to_distance,basis,view_matrix,projection,demo_frame,layer_colors

class GeometryTests(unittest.TestCase):
    def test_near_is_larger_raw(self):
        z=relative_to_distance(np.array([[0.,1.,2.,3.]]))
        self.assertTrue(np.all(np.diff(z[0])<0))
        self.assertTrue(np.all((z>=.64)&(z<=8.01)))
    def test_projection_roundtrip(self):
        h,w=5,9;rgb=np.arange(h*w*3,dtype=np.uint8).reshape(h,w,3);z=np.ones((h,w),np.float32)*2
        p=backproject(rgb,z,70,1);self.assertEqual(p.shape,(45,7));np.testing.assert_allclose(p[:,3:6],rgb.reshape(-1,3)/255,atol=1e-6)
        self.assertAlmostEqual(p[22,0],0);self.assertAlmostEqual(p[22,1],0);self.assertAlmostEqual(p[22,2],-2)
        m=projection(w/h,70)@view_matrix(np.zeros(3),0,0); clip=np.column_stack([p[:,:3],np.ones(len(p))])@m.T
        ndc=clip[:,:2]/clip[:,3:4];self.assertAlmostEqual(ndc[0,0],-8/9,places=6);self.assertAlmostEqual(ndc[0,1],4/5,places=6)
    def test_camera_basis(self):
        f,r,u=basis(90,0);np.testing.assert_allclose(f,[1,0,0],atol=1e-6);np.testing.assert_allclose(r,[0,0,1],atol=1e-6)
        pos=np.array([1.,2.,3.]);m=view_matrix(pos,25,12);np.testing.assert_allclose(m@np.r_[pos,1],[0,0,0,1],atol=1e-6)
    def test_demo_and_colors(self):
        rgb,d=demo_frame();p=backproject(rgb,d,70,2);self.assertEqual(len(p),32400)
        for layer in range(3):
            c=layer_colors(p,layer);self.assertEqual(c.shape,(len(p),3));self.assertTrue(np.all((c>=0)&(c<=1)))
    def test_constant_and_nan(self):
        self.assertTrue(np.isfinite(relative_to_distance(np.ones((3,3)))).all())
        with self.assertRaises(ValueError):relative_to_distance(np.full((2,2),np.nan))

if __name__=='__main__':unittest.main()
