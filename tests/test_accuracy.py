import tempfile, unittest, sys
from pathlib import Path
from unittest.mock import patch
import cv2
import numpy as np
from geometry import metric_distance, backproject
from depth_models import METRIC_MODELS, DEFAULT_SIZES
from stereo_source import StereoDepth
from main import options

class AccuracyTests(unittest.TestCase):
    def test_metric_scale_preserved_and_invalid_filtered(self):
        raw=np.array([[.5,2,4],[np.nan,-1,90]],np.float32)
        z=metric_distance(raw,.15,20)
        np.testing.assert_array_equal(z,[[.5,2,4],[0,0,0]])
        points=backproject(np.ones((2,3,3),np.uint8)*255,z,stride=1)
        np.testing.assert_array_equal(points[:,6],[.5,2,4]);np.testing.assert_array_equal(points[:,2],[-.5,-2,-4])
    def test_model_cli(self):
        for name in (*METRIC_MODELS,'depth-anything-v2-large'):
            with patch.object(sys,'argv',['main.py','--model',name]):
                a=options();self.assertEqual(a.model,name);self.assertEqual(a.infer_size,DEFAULT_SIZES[name])
    def test_stereo_cli(self):
        with patch.object(sys,'argv',['main.py','--source','stereo','--stereo-calibration','test.npz']):
            a=options();self.assertEqual(a.stereo_algorithm,'sgbm');self.assertEqual(a.right_camera,1)
    def test_stereo_known_disparity(self):
        w,h=320,192;f=240.;baseline=.1;shift=12
        k=np.array([[f,0,(w-1)/2],[0,f,(h-1)/2],[0,0,1.]])
        with tempfile.TemporaryDirectory() as d:
            path=str(Path(d)/'cal.npz')
            np.savez(path,size=[w,h],K1=k,K2=k,D1=np.zeros(5),D2=np.zeros(5),R=np.eye(3),T=np.array([-baseline,0,0.]))
            rng=np.random.default_rng(5); left=rng.integers(0,256,(h,w,3),dtype=np.uint8);right=np.zeros_like(left);right[:,:-shift]=left[:,shift:]
            for algo in ('sgbm','bm'):
                s=StereoDepth(path,algo,64);rgb,points=s.reconstruct(left,right,2,.1,10)
                self.assertGreater(len(points),2000);self.assertAlmostEqual(float(np.median(points[:,6])),f*baseline/shift,delta=.05)
                self.assertTrue(np.all(points[:,2]<0)); self.assertTrue(np.all((points[:,3:6]>=0)&(points[:,3:6]<=1)))
