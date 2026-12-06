import sys, time, unittest
from types import SimpleNamespace
from unittest.mock import patch
import cv2
import numpy as np
from slam import (camera_matrix, transform_points, virtual_view, RGBDTracker, Mapper, VoxelFusion,
                  TSDFFusion, display_cloud, pose_delta)
from main import options
from capture import Capture


def args(*extra):
    with patch.object(sys,'argv',['main.py','--source','kinect','--slam',*extra]):return options()


def scene():
    # Textured flat surface, camera translation to the right yields a left image shift.
    w,h=320,240; k=camera_matrix(w,h,62);z=2.
    rng=np.random.default_rng(23)
    gray=rng.integers(0,256,(h,w),np.uint8);gray=cv2.GaussianBlur(gray,(3,3),.6)
    rgb=np.repeat(gray[:,:,None],3,axis=2)
    depth=np.full((h,w),z,np.float32)
    shift=18
    moved=cv2.warpAffine(rgb,np.array([[1,0,-shift],[0,1,0]],np.float32),(w,h))
    return rgb,moved,depth,k,shift*z/k[0,0]

class SLAMTests(unittest.TestCase):
    def test_cli_and_allow_relative(self):
        self.assertTrue(args().slam);self.assertEqual(args().slam_fusion,'voxel')
        self.assertEqual(args('--slam-fusion','tsdf').slam_fusion,'tsdf')
        self.assertTrue(options(['--slam']).slam)
        with patch('sys.stderr'):
            with self.assertRaises(SystemExit):options(['--slam','--camera-only'])
    def test_pose_recovery_actual_opencv(self):
        rgb,moved,depth,k,dx=scene(); tracker=RGBDTracker(k)
        cur,m,status=tracker.propose(rgb,depth);self.assertIsNotNone(m);tracker.commit(cur,m.pose)
        cur,m,status=tracker.propose(moved,depth);self.assertIsNotNone(m)
        self.assertGreater(m.inliers,30);self.assertAlmostEqual(m.pose[0,3],dx,delta=.018)
        self.assertLess(np.linalg.norm(m.pose[1:3,3]),.025)
        self.assertGreater(virtual_view(m.pose)[0][0],0)
    def test_world_coordinate_and_voxel_cap(self):
        v=VoxelFusion(.1,100);k=camera_matrix(20,20,60);d=np.ones((20,20),np.float32);rgb=np.full((20,20,3),255,np.uint8)
        v.integrate(rgb,d,k,np.eye(4),1);self.assertLessEqual(len(v.cells),100)
        pose=np.eye(4);pose[0,3]=10;v.integrate(rgb,d,k,pose,1);self.assertTrue(v.full)
        xyz,c=v.extract();p=display_cloud(xyz,c,50);self.assertEqual(p.shape,(50,7));np.testing.assert_allclose(p[:,2],-1)
    def test_mapping_and_tracking_loss(self):
        rgb,moved,d,k,dx=scene();m=Mapper(args('--slam-voxel','.04','--slam-map-fps','30'),k,.5,5)
        p,changed=m.process(rgb,d);self.assertTrue(changed);self.assertGreater(len(p),100)
        old_keys=set(m.fusion.cells);time.sleep(.04)
        p2,changed=m.process(moved,d);self.assertTrue(changed);self.assertGreater(m.integrated,1)
        self.assertTrue(old_keys.issubset(m.fusion.cells));self.assertGreater(m.pose[0,3],.05)
        old=m.points;count=m.integrated;pose=m.pose.copy()
        p,changed=m.process(np.zeros_like(rgb),d);self.assertFalse(changed);self.assertIs(p,old);self.assertEqual(m.integrated,count);np.testing.assert_array_equal(m.pose,pose)
    def test_relocalization_to_origin(self):
        rgb,moved,d,k,dx=scene();t=RGBDTracker(k);cur,m,_=t.propose(rgb,d);t.commit(cur,m.pose)
        # Simulate losing the recent reference while the origin keyframe survives.
        blank=t.features(np.zeros_like(rgb),d);blank.pose=np.eye(4);blank.pose[0,3]=1.0;t.last=blank
        cur,m,status=t.propose(rgb,d);self.assertEqual(status,'RELOCALIZED');self.assertIsNotNone(m);np.testing.assert_allclose(m.pose,np.eye(4),atol=.002)
    def test_capture_freeze_resume_reset(self):
        rgb,moved,d,k,dx=scene();c=Capture(args('--slam-map-fps','30'));g=c.generation
        self.assertTrue(c.slam_rgbd(rgb,d,k,.5,5,g));first=c.latest;self.assertIsNotNone(first)
        c.set_paused(True);self.assertFalse(c.slam_rgbd(moved,d,k,.5,5,g));self.assertIs(c.latest,first)
        c.set_paused(False);time.sleep(.04);self.assertTrue(c.slam_rgbd(moved,d,k,.5,5,c.generation));self.assertGreater(c.latest[0],first[0]);self.assertGreater(c.slam_view[0][0],.05)
        c.request_map_reset();self.assertIsNone(c.latest);self.assertFalse(c.slam_rgbd(rgb,d,k,.5,5,g));self.assertTrue(c.slam_rgbd(rgb,d,k,.5,5,c.generation));self.assertEqual(c.mapper.integrated,1);self.assertEqual(c.slam_view[0],(0.,-0.,-0.))
    def test_cancel_before_integration(self):
        rgb,_,d,k,_=scene();m=Mapper(args(),k,.5,5)
        _,changed=m.process(rgb,d,accept=lambda:False);self.assertFalse(changed);self.assertEqual(m.integrated,0);self.assertIsNone(m.tracker.last)
    def test_optional_tsdf_extrinsic_and_depth_scale(self):
        # Mock API contract only; real Open3D integration is a separate optional test.
        from unittest.mock import MagicMock
        fake=MagicMock();fake.pipelines.integration.ScalableTSDFVolume.return_value=fake.volume
        rgb,_,d,k,dx=scene();pose=np.eye(4);pose[0,3]=dx
        with patch.dict(sys.modules,{'open3d':fake}):
            f=TSDFFusion(.025,100);f.integrate(rgb,d,k,pose,2)
            np.testing.assert_allclose(fake.volume.integrate.call_args.args[2],np.linalg.inv(pose))
            self.assertEqual(fake.geometry.RGBDImage.create_from_color_and_depth.call_args.kwargs['depth_scale'],1.)
    def test_real_tsdf_if_installed(self):
        try:import open3d
        except ImportError:self.skipTest('Open3D not installed in this environment')
        rgb,_,d,k,_=scene();f=TSDFFusion(.04,10000);f.integrate(rgb,d,k,np.eye(4),2);xyz,color=f.extract();self.assertGreater(len(xyz),100);self.assertAlmostEqual(float(np.median(xyz[:,2])),2.,delta=.08)

if __name__=='__main__':unittest.main()
