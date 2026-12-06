import unittest
from unittest.mock import patch, MagicMock
from types import SimpleNamespace
import sys
import tempfile
from pathlib import Path
import numpy as np
from onnx_depth import preprocess, postprocess, DepthStabilizer, load_onnx, model_path
from geometry import relative_to_distance, backproject
from main import options
from capture import Capture

class ONNXTests(unittest.TestCase):
    def test_cli(self):
        for model,size in [('fastdepth',224),('fastdepth-int8',224),('depth-anything-v2-small-onnx',518)]:
            with patch('sys.argv',['main.py','--model',model]):
                a=options();self.assertEqual(a.infer_size,size);self.assertEqual(a.depth_smoothing,.35)
    def test_rgb_preprocessing(self):
        rgb=np.zeros((10,20,3),np.uint8);rgb[:]=[255,128,0]
        x=preprocess(rgb,'fastdepth',224,[1,3,224,224]);self.assertEqual(x.shape,(1,3,224,224));self.assertEqual(x.dtype,np.float32)
        np.testing.assert_allclose(x[0,:,0,0],[1,128/255,0])
        x=preprocess(rgb,'depth-anything-v2-small-onnx',280,[1,3,'h','w'])
        self.assertEqual(x.shape,(1,3,280,280));np.testing.assert_allclose(x[0,:,0,0],[(1-.485)/.229,(128/255-.456)/.224,-.406/.225],rtol=1e-5)
    def test_fastdepth_direction_and_invalid(self):
        raw=np.array([[[[1.,4.],[2.,0.]]]],np.float32)
        inv=postprocess(raw,'fastdepth',(2,2));z=relative_to_distance(inv)
        z=np.where(np.isfinite(inv),z,0);self.assertLess(z[0,0],z[0,1]);self.assertEqual(z[1,1],0)
        pts=backproject(np.ones((2,2,3),np.uint8)*255,z,stride=1);self.assertEqual(len(pts),3)
    def test_smoothing_and_reset(self):
        rgb=np.zeros((4,4,3),np.uint8);s=DepthStabilizer(.5)
        a=np.ones((4,4),np.float32)*2;b=a*1.1
        s.apply(rgb,a,0);np.testing.assert_allclose(s.apply(rgb,b,0),2.1)
        np.testing.assert_allclose(s.apply(rgb,a,1),2)
        np.testing.assert_allclose(s.apply(rgb+100,b,1),2.2)
    def test_missing_int8(self):
        with tempfile.TemporaryDirectory() as d,patch('onnx_depth.MODEL_DIR',Path(d)):
            with self.assertRaisesRegex(FileNotFoundError,'prepare_fastdepth'):model_path('fastdepth-int8')
    def test_mock_ort_session(self):
        with tempfile.TemporaryDirectory() as d:
            model=Path(d)/'model.onnx';model.write_bytes(b'mock')
            session=MagicMock();session.get_inputs.return_value=[SimpleNamespace(name='input',type='tensor(float)',shape=[1,3,224,224])];session.get_outputs.return_value=[SimpleNamespace(name='depth')];session.run.return_value=[np.ones((1,1,224,224),np.float32)*2];session.get_providers.return_value=['CPUExecutionProvider']
            ort=SimpleNamespace(SessionOptions=MagicMock(),GraphOptimizationLevel=SimpleNamespace(ORT_ENABLE_ALL=99),InferenceSession=MagicMock(return_value=session),__version__='mock')
            args=SimpleNamespace(model='fastdepth',device='auto',precision='fp32',onnx_model_path=str(model),onnx_threads=2,infer_size=224)
            with patch.dict(sys.modules,{'onnxruntime':ort}):
                prepare,predict=load_onnx(args,lambda _:None);z=predict(prepare(np.zeros((20,30,3),np.uint8)),(20,30))
                np.testing.assert_allclose(z,.5);self.assertEqual(z.shape,(20,30));self.assertEqual(ort.InferenceSession.call_args.kwargs['providers'],['CPUExecutionProvider'])
    def test_inference_thread_onnx_without_torch(self):
        args=SimpleNamespace(model='fastdepth',device='cpu',infer_size=224,depth_smoothing=.35,fov=70,stride=1,depth_fps=30)
        c=Capture(args);rgb=np.full((4,4,3),128,np.uint8);c.publish_rgb(rgb,0)
        def predict(x,shape):
            c.stop.set();return np.arange(16,dtype=np.float32).reshape(4,4)+1
        with patch.dict(sys.modules,{'torch':None}),patch('capture.load_onnx',return_value=(lambda x:x,predict)):
            c.inference_loop()
        self.assertFalse(c.error);self.assertIsNotNone(c.latest);self.assertEqual(len(c.latest[2]),16);self.assertEqual(c.device,'ONNX CPU')
    def test_real_runtime_synthetic_graph_if_installed(self):
        try:
            import onnx,onnxruntime
            from onnx import helper,TensorProto
        except ImportError:self.skipTest('ONNX/ORT unavailable')
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'test.onnx'
            node=helper.make_node('ReduceMean',['rgb'],['depth'],axes=[1],keepdims=1)
            graph=helper.make_graph([node],'test',[helper.make_tensor_value_info('rgb',TensorProto.FLOAT,[1,3,224,224])],[helper.make_tensor_value_info('depth',TensorProto.FLOAT,[1,1,224,224])]);m=helper.make_model(graph,opset_imports=[helper.make_opsetid('',13)],ir_version=8);onnx.save(m,path)
            args=SimpleNamespace(model='fastdepth',device='cpu',precision='fp32',onnx_model_path=str(path),onnx_threads=1,infer_size=224)
            prepare,predict=load_onnx(args,lambda _:None);z=predict(prepare(np.full((10,20,3),255,np.uint8)),(10,20));np.testing.assert_allclose(z,1.)
