import unittest
from types import SimpleNamespace
from unittest.mock import patch
from main import options
from depth_models import resolve_device

class GPUOptionsTests(unittest.TestCase):
    def test_rocm_uses_cuda_api(self):
        torch=SimpleNamespace(cuda=SimpleNamespace(is_available=lambda:True))
        self.assertEqual(resolve_device(torch,'auto'),'cuda')
        self.assertEqual(resolve_device(torch,'cuda'),'cuda')
    def test_unavailable_explicit_gpu_raises(self):
        torch=SimpleNamespace(cuda=SimpleNamespace(is_available=lambda:False),backends=SimpleNamespace())
        self.assertEqual(resolve_device(torch,'auto'),'cpu')
        with self.assertRaises(RuntimeError):resolve_device(torch,'cuda')
    def test_cli_precision_and_device(self):
        with patch('sys.argv',['main.py','--device','cuda','--gpu-index','1','--precision','fp16','--opengl']):
            args=options()
        self.assertEqual((args.device,args.gpu_index,args.precision,args.opengl),('cuda',1,'fp16',True))
