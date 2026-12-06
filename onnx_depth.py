"""Local CPU ONNX depth inference. No torch import or ROCm requirement."""
import hashlib
import logging
import os
from pathlib import Path
import time
from urllib.request import urlopen
import cv2
import numpy as np

ONNX_MODELS = frozenset(('fastdepth', 'fastdepth-int8', 'depth-anything-v2-small-onnx'))
MODEL_DIR = Path(__file__).resolve().parent / 'models'
FAST_URL = 'https://media.axelera.ai/artifacts/model_cards/weights/depth_estimation/fast_depth_224x224.onnx'
DA_URL = 'https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model_quantized.onnx'
SOURCES = {
    'fastdepth': ('fastdepth.onnx', FAST_URL, 'md5', '7280fe93079cfa5fff03c0ac056f6dce'),
    'depth-anything-v2-small-onnx': ('depth-anything-v2-small-quantized.onnx', DA_URL, 'sha256', 'fcf51f1b230362b28690bb9d1809bf0431f29cad20534e3f589bd7285547f20d'),
}

def digest(path, algorithm):
    h = hashlib.new(algorithm)
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''): h.update(chunk)
    return h.hexdigest()

def model_path(name, override=None, stage=lambda s: None):
    if override:
        path = Path(override).expanduser().resolve()
        if not path.is_file(): raise FileNotFoundError(path)
        return path
    if name == 'fastdepth-int8':
        path = MODEL_DIR / 'fastdepth-int8.onnx'
        if not path.is_file():
            raise FileNotFoundError('FastDepth INT8 weights missing. Run python prepare_fastdepth.py --images calibration/ (see README), or supply --onnx-model-path with a compatible quantized model. For immediate use select --model fastdepth.')
        return path
    filename, url, algorithm, expected = SOURCES[name]
    path = MODEL_DIR / filename
    if path.is_file() and digest(path, algorithm) == expected: return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f'.{os.getpid()}.part')
    stage(f'Downloading {filename} from published model source')
    try:
        with urlopen(url, timeout=60) as src, tmp.open('wb') as dst:
            total = 0; last = time.monotonic()
            while True:
                block = src.read(1024*1024)
                if not block: break
                dst.write(block); total += len(block)
                if time.monotonic()-last>2:
                    stage(f'Downloading {filename}: {total/1e6:.1f} MB'); last=time.monotonic()
        if digest(tmp, algorithm) != expected: raise RuntimeError(f'Published checksum mismatch for {filename}; refusing to load')
        tmp.replace(path)
    finally: tmp.unlink(missing_ok=True)
    return path

def preprocess(rgb, name, size=224, input_shape=None):
    if rgb.ndim != 3 or rgb.shape[2] != 3: raise ValueError('Expected HWC RGB image')
    h=w=size
    if input_shape is not None:
        if len(input_shape)!=4 or (isinstance(input_shape[1],int) and input_shape[1]!=3):
            raise ValueError(f'Expected NCHW model input, got {input_shape}')
        if isinstance(input_shape[2],int): h=input_shape[2]
        if isinstance(input_shape[3],int): w=input_shape[3]
    image=cv2.resize(rgb,(w,h),interpolation=cv2.INTER_LINEAR if name.startswith('fastdepth') else cv2.INTER_CUBIC).astype(np.float32)/255
    if not name.startswith('fastdepth'):
        image=(image-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)
    return np.ascontiguousarray(image.transpose(2,0,1)[None])

def postprocess(raw, name, shape):
    raw=np.asarray(raw,dtype=np.float32).squeeze()
    if raw.ndim!=2: raise ValueError(f'Expected one depth map, got {raw.shape}')
    # FastDepth predicts distance-like values (larger = farther), unlike DAv2.
    # Convert to relative inverse depth for the existing geometry pipeline.
    valid=np.isfinite(raw)
    if name.startswith('fastdepth'): valid &= raw>0
    if not valid.any(): raise ValueError('ONNX model returned no valid depth')
    raw=np.where(valid,raw,0).astype(np.float32)
    if name.startswith('fastdepth'):
        raw=np.divide(1.,np.maximum(raw,1e-4),out=np.zeros_like(raw),where=valid)
    # Normalize interpolation by valid pixel coverage to avoid NaN bleeding.
    h,w=shape
    weight=cv2.resize(valid.astype(np.float32),(w,h),interpolation=cv2.INTER_LINEAR)
    result=cv2.resize(raw,(w,h),interpolation=cv2.INTER_LINEAR)/np.maximum(weight,1e-6)
    return np.where(weight>.5,result,np.nan).astype(np.float32)

def load_onnx(args, stage):
    if args.device not in ('auto','cpu'):
        raise RuntimeError('This ONNX backend is CPU-only; use --device cpu or auto. OpenGL rendering remains independent.')
    if args.precision!='fp32': raise RuntimeError('ONNX precision is determined by the selected graph; omit --precision or use fp32.')
    try: import onnxruntime as ort
    except ImportError as exc: raise RuntimeError('Install ONNX dependencies: python -m pip install -r requirements.txt') from exc
    path=model_path(args.model,args.onnx_model_path,stage)
    opts=ort.SessionOptions(); opts.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads=args.onnx_threads or min(4,os.cpu_count() or 1)
    opts.inter_op_num_threads=1
    stage(f'Creating ONNX CPU session: {path.name}')
    session=ort.InferenceSession(str(path),sess_options=opts,providers=['CPUExecutionProvider'])
    inputs=session.get_inputs(); outputs=session.get_outputs()
    if len(inputs)!=1 or inputs[0].type!='tensor(float)' or len(outputs)!=1:
        raise ValueError('Expected a single float32 RGB input and single depth output (QDQ graph with float interface)')
    inp=inputs[0]
    def prepare(rgb):return preprocess(rgb,args.model,args.infer_size,inp.shape)
    def predict(tensor,shape):return postprocess(session.run([outputs[0].name],{inp.name:tensor})[0],args.model,shape)
    stage('ONNX warm-up / validating input and output')
    t=time.monotonic()
    # Some models may predict zero for black images; use nonzero synthetic input for warm-up and check shape only.
    example=prepare(np.full((224,224,3),128,np.uint8))
    raw=session.run([outputs[0].name],{inp.name:example})[0]
    if np.asarray(raw).squeeze().ndim!=2: raise ValueError(f'Unexpected ONNX output shape: {np.asarray(raw).shape}')
    logging.info('[AI] ONNX Runtime %s | provider=%s | graph=%s | %.2f MiB | input=%s output=%s | threads=%d | warmup=%.1f ms',ort.__version__,session.get_providers(),path,path.stat().st_size/2**20,example.shape,np.asarray(raw).shape,opts.intra_op_num_threads,(time.monotonic()-t)*1000)
    return prepare,predict

class DepthStabilizer:
    """Blend only similar pixels in successive frames; reset on pause or camera motion."""
    def __init__(self, strength=.35):self.strength=strength;self.previous=None;self.gray=None;self.generation=None
    def apply(self,rgb,z,generation):
        if not self.strength:return z
        gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype(np.float32)
        if self.generation==generation and self.previous is not None and self.previous.shape==z.shape:
            delta=np.abs(gray-self.gray)
            # Do not smear depth during physical camera movement or at moving object boundaries.
            if np.mean(delta)<10:
                mask=(delta<8)&(z>0)&(self.previous>0)&(np.abs(z-self.previous)<.2*np.maximum(z,.1))
                z=np.where(mask,z*(1-self.strength)+self.previous*self.strength,z).astype(np.float32)
        self.previous=z.copy();self.gray=gray;self.generation=generation
        return z
