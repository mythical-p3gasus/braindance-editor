"""Selectable local relative and metric monocular depth inference backends."""
import logging
from pathlib import Path
import sys
import cv2
import numpy as np

MODELS = {'depth-anything-v2-small': 'depth-anything/Depth-Anything-V2-Small-hf',
          'depth-anything-v2-base': 'depth-anything/Depth-Anything-V2-Base-hf',
          'midas-small': 'MiDaS v2.1 Small', 'zipdepth': 'ZipDepth Base',
          'depth-anything-v2-large': 'depth-anything/Depth-Anything-V2-Large-hf',
          'depth-anything-v2-metric-indoor-small': 'depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf',
          'depth-anything-v2-metric-indoor-large': 'depth-anything/Depth-Anything-V2-Metric-Indoor-Large-hf',
          'depth-anything-v2-metric-outdoor-large': 'depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf',
          'depth-pro': 'apple/DepthPro-hf',
          'fastdepth': 'FastDepth ONNX FP32', 'fastdepth-int8': 'FastDepth ONNX INT8',
          'depth-anything-v2-small-onnx': 'Depth Anything V2 Small quantized ONNX'}
METRIC_MODELS = frozenset(name for name in MODELS if '-metric-' in name or name=='depth-pro')
DEFAULT_SIZES = {'depth-anything-v2-small': 392, 'depth-anything-v2-base': 392,
                 'midas-small': 256, 'zipdepth': 384, 'depth-pro':1536,
                 'fastdepth':224, 'fastdepth-int8':224, 'depth-anything-v2-small-onnx':518,
                 **{name:518 for name in MODELS if name.endswith('-large') or '-metric-' in name}}

def resolve_device(torch, requested):
    if requested == 'auto':
        return 'cuda' if torch.cuda.is_available() else 'mps' if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available() else 'cpu'
    if requested == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA/ROCm unavailable in installed PyTorch; use --device cpu or install the correct GPU build')
    if requested == 'mps' and not (hasattr(torch.backends, 'mps') and torch.backends.mps.is_available()):
        raise RuntimeError('MPS unavailable; use --device cpu')
    return requested

def load_backend(args, torch, device, stage):
    """Return preprocess(rgb), predict(input, shape). Metric backends return meters; other backends return relative inverse depth."""
    name = args.model
    if name.startswith('depth-anything'):
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        from PIL import Image
        repo = MODELS[name]
        stage(f'Loading {repo} processor / weights')
        processor = AutoImageProcessor.from_pretrained(repo, use_fast=False)
        model = AutoModelForDepthEstimation.from_pretrained(repo).to(device).eval()
        def prepare(rgb):
            # Preserve aspect ratio; align dimensions to the ViT patch size.
            h,w=rgb.shape[:2]; scale=args.infer_size/max(h,w)
            h=max(14,round(h*scale/14)*14); w=max(14,round(w*scale/14)*14)
            inputs=processor(images=Image.fromarray(rgb),return_tensors='pt',size={'height':h,'width':w},keep_aspect_ratio=False,ensure_multiple_of=14)
            return {k:v.to(device) for k,v in inputs.items()}
        def predict(inputs, shape):
            return resize_depth(torch,model(**inputs).predicted_depth,shape)
    elif name=='depth-pro':
        from transformers import DepthProImageProcessor, DepthProForDepthEstimation
        from PIL import Image
        stage('Loading Apple Depth Pro (fixed 1536 x 1536 input)')
        processor=DepthProImageProcessor.from_pretrained(MODELS[name])
        model=DepthProForDepthEstimation.from_pretrained(MODELS[name]).to(device).eval()
        def prepare(rgb):
            return dict(processor(images=Image.fromarray(rgb),return_tensors='pt').to(device))
        def predict(inputs,shape):
            out=processor.post_process_depth_estimation(model(**inputs),target_sizes=[shape])[0]
            fov=out.get('field_of_view')
            predict.fov=float(fov.float().item()) if fov is not None else None
            return out['predicted_depth'].float().cpu().numpy()
    elif name=='midas-small':
        stage('Loading official MiDaS v2.1 Small via PyTorch Hub / cached weights')
        try:
            import timm
        except ImportError as exc:
            raise RuntimeError('MiDaS requires timm and matching torchvision; see README (pip install -r requirements.txt)') from exc
        model=torch.hub.load('isl-org/MiDaS:v3_1','MiDaS_small',trust_repo=True).to(device).eval()
        transform=torch.hub.load('isl-org/MiDaS:v3_1','transforms',trust_repo=True).small_transform
        def prepare(rgb):
            # Official transform selects 256px and preserves aspect ratio.
            return transform(rgb).to(device)
        def predict(inputs,shape):
            return resize_depth(torch,model(inputs),shape)
    elif name=='zipdepth':
        root=Path(args.zipdepth_dir).expanduser().resolve()
        checkpoint=Path(args.zipdepth_checkpoint).expanduser().resolve() if args.zipdepth_checkpoint else root/'checkpoints'/'zipdepth_base.pth'
        if not (root/'zipdepth'/'model'/'architecture.py').is_file() or not checkpoint.is_file():
            raise FileNotFoundError('ZipDepth source/checkpoint missing. Run git clone https://github.com/fabiotosi92/ZipDepth vendor/ZipDepth; see README for dependencies and --zipdepth-dir / --zipdepth-checkpoint.')
        stage(f'Loading official ZipDepth checkpoint: {checkpoint}')
        sys.path.insert(0,str(root))
        from zipdepth.model.architecture import create_model
        from zipdepth.utils.model_utils import strip_state_dict_prefixes, fuse_remaining_conv_bn
        model=create_model(variant='base',upsample_unfold=not checkpoint.name.endswith('_npu.pth'))
        ckpt=torch.load(str(checkpoint),map_location='cpu',weights_only=True)
        missing,unexpected=model.load_state_dict(strip_state_dict_prefixes(ckpt.get('model_state_dict',ckpt)),strict=False)
        if missing: raise RuntimeError(f'ZipDepth checkpoint missing model parameters: {missing}')
        if unexpected: logging.info('[AI] ZipDepth unused checkpoint keys: %s',unexpected)
        model=model.to(device).eval(); model.fuse_for_inference(); fuse_remaining_conv_bn(model)
        if device=='cuda': model=model.to(memory_format=torch.channels_last)
        def prepare(rgb):
            h,w=rgb.shape[:2]; scale=args.infer_size/min(h,w)
            h=max(32,round(h*scale/32)*32); w=max(32,round(w*scale/32)*32)
            im=cv2.resize(rgb,(w,h),interpolation=cv2.INTER_LINEAR)
            return torch.from_numpy(im).permute(2,0,1).unsqueeze(0).to(device=device,dtype=torch.float32).div_(255.)
        def predict(inputs,shape):
            return resize_depth(torch,model(inputs),shape,align_corners=True)
    else: raise ValueError(f'Unknown model {name}')
    placements=sorted({str(p.device) for p in model.parameters()} | {str(b.device) for b in model.buffers()})
    logging.info('[AI] Loaded %s | parameters=%s | placement=%s | parameter dtype=%s',name,f'{sum(p.numel() for p in model.parameters()):,}',placements,next(model.parameters()).dtype)
    if not placements or any(torch.device(p).type!=device for p in placements):
        raise RuntimeError(f'Model placement mismatch: requested {device}, found {placements}')
    return prepare,predict

def resize_depth(torch,pred,shape,align_corners=False):
    if pred.ndim==2: pred=pred[None,None]
    elif pred.ndim==3: pred=pred[:,None]
    if pred.ndim!=4 or tuple(pred.shape[:2])!=(1,1):
        raise ValueError(f'Unexpected depth shape {tuple(pred.shape)}')
    return torch.nn.functional.interpolate(pred.float(),size=shape,mode='bilinear',align_corners=align_corners)[0,0].cpu().numpy()
