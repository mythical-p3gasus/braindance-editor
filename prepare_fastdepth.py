#!/usr/bin/env python3
"""Calibrate FastDepth INT8 with representative local images; no images leave the PC."""
import argparse
import logging
from pathlib import Path
import tempfile
import cv2
import numpy as np
from onnx_depth import MODEL_DIR, model_path, preprocess


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--images',type=Path,required=True,help='Folder of varied indoor RGB photos, ideally 100-500')
    p.add_argument('--input',help='Optional compatible FP32 FastDepth ONNX')
    p.add_argument('--output',type=Path,default=MODEL_DIR/'fastdepth-int8.onnx')
    p.add_argument('--max-images',type=int,default=300)
    a=p.parse_args()
    if a.max_images<10:p.error('Use at least 10 representative calibration images (100+ recommended)')
    import onnxruntime as ort
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process
    paths=sorted(x for x in a.images.rglob('*') if x.suffix.lower() in ('.jpg','.jpeg','.png','.bmp','.webp'))
    # Sample across sorted paths rather than calibrate on just the first scene.
    if len(paths)>a.max_images:paths=[paths[i] for i in np.linspace(0,len(paths)-1,a.max_images,dtype=int)]
    samples=[]
    for path in paths:
        bgr=cv2.imread(str(path))
        if bgr is not None:samples.append(preprocess(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB),'fastdepth'))
    if len(samples)<10:p.error(f'Only {len(samples)} readable images; provide more varied images')
    print(f'Calibrating with {len(samples)} images (not uploaded)',flush=True)
    src=model_path('fastdepth',a.input,lambda s:print(s,flush=True))
    output=a.output.resolve(); output.parent.mkdir(parents=True,exist_ok=True)
    if src.resolve()==output:p.error('Input and output must be different files')
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        optimized=Path(tmp)/'optimized.onnx'; candidate=Path(tmp)/'int8.onnx'
        quant_pre_process(str(src),str(optimized))
        base=ort.InferenceSession(str(optimized),providers=['CPUExecutionProvider']);inp=base.get_inputs()[0].name
        class Reader(CalibrationDataReader):
            def __init__(self):self.rewind()
            def rewind(self):self.it=iter(samples)
            def get_next(self):
                x=next(self.it,None)
                return None if x is None else {inp:x}
        quantize_static(str(optimized),str(candidate),Reader(),quant_format=QuantFormat.QDQ,
                        activation_type=QuantType.QInt8,weight_type=QuantType.QInt8,per_channel=True)
        quant=ort.InferenceSession(str(candidate),providers=['CPUExecutionProvider'])
        errors=[]
        for x in samples[::max(1,len(samples)//10)][:10]:
            ref=np.asarray(base.run(None,{inp:x})[0]); pred=np.asarray(quant.run(None,{quant.get_inputs()[0].name:x})[0])
            if ref.shape!=pred.shape or not np.isfinite(pred).all():raise RuntimeError('Quantized output failed validation')
            errors.append(float(np.mean(np.abs(ref-pred))/max(float(np.mean(np.abs(ref))),1e-6)))
        print(f'Calibration-sample relative MAE vs FP32: {np.mean(errors):.2%} (not ground-truth accuracy)',flush=True)
        if np.mean(errors)>.15:print('WARNING: noticeable quantization degradation; use FP32 or recalibrate with more varied images.',flush=True)
        candidate.replace(output)
    print(f'Created {output}. Launch with --model fastdepth-int8 --onnx-model-path "{output}"',flush=True)

if __name__=='__main__':
    logging.basicConfig(level=logging.INFO)
    main()
