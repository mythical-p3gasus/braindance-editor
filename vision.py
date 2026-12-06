"""Independent latest-frame object detection worker (no HTTP, no shared model state)."""
from dataclasses import dataclass
import logging, threading, time
import numpy as np

@dataclass(frozen=True)
class VisionConfig:
    enabled: bool=False
    device: str='cpu'
    fps: float=5.
    confidence: float=.5
    gpu_index: int=0

@dataclass(frozen=True)
class Detection:
    label: str
    score: float
    box: tuple  # normalized xyxy, relative to the exact RGB input frame

@dataclass(frozen=True)
class VisionResult:
    seq: int
    rgb: np.ndarray
    detections: tuple
    ms: float
    generation: int
    anchors: tuple=()
    epoch: int=0
    mapped: bool=False

def parse_detections(boxes,labels,scores,categories,shape,confidence):
    h,w=shape[:2]; result=[]
    for box,label,score in zip(boxes,labels,scores):
        if not np.isfinite(score) or score<confidence or not np.isfinite(box).all():continue
        idx=int(label)
        if idx<=0 or idx>=len(categories) or categories[idx]=='N/A':continue
        x1,y1,x2,y2=np.clip(np.asarray(box,dtype=float)/[w,h,w,h],0,1)
        if x2<=x1 or y2<=y1:continue
        result.append(Detection(categories[idx],float(score),(x1,y1,x2,y2)))
    return tuple(sorted(result,key=lambda d:d.score,reverse=True)[:30])

def load_detector(config):
    import torch
    from torchvision.models.detection import ssdlite320_mobilenet_v3_large, SSDLite320_MobileNet_V3_Large_Weights
    if config.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('Vision CUDA/ROCm unavailable; select CPU.')
    device=torch.device(f'cuda:{config.gpu_index}' if config.device=='cuda' else 'cpu')
    weights=SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
    model=ssdlite320_mobilenet_v3_large(weights=weights).eval().to(device)
    transform=weights.transforms();categories=weights.meta['categories']
    def predict(rgb,confidence):
        image=transform(torch.from_numpy(np.ascontiguousarray(rgb)).permute(2,0,1)).to(device)
        with torch.inference_mode():out=model([image])[0]
        return parse_detections(out['boxes'].cpu().numpy(),out['labels'].cpu().numpy(),out['scores'].cpu().numpy(),categories,rgb.shape,confidence)
    return predict

class VisionWorker:
    def __init__(self,capture):
        self.capture=capture;self.lock=threading.Lock();self.config=VisionConfig();self.revision=0
        self.result=None;self.status='OFF';self.error='';self.thread=None;self.count=0
    def configure(self,args):
        config=VisionConfig(getattr(args,'vision',False),getattr(args,'vision_device','cpu'),getattr(args,'vision_fps',5.),getattr(args,'vision_confidence',.5),getattr(args,'gpu_index',0))
        with self.lock:
            if config==self.config:return
            self.config=config;self.revision+=1;self.result=None;self.error='';self.status='QUEUED' if config.enabled else 'OFF'
    def snapshot(self):
        with self.lock:return self.config.enabled,self.status,self.result,self.error
    def start(self):
        self.thread=threading.Thread(target=self.run,name='VISION',daemon=True);self.thread.start()
    def close(self):
        if self.thread:self.thread.join(timeout=.5)
    def run(self):
        cap=self.capture;predict=None;loaded=None;last=-1;failed=-1;last_scan=-1;last_scan_at=0.
        while not cap.stop.is_set():
            with self.lock:cfg=self.config;rev=self.revision
            if not cfg.enabled:
                predict=None;loaded=None;last=-1;last_scan=-1;last_scan_at=0.;cap.stop.wait(.05);continue
            if rev==failed:cap.stop.wait(.05);continue
            try:
                key=(cfg.device,cfg.gpu_index)
                if predict is None or loaded!=key:
                    predict=None;loaded=None
                    with self.lock:
                        if rev==self.revision:self.status='LOADING SSDLITE'
                    cap.stage('VISION','Loading SSDLite MobileNetV3 / '+cfg.device)
                    predict=load_detector(cfg);loaded=key;last=-1;last_scan=-1;last_scan_at=0.
                with cap.lock:
                    frame=cap.frame;gen=cap.generation;paused=cap.pause.is_set();barrier=cap.resume_after
                    scan=cap.scan_frame;epoch=cap.map_epoch
                    if scan is not None and scan.generation==gen and scan.seq>barrier:
                        if scan.seq!=last_scan or time.monotonic()-last_scan_at<.75:
                            # Prefer a coherent RGB-D sample. If depth stalls, fall back
                            # to fresh RGB so the detector still runs independently.
                            frame=(scan.seq,scan.rgb)
                        else:scan=None
                    else:scan=None
                if paused or frame is None or (scan is not None and frame[0]==last_scan) or (scan is None and frame[0]<=last) or frame[0]<=barrier:
                    cap.stop.wait(.025);continue
                seq,rgb=frame;last=max(last,seq)
                if scan is not None:last_scan=seq;last_scan_at=time.monotonic()
                start=time.monotonic();detections=predict(rgb,cfg.confidence)
                from scanner import anchor_objects
                anchors=anchor_objects(scan,detections) if scan is not None else ()
                ms=(time.monotonic()-start)*1000
                # The thumbnail and its bounding boxes are from exactly the same frame.
                # Do not publish if paused, model config changed, or old generation.
                with cap.lock:
                    if cap.pause.is_set() or cap.generation!=gen or cap.map_epoch!=epoch or cap.stop.is_set():continue
                    with self.lock:
                        if rev!=self.revision:continue
                        self.result=VisionResult(seq,rgb,tuple(detections),ms,gen,anchors,epoch,scan.mapped if scan is not None else False);self.status='ACTIVE';self.error='';self.count+=1
                cap.stage('VISION','Object detection active')
                cap.metrics(vision_frames=self.count,vision_ms=round(ms,1),vision_seq=seq,vision_objects=len(detections),vision_device=cfg.device,vision_labels=', '.join(d.label for d in detections[:8]))
                cap.stop.wait(max(0,1/cfg.fps-(time.monotonic()-start)))
            except Exception as exc:
                logging.exception('Vision worker failed');predict=None;loaded=None;failed=rev
                with self.lock:
                    if rev==self.revision:self.status='ERROR';self.error=f'{type(exc).__name__}: {exc}'
                cap.stage('VISION','ERROR (depth continues)')
